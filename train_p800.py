#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3.5-9B 多模态 SFT（图像输入 + 工具调用的多轮对话），昆仑芯 P800 版本。

在 train_torch.py 的基础上改写，去掉了 P800 上装不了或需要厂商适配的依赖:
  - 不用 flash-attn / flash-linear-attention / causal-conv1d（都是英伟达卡的算子）；
  - 不用 DeepSpeed（需要昆仑芯适配的版本，本脚本未集成），多卡走 PyTorch 自带的 DDP；
  - 因此本版本只建议做 LoRA 训练；全参数训练 9B 单卡显存放不下。

环境: 昆仑芯 xPytorch 镜像，Python >= 3.11，transformers >= 5.9，pillow，accelerate，peft。
      先运行 `python train_p800.py --probe_only` 查看环境是否被正确识别。

数据: jsonl 或 json 文件，每条样本的格式与 train_swift.py 完全相同（ms-swift 的 Agent 多模态格式），
      本脚本会把它转换成 OpenAI 消息格式，再交给模型自带的对话模板渲染:

  {"tools": "[{\\"type\\": \\"function\\", \\"function\\": {\\"name\\": \\"get_weather\\", \\"parameters\\": {...}}}]",
   "images": ["/data/imgs/1.jpg"],
   "messages": [
     {"role": "user", "content": "<image>图里是哪个城市？查一下那里的天气"},
     {"role": "tool_call", "content": "{\\"name\\": \\"get_weather\\", \\"arguments\\": {\\"city\\": \\"上海\\"}}"},
     {"role": "tool_response", "content": "{\\"city\\": \\"上海\\", \\"weather\\": \\"小雨\\", \\"temp\\": 18}"},
     {"role": "assistant", "content": "图中是上海外滩，当地目前小雨，气温 18℃。"}]}

  图片路径支持本地路径、http(s) 链接和 base64 data URI。
  工具也可以返回图片: 在 tool_response 的 JSON 字符串里用 "<image>" 占位，并把图片路径按顺序追加到 images。
  注意: 同一批里不能混放带图片和纯文本的样本，所以数据里两种都有时请保持 --batch_size 1（默认值）。

启动:
  查看环境:   python train_p800.py --probe_only
  单卡 LoRA:  XPU_VISIBLE_DEVICES=0 python train_p800.py --data data/train.jsonl
  8 卡 LoRA:  XPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 train_p800.py --data data/train.jsonl
  显存不够:   加 --max_pixels 524288（每张图约 512 个 token）并调低 --max_length

显存日志: 每处理完一个批次打印一次显存（已分配 / 本批峰值 / 预留）以及该批次的 token 数和图片数，
          --mem_log_steps N 控制打印间隔，0 为不打印；显存不足时会打印出错批次的规模。

损失掩码: 只对 assistant 回复（含工具调用）计算 loss；system、user、工具返回、
          以及回复开头的 <|im_start|>assistant\\n 和空的 <think></think> 块不计 loss。
          启动时会自检：逐段拼接的编码结果必须与整条编码完全一致，否则直接报错退出。

说明: 这个脚本没有在 P800 上验证过，只在本机用极小的模型跑通过流程。如果报错，
      请把启动时打印的环境信息和完整报错发回来。
"""
import argparse
import base64
import importlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.request

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor, Trainer, TrainingArguments

IM_START = '<|im_start|>'
IMAGE_TAG = '<image>'  # 数据里的图片占位符
IMAGE_PAD = '<|image_pad|>'  # 对话模板渲染后的图片占位符
ASSISTANT_HEAD = 'assistant\n'  # 紧跟在 <|im_start|> 之后
EMPTY_THINK = '<think>\n\n</think>\n\n'  # 对话模板为最后一轮回复自动加的空思考块
PATCH_FACTOR = 32  # 图片宽高需对齐到 patch_size(16) * merge_size(2)
DTYPES = {'bfloat16': torch.bfloat16, 'float16': torch.float16, 'float32': torch.float32}


def maybe_relaunch():
    """设置了 NPROC_PER_NODE 且当前不在 torchrun 进程中时，用 torchrun 重新拉起自己。"""
    nproc = int(os.environ.get('NPROC_PER_NODE', '1'))
    if nproc <= 1 or 'LOCAL_RANK' in os.environ:
        return
    cmd = [sys.executable, '-m', 'torch.distributed.run', f'--nproc_per_node={nproc}',
           os.path.abspath(__file__), *sys.argv[1:]]
    os.execvp(cmd[0], cmd)


def pick_accelerator():
    """返回 (设备类型, 卡数)。昆仑芯的 xPytorch 可能把卡暴露成 cuda，也可能暴露成 xpu，两种都认。"""
    for name in ('cuda', 'xpu'):
        mod = getattr(torch, name, None)
        if mod is None:
            continue
        try:
            if mod.is_available() and mod.device_count() > 0:
                return name, mod.device_count()
        except Exception:
            continue
    return 'cpu', 0


def probe_environment():
    """打印环境信息，方便在 P800 上确认软件栈是否可用。"""
    import transformers
    device, count = pick_accelerator()
    log(f'Python {sys.version.split()[0]} | torch {torch.__version__} | transformers {transformers.__version__}')
    log(f'加速卡: {"识别到 %d 张，设备类型 %s" % (count, device) if count else "未识别到加速卡"}')
    for label, module in (('flash-linear-attention', 'fla'), ('causal-conv1d', 'causal_conv1d'),
                          ('flash-attn', 'flash_attn')):
        try:
            importlib.import_module(module)
            log(f'  {label}: 已安装')
        except Exception:
            log(f'  {label}: 未安装，transformers 会回退到普通实现（更慢、更占显存）')
    return device, count


def log(*parts):
    if int(os.environ.get('LOCAL_RANK', 0)) == 0:
        print(*parts, flush=True)


# ---------------------------------------------------------------- 数据处理

def load_jsonl(path):
    """读取训练数据：jsonl（每行一条样本）或带缩进的 json 数组文件。"""
    with open(path, encoding='utf-8') as f:
        text = f.read()
    rows = []
    if text.lstrip().startswith('['):  # json 数组，整体解析
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as e:
            raise SystemExit(f'{path} 不是合法的 JSON 文件: {e}')
        if not isinstance(rows, list):
            raise SystemExit(f'{path} 的顶层必须是数组')
    else:  # jsonl，逐行解析
        for no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f'{path} 第 {no} 行不是合法 JSON: {e}')
    if not rows:
        raise SystemExit(f'{path} 中没有样本')
    return rows


def to_openai(sample):
    """ms-swift Agent 格式 -> (OpenAI messages, tools, 图片来源列表)。"""
    tools = sample.get('tools')
    if isinstance(tools, str):
        tools = json.loads(tools)
    images = sample.get('images') or []
    used = 0
    msgs = []
    for m in sample['messages']:
        role, content = m['role'], m.get('content') or ''
        # 把文本里的 <image> 依次替换成图片项，图片顺序与对话模板中的 <|image_pad|> 一致
        if isinstance(content, str) and IMAGE_TAG in content:
            parts, cursor = [], 0
            for mt in re.finditer(re.escape(IMAGE_TAG), content):
                if mt.start() > cursor:
                    parts.append({'type': 'text', 'text': content[cursor:mt.start()]})
                if used >= len(images):
                    raise ValueError('<image> 数量多于 images 数量')
                parts.append({'type': 'image', 'image': images[used]})
                used += 1
                cursor = mt.end()
            if cursor < len(content):
                parts.append({'type': 'text', 'text': content[cursor:]})
            content = parts
        if role == 'tool_call':
            call = json.loads(content) if isinstance(content, str) else content
            tc = {'type': 'function',
                  'function': {'name': call['name'], 'arguments': call.get('arguments', {})}}
            # 连续的并行工具调用合并进同一条 assistant 消息
            if msgs and msgs[-1].get('_tool_calls_only'):
                msgs[-1]['tool_calls'].append(tc)
            else:
                msgs.append({'role': 'assistant', 'content': '', 'tool_calls': [tc], '_tool_calls_only': True})
        elif role in ('tool_response', 'tool'):
            # 工具返回里带 <image> 时，上面已经把 content 转成图文列表，直接保留，让对话模板把图片插到对应位置
            if isinstance(content, (str, list)):
                tool_content = content
            else:
                tool_content = json.dumps(content, ensure_ascii=False)
            msgs.append({'role': 'tool', 'content': tool_content})
        else:
            msgs.append({'role': role, 'content': content})
    for m in msgs:
        m.pop('_tool_calls_only', None)
    return msgs, tools, images


def smart_resize(w, h, max_pixels):
    """等比缩放到不超过 max_pixels，宽高对齐到 32 的倍数（与 Qwen 的 smart_resize 一致）。"""
    w2, h2 = max(PATCH_FACTOR, round(w / PATCH_FACTOR) * PATCH_FACTOR), max(PATCH_FACTOR, round(h / PATCH_FACTOR) * PATCH_FACTOR)
    if w2 * h2 > max_pixels:
        beta = math.sqrt(w * h / max_pixels)
        w2 = max(PATCH_FACTOR, math.floor(w / beta / PATCH_FACTOR) * PATCH_FACTOR)
        h2 = max(PATCH_FACTOR, math.floor(h / beta / PATCH_FACTOR) * PATCH_FACTOR)
    return w2, h2


def load_image(src, max_pixels):
    s = str(src)
    if s.startswith(('http://', 'https://')):
        img = Image.open(io.BytesIO(urllib.request.urlopen(s, timeout=30).read()))
    elif s.startswith('data:'):
        img = Image.open(io.BytesIO(base64.b64decode(s.split(',', 1)[1])))
    else:
        img = Image.open(s)
    img = img.convert('RGB')
    w, h = img.size
    w2, h2 = smart_resize(w, h, max_pixels)
    return img if (w2, h2) == (w, h) else img.resize((w2, h2), Image.BICUBIC)


class SftDataset(Dataset):
    def __init__(self, path, processor, args):
        self.processor = processor
        self.max_length = args.max_length
        self.max_pixels = args.max_pixels
        self.image_token = getattr(processor, 'image_token', IMAGE_PAD)
        self.pad_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id
        self.samples = [to_openai(r) for r in load_jsonl(path)]

        # assistant 消息头和空思考块各占多少个 token（这部分不计 loss）
        head = IM_START + ASSISTANT_HEAD
        self.head_len = len(self._tokens(head))
        self.think_len = len(self._tokens(head + EMPTY_THINK)) - self.head_len
        assert self._tokens(head + EMPTY_THINK)[:self.head_len] == self._tokens(head)
        # 启动时先把所有样本编码一遍：丢掉超过 max_length 的样本，并统计长度
        kept, lengths = [], []
        for i, s in enumerate(self.samples):
            n = len(self.encode(s)['input_ids'])
            if n <= self.max_length:
                kept.append(i)
                lengths.append(n)
            if (i + 1) % 500 == 0:
                log(f'  数据预处理 {i + 1}/{len(self.samples)}')
        self.index = kept
        lengths.sort()
        if not self.index:
            raise SystemExit('所有样本都超过 max_length，请调大 --max_length 或调小 --max_pixels')
        log(f'数据: 保留 {len(self.index)} 条，丢弃 {len(self.samples) - len(self.index)} 条超长；'
            f'长度 中位数 {lengths[len(lengths) // 2]} / 最长 {lengths[-1]} (上限 {self.max_length})')

        # 自检：逐段拼接的编码结果必须与整条编码完全一致，否则 loss 掩码会错位
        for i in self.index[:args.check]:
            self._check(self.samples[i])

    def _tokens(self, text):
        ids = self.processor(text=[text])['input_ids']
        return ids[0] if isinstance(ids[0], list) else ids[0].tolist()

    def encode(self, sample):
        msgs, tools, img_srcs = sample
        images = [load_image(s, self.max_pixels) for s in img_srcs]
        text = self.processor.apply_chat_template(msgs, tools=tools, tokenize=False)
        input_ids, labels, feats, seq_feats = [], [], {}, {}
        pos = 0
        # 对话模板以 <|im_start|> 分段，逐段编码后拼接，这样才能知道每一段的 token 边界
        for piece in text.split(IM_START)[1:]:
            n_img = piece.count(self.image_token)
            out = self.processor(text=[IM_START + piece], images=images[pos:pos + n_img] or None,
                                 return_tensors='pt')
            pos += n_img
            ids = out['input_ids'][0].tolist()
            lab = [-100] * len(ids)
            if piece.startswith(ASSISTANT_HEAD):
                skip = self.head_len
                if piece[len(ASSISTANT_HEAD):].startswith(EMPTY_THINK):
                    skip += self.think_len
                lab[skip:] = ids[skip:]
            input_ids += ids
            labels += lab
            for k, v in out.items():
                if k in ('input_ids', 'attention_mask'):
                    continue
                if v.ndim == 2 and v.shape == (1, len(ids)):  # 与序列等长的字段，如 mm_token_type_ids
                    seq_feats.setdefault(k, []).append(v[0])
                else:  # 图片特征，如 pixel_values、image_grid_thw
                    feats.setdefault(k, []).append(v)
        return {'input_ids': input_ids, 'labels': labels,
                **{k: torch.cat(v) for k, v in seq_feats.items()},
                **{k: torch.cat(v, dim=0) for k, v in feats.items()}}

    def _check(self, sample):
        msgs, tools, img_srcs = sample
        images = [load_image(s, self.max_pixels) for s in img_srcs]
        text = self.processor.apply_chat_template(msgs, tools=tools, tokenize=False)
        whole = self.processor(text=[text], images=images or None)['input_ids'][0]
        whole = whole if isinstance(whole, list) else whole.tolist()
        if whole != self.encode(sample)['input_ids']:
            raise SystemExit('分段编码与整条编码不一致，loss 掩码会错位，请检查 transformers 版本')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        return self.encode(self.samples[self.index[i]])


def make_collator(pad_id):
    def collate(batch):
        max_len = max(len(b['input_ids']) for b in batch)
        out = {'input_ids': [], 'attention_mask': [], 'labels': []}
        for b in batch:
            n = max_len - len(b['input_ids'])
            out['input_ids'].append(b['input_ids'] + [pad_id] * n)
            out['attention_mask'].append([1] * len(b['input_ids']) + [0] * n)
            out['labels'].append(b['labels'] + [-100] * n)
        out = {k: torch.tensor(v) for k, v in out.items()}
        keys = set().union(*(b.keys() for b in batch))
        if any(k not in b for b in batch for k in keys):
            raise ValueError('同一批里既有带图片的样本又有纯文本样本，模型无法混算。'
                             '请使用 --batch_size 1（默认值），或把数据按是否含图片分开训练。')
        for k in batch[0]:
            if k in out:
                continue
            if batch[0][k].ndim == 1 and all(len(b[k]) == len(b['input_ids']) for b in batch):
                # 与序列等长的字段（如 mm_token_type_ids）：补零后堆叠
                out[k] = torch.stack([torch.nn.functional.pad(b[k], (0, max_len - len(b[k]))) for b in batch])
            else:  # 图片特征（pixel_values、image_grid_thw）：按样本顺序拼接
                out[k] = torch.cat([b[k] for b in batch], dim=0)
        return out
    return collate


# ---------------------------------------------------------------- 显存日志

class MemoryLogger:
    """每处理完一个批次打印一次显存，只统计 0 号进程所在的那张卡。"""

    def __init__(self, device_type, every):
        self.mod = getattr(torch, device_type, None) if device_type in ('cuda', 'xpu') else None
        self.every = max(0, every)
        self.n = 0  # 已完成的批次数
        self.peak = 0.0  # 训练期间的显存峰值
        self.last = (0, 0)  # 最近一个批次的 (token 数, 图片数)
        self.ok = self.mod is not None and hasattr(self.mod, 'memory_allocated')
        self.warned = False

    def _gb(self, fn):
        try:
            return fn() / 1024 ** 3
        except Exception:
            return 0.0

    def note(self, inputs):
        """记住正在处理的批次规模，显存不足时用它判断是哪类样本。"""
        ids = inputs.get('input_ids') if isinstance(inputs, dict) else None
        grid = inputs.get('image_grid_thw') if isinstance(inputs, dict) else None
        self.last = (int(ids.shape[1]) if ids is not None else 0,
                     int(grid.shape[0]) if grid is not None else 0)

    def log_batch(self):
        self.n += 1
        if self.every == 0 or self.n % self.every != 0:
            return
        if not self.ok:
            if not self.warned:
                self.warned = True
                log('当前设备的 PyTorch 不提供显存查询接口，无法打印显存日志。')
            return
        used = self._gb(self.mod.memory_allocated)
        reserved = self._gb(getattr(self.mod, 'memory_reserved', lambda: 0))
        peak = self._gb(getattr(self.mod, 'max_memory_allocated', lambda: 0))
        self.peak = max(self.peak, peak)
        reset = getattr(self.mod, 'reset_peak_memory_stats', None)
        if reset is not None:
            try:
                reset()
            except Exception:
                pass
        log(f'{time.strftime("%H:%M:%S")} 批次 {self.n} | 本批 {self.last[0]} token、{self.last[1]} 张图 | '
            f'已分配 {used:.1f} GB | 本批峰值 {peak:.1f} GB | 预留 {reserved:.1f} GB')


class MemoryTrainer(Trainer):
    """在每个批次的前向和反向结束后记录显存。"""

    mem_logger = None

    def training_step(self, model, inputs, *args, **kwargs):
        if self.mem_logger is not None:
            self.mem_logger.note(inputs)
        loss = super().training_step(model, inputs, *args, **kwargs)
        if self.mem_logger is not None:
            self.mem_logger.log_batch()
        return loss


# ---------------------------------------------------------------- 训练

def main():
    maybe_relaunch()
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--data', help='训练数据 jsonl 路径')
    p.add_argument('--model', default='Qwen/Qwen3.5-9B')
    p.add_argument('--output_dir', default='output/qwen3.5-9b-sft-p800')
    p.add_argument('--mode', choices=['lora', 'full'], default='lora')
    p.add_argument('--dtype', choices=list(DTYPES), default='bfloat16',
                   help='如果 P800 不支持 bf16 而报错，改用 float16')
    p.add_argument('--attn_impl', choices=['sdpa', 'eager'], default='sdpa',
                   help='sdpa 报错时改用 eager（更慢，但兼容性最好）')
    p.add_argument('--dist_backend', default=None,
                   help='多卡时手动指定通信后端，例如 xccl；不填则由 PyTorch 自动选择')
    p.add_argument('--max_length', type=int, default=8192, help='超过该长度的样本会被丢弃')
    p.add_argument('--max_pixels', type=int, default=1024 * 1024, help='单张图片缩放后的最大像素，约 1024 个 token')
    p.add_argument('--epochs', type=float, default=3)
    p.add_argument('--batch_size', type=int, default=1, help='每卡 batch size')
    p.add_argument('--grad_accum', type=int, default=16)
    p.add_argument('--lr', type=float, default=None, help='不填则 LoRA 用 1e-4，全参数用 1e-5')
    p.add_argument('--lora_rank', type=int, default=16)
    p.add_argument('--save_steps', type=int, default=100)
    p.add_argument('--num_workers', type=int, default=4)
    p.add_argument('--warmup_ratio', type=float, default=0.03)
    p.add_argument('--resume', default=None, help='从该 checkpoint 目录继续训练')
    p.add_argument('--save_optimizer', action='store_true', help='保存 checkpoint 时连同优化器状态一起保存')
    p.add_argument('--check', type=int, default=8, help='启动时自检的样本数')
    p.add_argument('--mem_log_steps', type=int, default=1,
                   help='每隔多少个批次打印一次显存，0 为不打印（默认每个批次都打印）')
    p.add_argument('--probe_only', action='store_true', help='只打印环境信息，不训练')
    p.add_argument('--cpu', action='store_true', help='强制用 CPU 训练（仅用于小模型冒烟测试）')
    args = p.parse_args()

    device, n_cards = probe_environment()
    if args.probe_only:
        return
    if not args.data:
        p.error('需要 --data 指定训练数据')
    if device == 'cpu' and not args.cpu:
        raise SystemExit('没有识别到昆仑芯加速卡，训练会落到 CPU 上。请确认是在昆仑芯 xPytorch 镜像中运行，'
                         '并检查 XPU_VISIBLE_DEVICES 是否把卡分配给了本进程。')
    if 'LOCAL_RANK' in os.environ and args.dist_backend:
        # 多卡且手动指定了通信后端时，先在这里初始化，Trainer 会直接复用
        torch.distributed.init_process_group(backend=args.dist_backend)
    is_lora = args.mode == 'lora'
    if not is_lora:
        log('提示: 本脚本没有集成 DeepSpeed，全参数训练时每张卡都要放下完整的优化器状态，9B 模型在 96GB 显存上很可能不够。')

    processor = AutoProcessor.from_pretrained(args.model)
    log('预处理数据中（首次会较慢，图片越多越明显）...')
    dataset = SftDataset(args.data, processor, args)

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=DTYPES[args.dtype], attn_implementation=args.attn_impl)
    model.config.use_cache = False
    if is_lora:
        from peft import LoraConfig, get_peft_model
        # 只给语言模型里的线性层加 LoRA；视觉编码器（名字含 visual）和输出层 lm_head 不动
        targets = [n for n, m in model.named_modules()
                   if isinstance(m, torch.nn.Linear) and 'visual' not in n and not n.startswith('lm_head')]
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=args.lora_rank * 2, lora_dropout=0.05,
            target_modules=targets, task_type='CAUSAL_LM'))
        model.print_trainable_parameters()

    fields = TrainingArguments.__dataclass_fields__

    def compat(new_name, old_name, value):
        """transformers 不同版本里改过名的参数：优先用新名，旧版本退回旧名。"""
        return {new_name: value} if new_name in fields else {old_name: value}

    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr if args.lr else (1e-4 if is_lora else 1e-5),
        lr_scheduler_type='cosine',
        # 新版 transformers 移除了 warmup_ratio，改为给 warmup_steps 传 0~1 的小数表示预热比例
        **compat('warmup_ratio', 'warmup_steps', args.warmup_ratio),
        bf16=args.dtype == 'bfloat16',
        fp16=args.dtype == 'float16',
        **compat('activation_checkpointing', 'gradient_checkpointing', True),
        **compat('activation_checkpointing_kwargs', 'gradient_checkpointing_kwargs', {'use_reentrant': False}),
        use_cpu=device == 'cpu',
        dataloader_pin_memory=device == 'cuda',
        save_steps=args.save_steps,
        save_total_limit=3,
        save_only_model=not args.save_optimizer,
        logging_steps=5,
        dataloader_num_workers=args.num_workers,
        remove_unused_columns=False,
        report_to='none',
        seed=42,
    )
    trainer = MemoryTrainer(model=model, args=targs, train_dataset=dataset,
                            data_collator=make_collator(dataset.pad_id))
    mem = MemoryLogger(device, args.mem_log_steps)
    trainer.mem_logger = mem
    # 训练器不一定能认出昆仑芯的卡，这里确认模型确实被放到了加速卡上，避免悄悄用 CPU 训练
    model_device = next(model.parameters()).device.type
    if device != 'cpu' and model_device != device:
        raise SystemExit(f'训练器把模型放到了 {model_device} 上，而不是加速卡（{device}）。'
                         '这说明当前版本的 transformers 还不认识这块卡，请把这段报错和环境信息发回来。')
    log(f'模型所在设备: {model_device} | 数据类型: {args.dtype} | 注意力实现: {args.attn_impl} | '
        f'LoRA: {is_lora} | 卡数: {torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1}')
    try:
        trainer.train(resume_from_checkpoint=args.resume)
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            log(f'显存不足。已成功处理 {mem.n} 个批次；出错的是第 {mem.n + 1} 个批次，'
                f'{mem.last[0]} token、{mem.last[1]} 张图；此前记录到的显存峰值 {mem.peak:.1f} GB。')
        raise
    log(f'训练期间的显存峰值: {mem.peak:.1f} GB')
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    log(f'训练完成，结果已保存到 {args.output_dir}')


if __name__ == '__main__':
    main()
