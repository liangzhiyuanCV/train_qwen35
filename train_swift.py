#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3.5-9B 多模态 SFT（图像输入 + 工具调用的多轮对话），基于 ms-swift。

环境: pip install -U ms-swift "transformers>=5.9" "qwen_vl_utils>=0.0.14" peft liger-kernel deepspeed
      以及 flash-attn / flash-linear-attention / causal-conv1d 三个加速算子。

数据: jsonl，每行一条样本，使用 ms-swift 的 Agent 多模态格式（tools 是 JSON 字符串，
      tool_call / tool_response 的 content 也是 JSON 字符串，<image> 与 images 按顺序对应）:

  {"tools": "[{\\"type\\": \\"function\\", \\"function\\": {\\"name\\": \\"get_weather\\", \\"parameters\\": {...}}}]",
   "images": ["/data/imgs/1.jpg"],
   "messages": [
     {"role": "user", "content": "<image>图里是哪个城市？查一下那里的天气"},
     {"role": "tool_call", "content": "{\\"name\\": \\"get_weather\\", \\"arguments\\": {\\"city\\": \\"上海\\"}}"},
     {"role": "tool_response", "content": "{\\"city\\": \\"上海\\", \\"weather\\": \\"小雨\\", \\"temp\\": 18}"},
     {"role": "assistant", "content": "图中是上海外滩，当地目前小雨，气温 18℃。"}]}

启动:
  单卡 LoRA:        python train_swift.py --dataset data/train.jsonl
  4 卡 LoRA:        NPROC_PER_NODE=4 CUDA_VISIBLE_DEVICES=0,1,2,3 python train_swift.py --dataset data/train.jsonl
  8 卡全参数:       NPROC_PER_NODE=8 python train_swift.py --dataset data/train.jsonl --mode full --deepspeed zero3

本脚本没有列出的 swift sft 参数，可以直接追加在命令行末尾，例如 --packing true --freeze_vit true
"""
import os

# 单张图片最多占用的 token 数，必须在导入 ms-swift 之前设置
os.environ.setdefault('IMAGE_MAX_TOKEN_NUM', '1024')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import argparse
import subprocess
import sys


def maybe_relaunch():
    """设置了 NPROC_PER_NODE 且当前不在 torchrun 进程中时，用 torchrun 重新拉起自己。"""
    nproc = int(os.environ.get('NPROC_PER_NODE', '1'))
    if nproc <= 1 or 'LOCAL_RANK' in os.environ:
        return
    cmd = [sys.executable, '-m', 'torch.distributed.run', f'--nproc_per_node={nproc}',
           os.path.abspath(__file__), *sys.argv[1:]]
    sys.exit(subprocess.call(cmd))


def build_command(a, extra):
    is_lora = a.mode == 'lora'
    cmd = [
        '--model', a.model,
        '--dataset', a.dataset,
        '--output_dir', a.output_dir,
        '--tuner_type', a.mode,
        '--torch_dtype', 'bfloat16',
        '--attn_impl', a.attn_impl,
        '--max_length', str(a.max_length),
        '--num_train_epochs', str(a.epochs),
        '--per_device_train_batch_size', str(a.batch_size),
        '--gradient_accumulation_steps', str(a.grad_accum),
        '--learning_rate', str(a.lr if a.lr else (1e-4 if is_lora else 1e-5)),
        '--lr_scheduler_type', 'cosine',
        '--warmup_ratio', '0.03',
        '--split_dataset_ratio', '0.01',
        '--eval_steps', str(a.save_steps),
        '--save_steps', str(a.save_steps),
        '--save_total_limit', '3',
        '--logging_steps', '5',
        '--seed', '42',
        '--dataset_num_proc', '8',
        '--dataloader_num_workers', '4',
        # 思考模式：空 <think> 块不计 loss
        '--add_non_thinking_prefix', 'true',
        '--loss_scale', 'ignore_empty_think',
        '--report_to', a.report_to,
    ]
    if is_lora:
        cmd += ['--lora_rank', str(a.lora_rank), '--lora_alpha', str(a.lora_rank * 2),
                '--target_modules', 'all-linear']
    if a.deepspeed != 'none':
        cmd += ['--deepspeed', a.deepspeed]
    if a.liger:
        cmd += ['--use_liger_kernel', 'true']
    return cmd + extra


def main():
    maybe_relaunch()
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--dataset', required=True, help='训练数据 jsonl 路径')
    p.add_argument('--model', default='Qwen/Qwen3.5-9B')
    p.add_argument('--output_dir', default='output/qwen3.5-9b-sft')
    p.add_argument('--mode', choices=['lora', 'full'], default='lora')
    p.add_argument('--deepspeed', choices=['none', 'zero2', 'zero3'], default='zero2')
    p.add_argument('--attn_impl', choices=['flash_attention_2', 'sdpa'], default='flash_attention_2')
    p.add_argument('--max_length', type=int, default=8192)
    p.add_argument('--epochs', type=float, default=3)
    p.add_argument('--batch_size', type=int, default=1, help='每卡 batch size')
    p.add_argument('--grad_accum', type=int, default=16)
    p.add_argument('--lr', type=float, default=None, help='不填则 LoRA 用 1e-4，全参数用 1e-5')
    p.add_argument('--lora_rank', type=int, default=16)
    p.add_argument('--save_steps', type=int, default=100)
    p.add_argument('--liger', action='store_true', help='开启 liger kernel 以降低显存')
    p.add_argument('--report_to', default='tensorboard')
    a, extra = p.parse_known_args()

    from swift import sft_main
    cmd = build_command(a, extra)
    if int(os.environ.get('LOCAL_RANK', 0)) == 0:
        print('swift sft \\\n  ' + ' '.join(cmd), flush=True)
    sft_main(cmd)


if __name__ == '__main__':
    main()
