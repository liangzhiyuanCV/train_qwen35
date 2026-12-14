# Qwen3.5-9B 多模态 SFT 训练脚本

用图像输入和工具调用的多轮对话数据微调 Qwen3.5-9B。每个脚本一个 `.py` 文件，读同一种 jsonl 数据。

> 三个脚本都还没有在真实的 GPU 或昆仑芯 P800 上跑过完整训练。数据处理部分用 Qwen3.5-9B 的真实分词器检查过，训练流程用极小的模型在 CPU 上跑通过。第一次使用请先用几十条数据试跑。

## 脚本一览

| 脚本 | 依赖 | 适用硬件 | 说明 |
|---|---|---|---|
| `train_swift.py` | ms-swift 4.x 及其依赖 | 英伟达 GPU | 基于 ms-swift，数据清洗和损失掩码由框架完成 |
| `train_torch.py` | torch、transformers、accelerate、deepspeed，LoRA 需要 peft | 英伟达 GPU | 不用 ms-swift，脚本自己完成数据转换和损失掩码 |
| `train_p800.py` | 昆仑芯 xPytorch、transformers、accelerate、peft | 昆仑芯 P800 | 只建议做 LoRA，不使用 DeepSpeed 和英伟达专用算子 |

三个脚本都支持 LoRA 和全参数两种模式。`train_p800.py` 的全参数训练因为没有 DeepSpeed，显存很可能不够。

## 环境准备

**`train_swift.py`**

```bash
pip install -U ms-swift "transformers>=5.9" "qwen_vl_utils>=0.0.14" peft deepspeed
# 加速算子，需要编译安装
pip install "flash-attn==2.8.3" --no-build-isolation
pip install "flash-linear-attention>=0.4.2" --no-build-isolation
pip install git+https://github.com/Dao-AILab/causal-conv1d --no-build-isolation
```

**`train_torch.py`**

```bash
pip install "transformers>=5.9" accelerate deepspeed peft
# 下面三个加速算子不装也能跑，但会慢很多、更占显存
pip install "flash-attn==2.8.3" --no-build-isolation
pip install "flash-linear-attention>=0.4.2" --no-build-isolation
pip install git+https://github.com/Dao-AILab/causal-conv1d --no-build-isolation
```

**`train_p800.py`**

使用昆仑芯提供的 xPytorch 镜像，镜像里的 Python 需要 3.11 或更高，transformers 需要 5.9 或更高。不需要安装上面的加速算子，也不需要 DeepSpeed。

## 数据格式

训练数据是 jsonl 文件（每行一条样本），也可以是带缩进的 json 数组文件，三个脚本都能直接读取。`tools` 是工具定义的 JSON 字符串，`tool_call` 和 `tool_response` 的内容也是 JSON 字符串。文本里的 `<image>` 和 `images` 列表按顺序一一对应。

```json
{"tools": "[{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}]",
 "images": ["/data/imgs/1.jpg"],
 "messages": [
   {"role": "user", "content": "<image>图里是哪个城市？查一下那里的天气"},
   {"role": "tool_call", "content": "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"上海\"}}"},
   {"role": "tool_response", "content": "{\"city\": \"上海\", \"weather\": \"小雨\", \"temp\": 18}"},
   {"role": "assistant", "content": "图中是上海外滩，当地目前小雨，气温 18℃。"}]}
```

不需要工具调用时，去掉 `tools` 字段，`messages` 里只放 `user` 和 `assistant` 即可。连续的多条 `tool_call` 会被当作并行工具调用处理。

**工具返回图片。** 在 `tool_response` 的 JSON 字符串里用 `<image>` 占位，再把图片路径按顺序追加到 `images`。`<image>` 可以出现在 `messages` 的任何位置，三个脚本都按出现顺序和 `images` 对应：

```json
{"tools": "[{\"type\": \"function\", \"function\": {\"name\": \"plot_category_share\", \"description\": \"按时间范围统计各品类销量并生成占比饼图，返回图片\", \"parameters\": {\"type\": \"object\", \"properties\": {\"start_date\": {\"type\": \"string\"}, \"end_date\": {\"type\": \"string\"}}, \"required\": [\"start_date\", \"end_date\"]}}}]",
 "images": ["data/images/category_share.png"],
 "messages": [
   {"role": "user", "content": "帮我生成上个月各品类销量占比的饼图"},
   {"role": "tool_call", "content": "{\"name\": \"plot_category_share\", \"arguments\": {\"start_date\": \"2026-11-01\", \"end_date\": \"2026-11-30\"}}"},
   {"role": "tool_response", "content": "{\"status\": \"success\", \"title\": \"2026年11月各品类销量占比\", \"image\": \"<image>\"}"},
   {"role": "assistant", "content": "已生成上个月各品类销量占比的饼图。其中服饰占 45%，占比最高；其次是数码 30%、食品 15%、美妆 10%。"}]}
```

如果用户上传了一张图，工具又返回了一张图，`images` 里就按对话中出现的先后顺序放两个路径。

`train_torch.py` 和 `train_p800.py` 的图片路径支持本地路径、http(s) 链接和 base64 data URI。`train_swift.py` 由 ms-swift 读取图片，支持哪些来源取决于 ms-swift。

## 示例数据集

`data/example.json` 是一个可以直接用来试跑的 4 条样本的小数据集，带缩进、中文内容，方便直接阅读。`data/example.jsonl` 是同一份数据的单行版本，内容完全相同。配图在 `data/images/` 下：

| 样本 | 内容 | 演示的写法 |
|---|---|---|
| 1 | 看柱状图找出销售额最高的季度，再把结论写入报表 | 两轮对话，第一轮只看图回答，第二轮调用工具 |
| 2 | 让工具生成各品类销量占比的饼图，再描述这张图 | 工具返回一张新图片，用户没有上传图片 |
| 3 | 看 7 天订单折线图，先查库存，再创建补货单 | 一轮里先后调用两个不同的工具 |
| 4 | 同时查询两个城市的天气 | 没有图片的纯文本样本，一次并行调用两个工具 |

用这个数据集试跑（`.json` 和 `.jsonl` 都可以直接传给脚本）：

```bash
python train_torch.py --data data/example.json --epochs 1
```

样本里的图片路径是相对仓库根目录的，请在仓库根目录下启动，或者把路径改成绝对路径。第 3 条样本没有图片，所以这个数据集必须保持 `--batch_size 1`（默认值）。

## 启动训练

**`train_swift.py`**

```bash
# 单卡 LoRA
python train_swift.py --dataset data/train.jsonl

# 4 卡 LoRA
NPROC_PER_NODE=4 CUDA_VISIBLE_DEVICES=0,1,2,3 python train_swift.py --dataset data/train.jsonl

# 8 卡全参数
NPROC_PER_NODE=8 python train_swift.py --dataset data/train.jsonl --mode full --deepspeed zero3
```

**`train_torch.py`**

```bash
# 单卡 LoRA
python train_torch.py --data data/train.jsonl

# 4 卡 LoRA
torchrun --nproc_per_node=4 train_torch.py --data data/train.jsonl --deepspeed zero2

# 8 卡全参数
torchrun --nproc_per_node=8 train_torch.py --data data/train.jsonl --mode full --deepspeed zero3
```

**`train_p800.py`**

```bash
# 先查看环境，不训练
python train_p800.py --probe_only

# 单卡 LoRA
XPU_VISIBLE_DEVICES=0 python train_p800.py --data data/train.jsonl

# 8 卡 LoRA
XPU_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 train_p800.py --data data/train.jsonl
```

## 常用参数

三个脚本的参数名基本一致，只有数据路径不同：`train_swift.py` 用 `--dataset`，另外两个用 `--data`。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model` | `Qwen/Qwen3.5-9B` | 模型名称或本地路径 |
| `--mode` | `lora` | `lora` 或 `full` |
| `--deepspeed` | 见各脚本 | `zero2`、`zero3` 或 `none`，`train_p800.py` 没有这个参数 |
| `--max_length` | 8192 | 超过长度的样本会被丢弃 |
| `--epochs` | 3 | 训练轮数 |
| `--batch_size` | 1 | 每张卡一次处理的样本数 |
| `--grad_accum` | 16 | 梯度累积步数 |
| `--lr` | 自动 | 不填时 LoRA 用 1e-4，全参数用 1e-5 |
| `--lora_rank` | 16 | LoRA 的秩 |
| `--save_steps` | 100 | 每多少步保存一次 |
| `--output_dir` | 见各脚本 | 输出目录 |

各脚本独有的参数：

- `train_swift.py`：`--liger` 开启 liger kernel 以降低显存；脚本不认识的其他参数会原样传给 ms-swift，例如 `--packing true`。
- `train_torch.py`：`--max_pixels` 限制单张图片的像素数（默认约 1024 个 token）；`--resume` 从指定的 checkpoint 继续训练；`--save_optimizer` 保存 checkpoint 时连同优化器状态一起保存。
- `train_p800.py`：`--dtype` 可选 `bfloat16`、`float16`、`float32`；`--attn_impl` 可选 `sdpa`、`eager`；`--probe_only` 只打印环境信息。

## 使用前要知道的几点

- **图片样本和纯文本样本不能放在同一批里。** `train_torch.py` 和 `train_p800.py` 遇到这种批次会报错。数据里两种都有时，请保持 `--batch_size 1`。
- **图片分辨率决定占用。** 一张图默认约占 1024 个 token。显存不够时，`train_torch.py` 和 `train_p800.py` 用 `--max_pixels 524288` 调小（约 512 个 token），`train_swift.py` 设置环境变量 `IMAGE_MAX_TOKEN_NUM=512`。
- **启动时会先把全部数据编码一遍。** `train_torch.py` 和 `train_p800.py` 用这一步丢掉超长样本，第一次运行会比较慢。
- **只有模型的回复参与训练。** 两个不用 ms-swift 的脚本只对 assistant 的回复和工具调用计算损失，系统提示、用户消息、工具返回和回复开头的空思考块都不计损失。
- **编码结果会自检。** `train_torch.py` 和 `train_p800.py` 启动时会核对分段编码和整条编码是否一致，不一致会直接报错退出。

## 查看显存变化

`train_torch.py` 和 `train_p800.py` 每处理完一个批次会打印一行显存日志，只打印 0 号进程所在的那张卡：

```
14:02:31 批次 37 | 本批 1563 token、1 张图 | 已分配 19.8 GB | 本批峰值 24.1 GB | 预留 25.6 GB
```

- **已分配**：这一批次结束后仍被占用的显存，主要是不变的模型权重。它随步数持续上涨，说明显存在泄漏或碎片化。
- **本批峰值**：处理这一批次时显存的最高占用，主要由序列长度和图片数量决定。它在某个批次突然升高，对应的就是超长样本。
- **预留**：PyTorch 向设备申请的显存总量，比实际占用的数值大是正常现象。

显存不足时脚本会打印出错批次的位置和规模，例如：

```
显存不足。已成功处理 512 个批次；出错的是第 513 个批次，6320 token、4 张图；此前记录到的显存峰值 31.2 GB。
```

日志太密时用 `--mem_log_steps 10` 改为每 10 个批次打印一次，`--mem_log_steps 0` 关闭。如果日志里出现"当前设备的 PyTorch 不提供显存查询接口"，说明昆仑芯这版 PyTorch 没有开放显存统计，需要改用 `xpu-smi` 查看。

`train_swift.py` 由 ms-swift 负责训练，本仓库没有为它加显存日志。

## 在 P800 上遇到问题

`train_p800.py` 没有在真实的 P800 上验证过。出现下面的情况时按对应方式处理：

| 现象 | 处理方式 |
|---|---|
| `--probe_only` 显示未识别到加速卡 | 当前镜像的 PyTorch 没有把卡提供给 Python，需要换用昆仑芯提供的 xPytorch 镜像 |
| bf16 相关报错 | 加 `--dtype float16` |
| 注意力相关报错 | 加 `--attn_impl eager` |
| 显存不够 | 加 `--max_pixels 524288`，并调低 `--max_length` |
| 提示训练器把模型放到了 cpu 上 | 当前版本的 transformers 不认识这块卡，脚本会直接停下 |
| 多卡通信报错 | 加 `--dist_backend xccl`，或询问昆仑芯技术支持应使用的通信后端 |
