# 大模型训练与部署流水线项目报告

## 1. 项目概述

**项目目标**：构建一套完整的大模型训练与部署流水线，涵盖数据预处理、模型微调（SFT）、性能分析与优化、模型量化与边缘设备推理部署，最终模拟机器人的实时控制场景。

**技术栈**：

- **训练框架**：PyTorch 2.1.2、DeepSpeed 0.14.4、HuggingFace Transformers 4.40.2、TRL 0.8.6、PEFT 0.10.0、Accelerate 0.30.1
- **模型**：Qwen2-7B-Instruct（通义千问 7B 指令微调版）
- **数据集**：Alpaca-cleaned（清洗版指令微调数据集，约 5 万条）
- **性能分析**：PyTorch Profiler、TensorBoard/Perfetto
- **推理部署**：bitsandbytes 4-bit 量化、vLLM（计划）、AWQ/GPTQ（可选）
- **硬件环境**：2× NVIDIA GeForce RTX 3090 24GB，服务器主机内存容量有限（约 128GB），NVIDIA 驱动版本 12.0.80，系统内核 5.4.0

**工作目录**：`/media/data/lzl/llm-robotics-pipeline`

---

## 2. 环境搭建与依赖管理

### 2.1 虚拟环境

基于实验室已有的 Conda 环境 `agent-env`（Python 3.10）进行配置，所有依赖均安装在该环境内，避免影响系统其他项目。

### 2.2 关键依赖版本选择

| 包名 | 版本 | 选择原因 |
|------|------|----------|
| PyTorch | 2.1.2+cu121 | 与驱动版本（12.0.80）兼容，且为工业界广泛使用的稳定版本 |
| transformers | 4.40.2 | 支持 Qwen2-7B，且兼容 PyTorch 2.1.2 |
| trl | 0.8.6 | 与 transformers 4.40 匹配，提供 SFTTrainer |
| peft | 0.10.0 | 支持 LoRA，版本兼容 |
| accelerate | 0.30.1 | 提供 device_map 和分布式启动 |
| deepspeed | 0.14.4 | 与 PyTorch 2.1 兼容，避免新版 API 冲突 |
| bitsandbytes | 0.41.3 | 提供 4-bit 量化支持 |

### 2.3 主要环境问题与解决方案

在环境配置过程中，遇到并解决了多个深层兼容性问题：

- **PyTorch 与驱动不匹配**：安装默认版 PyTorch 后 `CUDA available: False`。通过直链安装 `torch-2.1.2+cu121` 解决。
- **NumPy 版本冲突**：新版 NumPy（2.x）导致 PyTorch 警告 `_ARRAY_API not found`，降级至 `numpy<2.0.0` 解决。
- **flash-attn 编译失败**：因服务器缺乏系统级 CUDA 编译器（nvcc）导致编译失败。改用 PyTorch 原生 SDPA（`attn_implementation="sdpa"`）作为替代，性能几乎无损。
- **setuptools 版本过高**：`pkg_resources` 缺失导致编译中断，降级 setuptools<70 解决。
- **DeepSpeed 编译依赖缺失**：ZeRO-3 Offload 需要 `cpu_adam.so` 等算子，缺少 CUDA Toolkit 和 libcurand。通过 `conda install cuda-toolkit=12.1 libaio` 并设置 `LIBRARY_PATH` 等环境变量解决。
- **锁页内存限制**：DeepSpeed 默认 `pin_memory=true` 触发系统限制（普通用户无法锁页大内存），改为 `false` 解决。

---

## 3. 数据工程

- **数据集**：`yahma/alpaca-cleaned`，包含 51,760 条指令微调数据（格式：instruction / input / output）。
- **下载方式**：使用 HuggingFace Hub 下载至本地 `data/alpaca-cleaned/alpaca_data_cleaned.json`。
- **数据打包（Packing）**：在训练中使用 TRL 的 `SFTTrainer` 并开启 `packing=True`，将多条短样本拼接到最大序列长度（512 或 1024），避免动态 Padding 带来的算力浪费。
- **数据预处理**：通过 `format_instruction` 函数将原始字段转换为统一的 Instruction 模板，提升模型对指令的理解能力。

---

## 4. 模型微调实验

### 4.1 LoRA 微调（成功）

**配置**：

- LoRA 参数：r=8, lora_alpha=16, dropout=0.05，目标模块 `q_proj` 和 `v_proj`
- 训练设置：batch_size=1, gradient_accumulation_steps=16（等效 batch=16），learning_rate=2e-4，max_seq_length=1024，max_steps=50，bf16 混合精度
- 优化器：AdamW

**结果**：

- **显存占用**：约 14.7 GB（单卡 RTX 3090 24GB）
- **GPU 利用率**：约 94%
- **训练状态**：成功运行 50 步，loss 正常下降

**结论**：LoRA 微调在单卡 24G 上完全可行，仅训练了约 0.05% 的参数，显存和计算开销可控。

### 4.2 全参数微调探索（失败但重要）

为验证全参数微调的可行性，进行了多次尝试：

| 方案 | 结果 | 原因分析 |
|------|------|----------|
| 直接全参数微调（单卡） | OOM（显存不足） | 7B 模型权重 14GB + 优化器状态（Adam）约 28GB，单卡 24GB 无法容纳 |
| DeepSpeed ZeRO-3 Offload（单卡） | OOM（显存差 130 MiB） | 反向传播最后一层（15 万词表）产生巨大临时张量，激活值峰值超出显存 |
| DeepSpeed ZeRO-3 Offload（双卡） | 进程被系统杀死（Signal 9） | 优化器状态卸载至 CPU 后需要 80–100GB 主机物理内存，超出服务器可用 RAM，触发 Linux OOM Killer |

**结论**：当前硬件（双 3090 + 有限内存）无法支持 7B 模型的全参数微调，**LoRA 是唯一可行的微调方案**。

该结论具有重要的工程指导意义，也为后续优化提供了方向（如采用更小的模型或使用 QLoRA 等进一步压缩显存）。

---

## 5. 性能分析与优化

### 5.1 Profiling 数据采集

使用 **PyTorch Profiler** 对 LoRA 微调过程进行性能分析，编写专用脚本 `profile_lora.py`：

- 配置 Profiler 调度：预热 1 步，活跃 3 步，记录 CPU/CUDA 活动、显存分配和调用栈。
- 生成 TensorBoard 兼容的 Trace 文件，保存至 `./profiler_logs`。

### 5.2 瓶颈分析（计划/初步）

通过 Perfetto 或 TensorBoard Profiler 可视化 Trace，重点分析：

- GPU 利用率曲线是否存在大量气泡（空闲时间）
- CPU 数据加载是否成为瓶颈
- 算子碎片化程度（是否大量小算子）

### 5.3 优化方向

- **计算优化**：已使用 SDPA（替代 Flash Attention 2），后续可尝试 `torch.compile` 融合算子。
- **IO 优化**：调整 DataLoader 的 `num_workers`、`prefetch_factor`，或将数据转为二进制格式。
- **通信优化**：多卡场景下对比 NCCL 不同配置。

**当前状态**：Trace 已抓取，分析工作待完成。由于 LoRA 训练本身 GPU 利用率已达 94%，优化重点可放在数据加载流水线和算子融合上。

---

## 6. 推理部署与量化

### 6.1 模型量化对比

使用 `bitsandbytes` 的 4-bit 量化（NF4 格式，双重量化）加载 Qwen2-7B-Instruct，对比 FP16 和 INT4 的性能。

**脚本**：`src/compare_quantization.py`（已完成，待运行）

**预期结果**：

- FP16 显存占用：约 14–16 GB
- INT4 显存占用：约 6–8 GB（降幅超过 50%）
- 生成速度：INT4 通常比 FP16 快 20%–40%
- 生成质量：在简单指令场景下，4-bit 量化造成的精度损失可接受

### 6.2 推理引擎加速（vLLM）

计划使用 vLLM 部署高性能推理服务，利用 PagedAttention 和连续批处理提升吞吐量。  
**当前状态**：受限于 PyTorch 与驱动版本兼容性问题，vLLM 部署尝试遇到阻碍。若环境允许，可通过新建独立环境安装新版 PyTorch + vLLM。

### 6.3 机器人控制场景模拟

编写 `robot_control_sim.py`，输入自然语言指令（如“向前移动 1 米”），模型输出 Python 控制代码（如 ROS 指令），并测量端到端延迟。  
目标：单条指令响应时间控制在 100 ms 以内（受限于模型大小和硬件，实际可能略高，但仍可满足实时性要求）。

**当前状态**：脚本已就绪，待运行量化模型后测试。

---

## 7. 问题与解决方案汇总

| 类别 | 问题描述 | 解决方案 |
|------|----------|----------|
| CUDA 驱动 | PyTorch 要求 CUDA 12.1，驱动仅 12.0.80，导致 CUDA 不可用 | 安装匹配的 PyTorch 2.1.2+cu121 |
| 编译依赖 | flash-attn 编译失败（缺 nvcc） | 使用 PyTorch 原生 SDPA 替代 |
| 包兼容性 | setuptools 84 移除 pkg_resources 导致编译失败 | 降级 setuptools<70 |
| 包兼容性 | transformers 新版强制 PyTorch>=2.5 | 降级 transformers 至 4.40.2 |
| DeepSpeed 编译 | 缺少 libcurand 导致 cpu_adam.so 构建失败 | 安装 CUDA Toolkit 12.1，配置 LIBRARY_PATH |
| 系统限制 | pin_memory 触发权限错误 | 关闭 DeepSpeed 的 pin_memory |
| 显存不足 | 单卡全参数微调 OOM | 改用 LoRA |
| 主机内存不足 | 双卡 ZeRO-3 Offload 触发 OOM Killer | 确认硬件极限，采用 LoRA |
| 推理依赖 | device_map 需要 accelerate | 安装 accelerate 0.30.1 |

---

## 8. 总结与展望

### 8.1 已完成工作

- 成功搭建大模型微调环境，解决多项底层兼容性问题。
- 完成数据下载与预处理，实现数据打包。
- 跑通 Qwen2-7B 的 LoRA 微调，显存和 GPU 利用率表现良好。
- 深入探索了全参数微调的硬件边界，得出 LoRA 为当前最优方案的结论。
- 使用 PyTorch Profiler 抓取了训练 Trace，为性能优化奠定基础。
- 编写了量化对比和机器人控制模拟脚本，推理部署阶段准备就绪。

### 8.2 经验与教训

- **硬件约束是首要考虑因素**：在有限资源下，参数高效微调（PEFT）是必然选择。
- **环境配置需谨慎**：大模型训练涉及众多底层库，版本冲突频繁，记录和解决过程本身就是宝贵的工程经验。
- **性能分析是优化的前提**：先 Profiling 再优化，避免盲目调参。

### 8.3 下一步计划

1. 运行量化对比实验，获取 FP16 vs INT4 的准确数据。
2. 若环境允许，部署 vLLM 并测试多请求吞吐量。
3. 完成机器人控制场景的延迟测试。
4. 根据 Profiler 结果实施针对性优化（如 `torch.compile`、数据加载调优），力求提升训练速度 10%–30%。
5. 整理完整的技术文档，包括环境配置指南、踩坑记录和性能对比图表。
