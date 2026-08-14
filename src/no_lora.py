# /media/data/lzl/llm-robotics-pipeline/src/no_lora.py
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from datasets import load_dataset

def main():
    # 1. 路径配置 (使用绝对路径)
    model_name_or_path = "/media/data/lzl/llm-robotics-pipeline/models/Qwen2-7B-Instruct"
    data_path = "/media/data/lzl/llm-robotics-pipeline/data/alpaca-cleaned/alpaca_data_cleaned.json"
    output_dir = "/media/data/lzl/llm-robotics-pipeline/models/qwen2-7b-sft-full"
    deepspeed_config = "/media/data/lzl/llm-robotics-pipeline/configs/ds_zero3_offload.json"

    print("正在加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("正在加载数据集...")
    dataset = load_dataset("json", data_files=data_path, split="train[:5000]")

    def format_instruction(example):
        if example.get("input", "") != "":
            return f"Instruction: {example['instruction']}\nInput: {example['input']}\nAnswer: {example['output']}"
        return f"Instruction: {example['instruction']}\nAnswer: {example['output']}"

    print("正在加载模型 (使用 BF16 和 SDPA 加速)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa"
        # 使用 DeepSpeed 时不指定 device_map，由 DS 自动分配
    )

    print("🔥 已关闭 LoRA，启动硬核全参数微调！")

    print("配置训练参数...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,        # 显存安全起见设为 1
        gradient_accumulation_steps=16,       # 等效 Batch Size = 16
        optim="adamw_torch",
        learning_rate=2e-5,
        logging_steps=1,
        max_steps=50,                         # 基线测试：跑 50 步看看吞吐量
        bf16=True,
        report_to="none",
        dataloader_num_workers=0,
        deepspeed=deepspeed_config,           # 🌟 挂载 DeepSpeed ZeRO-3
        gradient_checkpointing=True           # 🌟 显存救星：激活重计算 (省去 70% 激活显存)
    )

    print("初始化 SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        formatting_func=format_instruction,
        max_seq_length=512,
        tokenizer=tokenizer,
        args=training_args,
        packing=True
    )

    print("🚀 开始 DeepSpeed 全参数微调训练...")
    trainer.train()

if __name__ == "__main__":
    main()