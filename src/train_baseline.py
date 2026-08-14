# /media/data/lzl/llm-robotics-pipeline/src/train_baseline.py
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer
from datasets import load_dataset
from peft import LoraConfig, get_peft_model # 🌟 新增：引入 PEFT/LoRA 库

def main():
    model_name_or_path = "/media/data/lzl/llm-robotics-pipeline/models/Qwen2-7B-Instruct"
    data_path = "/media/data/lzl/llm-robotics-pipeline/data/alpaca-cleaned/alpaca_data_cleaned.json"
    output_dir = "/media/data/lzl/llm-robotics-pipeline/models/qwen2-7b-sft-lora" # 修改了输出目录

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
        attn_implementation="sdpa",
        device_map="auto" if "LOCAL_RANK" not in os.environ else None
    )

    # 🌟 新增：配置并应用 LoRA，这是显存不爆的核心！
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"], # 只微调注意力层的部分权重
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters() # 打印后你会发现，需要训练的参数只有原本的 0.1%

    print("配置训练参数...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,        # 🌟 降低：从 2 降为 1，确保显存安全
        gradient_accumulation_steps=16,       # 提高累加步数，维持等效 Batch Size = 16
        optim="adamw_torch",
        learning_rate=2e-4,                   # LoRA 的学习率通常比全量微调大10倍
        logging_steps=1,
        max_steps=50,
        bf16=True,
        report_to="none",
        dataloader_num_workers=4,
    )

    print("初始化 SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        formatting_func=format_instruction,
        max_seq_length=1024,
        tokenizer=tokenizer,
        args=training_args,
        packing=True
    )

    print("🚀 开始 LoRA 微调训练...")
    trainer.train()

if __name__ == "__main__":
    main()