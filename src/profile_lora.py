# /media/data/lzl/llm-robotics-pipeline/src/profile_lora.py
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, TrainerCallback
from datasets import load_dataset
from peft import LoraConfig, get_peft_model


# 🌟 Profiler 回调函数
class ProfilerCallback(TrainerCallback):
    def __init__(self, profiler):
        self.profiler = profiler

    def on_step_end(self, args, state, control, **kwargs):
        self.profiler.step()


def main():
    model_name_or_path = "/media/data/lzl/llm-robotics-pipeline/models/Qwen2-7B-Instruct"
    data_path = "/media/data/lzl/llm-robotics-pipeline/data/alpaca-cleaned/alpaca_data_cleaned.json"
    output_dir = "/media/data/lzl/llm-robotics-pipeline/models/qwen2-7b-profile"

    print("正在加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("正在安全加载数据集...")
    # 🌟 修复点：不使用字符串切片，先加载全部再安全 select 前 500 条
    raw_data = load_dataset("json", data_files=data_path)
    raw_dataset = raw_data["train"].select(range(min(500, len(raw_data["train"]))))

    print(f"成功加载数据集，样本数: {len(raw_dataset)}")

    # 🌟 原生 Tokenization 处理
    def tokenize_function(example):
        if example.get("input", "") != "":
            prompt = f"Instruction: {example['instruction']}\nInput: {example['input']}\nAnswer: {example['output']}"
        else:
            prompt = f"Instruction: {example['instruction']}\nAnswer: {example['output']}"

        result = tokenizer(prompt, truncation=True, max_length=512, padding="max_length")
        result["labels"] = result["input_ids"].copy()
        return result

    tokenized_dataset = raw_dataset.map(tokenize_function, remove_columns=raw_dataset.column_names)

    print("正在加载模型并应用 LoRA...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto" if "LOCAL_RANK" not in os.environ else None
    )

    peft_config = LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, peft_config)

    # 🌟 开启静态图编译算子融合
    print("🔥 正在开启 torch.compile 进行算子融合提速...")
    model = torch.compile(model)

    print("配置训练参数...")
    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        optim="adamw_torch",
        learning_rate=2e-4,
        logging_steps=1,
        max_steps=15,  # 跑 15 步抓取 Profiler
        bf16=True,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("🔍 启动 PyTorch Profiler 并开始训练...")
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            schedule=torch.profiler.schedule(wait=1, warmup=2, active=3, repeat=1),
            on_trace_ready=torch.profiler.tensorboard_trace_handler('./profiler_logs'),
            record_shapes=True,
            profile_memory=True,
            with_stack=True
    ) as prof:
        trainer.add_callback(ProfilerCallback(prof))
        trainer.train()

    print("✅ Profiling 完成！Trace 文件已生成至 ./profiler_logs 目录。")


if __name__ == "__main__":
    main()