# /media/data/lzl/llm-robotics-pipeline/src/compare_quantization.py
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

model_path = "/media/data/lzl/llm-robotics-pipeline/models/Qwen2-7B-Instruct"
prompt = "请用 Python 代码让机器人向前移动 1 米。"

def load_model(use_quantization=False):
    """加载模型，use_quantization=True 时使用 4bit 量化"""
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if use_quantization:
        # 4bit 量化配置
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quant_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa"
        )
    else:
        # FP16 分支：使用 device_map="auto" 让 accelerate 管理设备
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa"
        )

    return tokenizer, model

def generate(tokenizer, model, prompt, max_new_tokens=128):
    """执行生成并返回耗时和输出"""
    inputs = tokenizer(prompt, return_tensors="pt")
    # 获取模型所在的设备（因为使用了 device_map，模型可能分布在多个设备，这里取主设备）
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.7,
            top_p=0.9,
        )
    elapsed = time.time() - start
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return elapsed, generated_text

def print_memory_usage():
    """打印当前 GPU 显存占用"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        print(f"GPU 显存占用: allocated={allocated:.1f} MiB, reserved={reserved:.1f} MiB")
    else:
        print("No CUDA available.")

if __name__ == "__main__":
    print("="*60)
    print("加载 FP16 模型...")
    tokenizer_fp16, model_fp16 = load_model(use_quantization=False)
    print_memory_usage()
    time_fp16, text_fp16 = generate(tokenizer_fp16, model_fp16, prompt)
    print(f"FP16 生成耗时: {time_fp16:.3f} 秒")
    print(f"FP16 输出: {text_fp16}")
    # 释放显存
    del model_fp16
    torch.cuda.empty_cache()

    print("\n" + "="*60)
    print("加载 INT4 (bitsandbytes 4bit) 模型...")
    tokenizer_int4, model_int4 = load_model(use_quantization=True)
    print_memory_usage()
    time_int4, text_int4 = generate(tokenizer_int4, model_int4, prompt)
    print(f"INT4 生成耗时: {time_int4:.3f} 秒")
    print(f"INT4 输出: {text_int4}")
    del model_int4
    torch.cuda.empty_cache()

    print("\n" + "="*60)
    print(f"速度对比: FP16={time_fp16:.3f}s, INT4={time_int4:.3f}s")
    print("显存对比: FP16 约 14-16GB，INT4 约 6-8GB（具体以运行时打印为准）")