import torch
import pandas as pd
import json
from datasets import Dataset
import os  
from fire import Fire
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForSeq2Seq
)

# ================= 核心：带 KL 约束的 Trainer (已修复 Shift 逻辑) =================
class CatAwareTrainer(Trainer):
    def __init__(self, *args, lambda_kl=0.05, category_token_ids=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_kl = lambda_kl
        self.category_token_ids = category_token_ids

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss

        if self.lambda_kl > 0 and self.category_token_ids is not None:
            logits = outputs.logits
            labels = inputs["labels"]
            
            # 【核心修复】Causal LM 需要 Shift 才能对齐预测值和真实标签
            # 预测的是下一个 token，所以 logits 要去掉最后一个，labels 要去掉第一个
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # 在 shift_labels 中找到类别 Token 的位置
            cat_mask = torch.isin(shift_labels, torch.tensor(self.category_token_ids).to(shift_labels.device))
            
            if cat_mask.any():
                relevant_logits = shift_logits[cat_mask]
                # 只针对类别词表的维度计算分布
                cat_probs = torch.softmax(relevant_logits[:, self.category_token_ids], dim=-1)
                avg_cat_dist = cat_probs.mean(dim=0)
                
                uniform_dist = torch.ones_like(avg_cat_dist) / len(self.category_token_ids)
                # 计算 KL 散度，引导模型在不同大类间分布均匀，提升多样性
                kl_div = torch.sum(avg_cat_dist * (torch.log(avg_cat_dist + 1e-8) - torch.log(uniform_dist + 1e-8)))
                
                # 将 KL 惩罚加到主交叉熵 Loss 上
                loss = loss + self.lambda_kl * kl_div

        return (loss, outputs) if return_outputs else loss

# ================= 训练流程 =================
def train():

    # 1. 初始化模型与配置

    model_name = "Qwen/Qwen2.5-0.5B"  # 建议从纯净基座开始训练全量
    data_path = "./data/Amazon/train/Industrial_cat_aware.csv" # 确保指向全量训练集
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    # 2. 动态词表扩充 (依据 preprocess_cat.py 的统计结果)
    # 请根据 preprocess_cat.py 运行后打印的真实大类数量修改 range 内的数字
    NUM_CATEGORIES = 48 # 假设找到了 11 个大类，请务必根据实际情况修改
    new_tokens = [f"<cat_{i}>" for i in range(NUM_CATEGORIES)]
    tokenizer.add_tokens(new_tokens)
    model.resize_token_embeddings(len(tokenizer))
    cat_ids = tokenizer.convert_tokens_to_ids(new_tokens)
    print(f" 已成功添加 {len(new_tokens)} 个类别 Token，词表大小已更新。")
    # 3. 数据处理逻辑
    df = pd.read_csv(data_path)
    
    def process_func(example):
        # 统一评估时的 Prompt 格式
        instruction = f"User history: {example['history_item_sid']}\nNext item:"
        target = str(example['target_item_sid'])
        full_text = instruction + target + tokenizer.eos_token
        
        # 为了精确控制标签遮掩，分段 tokenize
        instruction_ids = tokenizer(instruction, add_special_tokens=False)["input_ids"]
        model_inputs = tokenizer(full_text, truncation=True, max_length=512)
        
        input_ids = model_inputs["input_ids"]
        labels = [-100] * len(input_ids) # 先全部遮掩 (Loss = 0)
        
        # 只让 Target 及其以后的部分参与 Loss 计算
        prefix_len = len(instruction_ids)
        if prefix_len < len(input_ids):
            labels[prefix_len:] = input_ids[prefix_len:]
            
        model_inputs["labels"] = labels
        return model_inputs

    dataset = Dataset.from_pandas(df).map(process_func, remove_columns=df.columns.tolist())
    
    # 4. 训练参数配置 (全量版)
    args = TrainingArguments(
        output_dir="./outputs/minionerec_cat_full_sft",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        learning_rate=2e-5,
        logging_steps=10,
        num_train_epochs=3,      # 全量数据建议跑 2-3 个 epoch
        save_steps=500,          # 提高保存步数，节省 IO
        bf16=True,
        lr_scheduler_type="cosine",
        save_total_limit=2,
        warmup_ratio=0.1
    )

    # 5. 启动 Trainer
    trainer = CatAwareTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        lambda_kl=0.05,
        category_token_ids=cat_ids
    )

    print(" 启动全量 SFT 训练...")
    trainer.train()
    
    # 保存结果
    save_path = os.path.join(output_dir, "final_checkpoint")
    os.makedirs(save_path, exist_ok=True)
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)
    print(f" 训练完成，模型已保存至: {save_path}")
    """# 保存结果

    save_path = "./outputs/minionerec_cat_full_sft/final_checkpoint"

    trainer.save_model(save_path)

    tokenizer.save_pretrained(save_path)

    print(f" 训练完成，模型已保存至: {save_path}")"""

if __name__ == "__main__":
    Fire(train)
    