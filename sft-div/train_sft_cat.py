import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    TrainingArguments, 
    Trainer, 
    DataCollatorForSeq2Seq
)

# ================= 核心：带 KL 约束的 Trainer =================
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
            
            # 找到预测类别 Token 的位置 (labels 中匹配 cat_token_ids 的位置)
            cat_mask = torch.isin(labels, torch.tensor(self.category_token_ids).to(labels.device))
            
            if cat_mask.any():
                relevant_logits = logits[cat_mask]
                # 只针对类别词表的维度计算分布
                cat_probs = torch.softmax(relevant_logits[:, self.category_token_ids], dim=-1)
                avg_cat_dist = cat_probs.mean(dim=0)
                
                uniform_dist = torch.ones_like(avg_cat_dist) / len(self.category_token_ids)
                # 计算 KL 散度
                kl_div = torch.sum(avg_cat_dist * (torch.log(avg_cat_dist + 1e-8) - torch.log(uniform_dist + 1e-8)))
                loss = loss + self.lambda_kl * kl_div

        return (loss, outputs) if return_outputs else loss

# ================= 训练流程 =================
def train():
    model_name = "./outputs/sft_category_aware_v2/final_checkpoint" # 你的基础模型
    data_path = "./data/Amazon/test/Industrial_cat_aware.csv"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16).cuda()

    # 1. 扩充词表：添加 <cat_0> 到 <cat_10>
    new_tokens = [f"<cat_{i}>" for i in range(11)]
    tokenizer.add_tokens(new_tokens)
    model.resize_token_embeddings(len(tokenizer))
    cat_ids = tokenizer.convert_tokens_to_ids(new_tokens)

    # 2. 加载数据
    df = pd.read_csv(data_path)
    # 构建 Prompt：History -> Target
    def process_func(example):
        instruction = f"User history: {example['history_item_sid']}\nNext item:"
        target = example['target_item_sid']
        full_text = instruction + target + tokenizer.eos_token
        
        model_inputs = tokenizer(full_text, truncation=True, max_length=512)
        # 构建 labels，屏蔽掉指令部分的 Loss (设为 -100)
        instruction_ids = tokenizer(instruction)["input_ids"]
        labels = [-100] * len(instruction_ids) + model_inputs["input_ids"][len(instruction_ids):]
        model_inputs["labels"] = labels
        return model_inputs

    dataset = Dataset.from_pandas(df).map(process_func)

    # 3. 训练参数
    args = TrainingArguments(
        output_dir="./outputs/minionerec_cat_v3",
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        logging_steps=10,
        num_train_epochs=3,
        save_steps=100,
        learning_rate=2e-5,
        bf16=True,
        lr_scheduler_type="cosine"
    )

    trainer = CatAwareTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        lambda_kl=0.05,
        category_token_ids=cat_ids
    )

    trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained("./outputs/minionerec_cat_v3/final_checkpoint")

if __name__ == "__main__":
    train()