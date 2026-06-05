import json
import re
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

# ================= 配置区 =================
MODEL_PATH = "./outputs/minionerec_cat_v3/final_checkpoint"
TEST_DATA_PATH = "./data/Amazon/test/Industrial_cat_aware.csv"
SAVE_PATH = "set_eval_results_path_diversity.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ==========================================

class CategoryDecayLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, cat_to_token_ids, decay_factor=0.8, initial_penalty=100.0):
        self.tokenizer = tokenizer
        self.cat_to_token_ids = cat_to_token_ids
        self.decay_factor = decay_factor
        self.initial_penalty = initial_penalty
        self.generated_cats = [] 

    def __call__(self, input_ids, scores):
        for i, cat_id in enumerate(reversed(self.generated_cats)):
            penalty = self.initial_penalty * (self.decay_factor ** i)
            cat_token_str = f"<cat_{cat_id}>"
            cat_token_id = self.tokenizer.convert_tokens_to_ids(cat_token_str)
            if cat_token_id is not None:
                scores[:, cat_token_id] -= penalty
            if cat_id in self.cat_to_token_ids:
                token_ids = self.cat_to_token_ids[cat_id]
                scores[:, token_ids] -= penalty
        return scores

def run_inference():
    print(f"正在加载模型: {MODEL_PATH}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, torch_dtype=torch.bfloat16).to(DEVICE)
    model.eval()

    # 1. 准备类目映射表
    cat_to_token_ids = {} 
    vocab = tokenizer.get_vocab()
    for i in range(11):
        tokens_for_this_cat = []
        for t_str, t_id in vocab.items():
            if t_str.startswith('<a_'):
                try:
                    a_id = int(re.search(r'\d+', t_str).group())
                    if a_id // 50 == i:
                        tokens_for_this_cat.append(t_id)
                except: continue
        cat_to_token_ids[i] = tokens_for_this_cat

    results = []
    df = pd.read_csv(TEST_DATA_PATH)

    print("开始生成测试 (100条)...")
    for i in tqdm(range(min(len(df), 100))):
        history_str = df.iloc[i]['history_item_sid']
        target_sid = df.iloc[i]['target_item_sid']
        prompt = f"User history: {history_str}\nNext item:"
        
        diversity_processor = CategoryDecayLogitsProcessor(tokenizer, cat_to_token_ids)
        current_predictions = []
        
        for _ in range(5): 
            input_ids = tokenizer.encode(prompt, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                output = model.generate(
                    input_ids,
                    max_new_tokens=20,
                    logits_processor=LogitsProcessorList([diversity_processor]),
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            gen_text = tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)
            cat_match = re.search(r"<cat_(\d+)>", gen_text)
            if cat_match:
                diversity_processor.generated_cats.append(int(cat_match.group(1)))
            current_predictions.append(gen_text)
        
        results.append({"target": target_sid, "predict": current_predictions})

    with open(SAVE_PATH, "w") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\n✅ 生成完成，结果已保存至 {SAVE_PATH}")

def calculate_metrics():
    print("\n正在计算 100 条样本的指标...")
    with open(SAVE_PATH, 'r') as f:
        data = json.load(f)

    hits = 0
    total_cats_covered = 0
    total_samples = len(data)

    for entry in data:
        target = entry['target'].strip()
        predictions = [p.strip() for p in entry['predict']]
        if target in predictions:
            hits += 1
        
        unique_cats = set()
        for pred in predictions:
            cat_match = re.search(r'<cat_(\d+)>', pred)
            if cat_match:
                unique_cats.add(cat_match.group(1))
        total_cats_covered += len(unique_cats)

    print("-" * 35)
    print(f"📊 评估报告 | 样本数: {total_samples}")
    print(f"✅ Hit Rate @ 5: {hits/total_samples:.2%}")
    print(f"🌈 Avg Category Coverage: {total_cats_covered/total_samples:.2f}/5.0")
    print("-" * 35)

if __name__ == "__main__":
    try:
        run_inference()
        calculate_metrics()
    except Exception as e:
        print(f"❌ 运行失败: {e}")