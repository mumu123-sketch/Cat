import json
import numpy as np
import pandas as pd
import math
import re

def build_popularity_dict(train_csv_path):
    print(f"Loading training data to compute item popularity: {train_csv_path}...")
    try:
        df = pd.read_csv(train_csv_path)
        col_name = 'item_sid' if 'item_sid' in df.columns else 'item_id'
        pop_dict = df[col_name].value_counts().to_dict()
        pop_dict = {str(k).strip(): v for k, v in pop_dict.items()}
        pop_values = list(pop_dict.values())
        # 默认使用 80% 分位数作为长尾截断阈值
        tail_threshold = np.percentile(pop_values, 80) if pop_values else 0
        return pop_dict, tail_threshold
    except Exception as e:
        print(f"Failed to load training data. Error: {e}")
        return {}, 0

def calculate_metrics(json_file, pop_dict, tail_threshold, k=10):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except Exception:
        return None

    hr_list, ndcg_list, cat_hit_list = [], [], []
    tail_ndcg_list, head_ndcg_list = [], []
    tail_hr_list = []  # 新增：用于存储长尾数据的命中情况 (即 Recall)
    
    for item in data:
        target = item.get('output', '').strip()
        target_cat_match = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', target)
        target_cat = target_cat_match.group(1) if target_cat_match else None
        target_pop = pop_dict.get(target, 0)
        
        preds = [p.strip() for p in item.get('predict', [])[:k]]
        if not preds: continue

        hit = 1 if target in preds else 0
        rank = preds.index(target) + 1 if hit else 0
        ndcg = 1.0 / math.log2(rank + 1) if hit else 0
        
        hr_list.append(hit)
        ndcg_list.append(ndcg)
        
        # 分层统计：判断目标物品是头部(Head)还是长尾(Tail)
        if target_pop <= tail_threshold:
            tail_ndcg_list.append(ndcg)
            tail_hr_list.append(hit)  # 新增：记录长尾样本的召回
        else:
            head_ndcg_list.append(ndcg)

        c_hit = 0
        for p in preds:
            p_m = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', p)
            if p_m and target_cat and p_m.group(1) == target_cat:
                c_hit = 1
                break
        cat_hit_list.append(c_hit)

    return {
        "HR@10": np.mean(hr_list),
        "NDCG@10": np.mean(ndcg_list),
        "Cat-HR": np.mean(cat_hit_list),
        "NDCG(H)": np.mean(head_ndcg_list) if head_ndcg_list else 0.0,
        "NDCG(T)": np.mean(tail_ndcg_list) if tail_ndcg_list else 0.0,
        "Recall(T)": np.mean(tail_hr_list) if tail_hr_list else 0.0  # 新增：返回长尾召回率
    }

def print_ablation_table(results_dict):
    print("\n" + "="*115)
    header = f"{'Metric':<14} | " + " | ".join([f"{name:<18}" for name in results_dict.keys()])
    print(header)
    print("-" * 115)
    
    # 纯净版指标列表：完全对齐你论文里的表头
    metrics_to_print = [
        "HR@10", "NDCG@10", "Cat-HR", 
        "NDCG(H)", "NDCG(T)", "Recall(T)"
    ]
    
    for metric in metrics_to_print:
        row = f" {metric:<13} | "
        for name, data in results_dict.items():
            if data is None:
                row += f"{'N/A':<18} | "
            else:
                val = data[metric]
                row += f"{val:<18.4f} | "
        print(row)
    print("="*115 + "\n")

if __name__ == "__main__":
    train_csv = "./data/Amazon/train/Industrial_cat_aware.csv" 
    pop_dict, tail_threshold = build_popularity_dict(train_csv)
    
    # 配置文件路径：去掉了 0.00，保留了最新的 4 个阶段
    experiments = {
        #"SFT (Base_0.05)": "sft_eval_final_0.05.json",
        #"RL (Rule)": "rl_rule1_eval_1000.json",        
        #"RL (Rule+CF)": "rl_rulecf_eval_1000.json", 
        #"RL (novel500)": "rl_industrial_beat_sft_novel_500.json", 
        "RL (novel500)": "rl_industrial_beat_sft_novel2_500.json",     
         
        "RL (novel1000)": "rl_industrial_beat_sft_novel2_1000.json",  
        "RL (novel1500)": "rl_industrial_beat_sft_novel2_1500.json",  
        "RL (novel2000)": "rl_industrial_beat_sft_novel2_2000.json"    
        #"Ours (Full1500)": "evaluate/full/rl_beat_sft_nodiv_1500_rule.json" 
        #"Ours (Full2000)": "evaluate/full/rl_eval_full_2000.json" 
    }
    
    results = {}
    for name, file_path in experiments.items():
        results[name] = calculate_metrics(file_path, pop_dict, tail_threshold)
        
    print_ablation_table(results)