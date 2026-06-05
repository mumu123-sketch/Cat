import json
import numpy as np
import pandas as pd
import math
import re
from collections import Counter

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

def calculate_gini(item_counts, total_items_catalog):
    """计算推荐频次的基尼系数 (越低越好)"""
    if not item_counts or total_items_catalog == 0:
        return 0.0
    # 将字典转化为包含所有物品推荐次数的数组 (没被推荐的次数为0)
    counts = np.array(list(item_counts.values()))
    # 补充未被推荐的物品 (频次为 0)
    zeros = np.zeros(total_items_catalog - len(counts))
    counts = np.concatenate([counts, zeros])
    
    # 按照频次从小到大排序
    counts = np.sort(counts)
    n = len(counts)
    total_sum = np.sum(counts)
    
    if total_sum == 0:
        return 0.0
        
    # Gini index 公式计算
    index = np.arange(1, n + 1)
    gini = ((np.sum((2 * index - n  - 1) * counts)) / (n * total_sum))
    return gini

def calculate_metrics(json_file, pop_dict, tail_threshold, k=10):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except Exception:
        return None

    hr_list, ndcg_list, cat_hit_list = [], [], []
    tail_ndcg_list, head_ndcg_list = [], []
    tail_hr_list = []  
    avg_pop_list = []
    
    all_recommended_items = [] # 用于计算 Gini 和 Coverage
    total_items_in_catalog = len(pop_dict) if pop_dict else 1

    # --- 新增：获取整个商品库中包含的所有 Unique 类目 ---
    total_cats_in_catalog = set()
    for item_str in pop_dict.keys():
        cat_match = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', item_str)
        if cat_match:
            total_cats_in_catalog.add(cat_match.group(1))

    for item in data:
        target = item.get('output', '').strip()
        target_cat_match = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', target)
        target_cat = target_cat_match.group(1) if target_cat_match else None
        target_pop = pop_dict.get(target, 0)
        
        preds = [p.strip() for p in item.get('predict', [])[:k]]
        if not preds: continue

        # 收集所有推荐出的物品，用于计算全局指标
        all_recommended_items.extend(preds)
        
        # 计算 Avg-Pop
        current_list_pop = [pop_dict.get(p, 0) for p in preds]
        avg_pop_list.append(np.mean(current_list_pop))

        hit = 1 if target in preds else 0
        rank = preds.index(target) + 1 if hit else 0
        ndcg = 1.0 / math.log2(rank + 1) if hit else 0
        
        hr_list.append(hit)
        ndcg_list.append(ndcg)
        
        if target_pop <= tail_threshold:
            tail_ndcg_list.append(ndcg)
            tail_hr_list.append(hit) 
        else:
            head_ndcg_list.append(ndcg)

        c_hit = 0
        for p in preds:
            p_m = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', p)
            if p_m and target_cat and p_m.group(1) == target_cat:
                c_hit = 1
                break
        cat_hit_list.append(c_hit)

    # --- 汇总计算 Gini, Coverage 和 CC ---
    item_counts = Counter(all_recommended_items)
    coverage = len(item_counts) / total_items_in_catalog
    gini = calculate_gini(item_counts, total_items_in_catalog)
    
    # 计算推荐列表实际覆盖的 Unique 类目数
    recommended_cats = set()
    for item_str in all_recommended_items:
        cat_match = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', item_str)
        if cat_match:
            recommended_cats.add(cat_match.group(1))
            
    cc = len(recommended_cats) / len(total_cats_in_catalog) if total_cats_in_catalog else 0.0

    return {
        "HR@10": np.mean(hr_list),
        "NDCG@10": np.mean(ndcg_list),
        "Cat-HR": np.mean(cat_hit_list),
        "NDCG(H)": np.mean(head_ndcg_list) if head_ndcg_list else 0.0,
        "NDCG(T)": np.mean(tail_ndcg_list) if tail_ndcg_list else 0.0,
        "Recall(T)": np.mean(tail_hr_list) if tail_hr_list else 0.0,
        "Avg-Pop": np.mean(avg_pop_list) if avg_pop_list else 0.0,
        "Coverage": coverage,
        "CC": cc,          # 替换完成：类目覆盖率
        "Gini": gini       
    }

def print_ablation_table(results_dict):
    print("\n" + "="*135)
    header = f"{'Metric':<12} | " + " | ".join([f"{name:<18}" for name in results_dict.keys()])
    print(header)
    print("-" * 135)
    
    # 打印列表已将 ILD 替换为 CC
    metrics_to_print = [
        "HR@10", "NDCG@10", "Cat-HR", 
        "NDCG(H)", "NDCG(T)", "Recall(T)",
        "Avg-Pop", "Coverage", "CC", "Gini"
    ]
    
    for metric in metrics_to_print:
        row = f" {metric:<11} | "
        for name, data in results_dict.items():
            if data is None:
                row += f"{'N/A':<18} | "
            else:
                val = data[metric]
                row += f"{val:<18.4f} | "
        print(row)
    print("="*135 + "\n")

if __name__ == "__main__":
    train_csv = "./data/Amazon/train/Industrial_cat_aware.csv" 
    pop_dict, tail_threshold = build_popularity_dict(train_csv)
    
    experiments = {
        "SFT (Base_0.00)": "sft_eval_final_0.00.json",
        "SFT (Base_0.05)": "sft_eval_final_0.05.json",
        "Ours (Full1000)": "evaluate/full/rl_eval_full_1000.json",  
        "Ours (Full3000)": "evaluate/full/rl_beat_sft_nodiv_3000_rule.json",  
        #"Ours (Full4000)": "evaluate/full/rl_beat_sft_nodiv_4000_rule.json",  
        #"RL (novel1000)": "rl_industrial_beat_sft_novel2_1000.json",   
          
    }
    
    results = {}
    for name, file_path in experiments.items():
        results[name] = calculate_metrics(file_path, pop_dict, tail_threshold)
        
    print_ablation_table(results)