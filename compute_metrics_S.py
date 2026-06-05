import json
import numpy as np
import pandas as pd
import math
import re

def build_popularity_dict(train_csv_path):
    """从训练集中统计物品的流行度，并计算区分 Head/Tail 的阈值"""
    print(f"Loading training data to compute item popularity: {train_csv_path}...")
    try:
        df = pd.read_csv(train_csv_path)
        col_name = 'item_sid' if 'item_sid' in df.columns else 'item_id'
        if col_name not in df.columns:
            print(f"Warning: Column {col_name} not found. Available columns: {df.columns.tolist()}")
            return {}, 0
            
        pop_dict = df[col_name].value_counts().to_dict()
        pop_dict = {str(k).strip(): v for k, v in pop_dict.items()}
        
        # 计算 Head/Tail 的分界线（以 80 分位数为例，前 20% 的物品为 Head，后 80% 为 Tail）
        pop_values = list(pop_dict.values())
        tail_threshold = np.percentile(pop_values, 80) if pop_values else 0
        
        print(f"Successfully loaded {len(pop_dict)} unique items.")
        print("Stratification strategy: Following the Pareto principle, the bottom 80% of items by frequency are defined as Tail Items, and the top 20% as Head Items.")
        return pop_dict, tail_threshold
    except Exception as e:
        print(f"Failed to load training data. Error: {e}")
        return {}, 0

def calculate_all_metrics(json_file, pop_dict, tail_threshold, k=10):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading {json_file}: {e}")
        return None

    hr_list, ndcg_list, cat_hit_list = [], [], []
    tail_ndcg_list, head_ndcg_list = [], []
    tail_hr_list = []  # 【新增】用于存储长尾样本的命中情况，用于计算 Recall(T)

    for item in data:
        target = item.get('output', '').strip()
        target_cat_match = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', target)
        target_cat = target_cat_match.group(1) if target_cat_match else None
        target_pop = pop_dict.get(target, 0)
        
        preds = [p.strip() for p in item.get('predict', [])[:k]]
        if not preds: continue

        # 1. 核心精度指标
        hit = 1 if target in preds else 0
        rank = preds.index(target) + 1 if hit else 0
        ndcg = 1.0 / math.log2(rank + 1) if hit else 0
        
        hr_list.append(hit)
        ndcg_list.append(ndcg)
        
        # 2. 分层 NDCG (Tail vs Head)
        if target_pop <= tail_threshold:
            tail_ndcg_list.append(ndcg)
            tail_hr_list.append(hit)      # 【新增】记录长尾样本的命中
        else:
            head_ndcg_list.append(ndcg)

        # 3. 类目命中指标
        c_hit = 0
        for p in preds:
            p_m = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', p)
            if p_m:
                pred_cat = p_m.group(1)
                if target_cat and pred_cat == target_cat:
                    c_hit = 1
                    break
        cat_hit_list.append(c_hit)

    return {
        "HR@10": np.mean(hr_list),
        "NDCG@10": np.mean(ndcg_list),
        "Category HR@10": np.mean(cat_hit_list),
        "NDCG@10 (Head)": np.mean(head_ndcg_list) if head_ndcg_list else 0.0,
        "NDCG@10 (Tail)": np.mean(tail_ndcg_list) if tail_ndcg_list else 0.0,
        "Recall(T)": np.mean(tail_hr_list) if tail_hr_list else 0.0   # 【新增】长尾召回率
    }

def print_final_table(sft_00_res, sft_05_res):
    print("\n" + "="*80)
    print(f"{'Evaluation Metric':<20} | {'SFT (KL=0.00)':<16} | {'SFT (KL=0.05)':<16} | {'Relative Improv.'}")
    print("-" * 80)
    
    # --- 1. 核心精度与类目命中 ---
    for m in ["HR@10", "NDCG@10", "Category HR@10"]:
        s, r = sft_00_res[m], sft_05_res[m]
        imp = (r - s) / s * 100 if s != 0 else 0
        print(f"{m:<20} | {s:<16.4f} | {r:<16.4f} | {imp:+.2f}%")
        
    print("-" * 80)
    
    # --- 2. 分层准确度 (Head/Tail) ---
    for m in ["NDCG@10 (Head)", "NDCG@10 (Tail)"]:
        s, r = sft_00_res[m], sft_05_res[m]
        imp = (r - s) / s * 100 if s != 0 else 0
        print(f"{m:<20} | {s:<16.4f} | {r:<16.4f} | {imp:+.2f}%")

    # 【新增】3. 长尾召回率 Recall(T)
    print("-" * 80)
    m = "Recall(T)"
    s, r = sft_00_res.get(m, 0), sft_05_res.get(m, 0)
    imp = (r - s) / s * 100 if s != 0 else 0
    print(f"{m:<20} | {s:<16.4f} | {r:<16.4f} | {imp:+.2f}%")

    print("="*80)
    print("\n")

if __name__ == "__main__":
    # 配置你的文件路径
    file_00 = "sft_eval_final_0.00.json"
    file_05 = "sft_eval_final_0.05.json"
    
    train_csv = "./data/Amazon/train/Industrial_cat_aware.csv" 
    
    # 1. 建立物品流行度画像 & 计算长尾阈值
    pop_dict, tail_threshold = build_popularity_dict(train_csv)
    
    # 2. 计算各项指标
    sft_00_data = calculate_all_metrics(file_00, pop_dict, tail_threshold)
    sft_05_data = calculate_all_metrics(file_05, pop_dict, tail_threshold)
    
    # 3. 打印战报
    if sft_00_data and sft_05_data:
        print_final_table(sft_00_data, sft_05_data)