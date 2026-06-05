import json
import numpy as np
import pandas as pd
import math
import re

def build_popularity_dict(train_csv_path):
    """从训练集中统计物品的流行度 (历史交互次数)"""
    print(f"正在加载训练集以计算物品流行度: {train_csv_path}...")
    try:
        df = pd.read_csv(train_csv_path)
        # 适配数据结构：找 item_sid 或 item_id 列
        col_name = 'item_sid' if 'item_sid' in df.columns else 'item_id'
        if col_name not in df.columns:
            print(f"警告：未找到 {col_name} 列")
            return {}
            
        pop_dict = df[col_name].value_counts().to_dict()
        pop_dict = {str(k).strip(): v for k, v in pop_dict.items()}
        print(f"成功加载！共统计了 {len(pop_dict)} 个独立物品的流行度。\n")
        return pop_dict
    except Exception as e:
        print(f"读取训练集失败，将跳过流行度计算。错误: {e}\n")
        return {}

def calculate_core_metrics(json_file, pop_dict, k=10):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading {json_file}: {e}")
        return None

    hr_list, ndcg_list, cat_hit_list = [], [], []
    unique_items = set()
    pop_list = []

    for item in data:
        target = item.get('output', '').strip()
        # 提取类目 ID
        target_cat_match = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', target)
        target_cat = target_cat_match.group(1) if target_cat_match else None
        
        preds = [p.strip() for p in item.get('predict', [])[:k]]
        if not preds: continue

        # 核心精度指标
        hit = 1 if target in preds else 0
        rank = preds.index(target) + 1 if hit else 0
        ndcg = 1.0 / math.log2(rank + 1) if hit else 0
        
        hr_list.append(hit)
        ndcg_list.append(ndcg)

        # 类目命中指标
        c_hit = 0
        if target_cat:
            for p in preds:
                p_m = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', p)
                if p_m and p_m.group(1) == target_cat:
                    c_hit = 1
                    break
        cat_hit_list.append(c_hit)
        
        # 长尾/多样性指标
        for p in preds:
            unique_items.add(p)
            if pop_dict:
                pop_list.append(pop_dict.get(p, 0))

    return {
        "HR@10": np.mean(hr_list),
        "NDCG@10": np.mean(ndcg_list),
        "C-HR@10": np.mean(cat_hit_list),
        "Coverage@10": len(unique_items),
        "AvgPop@10": np.mean(pop_list) if pop_list else 0.0
    }

def print_final_table(sft_res, rl_res):
    print("\n" + "="*90)
    print(f"{'Metric':<15} | {'SFT (Baseline)':<18} | {'RL (3000 Steps)':<18} | {'Improvement'}")
    print("-" * 90)
    
    # 打印精度指标
    accuracy_metrics = ["HR@10", "NDCG@10", "C-HR@10"]
    for m in accuracy_metrics:
        s, r = sft_res[m], rl_res[m]
        imp = (r - s) / s * 100 if s != 0 else 0
        print(f"{m:<15} | {s:<18.4f} | {r:<18.4f} | {imp:+.2f}%")
        
    print("-" * 90)
    
    # 打印多样性与长尾指标
    # Coverage (越高越好)
    s_cov, r_cov = sft_res["Coverage@10"], rl_res["Coverage@10"]
    imp_cov = (r_cov - s_cov) / s_cov * 100 if s_cov != 0 else 0
    print(f"{'Coverage@10':<15} | {s_cov:<18} | {r_cov:<18} | {imp_cov:+.2f}%")
    
    # AvgPop (越低越好)
    s_pop, r_pop = sft_res["AvgPop@10"], rl_res["AvgPop@10"]
    if s_pop > 0:
        imp_pop = (r_pop - s_pop) / s_pop * 100 if s_pop != 0 else 0
        # 如果流行度下降，加个提示
        trend = " (长尾提升!)" if imp_pop < 0 else ""
        print(f"{'AvgPop@10':<15} | {s_pop:<18.2f} | {r_pop:<18.2f} | {imp_pop:+.2f}% {trend}")

    print("="*90)

if __name__ == "__main__":
    # 【注意】请确保这里指向你真实的训练集路径
    train_csv_path = "./data/Amazon/train/Industrial_cat_aware.csv"
    
    # 构建流行度字典
    pop_dict = build_popularity_dict(train_csv_path)
    
    # 传入要评估的 JSON 文件
    sft_data = calculate_core_metrics("sft_eval_full_new.json", pop_dict)
    rl_data = calculate_core_metrics("rl_eval_full_new.json", pop_dict)
    
    if sft_data and rl_data:
        print_final_table(sft_data, rl_data)