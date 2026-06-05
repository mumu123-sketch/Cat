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
        # 适配你的数据结构：找 item_sid 或 item_id 列
        col_name = 'item_sid' if 'item_sid' in df.columns else 'item_id'
        if col_name not in df.columns:
            print(f"警告：未找到 {col_name} 列，可用列为 {df.columns.tolist()}")
            return {}
            
        pop_dict = df[col_name].value_counts().to_dict()
        # 将键转换为字符串，去掉两端空格，方便与生成的 json 匹配
        pop_dict = {str(k).strip(): v for k, v in pop_dict.items()}
        print(f"成功加载！共统计了 {len(pop_dict)} 个独立物品的流行度。")
        return pop_dict
    except Exception as e:
        print(f"读取训练集失败，将跳过流行度计算。错误: {e}")
        return {}

def calculate_all_metrics(json_file, pop_dict, k=10):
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
        target_cat_match = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', target)
        target_cat = target_cat_match.group(1) if target_cat_match else None
        
        preds = [p.strip() for p in item.get('predict', [])[:k]]
        if not preds: continue

        # 1. 核心精度指标
        hit = 1 if target in preds else 0
        rank = preds.index(target) + 1 if hit else 0
        ndcg = 1.0 / math.log2(rank + 1) if hit else 0
        
        hr_list.append(hit)
        ndcg_list.append(ndcg)

        # 2. 类目命中指标
        c_hit = 0
        if target_cat:
            for p in preds:
                p_m = re.search(r'[<\[](?:a_|cat_)?(\d+)[>\]]', p)
                if p_m and p_m.group(1) == target_cat:
                    c_hit = 1
                    break
        cat_hit_list.append(c_hit)

        # 3. 长尾/多样性指标
        for p in preds:
            # 记录独立推荐物品 (Coverage)
            unique_items.add(p)
            # 记录流行度 (如果 pop_dict 中没有，说明是极度冷门，记为 0)
            if pop_dict:
                pop_list.append(pop_dict.get(p, 0))

    return {
        "HR@10": np.mean(hr_list),
        "NDCG@10": np.mean(ndcg_list),
        "C-HR@10": np.mean(cat_hit_list),
        "Coverage@10": len(unique_items),
        "AvgPop@10": np.mean(pop_list) if pop_list else 0.0
    }

def print_final_table(sft_00_res, sft_05_res):
    print("\n" + "="*95)
    print(f"{'Metric Category':<16} | {'Metric':<12} | {'SFT (KL=0.00)':<15} | {'SFT (KL=0.05)':<15} | {'Improvement'}")
    print("-" * 95)
    
    # --- 1. 准确度指标 (越高越好) ---
    for m in ["HR@10", "NDCG@10", "C-HR@10"]:
        s, r = sft_00_res[m], sft_05_res[m]
        imp = (r - s) / s * 100 if s != 0 else 0
        print(f"{'Accuracy (↑)':<16} | {m:<12} | {s:<15.4f} | {r:<15.4f} | {imp:+.2f}%")
        
    print("-" * 95)
    
    # --- 2. 多样性与长尾指标 ---
    # Coverage (越高越好)
    s_cov, r_cov = sft_00_res["Coverage@10"], sft_05_res["Coverage@10"]
    imp_cov = (r_cov - s_cov) / s_cov * 100 if s_cov != 0 else 0
    print(f"{'Diversity (↑)':<16} | {'Coverage@10':<12} | {s_cov:<15} | {r_cov:<15} | {imp_cov:+.2f}%")
    
    # AvgPop (越低越长尾，越好)
    s_pop, r_pop = sft_00_res["AvgPop@10"], sft_05_res["AvgPop@10"]
    if s_pop > 0:
        imp_pop = (r_pop - s_pop) / s_pop * 100 if s_pop != 0 else 0
        # 流行度下降是长尾推荐的核心证明
        trend = " (长尾增强!)" if imp_pop < 0 else ""
        print(f"{'Novelty/Pop (↓)':<16} | {'AvgPop@10':<12} | {s_pop:<15.2f} | {r_pop:<15.2f} | {imp_pop:+.2f}% {trend}")

    print("="*95)
    print("* 解析:")
    print("  - Coverage@10: 给测试集用户生成的独立物品总数（数值越大，说明模型推得越宽泛）。")
    print("  - AvgPop@10: 推荐出的物品在原训练集中的平均出现次数（数值越小，说明越擅长挖掘长尾/冷门物品）。")
    print("\n")

if __name__ == "__main__":
    # 配置你的文件路径
    file_00 = "sft_eval_final_0.00.json"
    file_05 = "sft_eval_final_0.05.json"
    
    # 替换为你实际用于训练的 CSV 文件路径
    train_csv = "./data/Amazon/train/Industrial_cat_aware.csv" 
    
    # 1. 建立物品流行度画像
    pop_dict = build_popularity_dict(train_csv)
    
    # 2. 计算各项指标
    sft_00_data = calculate_all_metrics(file_00, pop_dict)
    sft_05_data = calculate_all_metrics(file_05, pop_dict)
    
    # 3. 打印战报
    if sft_00_data and sft_05_data:
        print_final_table(sft_00_data, sft_05_data)