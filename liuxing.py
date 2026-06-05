import pandas as pd
import numpy as np
import re

def build_novelty_dict(train_csv_path):
    print("Building Novelty Dictionary from training data...")
    df = pd.read_csv(train_csv_path)
    
    # 获取物品列名 (根据你的数据集调整为 item_sid 或 item_id)
    col_name = 'item_sid' if 'item_sid' in df.columns else 'item_id'
    
    # 统计每个物品的出现频次
    pop_counts = df[col_name].value_counts().to_dict()
    max_pop = max(pop_counts.values())
    
    novelty_dict = {}
    for item, count in pop_counts.items():
        item_str = str(item).strip()
        # 核心公式：对数归一化新颖度得分 (范围 0 到 1)
        # 最热门物品得分为 0，最冷门物品得分接近 1
        novelty_score = 1.0 - (np.log(count) / np.log(max_pop))
        novelty_dict[item_str] = float(novelty_score)
        
    print(f"Novelty Dict built! Total unique items: {len(novelty_dict)}")
    return novelty_dict

# 在主函数中调用并保存为全局变量或传给 Reward 函数
train_csv = "./data/Amazon/train/Industrial_cat_aware.csv" 
GLOBAL_NOVELTY_DICT = build_novelty_dict(train_csv)