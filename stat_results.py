import json
import numpy as np
import re

def calculate_sid_metrics(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    unique_sid_groups = [] # 统计第一层 (a层) 的多样性
    hits = 0
    total = len(data)
    
    for entry in data:
        predict_sids = entry.get('predict', [])
        target_sid = entry.get('output', "").strip()
        
        # 1. 提取每一条预测 SID 的第一层 (a_xxx) 作为类别代表
        # 例如从 "<a_251><b_92><c_50>" 提取 "a_251"
        current_cats = []
        for sid in predict_sids:
            match = re.search(r'<a_(\d+)>', sid)
            if match:
                current_cats.append(match.group(1))
        
        unique_cats = len(set(current_cats))
        unique_sid_groups.append(unique_cats)
        
        # 2. 计算 Hit Rate (直接比对 SID 字符串)
        if any(target_sid in p_sid for p_sid in predict_sids) or target_sid in predict_sids:
            hits += 1
            
    return {
        "avg_unique_categories": np.mean(unique_sid_groups) if unique_sid_groups else 0,
        "hit_rate": hits / total if total > 0 else 0,
        "total_samples": total
    }

# 统计
files = {
    "SFT (Baseline)": "results_sft.json",
    "RL (GRPO)": "results_rl.json"
}

print(f"{'Model Type':<20} | {'Avg Unique SIDs (a)':<20} | {'Hit Rate':<10}")
print("-" * 65)

results_data = {}
for name, path in files.items():
    try:
        res = calculate_sid_metrics(path)
        results_data[name] = res
        print(f"{name:<20} | {res['avg_unique_categories']:<20.4f} | {res['hit_rate']:<10.4%}")
    except Exception as e:
        print(f"{name:<20} | Error: {str(e)}")

# 计算增益
if "SFT (Baseline)" in results_data and results_data["SFT (Baseline)"]["avg_unique_categories"] > 0:
    sft_div = results_data["SFT (Baseline)"]["avg_unique_categories"]
    rl_div = results_data["RL (GRPO)"]["avg_unique_categories"]
    gain = (rl_div - sft_div) / sft_div * 100
    print("-" * 65)
    print(f"🚀 Diversity Gain (on SID Level): {gain:+.2f}%")