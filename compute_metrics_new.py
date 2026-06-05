import json
import numpy as np
import math
import re

def calculate_core_metrics(json_file, k=10):
    try:
        with open(json_file, 'r') as f:
            data = json.load(f)
    except Exception as e:
        return None

    hr_list, ndcg_list, cat_hit_list = [], [], []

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

    return {
        "HR@10": np.mean(hr_list),
        "NDCG@10": np.mean(ndcg_list),
        "C-HR@10": np.mean(cat_hit_list)
    }

def print_final_table(sft_res, rl_res):
    metrics = ["HR@10", "NDCG@10", "C-HR@10"]
    print("\n" + "="*85)
    print(f"{'Metric':<15} | {'SFT (Baseline)':<18} | {'RL (3000 Steps)':<18} | {'Improvement'}")
    print("-" * 85)
    
    for m in metrics:
        s, r = sft_res[m], rl_res[m]
        imp = (r - s) / s * 100 if s != 0 else 0
        print(f"{m:<15} | {s:<18.4f} | {r:<18.4f} | {imp:+.2f}%")
    print("="*85)

if __name__ == "__main__":
    #sft_data = calculate_core_metrics("sft_eval_full.json")
    #rl_data = calculate_core_metrics("rl_beat_sft_nodiv_3000_rule.json")
    #sft_data = calculate_core_metrics("sft_office_cat_aware_eval_v3.json")
    #rl_data = calculate_core_metrics("office_rl_eval_fix.json")
    #sft_data = calculate_core_metrics("sft_valid_eval_fair.json")
    #rl_data = calculate_core_metrics("rl_beat_sft_nodiv_2000_rule_new.json")
    sft_data = calculate_core_metrics("sft_eval_full_new.json")
    rl_data = calculate_core_metrics("rl_eval_full_new.json")
    
    if sft_data and rl_data:
        print_final_table(sft_data, rl_data)