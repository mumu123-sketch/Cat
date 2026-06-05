import pandas as pd
import json
import re
import ast

def create_rigorous_cat_aware_data(input_path, output_path, mapping_output_path):
    print(f"正在读取数据: {input_path}")
    df = pd.read_csv(input_path)
    
    # ==========================================
    # 第一步：寻找依据 (提取所有唯一的 a_id)
    # ==========================================
    print("正在扫描全量数据，建立科学的 Category 映射依据...")
    unique_a_ids = set()
    
    # 提取所有 target 和 history 中的 a_id
    def extract_a_id(sid_str):
        match = re.search(r"a_(\d+)", sid_str)
        if match:
            unique_a_ids.add(int(match.group(1)))

    df.iloc[:, 6].apply(extract_a_id) # 扫描 target
    for history_str in df.iloc[:, 5]: # 扫描 history
        try:
            sids = ast.literal_eval(history_str)
            for sid in sids:
                extract_a_id(sid)
        except:
            pass

    # 将找到的真实 a_id 排序，确保每次运行生成的映射是确定的
    sorted_a_ids = sorted(list(unique_a_ids))
    
    # 构建严谨的映射字典: 真实的 a_id -> 连续的 cat_id
    a_id_to_cat_id = {a_id: cat_id for cat_id, a_id in enumerate(sorted_a_ids)}
    total_cats = len(a_id_to_cat_id)
    
    # 保存这个映射字典作为论文依据
    with open(mapping_output_path, 'w') as f:
        json.dump(a_id_to_cat_id, f, indent=4)
    print(f"找到 {total_cats} 个真实大类，映射字典已保存至: {mapping_output_path}")

    # ==========================================
    # 第二步：依据映射表处理数据
    # ==========================================
    def transform_sid(sid_str):
        match = re.search(r"a_(\d+)", sid_str)
        if match:
            a_id = int(match.group(1))
            # 查表，拿到绝对正确的 cat_id
            cat_id = a_id_to_cat_id.get(a_id, 0) 
            return f"<cat_{cat_id}>{sid_str}"
        return sid_str

    def process_history(x):
        try:
            sids = ast.literal_eval(x)
            transformed_list = [transform_sid(s) for s in sids]
            return ", ".join(transformed_list) # 逗号分隔字符串
        except Exception:
            return x

    print("正在注入 <cat_x> 标签...")
    df['history_item_sid'] = df.iloc[:, 5].apply(process_history)
    df['target_item_sid'] = df.iloc[:, 6].apply(transform_sid)
    
    df.to_csv(output_path, index=False)
    print(f"处理完成，干净的训练数据已保存至: {output_path}")
    print(f"极其重要提示：你的 SFT 脚本中，添加词表的范围应该是 range({total_cats})")

if __name__ == "__main__":
    create_rigorous_cat_aware_data(
        ##input_path="./data/Amazon/valid/Industrial_and_Scientific_5_2016-10-2018-11.csv",
        ##output_path="./data/Amazon/valid/Industrial_cat_aware.csv",
        ##mapping_output_path="./data/Amazon/valid/category_mapping_evidence.json"

        input_path="./data/Amazon/valid/Office_Products_5_2016-10-2018-11.csv",
        output_path="./data/Amazon/valid/Office_cat_aware.csv",
        mapping_output_path="./data/Amazon/valid/Office_cat_mapping_evidence.json"
    )