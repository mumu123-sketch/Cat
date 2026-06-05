import torch
import os

# 1. 设置你的文件路径
cf_path = "./data/Amazon/cf_weights/office_sasrec.pth"  # 你要检查的权重路径
info_file = "./data/Amazon/info/Office_Products_5_2016-10-2018-11.txt" # Office 的信息文件

# 2. 从 info 文件计算 Office 的真实商品数
if os.path.exists(info_file):
    with open(info_file, 'r') as f:
        item_num = len(f.readlines())
    print(f"📈 Office 信息的商品总数 (item_num): {item_num}")
else:
    print("❌ 找不到 info_file，请检查路径")
    exit()

# 3. 加载权重并检查维度
if os.path.exists(cf_path):
    try:
        # 加上 map_location='cpu' 防止显存不足
        weights = torch.load(cf_path, map_location='cpu')
        
        # SASRec 的权重键名通常包含 'item_emb.weight'
        # 我们寻找符合 [n, 32] 形状的张量
        found_shape = None
        for key, value in weights.items():
            if 'item_emb.weight' in key:
                found_shape = value.shape
                break
        
        if found_shape:
            print(f"🔍 权重文件中的维度: {found_shape}")
            # 权重维度应该是 [item_num + 1, 32]
            if found_shape[0] == item_num + 1:
                print("✅ 确认成功：权重维度与 Office 商品数匹配！")
            else:
                print(f"❌ 维度不匹配！权重对应数目为 {found_shape[0]-1}，但 Office 需要 {item_num}。")
                print("⚠️ 这说明该权重可能是 Industrial 的或者其他版本的。")
        else:
            print("❓ 在 .pth 中找不到 item_emb 权重，请检查模型定义。")
            
    except Exception as e:
        print(f"❌ 加载失败: {e}")
else:
    print(f"❌ 找不到 cf_path: {cf_path}")