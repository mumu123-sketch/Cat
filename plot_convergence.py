import matplotlib.pyplot as plt
import numpy as np

# ====== 1. 填入你的真实实验数据 ======
# 训练步数 (X轴，8个点)
steps = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]

# SFT Baseline (水平基准线)
sft_baseline = 0.0504 

# TODO: 请务必将下面的列表替换为你真实的 NDCG@10 数据！
# 注意：列表里必须有 8 个数字，分别对应上面的 8 个步数。
# 这里我模拟了 Ours 在 2500 步达到最高点的趋势。
ndcg_rule = [0.0508, 0.0517, 0.0507, 0.0527, 0.0526, 0.0503, 0.0525, 0.0495] 
ndcg_rule_cf = [0.0469, 0.0491, 0.0476, 0.0459, 0.0472, 0.0465, 0.0479, 0.0478]       
ndcg_ours = [0.0507, 0.0546, 0.0559, 0.0566, 0.0568, 0.0552, 0.0559, 0.0562]
# ====== 2. 论文级图表样式设置 ======
plt.figure(figsize=(9, 6), dpi=300) # 稍微加宽一点图表，让 8 个点不拥挤
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 14

# ====== 3. 绘制折线 ======
# 画 Ours (红色，带星号，线最粗，代表你的核心方法)
plt.plot(steps, ndcg_ours, marker='*', markersize=12, linewidth=3, 
         color='#d62728', label='Ours (Rule + Latent + HEPO)')

# 画 Rule Only (虚线，蓝色，圆圈)
plt.plot(steps, ndcg_rule, marker='o', markersize=8, linewidth=2, 
         color='#1f77b4', linestyle='--', label='RL (Rule Only)')

# 画 Rule + Latent (点划线，绿色，方块，展示语义坍塌的坠落)
plt.plot(steps, ndcg_rule_cf, marker='s', markersize=8, linewidth=2, 
         color='#2ca02c', linestyle='-.', label='RL (Rule + Latent)')

# 画 SFT Baseline (灰色虚线作为参考线)
plt.axhline(y=sft_baseline, color='gray', linestyle=':', linewidth=2, 
            label='SFT Baseline')

# ====== 4. 图表美化 ======
plt.xlabel('Training Steps', fontweight='bold')
plt.ylabel('NDCG@10', fontweight='bold')

# 设置 X 轴刻度，强制显示这 8 个固定的步数
plt.xticks(steps) 

# 添加网格线，方便审稿人对齐数值
plt.grid(True, linestyle='--', alpha=0.5)

# 图例设置 (放在图里最佳位置，一般是右下方或右上方)
plt.legend(loc='best', frameon=True, shadow=False, edgecolor='black')

# ====== 5. 调整布局并保存 ======
plt.tight_layout()
# 存成 PDF 格式放进 LaTeX 是最清晰的 (矢量图，无限放大不失真)
plt.savefig('convergence_curve.pdf', format='pdf')
plt.savefig('convergence_curve.png', format='png')

print("✅ 图表已成功生成：convergence_curve.pdf")