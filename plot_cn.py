import matplotlib.pyplot as plt
import numpy as np

# 数据点 (Coverage, NDCG@10)
models = {
    'SFT (KL=0.00)': (0.8326, 0.0453),
    'SFT (KL=0.05)': (0.8249, 0.0504),
    'Full (w/o Novelty)': (0.7958, 0.0558),
    'Novel (w/ Novelty)': (0.8047, 0.0553)
}

# 设置学术风格
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2

fig, ax = plt.subplots(figsize=(8, 6))

# 定义颜色和标记
colors = {'SFT (KL=0.00)': '#2ecc71', 
          'SFT (KL=0.05)': '#3498db',
          'Full (w/o Novelty)': '#e74c3c',
          'Novel (w/ Novelty)': '#9b59b6'}
markers = {'SFT (KL=0.00)': 's',
           'SFT (KL=0.05)': '^',
           'Full (w/o Novelty)': 'o',
           'Novel (w/ Novelty)': 'D'}
sizes = {'SFT (KL=0.00)': 120,
         'SFT (KL=0.05)': 120,
         'Full (w/o Novelty)': 180,
         'Novel (w/ Novelty)': 180}

for name, (cov, ndcg) in models.items():
    ax.scatter(cov, ndcg, s=sizes[name], c=colors[name], marker=markers[name], 
               edgecolors='black', linewidth=1.5, label=name, zorder=3)

# 设置轴范围和标签
ax.set_xlim(0.79, 0.84)
ax.set_ylim(0.044, 0.057)
ax.set_xlabel('Coverage (Diversity ↑)', fontsize=14)
ax.set_ylabel('NDCG@10 (Accuracy ↑)', fontsize=14)
ax.set_title('Accuracy vs. Diversity Trade-off', fontsize=16, fontweight='bold')

# 网格和图例
ax.grid(True, linestyle=':', alpha=0.6)
ax.legend(loc='lower right', fontsize=11, frameon=True, fancybox=True, shadow=True)

plt.tight_layout()
plt.savefig('accuracy_vs_diversity_tradeoff_clean.pdf', dpi=300, bbox_inches='tight')
plt.savefig('accuracy_vs_diversity_tradeoff_clean.png', dpi=300, bbox_inches='tight')
plt.show()

print("✅ 清洁版图表已保存为 accuracy_vs_diversity_tradeoff_clean.pdf 和 .png")