import matplotlib.pyplot as plt
import numpy as np

# ================= 数据配置 (已闭环至 4000 步) =================
steps = [500, 1000, 1500, 2000, 2500, 3000, 3500, 4000]

sft_metrics = {
    'NDCG@10': 0.0504,
    'Avg-Pop': 47.12
}

full_metrics = {
    'NDCG@10': [0.0507, 0.0546, 0.0559, 0.0566, 0.0568, 0.0552, 0.0559, 0.0562],
    'Avg-Pop': [48.07, 50.3765, 52.07, 50.38, 51.25, 50.92, 50.97, 50.0603]
}

novel_metrics = {
    'NDCG@10': [0.0522, 0.0539, 0.0565, 0.0560, 0.0549, 0.0542, 0.0547, 0.0553],
    'Avg-Pop': [45.81, 47.4472, 46.73, 46.47, 46.27, 49.08, 49.04, 48.6160]
}

# ================= 绘图设置 =================
# 学术风格字体配置
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 13
plt.rcParams['axes.linewidth'] = 1.5

# 创建 1x2 并排子图，尺寸适合跨栏放置
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# 定义指标配置
metrics_config = [
    ('NDCG@10', '(a) Accuracy: NDCG@10 (Higher is Better)'),
    ('Avg-Pop', '(b) Popularity Bias: Avg-Pop (Lower is Better)')
]

# 颜色配置 (红蓝 CP)
color_sft = '#7f8c8d'   # 灰色虚线
color_full = '#e74c3c'  # 红色 (Full)
color_novel = '#2980b9' # 蓝色 (Novel)

for idx, (metric, title) in enumerate(metrics_config):
    ax = axes[idx]
    
    # SFT 基线
    ax.axhline(y=sft_metrics[metric], color=color_sft, linestyle='--', linewidth=2.5, label='SFT (Base)')
    
    # Ours (Full)
    ax.plot(steps, full_metrics[metric], marker='s', markersize=8, color=color_full, 
            linewidth=2.5, label='Ours (w/o Novelty)')
    
    # Ours (Novel)
    ax.plot(steps, novel_metrics[metric], marker='o', markersize=8, color=color_novel, 
            linewidth=2.5, label='Ours (Full w/ Novelty)')
    
    # 装饰
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel('Training Steps', fontsize=14)
    ax.set_xticks(steps)
    ax.grid(True, linestyle=':', alpha=0.7)
    
    # 留白优化
    all_vals = full_metrics[metric] + novel_metrics[metric] + [sft_metrics[metric]]
    y_min, y_max = min(all_vals), max(all_vals)
    padding = (y_max - y_min) * 0.15
    ax.set_ylim(y_min - padding, y_max + padding)

# 底部共享大图例
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=14, 
           bbox_to_anchor=(0.5, -0.08), frameon=False)

plt.tight_layout()

# 保存高质量学术图表
plt.savefig('accuracy_vs_bias_tradeoff_final.pdf', bbox_inches='tight', dpi=300)
plt.savefig('accuracy_vs_bias_tradeoff_final.png', bbox_inches='tight', dpi=300)

plt.show()
print("🎉 最终版双图绘制成功！文件名为 accuracy_vs_bias_tradeoff_final.pdf 和 png")