import matplotlib.pyplot as plt

# 数据来源：您的实验记录
weights = [0.8, 0.9, 1.5]
accuracies = [42.86, 57.14, 58.93]
clusters = [8, 9, 11]
ground_truth_clusters = 8

fig, ax1 = plt.subplots(figsize=(8, 5))

# 绘制准确率曲线 (左轴)
color = 'tab:red'
ax1.set_xlabel('Sequence Weight (W_seq)', fontsize=12)
ax1.set_ylabel('Accuracy (%)', color=color, fontsize=12)
ax1.plot(weights, accuracies, 'o-', color=color, linewidth=2, label='Accuracy')
ax1.tick_params(axis='y', labelcolor=color)
ax1.set_ylim(30, 70)
ax1.grid(True, linestyle='--', alpha=0.5)

# 绘制聚类数曲线 (右轴)
ax2 = ax1.twinx() 
color = 'tab:blue'
ax2.set_ylabel('Number of Clusters (k)', color=color, fontsize=12)
ax2.plot(weights, clusters, 's--', color=color, linewidth=2, label='Cluster Count')
ax2.tick_params(axis='y', labelcolor=color)
ax2.set_ylim(0, 15)

# 标记真实聚类数
ax2.axhline(y=ground_truth_clusters, color='green', linestyle=':', label='Ground Truth (k=8)')

# 添加图例和标题
plt.title('Impact of Sequence Weight on Clustering Performance', fontsize=14)
fig.legend(loc="upper left", bbox_to_anchor=(0.15, 0.85))

plt.tight_layout()
plt.savefig('my_benchmark_run/sensitivity_plot.png', dpi=300)
print("📈 趋势图已生成: my_benchmark_run/sensitivity_plot.png")