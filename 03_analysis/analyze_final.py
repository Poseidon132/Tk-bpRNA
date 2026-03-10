import matplotlib
matplotlib.use('Agg') # <--- 【关键修复】强制使用非交互式后端，解决 WSL 报错

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score, confusion_matrix
from scipy.optimize import linear_sum_assignment

# ================= 配置 =================
ALIGNMENT_RESULTS_FILE = "my_benchmark_run/ground_truth_results.txt" # 或者是 ground_truth_results.txt
DATASET_FILE = "bpRNA_align-main/dataset_miRNA.fa"
GROUP_SIZE = 7 
OUTPUT_DIR = "paper_figures"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def parse_fasta_order(fasta_path):
    names = []
    with open(fasta_path, 'r') as f:
        for line in f:
            if line.startswith(">"):
                names.append(line.strip()[1:].split()[0])
    return names

def load_and_normalize_matrix(result_file, ordered_names):
    n = len(ordered_names)
    name_to_idx = {name: i for i, name in enumerate(ordered_names)}
    matrix = np.zeros((n, n))
    
    with open(result_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] == "name_1": continue
            n1, n2, score = parts[0], parts[1], float(parts[2])
            if n1 in name_to_idx and n2 in name_to_idx:
                i, j = name_to_idx[n1], name_to_idx[n2]
                matrix[i, j] = score
                matrix[j, i] = score # 对称

    # 填充对角线并归一化
    for i in range(n):
        matrix[i, i] = matrix[i, :].max()
    
    min_val, max_val = matrix.min(), matrix.max()
    if max_val - min_val > 0:
        matrix = (matrix - min_val) / (max_val - min_val)
    
    return matrix

def match_labels(true_labels, pred_labels):
    """使用匈牙利算法对齐标签，以便绘制混淆矩阵"""
    size = max(pred_labels.max(), true_labels.max()) + 1
    cost_matrix = np.zeros((size, size))
    for t, p in zip(true_labels, pred_labels):
        cost_matrix[t, p] -= 1
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # 创建映射字典: Pred -> True (最佳匹配)
    map_dict = {c: r for r, c in zip(row_ind, col_ind)}
    
    # 将预测标签重映射，使其尽可能和真实标签一致
    aligned_pred = np.array([map_dict.get(p, p + 100) for p in pred_labels])
    
    acc = -cost_matrix[row_ind, col_ind].sum() / len(true_labels)
    return aligned_pred, acc

def plot_confusion_matrix(true_labels, pred_labels, save_path):
    """绘制精美的混淆矩阵"""
    cm = confusion_matrix(true_labels, pred_labels)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', square=True, cbar=False,
                xticklabels=[f"Fam {i+1}" for i in range(cm.shape[1])],
                yticklabels=[f"Fam {i+1}" for i in range(cm.shape[0])])
    plt.xlabel('Predicted Cluster')
    plt.ylabel('True Family')
    plt.title('Confusion Matrix: Which families merged?')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def main():
    print(f"📊 开始最终可视化分析...")
    
    # 1. 准备数据
    names = parse_fasta_order(DATASET_FILE)
    n_samples = len(names)
    true_labels = np.array([i // GROUP_SIZE for i in range(n_samples)])
    
    # 2. 加载矩阵
    print("   - 加载矩阵...")
    sim_matrix = load_and_normalize_matrix(ALIGNMENT_RESULTS_FILE, names)

    # 3. 聚类
    print("   - 聚类中...")
    af = AffinityPropagation(damping=0.5, random_state=42).fit(sim_matrix)
    labels_raw = af.labels_
    
    # 4. 对齐标签 (关键步骤)
    labels_aligned, acc = match_labels(true_labels, labels_raw)
    ari = adjusted_rand_score(true_labels, labels_raw)
    
    print("\n" + "="*40)
    print(f"🏆 最终成绩单")
    print(f"{'='*40}")
    print(f"   ✅ Accuracy : {acc:.2%}")
    print(f"   ✅ ARI      : {ari:.4f}")
    print(f"   🔢 聚类数   : {len(set(labels_raw))} (合并了 {8 - len(set(labels_raw))} 组)")
    print(f"{'='*40}")

    # 5. 生成图表
    # 图1: 相似度热图
    plt.figure(figsize=(10, 8))
    sns.heatmap(sim_matrix, cmap='viridis', xticklabels=False, yticklabels=False)
    plt.title(f'Similarity Matrix (Acc: {acc:.2f})')
    plt.savefig(os.path.join(OUTPUT_DIR, 'Figure_1_Heatmap.png'), dpi=300)
    plt.close()
    
    # 图2: 混淆矩阵 (揭示合并真相)
    plot_confusion_matrix(true_labels, labels_aligned, os.path.join(OUTPUT_DIR, 'Figure_2_ConfusionMatrix.png'))
    
    print(f"\n🖼️ 图表已保存至 {OUTPUT_DIR}/ 文件夹:")
    print(f"   1. Figure_1_Heatmap.png (论文图 5A 风格)")
    print(f"   2. Figure_2_ConfusionMatrix.png (展示合并情况)")
    print("\n🚀 建议: 查看混淆矩阵，找出非对角线上的色块，那就是被合并的家族！")

if __name__ == "__main__":
    main()