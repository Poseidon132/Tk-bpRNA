import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

# ================= 配置 =================
# ALIGNMENT_RESULTS_FILE = "my_benchmark_run/alignment_results.txt"
# ALIGNMENT_RESULTS_FILE = "my_benchmark_run/ground_truth_results.txt" # <-- 改成你的结果
# DATASET_FILE = "bpRNA_align-main/dataset_miRNA.fa"
# GROUP_SIZE = 7 
ALIGNMENT_RESULTS_FILE = "benchmark_riboswitch_run/alignment_results.txt"
DATASET_FILE = "bpRNA_align-main/dataset_Riboswitch.fa"
# 注意：论文中 Riboswitch 每个家族的序列数量可能不是 7，需要确认
# 如果不知道确切数量，我们先看聚类数，或者暂时假设它是均衡的
# 通常论文数据为了方便对比，会设为均衡的（例如每组 10 个）
# 我们先设 GROUP_SIZE = 10 试运行一下，看看总数是多少
GROUP_SIZE = 10

def parse_fasta_order(fasta_path):
    names = []
    with open(fasta_path, 'r') as f:
        for line in f:
            if line.startswith(">"):
                # 获取净名称 (兼容不同系统的换行符)
                clean_name = line.strip()[1:].split()[0]
                names.append(clean_name)
    return names

def load_and_normalize_matrix(result_file, ordered_names):
    n = len(ordered_names)
    name_to_idx = {name: i for i, name in enumerate(ordered_names)}
    matrix = np.zeros((n, n))
    
    # 1. 加载原始得分
    count = 0
    with open(result_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] == "name_1": continue
            
            n1, n2, score = parts[0], parts[1], float(parts[2])
            if n1 in name_to_idx and n2 in name_to_idx:
                i, j = name_to_idx[n1], name_to_idx[n2]
                matrix[i, j] = score
                matrix[j, i] = score
                count += 1
    
    print(f"   - 已加载比对数据: {count} 条")
    if count == 0:
        raise ValueError("❌ 矩阵为空！请检查 alignment_results.txt 中的名字是否与 dataset_miRNA.fa 一致。")

    # 2. 填充对角线 (Self-Score)
    # 由于 bpRNA-align 不输出自比对，我们假设自比对得分略高于该行的最大值
    # 这里先暂时填充为每行的最大值，稍后归一化
    for i in range(n):
        matrix[i, i] = matrix[i, :].max()

    # 3. Min-Max 归一化 (论文关键步骤)
    # 将矩阵映射到 [0, 1] 区间
    min_val = matrix.min()
    max_val = matrix.max()
    print(f"   - 原始得分范围: [{min_val:.2f}, {max_val:.2f}]")
    
    normalized_matrix = (matrix - min_val) / (max_val - min_val)
    print("   - 归一化完成 (0~1)")
    
    return normalized_matrix

def calculate_accuracy(true_labels, pred_labels):
    size = max(pred_labels.max(), true_labels.max()) + 1
    cost_matrix = np.zeros((size, size))
    for t, p in zip(true_labels, pred_labels):
        cost_matrix[t, p] -= 1
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    return -cost_matrix[row_ind, col_ind].sum() / len(true_labels)

def main():
    print(f"📊 开始 V2 分析 (带归一化)...")
    
    # 1. 准备数据
    if not os.path.exists(DATASET_FILE):
        print(f"❌ 找不到文件: {DATASET_FILE}"); return
    
    names = parse_fasta_order(DATASET_FILE)
    n_samples = len(names)
    true_labels = np.array([i // GROUP_SIZE for i in range(n_samples)])
    
    # 2. 构建并归一化矩阵
    try:
        sim_matrix = load_and_normalize_matrix(ALIGNMENT_RESULTS_FILE, names)
    except Exception as e:
        print(e); return

    # 3. 运行聚类 (使用标准参数)
    # damping=0.5 (默认), preference=None (中位数)
    print("   - 正在聚类 (Damping=0.5, Preference=Median)...")
    af = AffinityPropagation(damping=0.5, random_state=42).fit(sim_matrix)
    labels_pred = af.labels_
    n_clusters = len(set(labels_pred))
    
    # 4. 结果
    acc = calculate_accuracy(true_labels, labels_pred)
    ari = adjusted_rand_score(true_labels, labels_pred)
    
    print("\n" + "="*40)
    print(f"🏆 修正后结果 (miRNA Dataset)")
    print(f"{'='*40}")
    print(f"   🔢 发现聚类数: {n_clusters} (预期: 8)")
    print(f"   ✅ Accuracy  : {acc:.2%}")
    print(f"   ✅ ARI       : {ari:.4f}")
    print(f"{'='*40}")
    
    # 5. 绘制增强热图
    plt.figure(figsize=(10, 8))
    # 使用 seaborn 绘制带聚类结构的矩阵
    sns.heatmap(sim_matrix, cmap='viridis', xticklabels=False, yticklabels=False)
    plt.title(f'Normalized Similarity Matrix (Acc: {acc:.2f})')
    plt.savefig('my_benchmark_run/normalized_heatmap.png')
    print(f"\n🖼️ 归一化热图已保存至: my_benchmark_run/normalized_heatmap.png")

if __name__ == "__main__":
    main()