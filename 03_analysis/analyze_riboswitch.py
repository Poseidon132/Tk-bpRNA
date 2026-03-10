import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

# ================= 🔧 修正后的配置 =================
# 1. 结果文件 (原作者的 bpRNA-align 结果)
# 注意：刚才 pipeline 生成的是 alignment_results.txt
# ALIGNMENT_RESULTS_FILE = "benchmark_riboswitch_run/alignment_results.txt"
# 改为读取您的结果
# 必须指向刚才生成的 ground_truth_results.txt
ALIGNMENT_RESULTS_FILE = "benchmark_riboswitch_run/rnadistance_results.txt"

# 2. 数据集文件 (Riboswitch)
DATASET_FILE = "bpRNA_align-main/dataset_Riboswitch.fa"

# 3. 输出目录
OUTPUT_DIR = "benchmark_riboswitch_run"

# 4. 关键参数：Riboswitch 也是 7 个一组 (42 / 7 = 6 家族)
# 您的结果里聚类数是 8，说明可能有误判
GROUP_SIZE = 7 

# ================= 下面是分析逻辑 (无需修改) =================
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
    
    if not os.path.exists(result_file):
        print(f"❌ 找不到文件: {result_file}")
        return None

    with open(result_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] == "name_1": continue
            n1, n2, score = parts[0], parts[1], float(parts[2])
            if n1 in name_to_idx and n2 in name_to_idx:
                i, j = name_to_idx[n1], name_to_idx[n2]
                matrix[i, j] = score
                matrix[j, i] = score

    # 填充对角线并归一化
    for i in range(n):
        matrix[i, i] = matrix[i, :].max()
    
    min_v, max_v = matrix.min(), matrix.max()
    if max_v - min_v > 0:
        matrix = (matrix - min_v) / (max_v - min_v)
        
    return matrix

def calculate_accuracy(true_labels, pred_labels):
    size = max(pred_labels.max(), true_labels.max()) + 1
    cost = np.zeros((size, size))
    for t, p in zip(true_labels, pred_labels):
        cost[t, p] -= 1
    r, c = linear_sum_assignment(cost)
    return -cost[r, c].sum() / len(true_labels)

def main():
    print(f"📊 开始分析 Riboswitch 数据集...")
    print(f"   - 输入文件: {ALIGNMENT_RESULTS_FILE}")
    
    names = parse_fasta_order(DATASET_FILE)
    n_samples = len(names)
    # 计算真实标签 (假设每组7个)
    true_labels = np.array([i // GROUP_SIZE for i in range(n_samples)])
    print(f"   - 样本总数: {n_samples}, 预期家族数: {len(set(true_labels))}")
    
    sim_matrix = load_and_normalize_matrix(ALIGNMENT_RESULTS_FILE, names)
    if sim_matrix is None: return

    # 聚类
    af = AffinityPropagation(damping=0.5, random_state=42).fit(sim_matrix)
    labels = af.labels_
    
    # 指标
    acc = calculate_accuracy(true_labels, labels)
    ari = adjusted_rand_score(true_labels, labels)
    
    print("\n" + "="*40)
    print(f"🏆 Riboswitch 实验结果 (bpRNA-align 基准)")
    print(f"{'='*40}")
    print(f"   🔢 发现聚类数: {len(set(labels))} (预期: 6)")
    print(f"   ✅ Accuracy  : {acc:.2%}")
    print(f"   ✅ ARI       : {ari:.4f}")
    print(f"{'='*40}")
    
    # 保存热图
    plt.figure(figsize=(10, 8))
    sns.heatmap(sim_matrix, cmap='viridis', xticklabels=False, yticklabels=False)
    plt.title(f'Riboswitch Similarity (Acc: {acc:.2f})')
    save_path = os.path.join(OUTPUT_DIR, 'riboswitch_heatmap.png')
    plt.savefig(save_path)
    print(f"🖼️ 热图已保存: {save_path}")

if __name__ == "__main__":
    main()