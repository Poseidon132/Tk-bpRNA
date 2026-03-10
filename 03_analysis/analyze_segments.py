import sys
import os
sys.path.append(os.getcwd())

import numpy as np
import pandas as pd
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

def analyze(result_file, fasta_file, group_size=7): # 假设也是7个一组，如果不是会自动发现
    print(f"📊 分析文件: {result_file}")
    
    # 1. 解析真实标签
    names = []
    with open(fasta_file, 'r') as f:
        for line in f:
            if line.startswith(">"):
                names.append(line.strip()[1:].split()[0])
    
    n = len(names)
    true_labels = np.array([i // group_size for i in range(n)])
    
    # 2. 加载矩阵
    name_to_idx = {name: i for i, name in enumerate(names)}
    matrix = np.zeros((n, n))
    
    if not os.path.exists(result_file):
        print("❌ 文件不存在")
        return

    with open(result_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] == "name_1": continue
            n1, n2, sc = parts[0], parts[1], float(parts[2])
            if n1 in name_to_idx and n2 in name_to_idx:
                i, j = name_to_idx[n1], name_to_idx[n2]
                matrix[i, j] = sc
                matrix[j, i] = sc

    for i in range(n): matrix[i, i] = matrix[i, :].max()
    min_v, max_v = matrix.min(), matrix.max()
    if max_v - min_v > 0: matrix = (matrix - min_v) / (max_v - min_v)

    # 3. 聚类
    af = AffinityPropagation(damping=0.5, random_state=42).fit(matrix)
    pred = af.labels_
    
    # 4. 计算 Accuracy
    size = max(pred.max(), true_labels.max()) + 1
    cost = np.zeros((size, size))
    for t, p in zip(true_labels, pred): cost[t, p] -= 1
    r, c = linear_sum_assignment(cost)
    acc = -cost[r, c].sum() / n
    ari = adjusted_rand_score(true_labels, pred)
    
    print(f"   ✅ Accuracy: {acc:.2%} | ARI: {ari:.4f} | Clusters: {len(set(pred))}")

if __name__ == "__main__":
    print("--- 3 Segment Dataset ---")
    analyze("benchmark_3seg_run/my_algorithm_results.txt", 
            "bpRNA_align-main/dataset_3_segments.fa")
            
    print("\n--- 4 Segment Dataset ---")
    analyze("benchmark_4seg_run/my_algorithm_results.txt", 
            "bpRNA_align-main/dataset_4_segments.fa")