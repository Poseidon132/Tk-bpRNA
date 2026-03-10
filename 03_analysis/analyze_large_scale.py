import sys
import os
sys.path.append(os.getcwd())
import numpy as np
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

# 配置
BASELINE_FILE = "dataset_large_scale/alignment_results.txt"
OURS_FILE = "dataset_large_scale/my_algorithm_results.txt"
FASTA_FILE = "dataset_large_scale/dataset_large_scale.fa"

def parse_labels(fasta_path):
    names = []
    # 假设 ID 格式为 >RF00001_1，则 RF00001 是家族 ID
    with open(fasta_path) as f:
        names = [l.strip()[1:].split()[0] for l in f if l.startswith(">")]
    # 提取家族标签
    labels = [n.split('_')[0] for n in names]
    unique_labels = sorted(list(set(labels)))
    label_map = {l: i for i, l in enumerate(unique_labels)}
    return names, np.array([label_map[l] for l in labels]), len(unique_labels)

def analyze(file_path, names, true_labels):
    if not os.path.exists(file_path):
        return 0, 0, 0
    
    n = len(names)
    name_map = {name: i for i, name in enumerate(names)}
    matrix = np.zeros((n, n))
    
    with open(file_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] == "name_1": continue
            # 过滤掉不在列表里的（比如那1个失败的）
            if parts[0] in name_map and parts[1] in name_map:
                i, j = name_map[parts[0]], name_map[parts[1]]
                matrix[i, j] = float(parts[2])
                matrix[j, i] = float(parts[2])

    for i in range(n): matrix[i, i] = matrix[i, :].max()
    min_v, max_v = matrix.min(), matrix.max()
    if max_v - min_v > 0: matrix = (matrix - min_v) / (max_v - min_v)
    
    af = AffinityPropagation(damping=0.5, random_state=42).fit(matrix)
    pred = af.labels_
    
    # Calc Acc
    size = max(pred.max(), true_labels.max()) + 1
    cost = np.zeros((size, size))
    for t, p in zip(true_labels, pred): cost[t, p] -= 1
    r, c = linear_sum_assignment(cost)
    acc = -cost[r, c].sum() / n
    ari = adjusted_rand_score(true_labels, pred)
    
    return acc, ari, len(set(pred))

def main():
    print("🚀 大规模 RFAM 测试结果对比")
    names, true_labels, n_classes = parse_labels(FASTA_FILE)
    print(f"   - 样本数: {len(names)} | 真实家族数: {n_classes}")
    
    # 1. Baseline
    acc1, ari1, k1 = analyze(BASELINE_FILE, names, true_labels)
    print(f"\n[Baseline - bpRNA-align]")
    print(f"   Accuracy: {acc1:.2%}")
    print(f"   ARI     : {ari1:.4f}")
    print(f"   Clusters: {k1}")

    # 2. Ours
    acc2, ari2, k2 = analyze(OURS_FILE, names, true_labels)
    print(f"\n[Ours - Hybrid-Align]")
    print(f"   Accuracy: {acc2:.2%}")
    print(f"   ARI     : {ari2:.4f}")
    print(f"   Clusters: {k2}")
    
    if acc2 > acc1:
        print(f"\n✨ 胜利！提升了 {acc2 - acc1:.2%} 的准确率！")

if __name__ == "__main__":
    main()