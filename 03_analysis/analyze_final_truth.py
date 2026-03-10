import sys
import os
sys.path.append(os.getcwd())
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

# ================= 配置 =================
FASTA_FILE = "dataset_rfam_seed_truth/dataset_rfam_truth.fa"

DATASETS = {
    "Hybrid-Align (Ours)": "benchmark_final_truth/my_algo_results.txt",
    "RNAdistance (Struct)": "benchmark_final_truth/rnadistance_results.txt",
    "Biopython (Seq)": "benchmark_final_truth/biopython_results.txt"
}

def parse_labels_from_fasta(fasta_path):
    names = []
    labels = []
    with open(fasta_path) as f:
        for line in f:
            if line.startswith(">"):
                # >RF00001_1
                n = line.strip()[1:].split()[0]
                names.append(n)
                labels.append(n.split('_')[0]) # RF00001
    
    unique = sorted(list(set(labels)))
    label_map = {l: i for i, l in enumerate(unique)}
    return names, np.array([label_map[l] for l in labels]), len(unique)

def load_matrix_and_eval(name, filepath, ordered_ids, true_labels):
    n = len(ordered_ids)
    id_map = {x: i for i, x in enumerate(ordered_ids)}
    mat = np.zeros((n, n))
    
    if not os.path.exists(filepath):
        print(f"❌ 未找到: {filepath}")
        return 0, 0
    
    count = 0
    with open(filepath) as f:
        for line in f:
            p = line.strip().split()
            if len(p)<3 or p[0]=="name_1": continue
            n1, n2, s = p[0], p[1], float(p[2])
            if n1 in id_map and n2 in id_map:
                i, j = id_map[n1], id_map[n2]
                mat[i,j] = s
                mat[j,i] = s
                count += 1
                
    # 归一化
    for i in range(n): mat[i,i] = mat[i,:].max()
    if mat.max() > mat.min():
        mat = (mat - mat.min()) / (mat.max() - mat.min())
        
    af = AffinityPropagation(damping=0.5, random_state=42).fit(mat)
    pred = af.labels_
    
    size = max(pred.max(), true_labels.max()) + 1
    cost = np.zeros((size, size))
    for t, p in zip(true_labels, pred): cost[t, p] -= 1
    r, c = linear_sum_assignment(cost)
    acc = -cost[r, c].sum() / n
    ari = adjusted_rand_score(true_labels, pred)
    
    return acc, ari

def main():
    print("🏆 RFAM Ground Truth 最终对比")
    names, true_labels, n_classes = parse_labels_from_fasta(FASTA_FILE)
    print(f"   - 样本: {len(names)}, 家族: {n_classes}")
    
    print(f"{'Method':<25} | {'Acc':<8} | {'ARI':<8}")
    print("-" * 45)
    
    scores = []
    methods = []
    
    for method, path in DATASETS.items():
        acc, ari = load_matrix_and_eval(method, path, names, true_labels)
        print(f"{method:<25} | {acc:.2%}   | {ari:.4f}")
        scores.append(acc)
        methods.append(method)
        
    # Plot
    plt.figure(figsize=(8, 5))
    bars = plt.bar(methods, scores, color=['#d62728', '#1f77b4', '#2ca02c'])
    plt.title("Algorithm Performance on RFAM Seed (Ground Truth)")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1.1)
    for b in bars:
        plt.text(b.get_x()+b.get_width()/2, b.get_height(), f"{b.get_height():.1%}", ha='center', va='bottom')
    plt.savefig("final_truth_chart.png")
    print("\n📊 图表已保存: final_truth_chart.png")

if __name__ == "__main__":
    main()