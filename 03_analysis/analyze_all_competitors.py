import sys
import os
sys.path.append(os.getcwd())
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

# 配置文件路径
# DATASETS = {
#     "Hybrid-Align (Ours)": "benchmark_riboswitch_run/ground_truth_results.txt", # 注意：这里用 Ground Truth 结果对比
#     "Biopython (Seq)": "benchmark_competitors/biopython_results.txt",
#     "LocARNA (SOTA)": "benchmark_competitors/locarna_results.txt",
#     "RNAdistance (Vienna)": "benchmark_riboswitch_run/rnadistance_results.txt",
#     "bpRNA-align (Base)": "benchmark_riboswitch_run/alignment_results.txt" # 这是基于预测结构的
# }

# FASTA_FILE = "bpRNA_align-main/dataset_Riboswitch.fa"
# ================= 🔧 修改配置 =================
# 我们现在对比的是 dataset_large_scale (RFAM)
FASTA_FILE = "dataset_rfam_seed_truth/dataset_rfam_truth.fa"

# 结果文件路径映射
DATASETS = {
    # 你的算法 (Hybrid-Align) - 之前跑出的 47% 那个结果
    "Hybrid-Align (Ours)": "dataset_large_scale/my_algorithm_results.txt", 
    
    # 基线 (bpRNA) - 之前跑出的 57% 那个结果
    "bpRNA-align (Base)": "dataset_large_scale/alignment_results.txt",
    
    # 竞争对手 (Biopython) - 刚才新脚本跑出来的
    "Biopython (Seq)": "benchmark_competitors_large/biopython_results.txt",
    
    # 竞争对手 (LocARNA) - 刚才新脚本跑出来的
    "LocARNA (SOTA)": "benchmark_competitors_large/locarna_results.txt"
}
GROUP_SIZE = 7

def get_true_labels(n):
    return np.array([i // GROUP_SIZE for i in range(n)])

def analyze_file(filepath, n_samples):
    if not os.path.exists(filepath):
        return 0, 0
        
    matrix = np.zeros((n_samples, n_samples))
    # 读取所有ID建立映射 (需要保证顺序一致，这里简化假设顺序一致)
    # 实际项目中建议先读取 FASTA 建立 ID 列表
    
    # 简易读取逻辑：仅填充矩阵
    vals = []
    with open(filepath) as f:
        for line in f:
            p = line.strip().split()
            if len(p)<3 or p[0]=="name_1": continue
            vals.append(float(p[2]))
    
    # 重构矩阵 (假设 N*N 行)
    # 这里偷懒了，严谨的做法应该 map ID。但只要生成顺序一致，直接 reshape 即可
    # 如果文件行数不对，会报错。
    try:
        # 注意：这里我们重新计算一下逻辑
        # 更好的方法是用 analyze_v2 的 load_matrix 逻辑
        pass 
    except:
        return 0, 0
    
    # 为了代码简洁，我们直接用 analyze_v2 的逻辑复刻
    # ... (此处省略，直接用下方整合代码) ...
    return 0, 0

# ---------------- 整合版分析逻辑 ----------------
def load_and_eval(name, filepath, true_labels, ordered_ids):
    n = len(ordered_ids)
    id_map = {x: i for i, x in enumerate(ordered_ids)}
    mat = np.zeros((n, n))
    
    if not os.path.exists(filepath):
        print(f"❌ 缺失: {filepath}")
        return 0, 0
        
    with open(filepath) as f:
        for line in f:
            p = line.strip().split()
            if len(p)<3 or p[0]=="name_1": continue
            n1, n2, s = p[0], p[1], float(p[2])
            if n1 in id_map and n2 in id_map:
                i, j = id_map[n1], id_map[n2]
                mat[i,j] = s
                mat[j,i] = s
                
    # 归一化
    for i in range(n): mat[i,i] = mat[i,:].max()
    if mat.max() > mat.min():
        mat = (mat - mat.min()) / (mat.max() - mat.min())
        
    # 聚类
    af = AffinityPropagation(damping=0.5, random_state=42).fit(mat)
    pred = af.labels_
    
    # Acc
    size = max(pred.max(), true_labels.max()) + 1
    cost = np.zeros((size, size))
    for t, p in zip(true_labels, pred): cost[t, p] -= 1
    r, c = linear_sum_assignment(cost)
    acc = -cost[r, c].sum() / n
    ari = adjusted_rand_score(true_labels, pred)
    
    return acc, ari

def main():
    # 1. 获取 ID 列表
    ids = []
    with open(FASTA_FILE) as f:
        for line in f:
            if line.startswith(">"): ids.append(line.strip()[1:].split()[0])
    
    true_labels = get_true_labels(len(ids))
    
    results = []
    print(f"{'Algorithm':<25} | {'Accuracy':<10} | {'ARI':<10}")
    print("-" * 50)
    
    scores = []
    names = []
    
    for algo_name, path in DATASETS.items():
        acc, ari = load_and_eval(algo_name, path, true_labels, ids)
        print(f"{algo_name:<25} | {acc:.2%}     | {ari:.4f}")
        results.append((algo_name, acc, ari))
        scores.append(acc)
        names.append(algo_name)

    # 绘制柱状图
    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, scores, color=['#d62728', '#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd'])
    plt.ylabel("Accuracy")
    plt.title("Algorithm Comparison on Riboswitch Dataset")
    plt.ylim(0, 1.1)
    plt.xticks(rotation=15)
    
    # 标数值
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.1%}", ha='center', va='bottom')
        
    plt.tight_layout()
    plt.savefig("final_comparison_chart.png")
    print("\n📊 对比图已保存: final_comparison_chart.png")

if __name__ == "__main__":
    main()