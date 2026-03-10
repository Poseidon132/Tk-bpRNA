import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score, accuracy_score
from scipy.optimize import linear_sum_assignment

# ================= 配置 =================
# 输入文件路径 (确保和您生成的文件名一致)
ALIGNMENT_RESULTS_FILE = "my_benchmark_run/alignment_results.txt"
DATASET_FILE = "bpRNA_align-main/dataset_miRNA.fa"

# 论文设定：miRNA 数据集有 8 个家族，每个家族 7 条序列
GROUP_SIZE = 7 

def parse_fasta_order(fasta_path):
    """读取 FASTA 获取序列的标准顺序，用于生成真实标签"""
    names = []
    with open(fasta_path, 'r') as f:
        for line in f:
            if line.startswith(">"):
                # 获取净名称，如 bpRNA_RFAM_6123
                clean_name = line.strip()[1:].split()[0]
                names.append(clean_name)
    return names

def load_scores_to_matrix(result_file, ordered_names):
    """将两两得分文件转换为对称矩阵"""
    n = len(ordered_names)
    name_to_idx = {name: i for i, name in enumerate(ordered_names)}
    matrix = np.zeros((n, n))
    
    # 填充矩阵
    with open(result_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            # 跳过标题行或格式错误的行
            if len(parts) < 3 or parts[0] == "name_1":
                continue
                
            n1, n2, score = parts[0], parts[1], float(parts[2])
            
            # 确保名字在我们的列表中（处理可能的名字不匹配）
            if n1 in name_to_idx and n2 in name_to_idx:
                i, j = name_to_idx[n1], name_to_idx[n2]
                matrix[i, j] = score
                matrix[j, i] = score # 对称矩阵
            
            # 对角线自己比自己通常是最高分，如果没有数据，后续设为最大值
            
    # 处理对角线：设为该行的最大值 (Affinity Propagation 的偏好参数)
    np.fill_diagonal(matrix, matrix.max())
    
    return matrix

def calculate_accuracy(true_labels, pred_labels):
    """
    使用匈牙利算法计算聚类准确率 (Best Mapping Accuracy)
    因为聚类ID (0,1,2) 和真实标签 (0,1,2) 不一定对应，需要找到最佳匹配。
    """
    size = max(pred_labels.max(), true_labels.max()) + 1
    cost_matrix = np.zeros((size, size))
    
    for t, p in zip(true_labels, pred_labels):
        cost_matrix[t, p] -= 1 # 负数是为了用 linear_sum_assignment 求最小成本
        
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # 计算匹配对的数量
    correct_count = -cost_matrix[row_ind, col_ind].sum()
    return correct_count / len(true_labels)

def main():
    print(f"📊 开始分析实验结果...")
    
    # 1. 获取序列列表和真实标签
    if not os.path.exists(DATASET_FILE):
        print(f"❌ 找不到数据集文件: {DATASET_FILE}")
        return
        
    names = parse_fasta_order(DATASET_FILE)
    n_samples = len(names)
    print(f"   - 序列总数: {n_samples}")
    
    # 生成真实标签: [0,0,0,0,0,0,0, 1,1,1,1,1,1,1, ...]
    true_labels = np.array([i // GROUP_SIZE for i in range(n_samples)])
    n_families = len(set(true_labels))
    print(f"   - 推测家族数: {n_families} (基于每组 {GROUP_SIZE} 个)")

    # 2. 构建相似度矩阵
    if not os.path.exists(ALIGNMENT_RESULTS_FILE):
        print(f"❌ 找不到结果文件: {ALIGNMENT_RESULTS_FILE}，请先运行 pipeline。")
        return
        
    similarity_matrix = load_scores_to_matrix(ALIGNMENT_RESULTS_FILE, names)
    print("   - 相似度矩阵构建完成")

    # 3. 运行聚类 (Affinity Propagation)
    # damping=0.9 是为了收敛更稳定，preference=None 默认用中位数
    print("   - 正在进行 Affinity Propagation 聚类...")
    af = AffinityPropagation(damping=0.9, random_state=42).fit(similarity_matrix)
    labels_pred = af.labels_
    n_clusters_ = len(set(labels_pred))
    
    print(f"   - 聚类完成，发现聚类数: {n_clusters_}")

    # 4. 计算评估指标
    acc = calculate_accuracy(true_labels, labels_pred)
    ari = adjusted_rand_score(true_labels, labels_pred)
    
    print("\n" + "="*40)
    print(f"🏆 最终复现结果 (miRNA Dataset)")
    print(f"{'='*40}")
    print(f"   ✅ Accuracy (准确率): {acc:.2%}")
    print(f"   ✅ ARI (调整兰德指数): {ari:.4f}")
    print(f"{'='*40}")
    
    # 5. 绘制热图
    plt.figure(figsize=(10, 8))
    plt.imshow(similarity_matrix, cmap='viridis')
    plt.colorbar(label='Similarity Score')
    plt.title(f'Similarity Matrix (Acc: {acc:.2f})')
    plt.xlabel('Sequence Index')
    plt.ylabel('Sequence Index')
    plt.savefig('my_benchmark_run/final_heatmap.png')
    print(f"\n🖼️ 热图已保存至: my_benchmark_run/final_heatmap.png")

if __name__ == "__main__":
    main()