import os
import numpy as np
import pandas as pd
import time
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score, silhouette_score, accuracy_score
from scipy.optimize import linear_sum_assignment
from src.algo import encode_rna, align_rna_hybrid

# ================= 数据解析 =================
def parse_benchmark_file(filepath):
    """
    解析论文格式数据。
    假设格式为:
    >SequenceName_FamilyName  (标签通常在名字里)
    SEQUENCE
    STRUCTURE
    """
    data = []
    if not os.path.exists(filepath):
        print(f"❌ 找不到文件: {filepath}")
        return []
        
    with open(filepath, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]
        
    for i in range(0, len(lines), 3):
        if i+2 < len(lines):
            header = lines[i].replace('>', '')
            # 尝试从标题中提取真实标签(Family)
            # 假设格式如 "RF00162_SAM_1"，则 Family 可能是中间部分
            # 这里简单起见，假设标题本身包含分类信息，或者用户需要根据文件名调整
            # 真实论文数据中，Family通常是 header 的一部分
            family = header.split('_')[0] if '_' in header else header
            
            data.append({
                'name': header,
                'family': family, # 真实标签 (Ground Truth)
                'seq': lines[i+1].upper(),
                'dot': lines[i+2]
            })
    return data

# ================= 辅助指标计算 =================
def map_clusters_to_labels(true_labels, pred_clusters):
    """
    将聚类结果映射到真实标签，以计算 Accuracy。
    使用匈牙利算法 (Hungarian Algorithm) 找到最佳匹配。
    """
    # 将标签转换为数字ID
    unique_true = list(set(true_labels))
    unique_pred = list(set(pred_clusters))
    
    true_id_map = {label: i for i, label in enumerate(unique_true)}
    true_ids = np.array([true_id_map[l] for l in true_labels])
    
    # 构建混淆矩阵 (Cost Matrix)
    # Rows: True Classes, Cols: Predicted Clusters
    n_true = len(unique_true)
    n_pred = len(unique_pred)
    # 确保矩阵够大
    dim = max(n_true, n_pred)
    cost_matrix = np.zeros((dim, dim))
    
    for i in range(len(true_labels)):
        # 统计每个 True Class 和 Predicted Cluster 的重叠数
        # 我们想要最大化重叠，所以 Cost 取负数
        t_idx = true_ids[i]
        p_idx = pred_clusters[i]
        cost_matrix[t_idx, p_idx] -= 1 
        
    # 线性指派问题求解
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # 计算匹配后的准确率
    total_match = -cost_matrix[row_ind, col_ind].sum()
    accuracy = total_match / len(true_labels)
    return accuracy

# ================= 主实验逻辑 =================
def run_paper_benchmark(filename):
    input_path = os.path.join("dataset", filename)
    print(f"\n🧪 正在运行实验: {filename}")
    
    # 1. 加载数据
    data = parse_benchmark_file(input_path)
    if not data: return
    
    n = len(data)
    print(f"   - 加载了 {n} 条序列")
    
    # 2. 计算相似度矩阵
    print("   - 正在计算全对比矩阵 (Hybrid-Align)...")
    sim_matrix = np.zeros((n, n))
    tokens_cache = [encode_rna(d['dot']) for d in data]
    
    # 计时
    t0 = time.time()
    for i in range(n):
        sim_matrix[i, i] = 100.0 # 自相关最大值
        for j in range(i + 1, n):
            score, _, _ = align_rna_hybrid(
                tokens_cache[i], tokens_cache[j], 
                data[i]['seq'], data[j]['seq']
            )
            sim_matrix[i, j] = score
            sim_matrix[j, i] = score
    print(f"   - 矩阵计算耗时: {time.time()-t0:.2f}s")
    
    # 3. 执行聚类 (Affinity Propagation)
    # 论文使用的是 Affinity Propagation，它不需要指定聚类簇的数量
    print("   - 正在执行 Affinity Propagation 聚类...")
    af = AffinityPropagation(affinity='precomputed', damping=0.9).fit(sim_matrix)
    cluster_centers_indices = af.cluster_centers_indices_
    labels = af.labels_
    n_clusters_ = len(cluster_centers_indices)
    
    print(f"   - 发现聚类数: {n_clusters_}")
    
    # 4. 计算指标
    true_families = [d['family'] for d in data]
    
    # Accuracy (通过最佳匹配)
    acc = map_clusters_to_labels(true_families, labels)
    
    # Silhouette Score (轮廓系数，衡量聚类紧密度)
    # 需要距离矩阵，可以用 (Max - Sim) 近似
    try:
        dist_matrix = np.max(sim_matrix) - sim_matrix
        sil = silhouette_score(dist_matrix, labels, metric='precomputed')
    except:
        sil = 0.0 # 如果只有一个簇，无法计算
        
    # ARI (调整兰德指数，衡量与真实标签的一致性)
    ari = adjusted_rand_score(true_families, labels)
    
    print("-" * 40)
    print(f"🏆 实验结果 ({filename})")
    print(f"   - Accuracy (准确率): {acc:.4f}")
    print(f"   - ARI (调整兰德指数): {ari:.4f}")
    print(f"   - Silhouette Score:  {sil:.4f}")
    print("-" * 40)
    
    # 保存结果
    df_res = pd.DataFrame({
        'Sequence': [d['name'] for d in data],
        'True_Family': true_families,
        'Predicted_Cluster': labels
    })
    df_res.to_csv(f"results/{filename}_clusters.csv", index=False)
    print(f"   - 详细聚类结果已保存至 results/{filename}_clusters.csv")

if __name__ == "__main__":
    # 在这里列出你想跑的文件名
    datasets = [
        "riboswitch_data.txt", 
        "microRNA_data.txt",
        "example.dbn" # 测试用
    ]
    
    for ds in datasets:
        if os.path.exists(os.path.join("dataset", ds)):
            run_paper_benchmark(ds)
        else:
            print(f"⚠️ 跳过 {ds} (文件不存在)")