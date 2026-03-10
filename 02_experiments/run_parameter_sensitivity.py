import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AffinityPropagation
from sklearn.metrics import adjusted_rand_score
from scipy.optimize import linear_sum_assignment

sys.path.append(os.getcwd())
from src.algo import encode_rna, align_rna_hybrid, CONFIG

# ================= 配置 =================
# 使用 Riboswitch 真实数据集 (最能体现结构与序列的平衡)
INPUT_DIR = "dataset_rfam_seed_truth" 
OUTPUT_DIR = "04_paper_plots"
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# 参数搜索范围
W_STRUCT_RANGE = [0.0, 0.5, 1.0, 1.5, 2.0]
GAP_OPEN_RANGE = [-0.5, -1.5, -2.5, -3.5, -5.0]

def load_rfam_data():
    files = sorted([f for f in os.listdir(INPUT_DIR) if f.endswith(".st")])
    # 为了速度，只取前 30 条样本 (涵盖不同家族)
    # 必须包含不同家族才能做聚类评估
    selected_files = files[:30] 
    data = []
    labels = []
    for f in selected_files:
        path = os.path.join(INPUT_DIR, f)
        with open(path) as h:
            lines = h.readlines()
            if len(lines)>=2:
                seq = lines[0].strip().upper().replace("U","T")
                dot = lines[1].strip()
                name = f.split('_')[0] # RF00001
                data.append((seq, dot))
                labels.append(name)
    
    # 将标签转换为数字
    unique_labels = sorted(list(set(labels)))
    label_map = {l: i for i, l in enumerate(unique_labels)}
    numeric_labels = np.array([label_map[l] for l in labels])
    
    print(f"   - 加载样本: {len(data)} 条, 家族数: {len(unique_labels)}")
    return data, numeric_labels

def evaluate_params(data, true_labels, w_struct, gap_open):
    """在指定参数下运行全对比并计算 ARI"""
    # 临时修改全局配置
    CONFIG['W_STRUCT'] = w_struct
    CONFIG['W_SEQ'] = 0.5 # 固定序列权重
    CONFIG['GAP_OPEN'] = gap_open
    CONFIG['GAP_EXTEND'] = -0.5 # 固定延伸罚分
    
    n = len(data)
    matrix = np.zeros((n, n))
    
    # 预编码
    tokens_list = [encode_rna(d[1]) for d in data]
    seqs = [d[0] for d in data]
    
    # 计算矩阵 (上三角)
    for i in range(n):
        for j in range(i, n):
            # 自比对
            if i == j:
                s, _, _ = align_rna_hybrid(tokens_list[i], tokens_list[i], seqs[i], seqs[i])
                matrix[i, j] = s
            else:
                s, _, _ = align_rna_hybrid(tokens_list[i], tokens_list[j], seqs[i], seqs[j])
                matrix[i, j] = s
                matrix[j, i] = s
    
    # 归一化
    for i in range(n): matrix[i,i] = matrix[i,:].max()
    if matrix.max() > matrix.min():
        matrix = (matrix - matrix.min()) / (matrix.max() - matrix.min())
        
    # 聚类评估 (Affinity Propagation)
    try:
        af = AffinityPropagation(damping=0.5, random_state=42).fit(matrix)
        ari = adjusted_rand_score(true_labels, af.labels_)
        return ari
    except:
        return 0.0

def main():
    print("🔬 开始参数敏感性分析 (Parameter Sensitivity Grid Search)...")
    data, labels = load_rfam_data()
    
    results = np.zeros((len(GAP_OPEN_RANGE), len(W_STRUCT_RANGE)))
    
    print(f"\n   正在扫描 {len(GAP_OPEN_RANGE) * len(W_STRUCT_RANGE)} 组参数组合...")
    
    for i, gap in enumerate(GAP_OPEN_RANGE):
        for j, w in enumerate(W_STRUCT_RANGE):
            print(f"   - Testing: Gap={gap}, W_struct={w} ...", end="", flush=True)
            ari = evaluate_params(data, labels, w, gap)
            results[i, j] = ari
            print(f" ARI={ari:.4f}")
            
    # 绘制热图
    plt.figure(figsize=(8, 6))
    sns.heatmap(results, annot=True, fmt=".2f", cmap="viridis",
                xticklabels=W_STRUCT_RANGE, yticklabels=GAP_OPEN_RANGE)
    plt.xlabel("Structure Weight (W_STRUCT)")
    plt.ylabel("Gap Open Penalty")
    plt.title("Fig C: Parameter Sensitivity Analysis (ARI Score)")
    
    save_path = os.path.join(OUTPUT_DIR, "FigC_ParameterSensitivity.png")
    plt.savefig(save_path)
    print(f"\n✅ 参数热图已保存: {save_path}")
    print("   (颜色越亮代表效果越好，验证我们的参数是否在'高亮区')")

if __name__ == "__main__":
    main()