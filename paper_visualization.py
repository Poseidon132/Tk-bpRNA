import matplotlib
matplotlib.use('Agg') # 解决 WSL 无弹窗问题

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import AffinityPropagation
from scipy.optimize import linear_sum_assignment

# ================= 🔧 配置区域 =================
# 建议使用您跑出的真实结构结果 (87.5% 那个)
# 请确认文件名是否正确，可能是 ground_truth_results.txt 或 my_algorithm_results.txt
INPUT_FILE = "my_benchmark_run/ground_truth_results.txt" 
DATASET_FILE = "bpRNA_align-main/dataset_miRNA.fa"
OUTPUT_DIR = "paper_figures"
GROUP_SIZE = 7

# 绘图风格设置
sns.set_context("paper", font_scale=1.2)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ================= 🛠️ 数据处理函数 =================
def parse_families(fasta_path):
    """从 FASTA 中解析家族名称"""
    names = []
    families = []
    with open(fasta_path, 'r') as f:
        for line in f:
            if line.startswith(">"):
                # 假设 >bpRNA_RFAM_6123，我们取 6123 作为 ID，RFAM 作为家族前缀
                full_name = line.strip()[1:].split()[0]
                names.append(full_name)
                # 简单逻辑：按每7个一组分配家族ID (Family_1 ~ Family_8)
                fam_id = len(names) // GROUP_SIZE + (1 if len(names) % GROUP_SIZE != 0 else 0)
                families.append(f"Fam_{fam_id}") # 这里可以手动替换为真实家族名(如 Let-7)
    return names, families

def load_matrix(result_file, ordered_names):
    n = len(ordered_names)
    name_to_idx = {name: i for i, name in enumerate(ordered_names)}
    matrix = np.zeros((n, n))
    
    # 读取数据
    if not os.path.exists(result_file):
        # 尝试备用文件名
        alt_file = "my_benchmark_run/my_algorithm_results.txt"
        if os.path.exists(alt_file):
            print(f"⚠️ 未找到 {result_file}，使用 {alt_file} 代替")
            result_file = alt_file
        else:
            raise FileNotFoundError(f"找不到结果文件: {result_file}")

    with open(result_file, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 3 or parts[0] == "name_1": continue
            n1, n2, score = parts[0], parts[1], float(parts[2])
            if n1 in name_to_idx and n2 in name_to_idx:
                i, j = name_to_idx[n1], name_to_idx[n2]
                matrix[i, j] = score
                matrix[j, i] = score

    # 填充对角线 & 归一化
    for i in range(n):
        matrix[i, i] = matrix[i, :].max()
    
    min_v, max_v = matrix.min(), matrix.max()
    if max_v - min_v > 0:
        matrix = (matrix - min_v) / (max_v - min_v)
        
    return matrix

def match_labels(true_labels, pred_labels):
    """标签对齐"""
    size = max(pred_labels.max(), true_labels.max()) + 1
    cost = np.zeros((size, size))
    for t, p in zip(true_labels, pred_labels):
        cost[t, p] -= 1
    r, c = linear_sum_assignment(cost)
    mapping = {c_idx: r_idx for r_idx, c_idx in zip(r, c)}
    # 将没有匹配到的预测簇映射到未使用的新ID
    aligned = [mapping.get(p, p + 100) for p in pred_labels]
    return np.array(aligned)

# ================= 🎨 绘图函数 =================
def plot_clustermap(matrix, families, save_path):
    """绘制带聚类树的高级热图"""
    print("   🎨 正在绘制 ClusterMap...")
    
    # 构造 DataFrame 以获得更好的标签支持
    df = pd.DataFrame(matrix, index=families, columns=families)
    
    # 侧边颜色条 (区分家族)
    unique_fams = sorted(list(set(families)))
    lut = dict(zip(unique_fams, sns.color_palette("husl", len(unique_fams))))
    row_colors = pd.Series(families).map(lut)
    
    # 绘图
    g = sns.clustermap(df, 
                       cmap="viridis", 
                       row_cluster=True, col_cluster=True, # 显示聚类树
                       row_colors=row_colors, # 显示真实家族颜色条
                       linewidths=0, 
                       xticklabels=False, yticklabels=False, # 隐藏具体名字，太密了
                       figsize=(10, 10),
                       dendrogram_ratio=(.15, .15),
                       cbar_pos=(.02, .32, .03, .2))
    
    g.ax_heatmap.set_title("Hierarchical Clustering of RNA Families", pad=20, fontsize=16)
    
    # 添加图例
    for label, color in lut.items():
        g.ax_col_dendrogram.bar(0, 0, color=color, label=label, linewidth=0)
    g.ax_col_dendrogram.legend(loc="center", ncol=4, bbox_to_anchor=(0.5, 1.25), frameon=False)
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_confusion_matrix_pro(true, pred, save_path):
    """绘制出版级混淆矩阵"""
    print("   🎨 正在绘制 Confusion Matrix...")
    from sklearn.metrics import confusion_matrix
    
    # 计算混淆矩阵
    cm = confusion_matrix(true, pred)
    # 归一化为百分比
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(9, 8))
    ax = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                     square=True, linewidths=1, linecolor='black', clip_on=False,
                     cbar_kws={'label': 'Count'})
    
    # 轴标签
    ax.set_xlabel('Predicted Cluster', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Family', fontsize=14, fontweight='bold')
    ax.set_title('Confusion Matrix: Family Classification', fontsize=16, pad=20)
    
    # 调整刻度标签
    labels = [f"Fam {i+1}" for i in range(cm.shape[0])]
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels, rotation=0)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# ================= 🚀 主程序 =================
def main():
    print("🚀 开始生成出版级图表...")
    
    # 1. 准备数据
    names, family_names = parse_families(DATASET_FILE)
    true_labels = np.array([int(f.split('_')[1])-1 for f in family_names]) # 0-7
    
    # 2. 加载矩阵
    matrix = load_matrix(INPUT_FILE, names)
    
    # 3. 聚类 & 标签对齐
    af = AffinityPropagation(damping=0.5, random_state=42).fit(matrix)
    pred_labels = af.labels_
    aligned_pred = match_labels(true_labels, pred_labels)
    
    # 4. 生成图表
    # 图 1: ClusterMap (带树)
    plot_clustermap(matrix, family_names, os.path.join(OUTPUT_DIR, "Fig1_ClusterMap_Tree.png"))
    
    # 图 2: Confusion Matrix (Pro版)
    plot_confusion_matrix_pro(true_labels, aligned_pred, os.path.join(OUTPUT_DIR, "Fig2_Confusion_Matrix_Pro.png"))
    
    print("\n✅ 美化完成！请查看 paper_figures/ 文件夹：")
    print("   1. Fig1_ClusterMap_Tree.png (展示层次结构，非常高大上)")
    print("   2. Fig2_Confusion_Matrix_Pro.png (一眼看出哪两个家族合并了)")

if __name__ == "__main__":
    main()