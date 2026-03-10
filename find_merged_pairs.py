import numpy as np
from sklearn.cluster import AffinityPropagation
import os

# ================= 配置 =================
# 必须指向那个跑出 87.5% 结果的文件
RESULTS_FILE = "my_benchmark_run/ground_truth_results.txt" 
FASTA_FILE = "bpRNA_align-main/dataset_miRNA.fa"
GROUP_SIZE = 7

def get_data_info(fasta_path):
    names = []
    ids_by_family = {}
    with open(fasta_path, 'r') as f:
        for line in f:
            if line.startswith(">"):
                name = line.strip()[1:].split()[0]
                names.append(name)
                
    # 按每 7 个一组归类家族
    for idx, name in enumerate(names):
        fam_id = idx // GROUP_SIZE + 1
        if fam_id not in ids_by_family: ids_by_family[fam_id] = []
        ids_by_family[fam_id].append(name)
        
    return names, ids_by_family

def load_matrix(result_file, ordered_names):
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
                
    # 归一化
    for i in range(n): matrix[i, i] = matrix[i, :].max()
    min_v, max_v = matrix.min(), matrix.max()
    if max_v - min_v > 0: matrix = (matrix - min_v) / (max_v - min_v)
    return matrix

def main():
    print("🕵️ 正在侦探：寻找被合并的家族...")
    names, ids_by_fam = get_data_info(FASTA_FILE)
    matrix = load_matrix(RESULTS_FILE, names)
    if matrix is None: return
    
    # 聚类
    af = AffinityPropagation(damping=0.5, random_state=42).fit(matrix)
    labels = af.labels_
    
    # 映射 Cluster -> Families
    cluster_map = {}
    for i, cluster_id in enumerate(labels):
        fam_id = i // GROUP_SIZE + 1
        if cluster_id not in cluster_map: cluster_map[cluster_id] = set()
        cluster_map[cluster_id].add(fam_id)
        
    # 查找合并项
    found_merge = False
    for cid, fams in cluster_map.items():
        if len(fams) > 1:
            found_merge = True
            fams = sorted(list(fams))
            print(f"\n🚨 发现合并！聚类簇 #{cid} 同时包含了以下家族：")
            print(f"   👉 Family {fams[0]} 和 Family {fams[1]}")
            
            # 挑选代表序列 (取每个家族的第1个)
            id1 = ids_by_fam[fams[0]][0]
            id2 = ids_by_fam[fams[1]][0]
            
            print(f"\n💡 建议下一步操作 (Case Study):")
            print(f"   请运行 main.py 生成这两个家族的对比图：")
            print(f"   ID_1 = \"{id1}\"")
            print(f"   ID_2 = \"{id2}\"")
            
    if not found_merge:
        print("🎉 奇怪，没有发现合并？请检查是否使用了正确的结果文件。")

if __name__ == "__main__":
    main()