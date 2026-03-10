import sys
import os

# 1. 【关键修复】将根目录加入路径，解决 src 找不到的问题
sys.path.append(os.getcwd())

import time
from src.algo import encode_rna, align_rna_hybrid

# ================= 🔧 配置区域 =================
# 真实数据所在的文件夹 (大文件夹)
ST_FILES_DIR = "dataset_ground_truth/stFiles"

# 【关键修改】这里必须是 Riboswitch 的 FASTA，不能是 miRNA 的！
ID_SOURCE_FASTA = "bpRNA_align-main/dataset_Riboswitch.fa"

# 输出结果
OUTPUT_FILE = "benchmark_riboswitch_run/ground_truth_results.txt"

def get_ordered_ids(fasta_file):
    ids = []
    if not os.path.exists(fasta_file):
        print(f"❌ 找不到 FASTA 文件: {fasta_file}")
        return []
    with open(fasta_file, 'r') as f:
        for line in f:
            if line.startswith(">"):
                ids.append(line.strip()[1:].split()[0])
    return ids

def parse_st_file(filepath):
    seq, dot = "", ""
    try:
        with open(filepath, 'r') as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
            if len(lines) >= 2:
                seq = lines[0].upper()
                dot = lines[1]
    except: pass
    return seq, dot

def main():
    print(f"🚀 开始 Riboswitch Ground Truth 测试...")
    print(f"   - 结构目录: {ST_FILES_DIR}")
    print(f"   - ID 来源: {ID_SOURCE_FASTA}")

    target_ids = get_ordered_ids(ID_SOURCE_FASTA)
    if not target_ids: return

    data = []
    missing_count = 0
    
    # 加载数据
    for rna_id in target_ids:
        # 尝试直接拼接
        st_path = os.path.join(ST_FILES_DIR, f"{rna_id}.st")
        
        if os.path.exists(st_path):
            seq, dot = parse_st_file(st_path)
            if seq: data.append({'name': rna_id, 'seq': seq, 'dot': dot})
        else:
            missing_count += 1
            # 调试信息：只打印前几个缺失的，避免刷屏
            if missing_count <= 3:
                print(f"   ⚠️ 缺失: {rna_id} (路径: {st_path})")

    if missing_count > 0:
        print(f"   ... 总计缺失 {missing_count} 个文件。请检查 stFiles 目录是否完整。")

    n = len(data)
    print(f"   - 成功加载: {n} 条序列")
    
    if n == 0:
        print("❌ 没有加载到任何数据，终止运行。")
        return

    # 编码 & 计算
    print("   - 正在编码结构...")
    tokens = [encode_rna(d['dot']) for d in data]
    
    print(f"   - 开始 {n}x{n} 计算...")
    with open(OUTPUT_FILE, 'w') as f:
        f.write("name_1\tname_2\tscore\n")
        count = 0
        total = (n * (n + 1)) // 2
        for i in range(n):
            for j in range(i, n):
                score, _, _ = align_rna_hybrid(tokens[i], tokens[j], data[i]['seq'], data[j]['seq'])
                f.write(f"{data[i]['name']}\t{data[j]['name']}\t{score:.4f}\n")
                if i != j:
                    f.write(f"{data[j]['name']}\t{data[i]['name']}\t{score:.4f}\n")
                
                count += 1
                if count % 100 == 0:
                    print(f"     进度: {count}/{total}", end='\r')
    
    print(f"\n✅ 完成！结果已保存至 {OUTPUT_FILE}")

if __name__ == "__main__":
    main()