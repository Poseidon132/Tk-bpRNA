import os
import time
from src.algo import encode_rna, align_rna_hybrid

# ================= 配置 =================
# 真实数据所在的文件夹 (请确保路径正确)
ST_FILES_DIR = "/home/ge/projects/Tk_RNAAlign/dataset_ground_truth/stFiles"
# ID 列表来源 (保证顺序和之前一致)
ID_SOURCE_FASTA = "bpRNA_align-main/dataset_miRNA.fa"
# 结果保存位置
OUTPUT_FILE = "my_benchmark_run/ground_truth_results.txt"

def get_ordered_ids(fasta_file):
    ids = []
    with open(fasta_file, 'r') as f:
        for line in f:
            if line.startswith(">"):
                # 提取纯ID，例如 bpRNA_RFAM_6123
                ids.append(line.strip()[1:].split()[0])
    return ids

def parse_st_file(filepath):
    """解析 .st 文件获取真实序列和结构"""
    seq = ""
    dot = ""
    try:
        with open(filepath, 'r') as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
            # .st 格式通常是:
            # Line 1: Sequence
            # Line 2: Dot-Bracket
            # Line 3: Structure Array (我们用 encode_rna 重新生成，保证兼容性)
            if len(lines) >= 2:
                seq = lines[0].upper()
                dot = lines[1]
    except Exception as e:
        print(f"Error reading {filepath}: {e}")
    return seq, dot

def main():
    print(f"🚀 开始运行 Ground Truth 实验 ...")
    
    # 1. 确定要跑哪些文件 (按顺序)
    if not os.path.exists(ID_SOURCE_FASTA):
        print(f"❌ 找不到 ID 列表文件: {ID_SOURCE_FASTA}"); return
        
    target_ids = get_ordered_ids(ID_SOURCE_FASTA)
    print(f"   - 目标序列数: {len(target_ids)}")
    
    # 2. 加载数据
    data = []
    missing = []
    for rna_id in target_ids:
        st_path = os.path.join(ST_FILES_DIR, f"{rna_id}.st")
        if os.path.exists(st_path):
            seq, dot = parse_st_file(st_path)
            if seq and dot:
                data.append({'name': rna_id, 'seq': seq, 'dot': dot})
            else:
                print(f"   ⚠️ 文件格式异常: {rna_id}.st")
        else:
            missing.append(rna_id)
            
    if missing:
        print(f"   ❌ 缺少 {len(missing)} 个文件 (例如 {missing[0]})... 请检查解压路径！")
        return

    n = len(data)
    print(f"   - 成功加载 {n} 个真实结构文件")

    # 3. 预处理
    print("   - 正在编码结构...")
    tokens_cache = [encode_rna(d['dot']) for d in data]
    
    # 4. 全对比计算
    print(f"   - 开始 {n}x{n} 计算...")
    t0 = time.time()
    
    with open(OUTPUT_FILE, 'w') as f:
        f.write("name_1\tname_2\tscore\n")
        count = 0
        total = (n * (n + 1)) // 2
        
        for i in range(n):
            for j in range(i, n):
                score, _, _ = align_rna_hybrid(
                    tokens_cache[i], tokens_cache[j], 
                    data[i]['seq'], data[j]['seq']
                )
                f.write(f"{data[i]['name']}\t{data[j]['name']}\t{score:.4f}\n")
                if i != j:
                    f.write(f"{data[j]['name']}\t{data[i]['name']}\t{score:.4f}\n")
                
                count += 1
                if count % 100 == 0:
                    print(f"     进度: {count}/{total}", end='\r')

    print(f"\n✅ 计算完成！耗时: {time.time()-t0:.2f}s")
    print(f"📄 结果保存至: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()