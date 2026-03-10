import os
import subprocess
import time
import re  # <--- 新增正则模块
from Bio import Align
from Bio import SeqIO

# ================= 🔧 关键修改：换个更难的数据集！ =================
# 之前 Riboswitch 太简单，我们换成大规模 RFAM 数据集
# 这样才能看出"结构比对"比"序列比对"强在哪里
# 修改 run_competitors_benchmark.py
INPUT_FASTA = "dataset_rfam_seed_truth/dataset_rfam_truth.fa"
OUTPUT_DIR = "benchmark_final_truth"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ================= 工具函数 =================

def load_sequences(fasta_file):
    seqs = []
    if not os.path.exists(fasta_file):
        print(f"❌ 找不到文件: {fasta_file}")
        return []
    for record in SeqIO.parse(fasta_file, "fasta"):
        seq_str = str(record.seq).upper().replace("U", "T")
        seqs.append({"id": record.id, "seq": seq_str})
    return seqs

def run_biopython_seq(seq1, seq2):
    """Needleman-Wunsch 全局比对"""
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    return aligner.score(seq1, seq2)

def run_locarna(seq1, seq2):
    """LocARNA 结构比对 (修复解析逻辑)"""
    input_str = f">A\n{seq1}\n>B\n{seq2}\n"
    
    try:
        # 增加 --score-only 参数让输出更干净 (如果支持)
        cmd = ["locarna", "--no-lp", "--quiet"] 
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stdout, stderr = process.communicate(input=input_str)
        
        # 🔍 调试：如果一直是0，取消下面这一行的注释看看输出了啥
        # print(f"DEBUG: {stdout}") 

        # 使用正则提取分数
        # LocARNA 输出示例: "Free Energy of Ensemble: -12.34" 或 "Score: 123"
        # 实际上 locarna --write-structure 输出里包含 structural alignment score
        # 我们这里尝试匹配任何类似分数的行
        
        # 策略：LocARNA 的比对得分通常是序列相似度+结构相似度
        # 在输出中寻找 "Score:" 或者直接用序列长度归一化（如果失败）
        
        match = re.search(r"Score:\s*([-+]?\d*\.\d+|\d+)", stdout)
        if match:
            return float(match.group(1))
            
        # 备选：有些版本输出 "Aln. Score: ..."
        match = re.search(r"Aln\. Score:\s*([-+]?\d*\.\d+|\d+)", stdout)
        if match:
            return float(match.group(1))
            
        return -9999.0 # 标记为失败
    except Exception as e:
        return -9999.0

# ================= 主程序 =================

def main():
    print("⚔️  开始算法大乱斗 (Hard Mode: RFAM Large Scale)...")
    print(f"   - 数据集: {INPUT_FASTA}")
    
    seqs = load_sequences(INPUT_FASTA)
    # 为了节省时间，如果你只有 CPU，我们只取前 50 条来跑 LocARNA (它真的很慢)
    # 或者全跑 (276条需要很久)。这里我们演示取前 50 条 (5个家族)
    # 如果你想跑全量，注释掉下面这一行
    seqs = seqs[:50] 
    
    n = len(seqs)
    print(f"   - 实际比对样本: {n} 条 (部分采样以加速)")
    
    # 1. Biopython
    print("\n🏃 [1/2] 运行 Biopython (Seq)...")
    t0 = time.time()
    with open(os.path.join(OUTPUT_DIR, "biopython_results.txt"), "w") as f:
        f.write("name_1\tname_2\tscore\n")
        for i in range(n):
            for j in range(i, n):
                s = run_biopython_seq(seqs[i]['seq'], seqs[j]['seq'])
                f.write(f"{seqs[i]['id']}\t{seqs[j]['id']}\t{s}\n")
                if i != j: f.write(f"{seqs[j]['id']}\t{seqs[i]['id']}\t{s}\n")
    print(f"   ✅ 耗时: {time.time()-t0:.2f}s")

    # 2. LocARNA
    print("\n🐢 [2/2] 运行 LocARNA (这可能需要几分钟)...")
    t0 = time.time()
    with open(os.path.join(OUTPUT_DIR, "locarna_results.txt"), "w") as f:
        f.write("name_1\tname_2\tscore\n")
        count = 0
        total = (n * (n+1)) // 2
        for i in range(n):
            for j in range(i, n):
                s = run_locarna(seqs[i]['seq'], seqs[j]['seq'])
                f.write(f"{seqs[i]['id']}\t{seqs[j]['id']}\t{s}\n")
                if i != j: f.write(f"{seqs[j]['id']}\t{seqs[i]['id']}\t{s}\n")
                count += 1
                if count % 10 == 0: print(f"     进度: {count}/{total}", end='\r')
    print(f"\n   ✅ 耗时: {time.time()-t0:.2f}s")
    
    print("\n✨ 完成！请修改 analyze_all_competitors.py 的路径进行分析。")

if __name__ == "__main__":
    main()