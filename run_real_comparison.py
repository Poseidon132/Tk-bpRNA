import time
import numpy as np
import matplotlib.pyplot as plt
import subprocess
import os
from Bio import Align
from src.algo import encode_rna, align_rna_hybrid

# ================= 配置 =================
# 这里定义我们要测试的序列长度
LENGTHS = [50, 100, 150, 200, 300]  # LocARNA 跑不动太长的，所以我们测短一点看趋势
OUTPUT_FILE = "results/real_comparison_plot.png"

# ================= 算法封装 =================

# 1. Hybrid-Align (你的算法)
def run_hybrid(seq, dot):
    t0 = time.time()
    tokens = encode_rna(dot)
    score, _, _ = align_rna_hybrid(tokens, tokens, seq, seq)
    return time.time() - t0, score

# 2. Seq-Only (Biopython Global)
def run_seq_only(seq):
    t0 = time.time()
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.score(seq, seq) # Self alignment
    return time.time() - t0

# 3. LocARNA (真实调用外部工具)
def run_locarna(seq):
    # 将序列写入临时文件
    with open("temp.fa", "w") as f:
        f.write(f">A\n{seq}\n>B\n{seq}\n")
    
    t0 = time.time()
    try:
        # 调用 locarna 命令行，--no-lp 禁止孤立碱基对以加速
        subprocess.run(["locarna", "temp.fa", "--no-lp"], 
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
        dt = time.time() - t0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        dt = None # 超时或未安装
    return dt

# ================= 生成随机 RNA 数据 =================
def generate_rna(length):
    bases = ['A','C','G','U']
    seq = "".join(np.random.choice(bases, length))
    # 模拟一个简单的结构: Stem-Loop-Stem
    stem = length // 4
    dot = "(" * stem + "." * (length - 2*stem) + ")" * stem
    return seq, dot

# ================= 主程序 =================
if __name__ == "__main__":
    print(f"🚀 开始运行真实算法对比 (Lengths: {LENGTHS})...")
    print(f"{'Length':<8} | {'Hybrid(s)':<10} | {'Seq(s)':<10} | {'LocARNA(s)':<10}")
    print("-" * 50)
    
    times_hybrid = []
    times_seq = []
    times_locarna = []
    
    for L in LENGTHS:
        seq, dot = generate_rna(L)
        
        # Run Hybrid
        t_hyb, _ = run_hybrid(seq, dot)
        times_hybrid.append(t_hyb)
        
        # Run Seq
        t_seq = run_seq_only(seq)
        times_seq.append(t_seq)
        
        # Run LocARNA
        t_loc = run_locarna(seq)
        if t_loc is None:
            t_loc = np.nan
            print(f"⚠️ LocARNA 未安装或超时 (L={L})")
        times_locarna.append(t_loc)
        
        print(f"{L:<8} | {t_hyb:.5f}    | {t_seq:.5f}    | {t_loc if t_loc else 'N/A':.5f}")

    # ================= 绘图 =================
    plt.figure(figsize=(10, 6))
    plt.plot(LENGTHS, times_hybrid, 'o-', label='Hybrid-Align (Yours)', color='#1f77b4', linewidth=2)
    plt.plot(LENGTHS, times_seq, 'x--', label='Seq-Only (Baseline)', color='gray')
    
    # 过滤掉 LocARNA 失败的点
    valid_loc = [(l, t) for l, t in zip(LENGTHS, times_locarna) if not np.isnan(t)]
    if valid_loc:
        lx, ly = zip(*valid_loc)
        plt.plot(lx, ly, 's-', label='LocARNA (Gold Standard)', color='#d62728')
    
    plt.yscale('log') # 使用对数坐标，因为 LocARNA 会比你慢几个数量级
    plt.xlabel('Sequence Length (nt)')
    plt.ylabel('Runtime (seconds) - Log Scale')
    plt.title('Performance Benchmark: Hybrid vs Seq vs LocARNA')
    plt.legend()
    plt.grid(True, which="both", ls="-", alpha=0.2)
    
    os.makedirs("results", exist_ok=True)
    plt.savefig(OUTPUT_FILE)
    print(f"\n✅ 对比图已生成: {OUTPUT_FILE}")
    print("👉 注意：Y轴是对数坐标。如果在图上 Hybrid 远低于 LocARNA，说明你的速度优势是指数级的！")