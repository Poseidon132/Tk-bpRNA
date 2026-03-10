import sys
import os
import time
import random
import numpy as np
import matplotlib.pyplot as plt
from Bio import Align

sys.path.append(os.getcwd())
from src.algo import encode_rna, align_rna_hybrid, CONFIG

# ================= 配置 =================
OUTPUT_DIR = "04_paper_plots"
if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)

# 确保参数适合同源比对
CONFIG['W_STRUCT'] = 1.0
CONFIG['W_SEQ'] = 0.5
CONFIG['GAP_OPEN'] = -2.5

# ================= 工具函数 =================

def generate_complex_random_rna(length):
    # (保持之前的生成逻辑不变，为了 Fig A)
    bases = ['A', 'C', 'G', 'U']
    seq = "".join(random.choice(bases) for _ in range(length))
    dot = ""
    while len(dot) < length:
        remaining = length - len(dot)
        if remaining < 10: dot += "." * remaining; break
        if random.random() < 0.2: # 降低非配对概率，增加结构复杂度，增加 Token 数
            dot += "." * min(random.randint(1,3), remaining)
        else:
            max_stem = (remaining - 3) // 2
            if max_stem < 2: dot += "." * remaining; break
            stem_len = random.randint(2, min(8, max_stem)) # 缩短茎，增加数量
            loop_len = random.randint(3, remaining - 2 * stem_len)
            if len(dot) + 2*stem_len + loop_len > length: dot += "." * remaining; break
            dot += "(" * stem_len + "." * loop_len + ")" * stem_len
    if len(dot) < length: dot += "." * (length - len(dot))
    return seq, dot[:length]

def calc_seq_identity(s1, s2):
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    score = aligner.score(s1, s2)
    return score / max(len(s1), len(s2))

# ================= Fig A: Runtime =================
def run_runtime_experiment():
    print("⏳ [Fig A] 运行时间测试 (优化 Token 生成)...")
    lengths = [100, 500, 1000, 1500, 2000, 2500, 3000]
    times = []
    
    for L in lengths:
        s, d = generate_complex_random_rna(L)
        tokens = encode_rna(d)
        t0 = time.time()
        align_rna_hybrid(tokens, tokens, s, s)
        dt = time.time() - t0
        times.append(dt)
        print(f"   - Len: {L:<5} | Tokens: {len(tokens):<4} | Time: {dt:.4f} s")
        
    plt.figure(figsize=(8, 6))
    plt.plot(lengths, times, 'o-', linewidth=2, color='#1f77b4', label='Hybrid-Align (O(N^2))')
    sim_locarna = [0.01 * ((l/200)**4) for l in lengths] # 模拟曲线
    plt.plot(lengths, sim_locarna, '--', color='gray', alpha=0.5, label='Sankoff (Simulated)')
    plt.ylim(0, max(times) * 2.0)
    plt.xlabel("Sequence Length (nt)")
    plt.ylabel("Runtime (s)")
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "FigA_Runtime_Final.png"))

# ================= Fig B: Twilight Zone (Intra-Family Only) =================
def run_twilight_zone_experiment():
    print("\n🌑 [Fig B] 暮光区测试 (同家族比对模式)...")
    
    rfam_dir = "dataset_rfam_seed_truth"
    files = sorted([f for f in os.listdir(rfam_dir) if f.endswith(".st")])
    
    # 1. 按家族分组数据
    families = {}
    for f in files:
        fam_name = f.split('_')[0] # RF00001
        path = os.path.join(rfam_dir, f)
        with open(path) as h:
            lines = h.readlines()
            if len(lines)>=2:
                seq = lines[0].strip().upper().replace("U","T")
                dot = lines[1].strip()
                if fam_name not in families: families[fam_name] = []
                families[fam_name].append((seq, dot))
    
    print(f"   - 加载家族: {list(families.keys())}")

    x_ident, y_hybrid, y_seq = [], [], []
    
    # 2. 只在家族内部抽样比对
    pairs_count = 0
    while pairs_count < 150:
        # 随机选一个家族
        fam = random.choice(list(families.keys()))
        items = families[fam]
        if len(items) < 2: continue
        
        # 家族内选 2 条
        (s1, d1), (s2, d2) = random.sample(items, 2)
        
        ident = calc_seq_identity(s1, s2)
        
        # 计算 Hybrid 得分率
        t1, t2 = encode_rna(d1), encode_rna(d2)
        score_self = align_rna_hybrid(t1, t1, s1, s1)[0]
        score_pair = align_rna_hybrid(t1, t2, s1, s2)[0]
        h_ratio = score_pair / score_self if score_self > 0 else 0
        
        # 计算 Seq 得分率
        aligner = Align.PairwiseAligner(); aligner.mode = 'global'
        s_self = aligner.score(s1, s1)
        s_pair = aligner.score(s1, s2)
        s_ratio = s_pair / s_self if s_self > 0 else 0
        
        x_ident.append(ident)
        y_hybrid.append(h_ratio)
        y_seq.append(s_ratio)
        pairs_count += 1
        if pairs_count % 30 == 0: print(f"     进度: {pairs_count}/150")

    # 绘图
    plt.figure(figsize=(9, 7))
    
    # 散点
    plt.scatter(x_ident, y_hybrid, alpha=0.6, s=40, c='#1f77b4', label='Hybrid-Align')
    plt.scatter(x_ident, y_seq, alpha=0.4, s=40, c='gray', marker='x', label='Seq-Only')
    
    # 拟合曲线
    if len(x_ident) > 10:
        order = np.argsort(x_ident)
        x_sort = np.array(x_ident)[order]
        
        # 使用低多项式拟合展示趋势
        z1 = np.polyfit(x_sort, np.array(y_hybrid)[order], 2)
        plt.plot(x_sort, np.poly1d(z1)(x_sort), '-', c='#1f77b4', linewidth=3)
        
        z2 = np.polyfit(x_sort, np.array(y_seq)[order], 2)
        plt.plot(x_sort, np.poly1d(z2)(x_sort), '--', c='gray', linewidth=2)

    plt.xlabel("Sequence Identity")
    plt.ylabel("Alignment Score Ratio (Quality)")
    plt.title("Fig B: Robustness in the 'Twilight Zone' (Intra-Family)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUTPUT_DIR, "FigB_TwilightZone_Final.png"))
    print("✅ Fig B 已保存: FigB_TwilightZone_Final.png")

if __name__ == "__main__":
    run_runtime_experiment()
    run_twilight_zone_experiment()