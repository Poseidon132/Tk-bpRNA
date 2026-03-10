import sys
import os
import time
from Bio import Align
from Bio import SeqIO
from src.algo import encode_rna, align_rna_hybrid, CONFIG

# ================= 配置 =================
INPUT_DIR = "dataset_long_rna"
CONFIG['W_STRUCT'] = 1.0  # 长序列结构极其重要
CONFIG['W_SEQ'] = 0.5     # 序列辅助

def get_seqs(directory):
    seqs = []
    files = sorted([f for f in os.listdir(directory) if f.endswith(".st")])
    for f in files:
        path = os.path.join(directory, f)
        with open(path) as h:
            lines = h.readlines()
            if len(lines) >= 2:
                seqs.append({
                    "name": f.replace(".st", ""),
                    "seq": lines[0].strip().upper().replace("U", "T"),
                    "dot": lines[1].strip()
                })
    return seqs

def run_biopython(s1, s2):
    """纯序列比对基线"""
    aligner = Align.PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -2.0
    aligner.extend_gap_score = -0.5
    return aligner.score(s1, s2)

def main():
    print("🔬 长 RNA (16S/23S) 效果深度对比 (Hybrid vs Sequence)")
    print("="*60)
    
    data = get_seqs(INPUT_DIR)
    # 按家族分组: 16S 和 23S 分开比
    groups = {}
    for d in data:
        fam = d['name'].split('_')[0] # 16S 或 23S
        if fam not in groups: groups[fam] = []
        groups[fam].append(d)
        
    print(f"{'Pair':<30} | {'Len':<10} | {'Method':<12} | {'Time (s)':<8} | {'Score Ratio':<12}")
    print("-" * 80)
    
    for fam, items in groups.items():
        if len(items) < 2: continue
        
        # 只取前两个做一对一对比 (Pairwise)
        A = items[0]
        B = items[1]
        pair_name = f"{A['name']} vs {B['name']}"
        avg_len = (len(A['seq']) + len(B['seq'])) / 2
        
        # --- 1. Hybrid-Align (Ours) ---
        # 先算自比对得分 (作为分母/满分)
        t_A = encode_rna(A['dot'])
        score_self, _, _ = align_rna_hybrid(t_A, t_A, A['seq'], A['seq'])
        
        # 算两两比对
        t_start = time.time()
        t_B = encode_rna(B['dot'])
        score_hybrid, _, _ = align_rna_hybrid(t_A, t_B, A['seq'], B['seq'])
        t_end = time.time()
        
        ratio_hybrid = score_hybrid / score_self
        
        print(f"{pair_name:<30} | {int(avg_len):<10} | {'Hybrid':<12} | {t_end-t_start:<8.2f} | {ratio_hybrid:.2%}")
        
        # --- 2. Biopython (Baseline) ---
        # 序列自比对
        score_seq_self = run_biopython(A['seq'], A['seq'])
        # 序列两两比对
        t_start = time.time()
        score_seq = run_biopython(A['seq'], B['seq'])
        t_end = time.time()
        
        ratio_seq = score_seq / score_seq_self
        
        print(f"{'':<30} | {'':<10} | {'Seq-Only':<12} | {t_end-t_start:<8.2f} | {ratio_seq:.2%}")
        print("-" * 80)

    print("\n📝 结果解读指南:")
    print("1. [Score Ratio]: 如果 Hybrid > Seq-Only，说明结构信息成功帮助了比对。")
    print("2. [Time]: 只要 Hybrid 的时间在可接受范围(如 <60s)，即验证了 Scalability。")
    print("3. [Paper Comparison]: 作者论文指出，在低序列相似度(Seq Identity < 60%)时，")
    print("   纯序列比对的 Ratio 会急剧下降，而 Hybrid 应保持高位。")

if __name__ == "__main__":
    main()