import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import List

# ================= 配置区域 =================
CONFIG = {
    'W_STRUCT': 0.5,        # 结构权重
    'W_SEQ': 1.0,           # 序列权重 (混合评分的核心) 从 0.8 改为 1.5 (大幅提升序列影响力)
    'GAP_OPEN': -3.0,       # 倒置仿射: 开口代价小
    'GAP_EXTEND': -1.0,     # 倒置仿射: 延伸代价大
    'STEM_GAP_FACTOR': 2.0, # 茎部难以插入空位
    'LOOP_GAP_FACTOR': 1.0, # 环部容易插入空位
}

# ================= 结构定义 =================
@dataclass
class Token:
    ch: str
    start: int
    end: int
    @property
    def length(self) -> int: return self.end - self.start + 1
    @property
    def seq_slice(self) -> slice: return slice(self.start, self.end + 1)

class LogOddsMatrix:
    def __init__(self):
        self.matrix = {}
        self.STEMS, self.LOOPS, self.ENDS = {'[', ']'}, {'H', 'I', 'M'}, {'E'}
        all_chars = list(self.STEMS | self.LOOPS | self.ENDS)
        for c1 in all_chars:
            for c2 in all_chars:
                score = -5
                if c1 == c2:
                    if c1 in self.STEMS: score = 10
                    elif c1 in self.LOOPS: score = 6
                    elif c1 in self.ENDS: score = 4
                elif c1 in self.LOOPS and c2 in self.LOOPS: score = -2
                elif c1 in self.ENDS and c2 in self.LOOPS: score = -3
                elif c1 in self.LOOPS and c2 in self.ENDS: score = -3
                elif (c1 in self.STEMS and c2 not in self.STEMS) or (c2 in self.STEMS and c1 not in self.STEMS): score = -12
                self.matrix[(c1, c2)] = score
    def get_score(self, ch1, ch2): return self.matrix.get((ch1, ch2), -5)

LOG_ODDS = LogOddsMatrix()

# ================= 辅助函数 =================
def dot_to_structure_seq(dot: str) -> str:
    n = len(dot)
    out = list(dot)
    for i in range(n):
        if dot[i] in "()": out[i] = "S"
        else: out[i] = "."
    i = 0
    while i < n:
        if out[i] == ".":
            j = i
            while j < n and out[j] == ".": j += 1
            if i > 0 and j < n and dot[i-1] == "(" and dot[j] == ")": label = "H"
            elif (i > 0 and dot[i-1] == "(") and (j < n and dot[j] == "("): label = "I"
            elif (i > 0 and dot[i-1] == ")") and (j < n and dot[j] == ")"): label = "I"
            elif (i > 0 and dot[i-1] == ")") and (j < n and dot[j] == "("): label = "M"
            else: label = "E"
            for k in range(i, j): out[k] = label
            i = j
        else: i += 1
    return "".join(out)

def encode_rna(dotbracket: str) -> List[Token]:
    struct_seq = dot_to_structure_seq(dotbracket)
    tokens = []
    if not struct_seq: return tokens
    start = 0
    def get_real_ch(idx, base_ch): return ("[" if dotbracket[idx] == "(" else "]") if base_ch == "S" else base_ch
    curr_real_ch = get_real_ch(0, struct_seq[0])
    for i in range(1, len(struct_seq)):
        real_ch = get_real_ch(i, struct_seq[i])
        if real_ch != curr_real_ch:
            tokens.append(Token(curr_real_ch, start, i-1))
            curr_real_ch = real_ch
            start = i
    tokens.append(Token(curr_real_ch, start, len(struct_seq)-1))
    return tokens

# ================= 核心算法 =================
def compute_sequence_similarity(seq1, seq2):
    if not seq1 or not seq2: return 0.0
    min_len = min(len(seq1), len(seq2))
    matches = sum(1 for i in range(min_len) if seq1[i] == seq2[i])
    return matches / max(len(seq1), len(seq2))

def get_hybrid_score(t1, t2, raw1, raw2):
    struct_base = LOG_ODDS.get_score(t1.ch, t2.ch)
    len_diff = abs(t1.length - t2.length)
    len_penalty = (2.0 if t1.ch in LOG_ODDS.STEMS else 0.5) * np.log2(len_diff + 1)
    score_struct = struct_base - len_penalty
    seq_sim = compute_sequence_similarity(raw1[t1.seq_slice], raw2[t2.seq_slice])
    score_seq = seq_sim * 6.0
    return (CONFIG['W_STRUCT'] * score_struct) + (CONFIG['W_SEQ'] * score_seq)

def calculate_context_gap_cost(token, is_open):
    base = CONFIG['GAP_OPEN'] if is_open else CONFIG['GAP_EXTEND']
    if token.ch in LOG_ODDS.STEMS: return base * CONFIG['STEM_GAP_FACTOR']
    elif token.ch in LOG_ODDS.LOOPS: return base * CONFIG['LOOP_GAP_FACTOR']
    else: return base

def align_rna_hybrid(tokens1, tokens2, raw1, raw2):
    n, m = len(tokens1), len(tokens2)
    M = np.full((n + 1, m + 1), -np.inf)
    Ix = np.full((n + 1, m + 1), -np.inf)
    Iy = np.full((n + 1, m + 1), -np.inf)
    trace = np.zeros((n + 1, m + 1), dtype=int)
    M[0][0] = 0
    for i in range(1, n + 1):
        cost = calculate_context_gap_cost(tokens1[i-1], True)
        M[i][0] = M[i-1][0] + cost; trace[i][0] = 2
    for j in range(1, m + 1):
        cost = calculate_context_gap_cost(tokens2[j-1], True)
        M[0][j] = M[0][j-1] + cost; trace[0][j] = 3
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            t1, t2 = tokens1[i-1], tokens2[j-1]
            score_match = M[i-1][j-1] + get_hybrid_score(t1, t2, raw1, raw2)
            gap_x = max(M[i-1][j] + calculate_context_gap_cost(t1, True), Ix[i-1][j] + calculate_context_gap_cost(t1, False))
            Ix[i][j] = gap_x
            gap_y = max(M[i][j-1] + calculate_context_gap_cost(t2, True), Iy[i][j-1] + calculate_context_gap_cost(t2, False))
            Iy[i][j] = gap_y
            best = max(score_match, gap_x, gap_y)
            M[i][j] = best
            if best == score_match: trace[i][j] = 1
            elif best == gap_x: trace[i][j] = 2
            else: trace[i][j] = 3
    path = []
    i, j = n, m
    while i > 0 or j > 0:
        op = trace[i][j]
        if op == 1: path.append((i-1, j-1)); i-=1; j-=1
        elif op == 2: path.append((i-1, -1)); i-=1
        elif op == 3: path.append((-1, j-1)); j-=1
        else:
            if i > 0: path.append((i-1, -1)); i-=1
            elif j > 0: path.append((-1, j-1)); j-=1
            else: break
    return M[n][m], list(reversed(path)), M

# ================= 可视化 =================
def plot_results(seq1, seq2, tokens1, tokens2, path, matrix, save_dir, filename_prefix="result"):
    if not os.path.exists(save_dir): os.makedirs(save_dir)
    full_prefix = os.path.join(save_dir, filename_prefix)
    
    # 1. Heatmap
    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, cmap='viridis', interpolation='nearest', aspect='auto')
    plt.colorbar(label='Hybrid Score')
    plt.plot([p[1]+1 for p in path], [p[0]+1 for p in path], 'r-', linewidth=2, alpha=0.8)
    plt.title(f"Score: {matrix[-1][-1]:.1f}")
    plt.tight_layout(); plt.savefig(f"{full_prefix}_heatmap.png"); plt.close()
    
    # 2. Topology
    fig, ax = plt.subplots(figsize=(12, 5))
    x_pos = 0
    for idx1, idx2 in path:
        t1 = tokens1[idx1] if idx1 != -1 else None
        t2 = tokens2[idx2] if idx2 != -1 else None
        if t1:
            col = '#1f77b4' if t1.ch in ['[',']'] else '#ff7f0e'
            ax.scatter(x_pos, 2, c=col, s=100, zorder=10, edgecolors='black')
            ax.text(x_pos, 2.3, f"{t1.ch}", ha='center', fontsize=8, fontweight='bold')
        if t2:
            col = '#1f77b4' if t2.ch in ['[',']'] else '#ff7f0e'
            ax.scatter(x_pos, 1, c=col, s=100, zorder=10, edgecolors='black')
            ax.text(x_pos, 0.7, f"{t2.ch}", ha='center', fontsize=8, fontweight='bold')
        if t1 and t2:
            s1_sub = seq1[t1.seq_slice]; s2_sub = seq2[t2.seq_slice]
            sim = compute_sequence_similarity(s1_sub, s2_sub)
            is_match = (t1.ch == t2.ch)
            if is_match and sim > 0.8: style, color = ('-', 'green') 
            elif is_match: style, color = ('--', 'orange') 
            else: style, color = (':', 'red') 
            ax.plot([x_pos, x_pos], [1, 2], linestyle=style, color=color, alpha=0.6)
        x_pos += 1
    ax.set_ylim(0, 3); ax.axis('off')
    plt.tight_layout(); plt.savefig(f"{full_prefix}_topology.png"); plt.close()
    print(f"✅ Generated plots in {save_dir}")