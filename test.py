import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple

# ==============================================================================
# 1. 基础类与配置
# ==============================================================================
CONFIG = {
    'W_STRUCT': 1.0, 
    'W_SEQ': 0.8,
    'GAP_OPEN': -1.5,
    'GAP_EXTEND': -6.0,
    'STEM_GAP_FACTOR': 2.5,
    'LOOP_GAP_FACTOR': 0.6,
}

@dataclass
class Token:
    ch: str; start: int; end: int
    @property
    def length(self): return self.end - self.start + 1
    @property
    def slice(self): return slice(self.start, self.end + 1)

class RNAEncoder:
    """编码器：将序列转换为 Token"""
    @staticmethod
    def encode(dot: str) -> List[Token]:
        if not dot: return []
        n = len(dot)
        temp_type = ["S" if c in "()" else "." for c in dot]
        
        # 简单的环类型标记
        i = 0
        while i < n:
            if temp_type[i] == ".":
                j = i
                while j < n and temp_type[j] == ".": j += 1
                left = dot[i-1] if i > 0 else None
                right = dot[j] if j < n else None
                label = "E"
                if left == "(" and right == ")": label = "H"
                elif left == "(" and right == "(": label = "I"
                elif left == ")" and right == ")": label = "I"
                elif left == ")" and right == "(": label = "M"
                for k in range(i, j): temp_type[k] = label
                i = j
            else: i += 1

        tokens = []
        start = 0
        def get_ch(idx, t): return ("[" if dot[idx] == "(" else "]") if t == "S" else t
        curr = get_ch(0, temp_type[0])
        
        for i in range(1, n):
            c = get_ch(i, temp_type[i])
            if c != curr:
                tokens.append(Token(curr, start, i-1))
                curr = c; start = i
        tokens.append(Token(curr, start, n-1))
        return tokens

class Scorer:
    """打分器"""
    def __init__(self):
        self.STEMS, self.LOOPS = {'[', ']'}, {'H', 'I', 'M'}
    
    def get_struct_score(self, t1, t2):
        score = -5
        if t1.ch == t2.ch:
            score = 10 if t1.ch in self.STEMS else (6 if t1.ch in self.LOOPS else 4)
        elif (t1.ch in self.STEMS) != (t2.ch in self.STEMS): score = -12
        else: score = -2
        
        diff = abs(t1.length - t2.length)
        penalty = 2.0 * np.log2(diff + 1) if t1.ch in self.STEMS else 0.5 * np.log2(diff + 1)
        return score - penalty

    def get_gap_cost(self, token, is_open):
        base = CONFIG['GAP_OPEN'] if is_open else CONFIG['GAP_EXTEND']
        if token.ch in self.STEMS: return base * CONFIG['STEM_GAP_FACTOR']
        if token.ch in self.LOOPS: return base * CONFIG['LOOP_GAP_FACTOR']
        return base

scorer = Scorer()

# ==============================================================================
# 2. 对齐与回溯核心
# ==============================================================================

def align_rna(tokens_A, tokens_B, seq_A, seq_B):
    n, m = len(tokens_A), len(tokens_B)
    M = np.full((n + 1, m + 1), -np.inf)
    Trace = np.zeros((n + 1, m + 1), dtype=int)
    M[0][0] = 0

    # 初始化
    for i in range(1, n + 1):
        M[i][0] = M[i-1][0] + scorer.get_gap_cost(tokens_A[i-1], i==1)
        Trace[i][0] = 2 # Up (Gap B)
    for j in range(1, m + 1):
        M[0][j] = M[0][j-1] + scorer.get_gap_cost(tokens_B[j-1], j==1)
        Trace[0][j] = 3 # Left (Gap A)

    # 填表
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            tA, tB = tokens_A[i-1], tokens_B[j-1]
            
            # Hybrid Score
            struct_s = scorer.get_struct_score(tA, tB)
            # 简单序列相似度
            sA_sub = seq_A[tA.slice]; sB_sub = seq_B[tB.slice]
            matches = sum(1 for a, b in zip(sA_sub, sB_sub) if a == b)
            seq_s = (matches / max(len(sA_sub), len(sB_sub))) * 6.0
            
            score_match = M[i-1][j-1] + (CONFIG['W_STRUCT']*struct_s + CONFIG['W_SEQ']*seq_s)
            
            cost_A = scorer.get_gap_cost(tA, Trace[i-1][j] != 2)
            score_gap_A = M[i-1][j] + cost_A # i 移动, j 不动 -> A 有, B 空 -> Gap B
            
            cost_B = scorer.get_gap_cost(tB, Trace[i][j-1] != 3)
            score_gap_B = M[i][j-1] + cost_B # j 移动, i 不动 -> B 有, A 空 -> Gap A
            
            best = max(score_match, score_gap_A, score_gap_B)
            M[i][j] = best
            if best == score_match: Trace[i][j] = 1
            elif best == score_gap_A: Trace[i][j] = 2
            else: Trace[i][j] = 3

    # 回溯路径
    path = []
    i, j = n, m
    while i > 0 or j > 0:
        op = Trace[i][j]
        if op == 1: path.append((1, i-1, j-1)); i-=1; j-=1
        elif op == 2: path.append((2, i-1, -1)); i-=1
        elif op == 3: path.append((3, -1, j-1)); j-=1
        else: break # Should handle boundaries
            
    return list(reversed(path))

# ==============================================================================
# 3. 可视化模块 (新增！)
# ==============================================================================

class AlignmentVisualizer:
    @staticmethod
    def pad_strings(s1, struct1, s2, struct2):
        """将两个不等长的字符串填充到相同长度 (用 - 补齐)"""
        max_len = max(len(s1), len(s2))
        s1 = s1.ljust(max_len, '-')
        struct1 = struct1.ljust(max_len, '-')
        s2 = s2.ljust(max_len, '-')
        struct2 = struct2.ljust(max_len, '-')
        return s1, struct1, s2, struct2

    @staticmethod
    def visualize(tokens_A, tokens_B, seq_A, dot_A, seq_B, dot_B, path):
        # 1. 重建对齐字符串
        aln_seq_A, aln_dot_A = "", ""
        aln_seq_B, aln_dot_B = "", ""
        aln_middle = "" # 用于显示匹配状态 (|)

        for op, i, j in path:
            if op == 1: # Match
                tA, tB = tokens_A[i], tokens_B[j]
                
                # 提取片段
                sub_sA, sub_dA = seq_A[tA.slice], dot_A[tA.slice]
                sub_sB, sub_dB = seq_B[tB.slice], dot_B[tB.slice]
                
                # 补齐长度 (Token 内部对齐)
                sub_sA, sub_dA, sub_sB, sub_dB = AlignmentVisualizer.pad_strings(sub_sA, sub_dA, sub_sB, sub_dB)
                
                aln_seq_A += sub_sA
                aln_dot_A += sub_dA
                aln_seq_B += sub_sB
                aln_dot_B += sub_dB
                
                # 生成中间行
                mid = ""
                for k in range(len(sub_sA)):
                    if sub_sA[k] == sub_sB[k] and sub_sA[k] != '-': mid += "|"
                    elif sub_dA[k] == sub_dB[k] and sub_dA[k] != '-': mid += ":" # 结构匹配但序列不匹配
                    else: mid += " "
                aln_middle += mid

            elif op == 2: # Gap in B (A exist, B is -)
                tA = tokens_A[i]
                sub_sA, sub_dA = seq_A[tA.slice], dot_A[tA.slice]
                gap_len = len(sub_sA)
                
                aln_seq_A += sub_sA
                aln_dot_A += sub_dA
                aln_seq_B += "-" * gap_len
                aln_dot_B += "-" * gap_len
                aln_middle += " " * gap_len

            elif op == 3: # Gap in A (B exist, A is -)
                tB = tokens_B[j]
                sub_sB, sub_dB = seq_B[tB.slice], dot_B[tB.slice]
                gap_len = len(sub_sB)
                
                aln_seq_A += "-" * gap_len
                aln_dot_A += "-" * gap_len
                aln_seq_B += sub_sB
                aln_dot_B += sub_dB
                aln_middle += " " * gap_len

        # 2. 块状输出 (模仿 BLAST/Clustal)
        block_size = 60
        length = len(aln_seq_A)
        
        print("\n=== 🧬 最终对齐可视化 (Visual Alignment) ===")
        print("图例: '|' = 碱基完全匹配, ':' = 结构匹配/碱基不同, '-' = 空位\n")
        
        for i in range(0, length, block_size):
            end = min(i + block_size, length)
            
            # 格式化输出: 结构A -> 序列A -> 匹配线 -> 序列B -> 结构B
            print(f"Struc A: {aln_dot_A[i:end]}")
            print(f"Seq   A: {aln_seq_A[i:end]}  {end}")
            print(f"         {aln_middle[i:end]}")
            print(f"Seq   B: {aln_seq_B[i:end]}  {end}")
            print(f"Struc B: {aln_dot_B[i:end]}")
            print("-" * 70) # 分隔线

# ==============================================================================
# 4. 主程序
# ==============================================================================

if __name__ == "__main__":
    # 输入数据 (您的示例)
    seq_A = "GCGTTGGTGGTATAGTGGTgAGCATAGCTGCCTTCCAAGCAGTTGaCCCGGGTTCGATTCCCGGCCAACGCA"
    dot_A = "(((((((..((.(........).)).(((((.......)))))....(((((.......))))))))))))." 
    
    seq_B = "GGGGAATTAGCTCAAGTGGTAGAGCGCTTGCTTAGCATGCAAGAGGtAGTGGGATCAATGCCCACATTCTCCA"
    dot_B = "(((((((..((((........)))).(((((.......))))).....(((((.......))))))))))))."
    
    # 统一转大写
    seq_A = seq_A.upper()
    seq_B = seq_B.upper()

    print(f"Seq A Len: {len(seq_A)}")
    print(f"Seq B Len: {len(seq_B)}")

    # 1. 编码
    tokens_A = RNAEncoder.encode(dot_A)
    tokens_B = RNAEncoder.encode(dot_B)
    
    # 2. 对齐
    path = align_rna(tokens_A, tokens_B, seq_A, seq_B)
    
    # 3. 可视化
    AlignmentVisualizer.visualize(tokens_A, tokens_B, seq_A, dot_A, seq_B, dot_B, path)