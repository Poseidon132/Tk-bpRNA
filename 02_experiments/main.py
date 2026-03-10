import sys
import os
# 确保能导入 src
sys.path.append(os.getcwd())
from src.algo import encode_rna, align_rna_hybrid, plot_results

# 真实数据路径
ST_DIR = "dataset_ground_truth/stFiles" 

def load_rna_from_st(rna_id):
    path = os.path.join(ST_DIR, f"{rna_id}.st")
    if not os.path.exists(path):
        print(f"❌ 找不到 {path}")
        return None, None
    
    with open(path, 'r') as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        if len(lines) >= 2:
            return lines[0].upper(), lines[1] # Seq, Dot
    return None, None

if __name__ == "__main__":
    # === 在这里指定你想比对的两个 RNA ID ===
    # 比如我们选同一家族的两个成员，看看它们有多像
    ID_1 = "bpRNA_RFAM_21142" 
    ID_2 = "bpRNA_RFAM_22545" # 假设这是另一个
    
    print(f"🧬 正在比对: {ID_1} vs {ID_2}")
    
    seq_A, dot_A = load_rna_from_st(ID_1)
    seq_B, dot_B = load_rna_from_st(ID_2)
    
    if seq_A and seq_B:
        tokens_A = encode_rna(dot_A)
        tokens_B = encode_rna(dot_B)
        
        # 运行比对
        score, path, M = align_rna_hybrid(tokens_A, tokens_B, seq_A, seq_B)
        print(f"   得分: {score:.2f}")
        
        # 生成图片
        output_dir = "paper_figures"
        prefix = f"Align_{ID_1}_vs_{ID_2}"
        plot_results(seq_A, seq_B, tokens_A, tokens_B, path, M, output_dir, prefix)
        
        print(f"✅ 图已生成: {output_dir}/{prefix}_topology.png")
    else:
        print("无法加载数据，请检查 ID 是否正确。")