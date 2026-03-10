import os
import numpy as np
import pandas as pd
import time
# 从 src.algo 导入你的算法
from src.algo import encode_rna, align_rna_hybrid

def parse_dbn_file(filepath):
    data_list = []
    if not os.path.exists(filepath): return []
    with open(filepath, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]
    for i in range(0, len(lines), 3):
        if i+2 < len(lines):
            data_list.append({
                'name': lines[i].replace('>', ''),
                'seq': lines[i+1].upper(),
                'dot': lines[i+2]
            })
    return data_list

def run_experiment(input_file, output_dir):
    data = parse_dbn_file(input_file)
    if not data:
        print(f"No data found in {input_file}")
        return
    
    n = len(data)
    names = [d['name'] for d in data]
    sim_matrix = np.zeros((n, n))
    tokens_cache = [encode_rna(d['dot']) for d in data]
    
    print(f"Running All-vs-All for {n} sequences...")
    start = time.time()
    
    for i in range(n):
        sim_matrix[i, i] = 100.0 # 自对比较（占位）
        for j in range(i + 1, n):
            score, _, _ = align_rna_hybrid(
                tokens_cache[i], tokens_cache[j], 
                data[i]['seq'], data[j]['seq']
            )
            sim_matrix[i, j] = score
            sim_matrix[j, i] = score
            
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "similarity_matrix.csv")
    pd.DataFrame(sim_matrix, index=names, columns=names).to_csv(out_path)
    print(f"Experiment done in {time.time()-start:.2f}s. Saved to {out_path}")

if __name__ == "__main__":
    # 运行 dataset 下的 example.dbn
    run_experiment("dataset/example.dbn", "results")