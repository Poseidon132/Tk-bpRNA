import os
import requests
from Bio import AlignIO
from io import StringIO

# ================= 配置 =================
OUTPUT_DIR = "dataset_rfam_seed_truth"
# 选取几个经典的、结构差异大的家族
TARGET_FAMILIES = [
    "RF00001", # 5S_rRNA (结构非常经典)
    "RF00005", # tRNA (经典三叶草结构)
    "RF00162", # SAM riboswitch (复杂)
    "RF00017", # Src_loop (较短)
    "RF00505", # RDN (中等)
]
# 为了展示效果，每个家族只取前 20 条最标准的
LIMIT_PER_FAMILY = 20 

def download_stockholm(rfam_acc):
    """下载 RFAM Seed Alignment (包含真实结构)"""
    url = f"https://rfam.org/family/{rfam_acc}/alignment?acc={rfam_acc}&format=stockholm&download=0"
    print(f"   ⬇️ 正在下载 {rfam_acc} ...")
    try:
        r = requests.get(url, timeout=15)
        if r.status_code == 200:
            return r.text
    except Exception as e:
        print(f"   ❌ 下载失败: {e}")
    return None

def process_stockholm(content, family_id, output_dir):
    """解析 Stockholm 格式，提取每条序列的真实结构"""
    try:
        # BioPython 读取
        align = AlignIO.read(StringIO(content), "stockholm")
        
        # 获取共识结构 (Consensus Structure)
        # RFAM 的结构保存在 column_annotations 中
        if 'secondary_structure' not in align.column_annotations:
            print(f"   ⚠️ {family_id} 没有共识结构数据，跳过。")
            return 0
            
        ss_cons = align.column_annotations['secondary_structure']
        
        count = 0
        file_list = []
        
        for record in align:
            if count >= LIMIT_PER_FAMILY: break
            
            # 原始序列 (带 Gap)
            seq_aln = str(record.seq).upper().replace("U", "T")
            
            # 投影：我们需要去除序列中的 Gap (- 或 .)，同时去除结构中对应的位置
            real_seq = ""
            real_dot = ""
            
            for char_s, char_d in zip(seq_aln, ss_cons):
                if char_s not in ['-', '.']:
                    real_seq += char_s
                    # 结构里的 < > 通常对应 ()，也可能有些非标准符号，统一转标准
                    c_d = char_d
                    if c_d in ['<', '[', '{']: c_d = '('
                    elif c_d in ['>', ']', '}']: c_d = ')'
                    elif c_d not in ['(', ')']: c_d = '.' # 其他都当做不配对
                    real_dot += c_d
            
            # 过滤掉太短的或结构为空的
            if len(real_seq) < 30 or "(" not in real_dot:
                continue
                
            # 保存为 .st 文件
            # ID: RF00001_1
            seq_id = f"{family_id}_{count+1}"
            filename = f"{seq_id}.st"
            save_path = os.path.join(output_dir, filename)
            
            with open(save_path, 'w') as f:
                f.write(f"{real_seq}\n{real_dot}")
                
            file_list.append(seq_id)
            count += 1
            
        print(f"     ✅ 提取了 {count} 条带真实结构的序列")
        return count
        
    except Exception as e:
        print(f"   ❌ 解析错误: {e}")
        return 0

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"🚀 开始构建 RFAM Ground Truth 数据集...")
    print("   (来源: RFAM Seed Alignment, 包含人工校对的真实结构)")
    
    total = 0
    # 同时生成一个 FASTA 文件供 Biopython 使用
    fasta_lines = []
    
    for fam in TARGET_FAMILIES:
        content = download_stockholm(fam)
        if content:
            n = process_stockholm(content, fam, OUTPUT_DIR)
            total += n
            
            # 顺便把刚生成的 .st 读取出来存入 FASTA
            # 这样保证 ID 和 序列完全一致
            for i in range(n):
                seq_id = f"{fam}_{i+1}"
                with open(os.path.join(OUTPUT_DIR, f"{seq_id}.st")) as f:
                    lines = f.readlines()
                    if len(lines)>=1:
                        seq = lines[0].strip()
                        fasta_lines.append(f">{seq_id}\n{seq}\n")

    # 保存总 FASTA
    with open(os.path.join(OUTPUT_DIR, "dataset_rfam_truth.fa"), "w") as f:
        f.writelines(fasta_lines)
        
    print(f"\n✨ 完成！共处理 {total} 条序列。")
    print(f"   - 结构文件 (.st): {OUTPUT_DIR}/")
    print(f"   - 序列文件 (.fa): {OUTPUT_DIR}/dataset_rfam_truth.fa")

if __name__ == "__main__":
    main()