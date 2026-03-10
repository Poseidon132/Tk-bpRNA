import requests
import os
import random

# ================= 配置 =================
OUTPUT_DIR = "dataset_large_scale"
OUTPUT_FASTA = "dataset_large_scale.fa"
# 选取 10 个经典的、结构各异的 RFAM 家族 ID
TARGET_FAMILIES = [
    "RF00001", # 5S_rRNA
    "RF00002", # 5_8S_rRNA
    "RF00005", # tRNA
    "RF00015", # U4
    "RF00017", # Src
    "RF00050", # FMN
    "RF00162", # SAM
    "RF00167", # Purine
    "RF00169", # Cobalamin
    "RF00505", # RDN
]
SEQS_PER_FAMILY = 30 # 每个家族随机取 30 条 -> 总共 300 条

def fetch_family_seeds(rfam_acc):
    """从 RFAM API 获取种子序列"""
    url = f"https://rfam.org/family/{rfam_acc}/alignment?acc={rfam_acc}&format=fastau&download=0"
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            return r.text
    except Exception as e:
        print(f"   ⚠️ 下载失败 {rfam_acc}: {e}")
    return None

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"🚀 开始构建大规模数据集 (目标: {len(TARGET_FAMILIES)} 家族 x {SEQS_PER_FAMILY} 条)...")
    
    all_seqs = []
    
    for fam in TARGET_FAMILIES:
        print(f"   -正在下载 {fam} ...")
        fasta_content = fetch_family_seeds(fam)
        if not fasta_content: continue
        
        # 解析 FASTA
        lines = fasta_content.splitlines()
        entries = []
        current_head = ""
        current_seq = ""
        
        for line in lines:
            if line.startswith(">"):
                if current_head: entries.append((current_head, current_seq))
                current_head = line.strip()
                current_seq = ""
            else:
                current_seq += line.strip()
        if current_head: entries.append((current_head, current_seq))
        
        # 随机采样，并清洗去除非标准字符
        clean_entries = []
        for h, s in entries:
            s_clean = s.replace('U', 'T').replace('-', '').upper() # 转DNA格式，去Gap
            # 过滤太短或太长的
            if 50 <= len(s_clean) <= 400:
                # 重命名 ID 以便后续识别: >RF00001_Seq1
                clean_entries.append(s_clean)
                
        if len(clean_entries) > SEQS_PER_FAMILY:
            selected = random.sample(clean_entries, SEQS_PER_FAMILY)
        else:
            selected = clean_entries
            
        print(f"     -> 获取到 {len(selected)} 条有效序列")
        
        for i, s in enumerate(selected):
            # 格式: >FamilyID_Index
            # 这样后续我们可以通过 split('_')[0] 知道真实标签
            header = f">{fam}_{i+1}"
            all_seqs.append(f"{header}\n{s}\n")
            
    # 保存总文件
    with open(os.path.join(OUTPUT_DIR, OUTPUT_FASTA), 'w') as f:
        f.writelines(all_seqs)
        
    print(f"\n✨ 大规模数据集构建完成！")
    print(f"   - 文件: {os.path.join(OUTPUT_DIR, OUTPUT_FASTA)}")
    print(f"   - 总序列数: {len(all_seqs)}")
    print("👉 下一步：请使用 run_dataset_pipeline.py 对这个新文件进行预测结构生成。")

if __name__ == "__main__":
    main()