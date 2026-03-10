import os
import requests
import time

# ================= 配置 =================
INPUT_FASTA = "bpRNA_align-main/dataset_Riboswitch.fa"
OUTPUT_DIR = "dataset_ground_truth/riboswitch_st"
BASE_URL = "https://bprna.cgrb.oregonstate.edu/downloads/structures/"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

def parse_ids(fasta_file):
    ids = []
    with open(fasta_file, 'r') as f:
        for line in f:
            if line.startswith(">"):
                ids.append(line.strip()[1:].split()[0])
    return ids

def download_file(rna_id):
    filename = f"{rna_id}.st"
    save_path = os.path.join(OUTPUT_DIR, filename)
    if os.path.exists(save_path): return True
    
    try:
        url = f"{BASE_URL}{filename}"
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=5)
        if r.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(r.content)
            print(f"   ✅ 下载: {filename}")
            return True
        else:
            print(f"   ❌ 404 未找到: {filename} (可能需要手动下载)")
            return False
    except:
        return False

def main():
    print("🚀 开始下载 Riboswitch 真实结构...")
    ids = parse_ids(INPUT_FASTA)
    print(f"   - 目标: {len(ids)} 个文件")
    
    success = 0
    for i, rna_id in enumerate(ids):
        if download_file(rna_id):
            success += 1
        time.sleep(0.2)
        
    print(f"\n✨ 完成! 成功: {success}/{len(ids)}")
    print(f"📂 文件保存在: {OUTPUT_DIR}")
    
    # 提醒用户
    if success < len(ids):
        print("⚠️ 部分文件下载失败。请检查是否需要从官网下载 tar 包并手动解压到上述目录。")

if __name__ == "__main__":
    main()