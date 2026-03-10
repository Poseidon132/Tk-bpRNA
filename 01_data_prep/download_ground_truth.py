import os
import requests
import time

# ================= 配置 =================
# 从 dataset_miRNA.fa 中提取 ID
INPUT_FASTA = "bpRNA_align-main/dataset_miRNA.fa"
OUTPUT_DIR = "dataset_ground_truth"
# bpRNA 官网下载接口 (基于 ID)
BASE_URL = "https://bprna.cgrb.oregonstate.edu/downloads/structures/"

def parse_ids(fasta_file):
    ids = []
    with open(fasta_file, 'r') as f:
        for line in f:
            if line.startswith(">"):
                # 获取ID，例如 bpRNA_RFAM_6123
                name = line.strip()[1:].split()[0]
                ids.append(name)
    return ids

def download_file(rna_id, save_dir):
    # 尝试下载 .st 文件
    filename = f"{rna_id}.st"
    url = f"{BASE_URL}{filename}"
    save_path = os.path.join(save_dir, filename)
    
    if os.path.exists(save_path):
        print(f"   [已存在] {filename}")
        return True

    try:
        # 模拟浏览器请求
        headers = {'User-Agent': 'Mozilla/5.0'}
        r = requests.get(url, headers=headers, timeout=10)
        
        if r.status_code == 200:
            with open(save_path, 'wb') as f:
                f.write(r.content)
            print(f"   ✅ 下载成功: {filename}")
            return True
        else:
            print(f"   ❌ 下载失败 (HTTP {r.status_code}): {url}")
            return False
    except Exception as e:
        print(f"   ⚠️ 连接错误: {e}")
        return False

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    print(f"1. 读取 ID 列表: {INPUT_FASTA}")
    if not os.path.exists(INPUT_FASTA):
        print("❌ 找不到 FASTA 文件，请检查路径！")
        return

    ids = parse_ids(INPUT_FASTA)
    print(f"   - 共有 {len(ids)} 个 ID 需要下载")
    
    print("\n2. 开始从 bpRNA 数据库下载真实结构...")
    success_count = 0
    for i, rna_id in enumerate(ids):
        # 礼貌性延时，避免被封 IP
        if download_file(rna_id, OUTPUT_DIR):
            success_count += 1
        time.sleep(0.5) 
        
    print(f"\n✨ 下载完成! 成功: {success_count}/{len(ids)}")
    
    # 生成新的 file_list.txt 指向真实数据
    list_path = os.path.join(OUTPUT_DIR, "file_list_ground_truth.txt")
    with open(list_path, 'w') as f:
        for rna_id in ids:
            path = os.path.abspath(os.path.join(OUTPUT_DIR, f"{rna_id}.st"))
            f.write(path + "\n")
    print(f"📝 新的文件列表已生成: {list_path}")
    print("👉 请使用这个新列表重新运行 bpRNA-align 或您的 Hybrid-Align！")

if __name__ == "__main__":
    main()