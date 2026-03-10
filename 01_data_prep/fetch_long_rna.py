import os
import requests
from Bio import AlignIO
from io import StringIO
import urllib3

# ================= 🔧 修复 SSL 报错的关键设置 =================
# 禁用 "InsecureRequestWarning" 警告，防止刷屏
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ================= 配置 =================
OUTPUT_DIR = "dataset_long_rna"
TARGETS = {
    "16S_rRNA": "RF00177", # SSU_rRNA_bacteria
    "23S_rRNA": "RF02541"  # LSU_rRNA_bacteria
}
# 注意：长序列比对非常慢 (O(N^2))
# 为了演示，我们只下载最典型的 2 条，否则您的电脑可能要跑几个小时
LIMIT = 2 

def download_and_extract(name, rfam_id):
    # RFAM 下载链接
    url = f"https://rfam.org/family/{rfam_id}/alignment?acc={rfam_id}&format=stockholm&download=0"
    print(f"   ⬇️ 正在下载 {name} ({rfam_id})...")
    
    try:
        # 【关键修改】verify=False 跳过 SSL 证书验证
        r = requests.get(url, timeout=60, verify=False)
        
        if r.status_code != 200:
            print(f"   ❌ 下载失败 (状态码: {r.status_code})")
            return
            
        align = AlignIO.read(StringIO(r.text), "stockholm")
        ss_cons = align.column_annotations['secondary_structure']
        
        count = 0
        
        for record in align:
            if count >= LIMIT: break
            
            # 投影序列和结构 (去除 Gap)
            raw_seq = str(record.seq).upper().replace("U", "T")
            real_seq = ""
            real_dot = ""
            
            for s, d in zip(raw_seq, ss_cons):
                if s not in ['-', '.']:
                    real_seq += s
                    # 映射结构符号
                    c = d
                    if c in ['<', '[', '{']: c = '('
                    elif c in ['>', ']', '}']: c = ')'
                    elif c not in ['(', ')']: c = '.'
                    real_dot += c
            
            # 16S 通常 > 1400nt, 23S > 2500nt
            # 这里的阈值设为 1000，确保我们下载的是完整的 rRNA，而不是碎片
            if len(real_seq) < 1000: continue
            
            seq_id = f"{name}_{count+1}"
            save_path = os.path.join(OUTPUT_DIR, f"{seq_id}.st")
            
            with open(save_path, "w") as f:
                f.write(f"{real_seq}\n{real_dot}")
            
            print(f"     ✅ 保存: {seq_id} (长度: {len(real_seq)} bp)")
            count += 1
            
    except Exception as e:
        print(f"   ❌ 处理出错: {e}")

def main():
    if not os.path.exists(OUTPUT_DIR): os.makedirs(OUTPUT_DIR)
    print("🚀 开始构建 Long RNA 数据集 (16S/23S)...")
    print("   (已启用 SSL 绕过模式)")
    
    for name, r_id in TARGETS.items():
        download_and_extract(name, r_id)
        
    print(f"\n✨ 完成！文件保存在 {OUTPUT_DIR}/")

if __name__ == "__main__":
    main()