import sys
import os
import glob
import time

# 添加项目根目录到路径
sys.path.append(os.getcwd())

from src.algo import encode_rna, align_rna_hybrid, CONFIG

# ================= 🔧 实验配置 (RFAM Ground Truth) =================
# 修改输入目录为刚才下载的长序列目录
INPUT_DIR = "dataset_long_rna"
OUTPUT_FILE = "benchmark_long_rna/results.txt"

# 确保输出目录存在
import os
if not os.path.exists("benchmark_long_rna"): os.makedirs("benchmark_long_rna")

# ================= 🧬 参数微调 (针对真实结构) =================
# 因为输入的是 RFAM 官方的人工校对结构，结构信息非常可靠 (High Confidence)。
# 所以我们要回调参数，让结构占主导地位，序列辅助即可。
CONFIG['W_STRUCT'] = 1.0
CONFIG['W_SEQ'] = 0.5        # 0.5 适中，既能区分序列差异，又不干扰结构
CONFIG['GAP_OPEN'] = -2.5    # 标准罚分 (真实结构通常比较规整，不需要极度宽容)
CONFIG['GAP_EXTEND'] = -0.5
# =============================================================

def parse_st_file(filepath):
    """解析 .st 文件 (Line 1: Seq, Line 2: Dot-Bracket)"""
    try:
        with open(filepath, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]
            if len(lines) >= 2:
                # 统一转大写，U转T
                seq = lines[0].upper().replace('U', 'T')
                dot = lines[1]
                return seq, dot
    except Exception as e:
        print(f"Error parsing {filepath}: {e}")
    return None, None

def get_file_list(directory):
    # 搜索目录下所有的 .st 文件
    return sorted(glob.glob(os.path.join(directory, "*.st")))

def main():
    print(f"🚀 开始运行 Hybrid-Align (RFAM Ground Truth)...")
    print(f"   - 输入目录: {INPUT_DIR}")
    print(f"   - 参数配置: W_STRUCT={CONFIG['W_STRUCT']}, W_SEQ={CONFIG['W_SEQ']}")

    files = get_file_list(INPUT_DIR)
    n = len(files)
    
    if n == 0:
        print(f"❌ 错误: 在 {INPUT_DIR} 下没找到 .st 文件！")
        return

    print(f"   - 加载了 {n} 个序列文件")
    
    # 1. 加载数据
    data = []
    names = []
    
    for fp in files:
        name = os.path.basename(fp).replace(".st", "")
        seq, dot = parse_st_file(fp)
        if seq and dot:
            data.append({'name': name, 'seq': seq, 'dot': dot})
            names.append(name)
        else:
            print(f"   ⚠️ 跳过无效文件: {name}")

    n_valid = len(data)
    print(f"   - 有效序列: {n_valid} 条")

    # 2. 编码结构 (预处理)
    print("   - 正在编码结构 (Structure Encoding)...")
    tokens_list = [encode_rna(d['dot']) for d in data]

    # 3. 全矩阵比对
    print(f"   - 开始 {n_valid}x{n_valid} 全对比计算...")
    t0 = time.time()
    
    count = 0
    total_pairs = (n_valid * (n_valid + 1)) // 2
    
    with open(OUTPUT_FILE, 'w') as f:
        f.write("name_1\tname_2\tscore\n")
        
        for i in range(n_valid):
            for j in range(i, n_valid):
                # 调用核心算法
                score, _, _ = align_rna_hybrid(
                    tokens_list[i], tokens_list[j], 
                    data[i]['seq'], data[j]['seq']
                )
                
                # 写入结果 (双向)
                f.write(f"{data[i]['name']}\t{data[j]['name']}\t{score:.4f}\n")
                if i != j:
                    f.write(f"{data[j]['name']}\t{data[i]['name']}\t{score:.4f}\n")
                
                count += 1
                if count % 100 == 0:
                    print(f"     进度: {count}/{total_pairs}", end='\r')

    t_end = time.time()
    print(f"\n✅ 计算完成！耗时: {t_end - t0:.2f}s")
    print(f"📄 结果已保存: {OUTPUT_FILE}")

if __name__ == "__main__":
    main()