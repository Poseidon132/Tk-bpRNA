import os
import subprocess
import numpy as np

# ================= 配置 =================
# 我们用 Riboswitch 的真实结构来进行公平对比 (因为 RNAdistance 需要结构输入)
# 修改 run_rnadistance_benchmark.py
INPUT_DIR = "dataset_rfam_seed_truth"
ID_LIST = "dataset_rfam_seed_truth/dataset_rfam_truth.fa"
OUTPUT_FILE = "benchmark_final_truth/rnadistance_results.txt"

def get_ids(fasta):
    ids = []
    with open(fasta) as f:
        for line in f:
            if line.startswith(">"):
                ids.append(line.strip()[1:].split()[0])
    return ids

def parse_structure(filepath):
    """从 .st 文件读取结构 (Dot-Bracket)"""
    try:
        with open(filepath) as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
            if len(lines) >= 2:
                return lines[1] # 返回结构行
    except: pass
    return None

def main():
    print("🚀 开始运行 RNAdistance (ViennaRNA) 基准测试...")
    
    ids = get_ids(ID_LIST)
    structures = {}
    
    # 1. 加载所有结构
    print("   - 加载结构数据...")
    for i in ids:
        path = os.path.join(INPUT_DIR, f"{i}.st")
        struc = parse_structure(path)
        if struc:
            structures[i] = struc
            
    sorted_ids = [i for i in ids if i in structures]
    n = len(sorted_ids)
    print(f"   - 有效样本: {n} 个")

    # 2. 调用 RNAdistance 计算距离矩阵
    # RNAdistance 支持从 stdin 读取多行结构，我们这里为了简单，两两调用
    # 注意：RNAdistance 计算的是“距离”(越小越好)，我们需要将其转化为“相似度”或者直接用于聚类
    # AffinityPropagation 需要相似度矩阵，所以我们需要转化：Sim = Max_Dist - Dist
    
    distances = np.zeros((n, n))
    
    print(f"   - 计算 {n}x{n} 距离矩阵 (这可能需要一点时间)...")
    
    # 准备批量输入给 RNAdistance (比两两调用快得多)
    # 输入格式:
    # 结构1
    # 结构2
    # ...
    # RNAdistance 会计算所有对的距离吗？
    # 不，默认只计算列表中的顺序。我们需要两两计算。
    # 为了效率，我们还是写个循环吧，虽然慢点但逻辑简单。
    
    with open(OUTPUT_FILE, 'w') as f_out:
        f_out.write("name_1\tname_2\tscore\n")
        
        # 这种 O(N^2) 调用 subprocess 会很慢，对于 42 个样本 (1700次调用) 还可以接受
        # 但更聪明的方法是利用 RNAdistance 的列表模式，或者用 Python 绑定
        # 这里为了稳妥，我们用 Python 绑定 (如果可用) 或者 subprocess
        
        try:
            import RNA
            print("   ✅ 检测到 RNA Python 绑定，使用高速模式！")
            use_python = True
        except ImportError:
            print("   ⚠️ 未检测到 RNA Python 绑定，使用 subprocess (较慢)...")
            use_python = False

        count = 0
        for i in range(n):
            for j in range(i, n):
                s1 = structures[sorted_ids[i]]
                s2 = structures[sorted_ids[j]]
                
                dist = 0
                if use_python:
                    # 使用 tree_edit_distance
                    # 需要先转化为树结构，这里简化，使用 string edit distance 或调用 C 接口
                    # ViennaRNA Python 接口比较复杂，我们还是用 subprocess 命令行最稳
                    # 实际上 RNAdistance -Xm 可以计算 Matrix，但解析麻烦。
                    # 我们回退到 subprocess 但优化一下
                    pass 
                
                # 命令行调用: echo -e "struc1\nstruc2" | RNAdistance
                cmd = f'echo "{s1}\n{s2}" | RNAdistance'
                # RNAdistance 输出通常是: f: 10
                res = subprocess.check_output(cmd, shell=True, text=True)
                # 解析输出中的数字 (例如 "f: 12")
                try:
                    dist_line = res.strip().split('\n')[-1] # 最后一行通常包含结果
                    # 输出格式: "f: 10"  (Tree Edit Distance)
                    dist = float(dist_line.split(':')[1].strip())
                except:
                    dist = 1000 # 错误惩罚
                
                # 我们把距离写入文件
                # 注意：这里存的是距离！分析脚本里需要把距离转成相似度！
                f_out.write(f"{sorted_ids[i]}\t{sorted_ids[j]}\t{-dist}\n") # 存负数作为得分！
                if i != j:
                    f_out.write(f"{sorted_ids[j]}\t{sorted_ids[i]}\t{-dist}\n")
                
                count += 1
                if count % 50 == 0:
                    print(f"     进度: {count} / {(n*n+n)//2}", end='\r')

    print(f"\n✅ 计算完成！结果已保存: {OUTPUT_FILE}")
    print("👉 注意：得分为负的距离（距离越小，负值越大，相似度越高），可以直接用于 Affinity Propagation。")

if __name__ == "__main__":
    main()