import os
import subprocess
import shutil

# ================= 配置 =================
# 作者的数据集文件
# 修改输入
INPUT_FASTA = "dataset_large_scale/dataset_large_scale.fa"
# 修改输出目录
OUTPUT_DIR = "dataset_large_scale"
# bpRNA 脚本位置
BPRNA_SCRIPT = "bpRNA_align-main/bpRNA_align.py"
BPRNA_PL = "bpRNA_align-main/bpRNA.pl"

def run_command(cmd):
    try:
        subprocess.check_call(cmd, shell=True)
    except subprocess.CalledProcessError:
        pass # 允许部分失败

def parse_fasta(fasta_file):
    seqs = {}
    name = None
    with open(fasta_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0] # 确保只取第一部分名字
            else:
                if name:
                    seqs[name] = line
    return seqs

def main():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    print(f"1. 正在读取数据集: {INPUT_FASTA} ...")
    sequences = parse_fasta(INPUT_FASTA)
    print(f"   - 共有 {len(sequences)} 条序列")

    st_files_list = []

    print("\n2. 开始生成结构文件 (.dbn -> .st) ...")
    
    for name, seq in sequences.items():
        # 清理文件名
        safe_name = name.replace("|", "_").replace("/", "_")
        dbn_file = os.path.join(OUTPUT_DIR, f"{safe_name}.dbn")
        
        # 目标 st 文件路径 (我们希望它在 output 目录)
        target_st_file = os.path.join(OUTPUT_DIR, f"{safe_name}.st")
        
        # 1. 使用 RNAfold 预测结构
        rna_input = f">{safe_name}\n{seq}"
        cmd_fold = f'echo "{rna_input}" | RNAfold --noPS > "{dbn_file}"'
        run_command(cmd_fold)
        
        # 2. 使用 bpRNA.pl 转换格式
        if os.path.exists(dbn_file):
            cmd_convert = f"perl {BPRNA_PL} {dbn_file}"
            run_command(cmd_convert)
            
            # 【关键修正】: bpRNA.pl 会在当前根目录生成 .st 文件
            # 我们需要把它移动到 OUTPUT_DIR
            generated_st_in_root = f"{safe_name}.st"
            
            if os.path.exists(generated_st_in_root):
                # 移动文件
                shutil.move(generated_st_in_root, target_st_file)
                st_files_list.append(target_st_file)
                print(f"   ✅ 生成并归档: {safe_name}.st")
            elif os.path.exists(target_st_file):
                # 假如已经存在了
                st_files_list.append(target_st_file)
                print(f"   ✅ 已存在: {safe_name}.st")
            else:
                print(f"   ⚠️ 未找到生成的 .st 文件: {safe_name}")

    if not st_files_list:
        print("❌ 没有生成任何 .st 文件，终止。")
        return

    # 3. 生成文件列表
    list_file_path = os.path.join(OUTPUT_DIR, "file_list.txt")
    with open(list_file_path, "w") as f:
        for path in st_files_list:
            f.write(os.path.abspath(path) + "\n")
    print(f"\n3. 文件列表已生成: {list_file_path}")

    # 4. 运行 bpRNA-align
    print("\n4. 正在运行 bpRNA-align ...")
    result_file = os.path.join(OUTPUT_DIR, "alignment_results.txt")
    
    cmd_align = (
        f"python {BPRNA_SCRIPT} "
        f"-f {list_file_path} "
        f"-w 20 "
        f"-o {result_file}"
    )
    run_command(cmd_align)
    
    print(f"\n✨ 运行完成！结果保存在: {result_file}")

if __name__ == "__main__":
    main()