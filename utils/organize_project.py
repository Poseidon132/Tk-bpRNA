import os
import shutil

# 定义目录结构和对应的文件
STRUCTURE = {
    "01_data_prep": [
        "run_dataset_pipeline.py",    # 跑 RNAfold 预测流程
        "download_ground_truth.py",   # 下载真实结构数据
        "download_and_run.py"         # 旧的下载脚本
    ],
    "02_experiments": [
        "run_my_algo_benchmark.py",   # 跑你的算法 (预测结构)
        "run_ground_truth.py",        # 跑你的算法 (真实结构)
        "main.py"                     # 单次演示
    ],
    "03_analysis": [
        "analyze_benchmark.py",       # V1 分析
        "analyze_v2.py",              # V2 分析 (归一化)
        "analyze_final.py",           # 最终可视化 (混淆矩阵)
        "plot_sensitivity.py"         # 参数敏感性绘图
    ],
    "utils": [
        "init_project.py",            # 项目初始化
        "generate_zip.py",            # 打包脚本
        "organize_project.py"         # 本脚本
    ]
}

def main():
    print("🧹 开始整理项目目录...")
    
    # 1. 创建文件夹
    for folder in STRUCTURE.keys():
        if not os.path.exists(folder):
            os.makedirs(folder)
            print(f"   + 创建目录: {folder}/")

    # 2. 移动文件
    moved_count = 0
    for folder, files in STRUCTURE.items():
        for filename in files:
            if os.path.exists(filename):
                try:
                    shutil.move(filename, os.path.join(folder, filename))
                    print(f"   -> 移动 {filename} 到 {folder}/")
                    moved_count += 1
                except Exception as e:
                    print(f"   ! 移动失败 {filename}: {e}")
    
    print(f"\n✨ 整理完成！共移动了 {moved_count} 个文件。")
    print("⚠️ 注意：移动脚本后，如果要运行它们，需要在根目录使用模块化运行方式，例如：")
    print("   python -m 03_analysis.analyze_final")

if __name__ == "__main__":
    main()