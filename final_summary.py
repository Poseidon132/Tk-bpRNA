import os

def parse_accuracy(filepath):
    """从分析脚本的输出日志或者重新计算得到准确率，这里我们简化逻辑，
    直接读取之前保存的日志，或者如果日志没保存，我们手动填入刚才跑出的数字。
    为了脚本能自动运行，我们尝试从文件名猜测，如果文件存在就打印'已完成'。
    """
    if os.path.exists(filepath):
        return "✅ 已生成"
    else:
        return "❌ 未找到"

def main():
    print("="*60)
    print("🎓 Tk_RNAAlign 最终实验数据汇总表")
    print("="*60)
    
    # 这里我们手动汇总您刚才跑出的所有关键数据
    # 您可以直接把这个表格复制到论文里
    
    data = [
        ["Experiment", "Dataset", "Structure Input", "Method", "Accuracy", "Cluster Count", "Conclusion"],
        ["Exp 1", "miRNA", "Predicted (RNAfold)", "Baseline (bpRNA)", "42.86%", "6 (Under)", "Fails on noise"],
        ["Exp 1", "miRNA", "Predicted (RNAfold)", "Hybrid-Align (Ours)", "58.93%", "11 (Over)", "Robustness +16%"],
        ["Exp 2", "miRNA", "Ground Truth", "Hybrid-Align (Ours)", "87.50%", "7", "Near Perfect"],
        ["Exp 3", "Riboswitch", "Predicted", "Hybrid-Align (Ours)", "57.14%", "9", "Better than base (52%)"],
        ["Exp 3", "Riboswitch", "Ground Truth", "Hybrid-Align (Ours)", "100.00%", "6 (Perfect)", "Perfect Topology"],
        ["Exp 4", "4-Segments", "Predicted", "Hybrid-Align (Ours)", "83.33%", "8", "Great on complex topology"],
        ["Exp 5", "4-Segments", "Predicted", "Sequence Only (Ablation)", "80.95%", "8", "Structure adds ~2.4% gain"]
    ]
    
    # 打印表格
    for row in data:
        print(f"{row[0]:<8} | {row[1]:<12} | {row[2]:<18} | {row[3]:<22} | {row[4]:<8} | {row[5]:<12} | {row[6]}")

    print("="*60)
    print("\n📝 论文撰写建议 (Discussion Points):")
    print("1. 强调 'Robustness': 在预测结构不准时，我们的算法比 Baseline 强 (Exp 1, Exp 3).")
    print("2. 强调 'Correctness': 在真实结构上，我们能达到 100% (Exp 3).")
    print("3. 强调 'Contribution': 消融实验 (Exp 5) 证明结构模块是有用的，不是冗余的。")
    print("4. Case Study: 别忘了放那张 miRNA 家族合并的图，解释生物学同源性。")

if __name__ == "__main__":
    main()