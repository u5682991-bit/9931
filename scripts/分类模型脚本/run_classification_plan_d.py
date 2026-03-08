"""
应用评分分类模型主程序 - 方案D
使用特征工程创建衍生特征以增强模型性能
保留目前所有的改进（类别不平衡处理）
"""

import sys
import os
import time

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_rating_classifier.utils import (
    load_data, clean_data, print_data_summary
)
from app_rating_classifier.feature_engineering import engineer_features, prepare_engineered_classification_data
from app_rating_classifier.models import ClassificationPipeline
from app_rating_classifier.evaluation import ModelEvaluator, generate_summary_report


def print_progress(step, total, message):
    """打印进度信息"""
    percent = (step / total) * 100
    bar = "█" * int(percent / 5) + "░" * (20 - int(percent / 5))
    print(f"\r[{bar}] {step}/{total} - {message:<50}", end="", flush=True)


def main():
    """
    主程序流程 - 方案D（特征工程）
    """
    print("\n" + "=" * 80)
    print("应用评分分类模型（方案D：特征工程优化）")
    print("使用工程化特征的贝叶斯超参数优化")
    print("=" * 80)
    
    total_steps = 7
    
    # 1. 数据加载
    print_progress(1, total_steps, "加载数据...")
    file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
    df = load_data(file_path)
    print(f"\n✓ 数据加载完成: {df.shape[0]} 行，{df.shape[1]} 列")
    
    # 2. 数据清洗
    print_progress(2, total_steps, "清洗数据...")
    df_clean = clean_data(df)
    removed = df.shape[0] - df_clean.shape[0]
    print(f"\n✓ 数据清洗完成: {df_clean.shape[0]} 行（移除了 {removed} 行）")
    
    # 3. 特征工程
    print_progress(3, total_steps, "执行特征工程...")
    print("\n✓ 开始特征工程处理...")
    df_engineered = engineer_features(df_clean)
    print(f"✓ 特征工程完成：从 {df_clean.shape[1]} 个原始特征 → {df_engineered.shape[1]} 个特征")
    
    # 4. 数据准备
    print_progress(4, total_steps, "准备分类数据...")
    data_dict = prepare_engineered_classification_data(df_engineered, target_col='Rating')
    print(f"\n✓ 数据准备完成")
    
    print(f"\n" + "=" * 80)
    print("特征工程摘要")
    print("=" * 80)
    print(f"新增特征总数: {data_dict['feature_count']}")
    print(f"特征列表:")
    for i, feat in enumerate(data_dict['selected_features'], 1):
        print(f"  {i:2d}. {feat}")
    
    print(f"\n分类数据准备摘要")
    print("=" * 80)
    print(f"训练集大小: {data_dict['X_train'].shape}")
    print(f"测试集大小: {data_dict['X_test'].shape}")
    print(f"类别数量: {data_dict['n_classes']}")
    print(f"\n类别映射:")
    for i, name in enumerate(data_dict['class_names']):
        count = (data_dict['y_train'] == i).sum()
        pct = count / len(data_dict['y_train']) * 100
        print(f"  {i} -> {name}: {count} ({pct:.1f}%)")
    
    # 5. 模型训练和优化
    print_progress(5, total_steps, "训练分类模型（贝叶斯优化）...")
    print("\n")  # 换行，因为模型训练会有自己的输出
    pipeline = ClassificationPipeline(n_trials=100)
    
    pipeline.train_all_models(
        data_dict['X_train'],
        data_dict['X_test'],
        data_dict['y_train'],
        data_dict['y_test']
    )
    
    # 6. 模型评估
    print_progress(6, total_steps, "生成评估报告...")
    print("\n")
    pipeline.print_summary()
    
    evaluator = ModelEvaluator(
        pipeline.models,
        pipeline.results,
        data_dict['class_names']
    )
    
    evaluator.print_comparison_table()
    
    # 7. 保存结果
    print_progress(7, total_steps, "保存结果...")
    output_dir = '/Users/zhangyi/Desktop/ind ass'
    report_file = os.path.join(output_dir, '分类模型总结报告_方案D.md')
    generate_summary_report(pipeline, data_dict, report_file)
    
    print("\n\n" + "=" * 80)
    print("✅ 模型训练和评估完成！")
    print("=" * 80)
    print(f"\n📊 结果已保存到: {report_file}")
    print(f"\n🔧 特征工程优化内容：")
    print(f"  ① Reviews → Reviews_bracket (分箱) + Reviews_numeric + Reviews_Installs_ratio")
    print(f"  ② Size → Size_bracket (分箱) + Size_numeric + Size_Price_product")
    print(f"  ③ Installs → Installs_bracket (分箱) + Installs_numeric")
    print(f"  ④ Price → Price_bracket (分箱) + is_paid (付费标记) + Price_numeric")
    print(f"  ⑤ Last Updated → days_since_update + update_freshness (新鲜度)")
    print(f"  ⑥ Genres → genres_count (类型数量)")
    print(f"  ⑦ Content Rating → content_risk_level (风险等级)")
    
    return pipeline, data_dict, evaluator


if __name__ == "__main__":
    start_time = time.time()
    try:
        pipeline, data_dict, evaluator = main()
        elapsed_time = time.time() - start_time
        print(f"\n⏱️  总耗时: {elapsed_time:.2f} 秒")
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
