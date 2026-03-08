"""
应用评分分类模型主程序
使用逻辑回归、随机森林、XGBoost 三个经典分类算法进行应用评分分类预测
"""

import sys
import os
import time

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app_rating_classifier.utils import (
    load_data, clean_data, encode_features, 
    prepare_classification_data, print_data_summary
)
from app_rating_classifier.models import ClassificationPipeline
from app_rating_classifier.evaluation import ModelEvaluator, generate_summary_report


def print_progress(step, total, message):
    """打印进度信息"""
    percent = (step / total) * 100
    bar = "█" * int(percent / 5) + "░" * (20 - int(percent / 5))
    print(f"\r[{bar}] {step}/{total} - {message:<50}", end="", flush=True)


def main():
    """
    主程序流程
    """
    print("\n" + "=" * 80)
    print("应用评分分类模型")
    print("使用三个经典分类算法的贝叶斯超参数优化")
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
    
    # 3. 特征编码
    print_progress(3, total_steps, "编码特征...")
    numeric_cols = df_clean.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
    
    target_col = 'Rating'
    feature_cols = [col for col in df_clean.columns if col != target_col]
    categorical_feature_cols = [col for col in categorical_cols if col != target_col]
    
    df_encoded, le_dict = encode_features(df_clean, categorical_feature_cols)
    print(f"\n✓ 特征编码完成: {len(categorical_feature_cols)} 个分类特征已编码")
    
    # 4. 数据准备
    print_progress(4, total_steps, "准备分类数据...")
    data_dict = prepare_classification_data(
        df_encoded, feature_cols, categorical_feature_cols, target_col
    )
    print(f"\n✓ 数据准备完成")
    print_data_summary(data_dict)
    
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
    report_file = os.path.join(output_dir, '分类模型总结报告.md')
    generate_summary_report(pipeline, data_dict, report_file)
    
    print("\n\n" + "=" * 80)
    print("✅ 模型训练和评估完成！")
    print("=" * 80)
    print(f"\n📊 结果已保存到: {report_file}")
    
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
