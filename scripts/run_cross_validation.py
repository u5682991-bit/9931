"""
分类和回归任务的交叉验证示例脚本
"""

import sys
sys.path.insert(0, '/Users/zhangyi/Desktop/ind ass')

from app_rating_classifier.utils import load_data, clean_data, encode_features
from app_rating_classifier.cross_validation import CrossValidationEvaluator
import pandas as pd
import numpy as np

def run_classification_cv():
    """运行分类交叉验证"""
    
    print("\n" + "="*80)
    print("应用评分分类 - 交叉验证评估")
    print("="*80)
    
    # 1. 加载和清理数据
    file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
    df = load_data(file_path)
    print(f"\n原始数据: {df.shape[0]} 行 × {df.shape[1]} 列")
    
    df_clean = clean_data(df)
    print(f"清理后数据: {df_clean.shape[0]} 行")
    
    # 2. 特征编码
    categorical_features = ['Category', 'Type', 'Content Rating', 'Genres', 'Android Ver']
    df_encoded, _ = encode_features(df_clean, categorical_features)
    
    # 3. 准备分类数据
    target_col = 'Rating'
    feature_cols = [col for col in df_encoded.columns if col != target_col]
    
    X = df_encoded[feature_cols].values
    y = df_encoded[target_col].values
    
    print(f"\n特征维度: {X.shape[1]}")
    print(f"样本数: {X.shape[0]}")
    print(f"类别数: {len(np.unique(y))}")
    
    # 4. 交叉验证评估三个模型
    evaluator = CrossValidationEvaluator()
    
    results_all = {}
    for model_name in ['LogisticRegression', 'RandomForest', 'XGBoost']:
        results = evaluator.evaluate_classification(X, y, model_name, n_splits=5)
        results_all[model_name] = results
    
    # 5. 汇总比较
    print("\n" + "="*80)
    print("分类模型交叉验证对比总结")
    print("="*80)
    print(f"\n{'模型':<20} {'准确率':<20} {'F1分数':<20} {'耗时':<10}")
    print("-"*70)
    
    for model_name, results in results_all.items():
        acc = results['accuracy_mean']
        f1 = results['f1_weighted_mean']
        time_taken = results['elapsed_time']
        print(f"{model_name:<20} {acc:.4f}±{results['accuracy_std']:.4f}   "
              f"{f1:.4f}±{results['f1_weighted_std']:.4f}   {time_taken:.2f}s")
    
    return results_all


def run_regression_cv():
    """运行回归交叉验证"""
    
    print("\n" + "="*80)
    print("应用评分回归 - 交叉验证评估")
    print("="*80)
    
    # 1. 加载和清理数据
    file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
    df = load_data(file_path)
    print(f"\n原始数据: {df.shape[0]} 行 × {df.shape[1]} 列")
    
    df_clean = clean_data(df)
    print(f"清理后数据: {df_clean.shape[0]} 行")
    
    # 2. 特征编码
    categorical_features = ['Category', 'Type', 'Content Rating', 'Genres', 'Android Ver']
    df_encoded, _ = encode_features(df_clean, categorical_features)
    
    # 3. 准备回归数据
    target_col = 'Rating'
    feature_cols = ['Category', 'Type', 'Content Rating', 'Genres',
                   'Reviews', 'Size', 'Installs', 'Price', 'Android Ver']
    
    X = df_encoded[feature_cols].values
    y = df_encoded[target_col].values
    
    print(f"\n特征维度: {X.shape[1]}")
    print(f"样本数: {X.shape[0]}")
    print(f"目标范围: [{y.min():.2f}, {y.max():.2f}]")
    
    # 4. 交叉验证评估三个模型
    evaluator = CrossValidationEvaluator()
    
    results_all = {}
    for model_name in ['Ridge', 'RandomForest', 'XGBoost']:
        results = evaluator.evaluate_regression(X, y, model_name, n_splits=5)
        results_all[model_name] = results
    
    # 5. 汇总比较
    print("\n" + "="*80)
    print("回归模型交叉验证对比总结")
    print("="*80)
    print(f"\n{'模型':<20} {'RMSE':<20} {'R²':<20} {'耗时':<10}")
    print("-"*70)
    
    for model_name, results in results_all.items():
        rmse = results['rmse_mean']
        r2 = results['r2_mean']
        time_taken = results['elapsed_time']
        print(f"{model_name:<20} {rmse:.4f}±{results['rmse_std']:.4f}   "
              f"{r2:.4f}±{results['r2_std']:.4f}   {time_taken:.2f}s")
    
    return results_all


if __name__ == '__main__':
    # 运行分类交叉验证
    clf_cv_results = run_classification_cv()
    
    # 运行回归交叉验证
    reg_cv_results = run_regression_cv()
    
    print("\n✅ 交叉验证完成！")
    print("\n关键观察:")
    print(f"  分类：RandomForest 准确率 {clf_cv_results['RandomForest']['accuracy_mean']:.4f}")
    print(f"  回归：XGBoost R² {reg_cv_results['XGBoost']['r2_mean']:.4f}")
