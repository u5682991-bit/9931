"""
回归模型：方案A（原始版，12个特征）
使用全部12个特征训练回归模型预测应用评分
"""

import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
sys.path.append('/Users/zhangyi/Desktop/ind ass')

from app_rating_classifier.utils import load_data, clean_data, encode_features, standardize_features
from app_rating_classifier.models import RegressionPipeline

def prepare_regression_data(data_file='data/DSML Individual Coursework Dataset2526.xlsx'):
    """准备回归数据"""
    # 加载和清理数据
    df = load_data(data_file)
    print(f"📊 原始数据: {len(df)} 行")
    
    df = clean_data(df)
    print(f"✅ 清理后数据: {len(df)} 行")
    
    # 处理 Size 列（去掉单位）
    if 'Size' in df.columns:
        df['Size'] = df['Size'].astype(str).str.replace('M', '').str.replace('k', '')
        df['Size'] = pd.to_numeric(df['Size'], errors='coerce').fillna(0)
    
    # 编码分类特征
    categorical_features = ['Category', 'Type', 'Content Rating', 'Genres', 'Android Ver']
    df, _ = encode_features(df, categorical_features)
    
    # 检查 Rating (目标变量)
    print(f"\n📈 Rating 分布:")
    print(f"   最小: {df['Rating'].min():.2f}")
    print(f"   最大: {df['Rating'].max():.2f}")
    print(f"   平均: {df['Rating'].mean():.2f}")
    print(f"   中位数: {df['Rating'].median():.2f}")
    
    # 分离特征和目标
    # 使用分类特征（已编码）和数值特征，排除高基数特征
    feature_columns = ['Category', 'Type', 'Content Rating', 'Genres',
                      'Reviews', 'Size', 'Installs', 'Price', 'Android Ver']
    
    # 转换数值列为float
    numeric_cols = ['Reviews', 'Size', 'Installs', 'Price']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    X = df[feature_columns].copy()
    y = df['Rating'].copy()
    
    print(f"\n📋 使用特征数: {len(feature_columns)}")
    print(f"   {feature_columns}")
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 划分训练/测试集 (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    print(f"\n🔀 数据划分:")
    print(f"   训练集: {len(X_train)} 样本")
    print(f"   测试集: {len(X_test)} 样本")
    
    return X_train, X_test, y_train, y_test

def main():
    print("="*70)
    print("🎯 回归任务：预测应用评分 (Rating)")
    print("="*70)
    print("\n💡 方案A - 原始版（12个特征）")
    print("   使用全部可用特征，不做特征工程")
    
    # 准备数据
    X_train, X_test, y_train, y_test = prepare_regression_data()
    
    # 训练模型
    pipeline = RegressionPipeline(n_trials=100)
    pipeline.train_all_models(X_train, X_test, y_train, y_test)
    
    # 打印汇总
    pipeline.print_summary()
    
    # 详细指标
    print("\n" + "="*70)
    print("📊 详细性能指标对比")
    print("="*70)
    
    comparison_data = []
    for model_name in ['Ridge', 'RandomForest', 'XGBoost']:
        if model_name in pipeline.results:
            results = pipeline.results[model_name]
            comparison_data.append({
                'Model': model_name,
                'RMSE': f"{results['rmse']:.4f}",
                'MAE': f"{results['mae']:.4f}",
                'R²': f"{results['r2']:.4f}",
                'Time': f"{results['elapsed_time']:.2f}s"
            })
    
    print("\n| 模型 | RMSE | MAE | R² | 耗时 |")
    print("|------|------|------|------|------|")
    for item in comparison_data:
        print(f"| {item['Model']:<14} | {item['RMSE']:<8} | {item['MAE']:<8} | {item['R²']:<8} | {item['Time']:<8} |")

if __name__ == '__main__':
    main()
