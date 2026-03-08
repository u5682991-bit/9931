"""
回归模型可视化脚本 - 预测散点图和残差分析
"""

import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

sys.path.append('/Users/zhangyi/Desktop/ind ass')

from app_rating_classifier.utils import load_data, clean_data, encode_features
from app_rating_classifier.models import RegressionPipeline, VisualizationTools

def prepare_regression_data(data_file='data/DSML Individual Coursework Dataset2526.xlsx'):
    """准备回归数据"""
    df = load_data(data_file)
    print(f"📊 原始数据: {len(df)} 行")
    
    df = clean_data(df)
    print(f"✅ 清理后数据: {len(df)} 行")
    
    # 处理 Size 列
    if 'Size' in df.columns:
        df['Size'] = df['Size'].astype(str).str.replace('M', '').str.replace('k', '')
        df['Size'] = pd.to_numeric(df['Size'], errors='coerce').fillna(0)
    
    # 编码分类特征
    categorical_features = ['Category', 'Type', 'Content Rating', 'Genres', 'Android Ver']
    df, _ = encode_features(df, categorical_features)
    
    # 分离特征和目标
    feature_columns = ['Category', 'Type', 'Content Rating', 'Genres',
                      'Reviews', 'Size', 'Installs', 'Price', 'Android Ver']
    
    numeric_cols = ['Reviews', 'Size', 'Installs', 'Price']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    X = df[feature_columns].copy()
    y = df['Rating'].copy()
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    print(f"📋 使用特征数: {len(feature_columns)}")
    print(f"🔀 数据划分: 训练集 {len(X_train)}, 测试集 {len(X_test)}")
    
    return X_train, X_test, y_train, y_test

def main():
    print("\n" + "="*80)
    print("🎨 回归模型可视化 - 预测散点图和残差分析")
    print("="*80)
    
    # 准备数据
    print("\n📊 准备回归数据...")
    X_train, X_test, y_train, y_test = prepare_regression_data()
    
    # 训练模型
    print("\n🤖 训练回归模型（方案A）...")
    pipeline = RegressionPipeline(n_trials=100)
    pipeline.train_all_models(X_train, X_test, y_train, y_test)
    
    pipeline.print_summary()
    
    # 生成可视化
    print("\n" + "="*80)
    print("📊 生成预测结果可视化...")
    print("="*80)
    
    output_dir = '/Users/zhangyi/Desktop/ind ass'
    
    for model_name in ['Ridge', 'RandomForest', 'XGBoost']:
        if model_name in pipeline.models:
            model = pipeline.models[model_name]
            y_pred = model.predict(X_test)
            
            # 预测散点图
            save_path = os.path.join(output_dir, f'预测散点图_{model_name}.png')
            print(f"\n▶ 生成 {model_name} 预测散点图...")
            VisualizationTools.plot_regression_prediction(
                y_test, y_pred, model_name, save_path=save_path
            )
            
            # 残差分析图
            save_path = os.path.join(output_dir, f'残差分析_{model_name}.png')
            print(f"▶ 生成 {model_name} 残差分析图...")
            VisualizationTools.plot_regression_residuals(
                y_test, y_pred, model_name, save_path=save_path
            )
    
    # 模型性能对比
    print("\n▶ 生成模型RMSE对比图...")
    rmse_dict = {}
    for model_name in ['Ridge', 'RandomForest', 'XGBoost']:
        if model_name in pipeline.results:
            rmse_dict[model_name] = pipeline.results[model_name]['rmse']
    
    save_path = os.path.join(output_dir, '模型RMSE对比.png')
    VisualizationTools.plot_model_comparison(rmse_dict, metric='RMSE', save_path=save_path)
    
    print("\n" + "="*80)
    print("✅ 可视化完成！")
    print("="*80)
    print(f"\n📁 生成的文件：")
    print(f"   • 预测散点图_Ridge.png")
    print(f"   • 预测散点图_RandomForest.png")
    print(f"   • 预测散点图_XGBoost.png")
    print(f"   • 残差分析_Ridge.png")
    print(f"   • 残差分析_RandomForest.png")
    print(f"   • 残差分析_XGBoost.png")
    print(f"   • 模型RMSE对比.png")
    print(f"\n💾 所有文件已保存到: {output_dir}")

if __name__ == "__main__":
    import os
    try:
        main()
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
