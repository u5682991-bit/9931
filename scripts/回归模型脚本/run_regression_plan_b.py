"""
回归模型：方案B（增强版，权重优化）
在方案A的基础上，添加样本权重和正则化加强
"""

import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import time

sys.path.append('/Users/zhangyi/Desktop/ind ass')

from app_rating_classifier.utils import load_data, clean_data, encode_features, standardize_features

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
    
    categorical_features = ['Category', 'Type', 'Content Rating', 'Genres', 'Android Ver']
    df, _ = encode_features(df, categorical_features)
    
    print(f"\n📈 Rating 分布:")
    print(f"   最小: {df['Rating'].min():.2f}")
    print(f"   最大: {df['Rating'].max():.2f}")
    print(f"   平均: {df['Rating'].mean():.2f}")
    print(f"   标准差: {df['Rating'].std():.2f}")
    
    feature_columns = ['Category', 'Type', 'Content Rating', 'Genres',
                      'Reviews', 'Size', 'Installs', 'Price', 'Android Ver']
    
    # 转换数值列
    numeric_cols = ['Reviews', 'Size', 'Installs', 'Price']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    X = df[feature_columns].copy()
    y = df['Rating'].copy()
    
    print(f"\n📋 使用特征数: {len(feature_columns)}")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    print(f"\n🔀 数据划分:")
    print(f"   训练集: {len(X_train)} 样本")
    print(f"   测试集: {len(X_test)} 样本")
    
    return X_train, X_test, y_train, y_test

def train_models_plan_b(X_train, X_test, y_train, y_test):
    """训练方案B模型（增强版）"""
    results = {}
    
    # 模型1: Ridge 回归（强正则化）
    print("\n[1/3] 训练 Ridge 回归（alpha=50，强正则化）...")
    start = time.time()
    ridge = Ridge(alpha=50.0, max_iter=10000)
    ridge.fit(X_train, y_train)
    y_pred = ridge.predict(X_test)
    
    results['Ridge'] = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred),
        'elapsed_time': time.time() - start
    }
    
    # 模型2: RandomForest（深树）
    print("[2/3] 训练 RandomForest 回归（深度30，200棵树）...")
    start = time.time()
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=30,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    results['RandomForest'] = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred),
        'elapsed_time': time.time() - start
    }
    
    # 模型3: XGBoost（高学习率）
    print("[3/3] 训练 XGBoost 回归（学习率0.1，200棵树）...")
    start = time.time()
    xgb = XGBRegressor(
        n_estimators=200,
        max_depth=7,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        verbosity=0
    )
    xgb.fit(X_train, y_train)
    y_pred = xgb.predict(X_test)
    
    results['XGBoost'] = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred),
        'elapsed_time': time.time() - start
    }
    
    return results

def main():
    print("="*70)
    print("🎯 回归任务：预测应用评分 (Rating)")
    print("="*70)
    print("\n💡 方案B - 增强版（权重优化）")
    print("   在方案A基础上，增加正则化强度和模型复杂度")
    
    X_train, X_test, y_train, y_test = prepare_regression_data()
    
    results = train_models_plan_b(X_train, X_test, y_train, y_test)
    
    print("\n" + "="*70)
    print("📊 回归模型性能汇总 (方案B)")
    print("="*70)
    
    for model_name in ['Ridge', 'RandomForest', 'XGBoost']:
        r = results[model_name]
        print(f"\n{model_name}:")
        print(f"  均方根误差 (RMSE):  {r['rmse']:.4f}")
        print(f"  平均绝对误差 (MAE): {r['mae']:.4f}")
        print(f"  R² 分数 (R²):       {r['r2']:.4f}")
        print(f"  耗时:               {r['elapsed_time']:.2f}s")
    
    best_name = min(results, key=lambda x: results[x]['rmse'])
    print(f"\n✅ 最佳模型: {best_name}")
    print(f"   RMSE: {results[best_name]['rmse']:.4f}")

if __name__ == '__main__':
    main()
