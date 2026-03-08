"""
回归模型：方案D（特征工程版）
创建20个衍生特征来增强模型表现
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
import pandas as pd

sys.path.append('/Users/zhangyi/Desktop/ind ass')

from app_rating_classifier.utils import load_data, clean_data, encode_features

def create_engineered_features(df):
    """为回归创建工程特征"""
    df = df.copy()
    
    # 先转换数值列
    numeric_cols = ['Reviews', 'Size', 'Installs', 'Price']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    # 1. 数值特征的分组
    df['Reviews_bracket'] = pd.cut(df['Reviews'], bins=5, labels=False, duplicates='drop')
    df['Size_bracket'] = pd.cut(df['Size'], bins=5, labels=False, duplicates='drop')
    df['Installs_bracket'] = pd.cut(df['Installs'], bins=5, labels=False, duplicates='drop')
    df['Price_bracket'] = pd.cut(df['Price'], bins=5, labels=False, duplicates='drop')
    
    # 2. 更新新鲜度
    from datetime import datetime
    df['Last_Updated'] = pd.to_datetime(df.get('Last Updated', datetime.now()), errors='coerce')
    df['update_freshness'] = (datetime.now() - df['Last_Updated']).dt.days
    
    # 3. 是否付费
    df['is_paid'] = (df['Type'] == 'Paid').astype(int)
    
    # 4. 内容风险等级
    risk_mapping = {'Everyone': 1, 'Everyone 10+': 2, 'Everyone 12+': 3, 
                   'Everyone 16+': 4, 'Everyone 18+': 5}
    df['content_risk_level'] = df['Content Rating'].map(risk_mapping).fillna(3)
    
    # 5. 流派数量（处理Genres为字符串）
    df['genres_count'] = df['Genres'].astype(str).str.split(';').str.len()
    
    # 6. 数值化处理
    df['Reviews_numeric'] = df['Reviews'].fillna(0)
    df['Size_numeric'] = df['Size'].fillna(0)
    df['Installs_numeric'] = df['Installs'].fillna(0)
    df['Price_numeric'] = df['Price'].fillna(0)
    
    # 7. 交互特征
    df['Reviews_Installs_ratio'] = (df['Reviews_numeric'] + 1) / (df['Installs_numeric'] + 1)
    df['Size_Price_product'] = df['Size_numeric'] * df['Price_numeric']
    
    return df

def prepare_regression_data_engineered(data_file='data/DSML Individual Coursework Dataset2526.xlsx'):
    """准备回归数据（特征工程版）"""
    df = load_data(data_file)
    print(f"📊 原始数据: {len(df)} 行")
    
    df = clean_data(df)
    print(f"✅ 清理后数据: {len(df)} 行")
    
    # 处理 Size 列
    if 'Size' in df.columns:
        df['Size'] = df['Size'].astype(str).str.replace('M', '').str.replace('k', '')
        df['Size'] = pd.to_numeric(df['Size'], errors='coerce').fillna(0)
    
    # 编码基础特征
    categorical_features = ['Category', 'Type', 'Content Rating', 'Genres', 'Android Ver']
    df, _ = encode_features(df, categorical_features)
    
    # 创建工程特征
    print("\n🔧 创建工程特征...")
    df = create_engineered_features(df)
    
    # 处理所有数值列
    numeric_cols = ['Reviews_numeric', 'Size_numeric', 'Installs_numeric', 'Price_numeric']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
    
    print(f"\n📈 Rating 分布:")
    print(f"   最小: {df['Rating'].min():.2f}")
    print(f"   最大: {df['Rating'].max():.2f}")
    print(f"   平均: {df['Rating'].mean():.2f}")
    
    # 20个工程特征
    feature_columns = [
        'Category', 'Type', 'Content Rating', 'Genres', 'Android Ver',  # 5个
        'Reviews_bracket', 'Size_bracket', 'Installs_bracket', 'Price_bracket', 'update_freshness',  # 5个
        'is_paid', 'content_risk_level', 'genres_count', 'Reviews_numeric', 'Size_numeric',  # 5个
        'Installs_numeric', 'Price_numeric', 'Reviews_Installs_ratio', 'Size_Price_product'  # 4个
    ]
    
    X = df[feature_columns].copy()
    X = X.fillna(0)  # 填充任何剩余的NaN
    y = df['Rating'].copy()
    
    print(f"\n📋 使用特征数: {len(feature_columns)} (工程特征)")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    print(f"\n🔀 数据划分:")
    print(f"   训练集: {len(X_train)} 样本")
    print(f"   测试集: {len(X_test)} 样本")
    
    return X_train, X_test, y_train, y_test

def train_models_plan_d(X_train, X_test, y_train, y_test):
    """训练方案D模型"""
    results = {}
    
    print("\n[1/3] 训练 Ridge 回归...")
    start = time.time()
    ridge = Ridge(alpha=15.0, max_iter=10000)
    ridge.fit(X_train, y_train)
    y_pred = ridge.predict(X_test)
    
    results['Ridge'] = {
        'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
        'mae': mean_absolute_error(y_test, y_pred),
        'r2': r2_score(y_test, y_pred),
        'elapsed_time': time.time() - start
    }
    
    print("[2/3] 训练 RandomForest 回归...")
    start = time.time()
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=25,
        min_samples_split=3,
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
    
    print("[3/3] 训练 XGBoost 回归...")
    start = time.time()
    xgb = XGBRegressor(
        n_estimators=200,
        max_depth=8,
        learning_rate=0.08,
        subsample=0.85,
        colsample_bytree=0.85,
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
    print("\n💡 方案D - 特征工程版（20个特征）")
    print("   创建衍生特征来增强模型表现")
    
    X_train, X_test, y_train, y_test = prepare_regression_data_engineered()
    
    results = train_models_plan_d(X_train, X_test, y_train, y_test)
    
    print("\n" + "="*70)
    print("📊 回归模型性能汇总 (方案D)")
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
