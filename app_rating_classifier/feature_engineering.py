"""
特征工程模块
从原始特征创建衍生特征以增强模型性能
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def engineer_features(df):
    """
    对数据进行特征工程，创建新的衍生特征
    
    参数:
        df (pd.DataFrame): 原始数据
        
    返回:
        pd.DataFrame: 添加了新特征的数据
    """
    df_eng = df.copy()
    
    # 1. Reviews 特征工程 - 转换为数值并创建分箱
    print("  ① 处理 Reviews 特征...")
    # Reviews 可能是数值或字符串，需要先转换
    df_eng['Reviews_numeric'] = pd.to_numeric(
        df_eng['Reviews'].astype(str).str.replace(',', ''), 
        errors='coerce'
    ).fillna(0)
    
    # 创建 Reviews 分箱特征
    df_eng['Reviews_bracket'] = pd.cut(df_eng['Reviews_numeric'], 
                                       bins=[0, 1000, 10000, 100000, float('inf')],
                                       labels=['low', 'medium', 'high', 'very_high'],
                                       include_lowest=True)
    
    # 2. Size 特征工程 - 转换为数值（MB）
    print("  ② 处理 Size 特征...")
    def parse_size(size_str):
        if pd.isna(size_str) or size_str == 'Varies with device':
            return 0
        size_str = str(size_str).strip()
        if 'M' in size_str:
            return float(size_str.replace('M', ''))
        elif 'k' in size_str:
            return float(size_str.replace('k', '')) / 1024
        elif 'G' in size_str:
            return float(size_str.replace('G', '')) * 1024
        return 0
    
    df_eng['Size_numeric'] = df_eng['Size'].apply(parse_size)
    
    # 创建 Size 分箱特征
    df_eng['Size_bracket'] = pd.cut(df_eng['Size_numeric'],
                                    bins=[0, 10, 50, 100, float('inf')],
                                    labels=['small', 'medium', 'large', 'very_large'],
                                    include_lowest=True)
    
    # 3. Installs 特征工程 - 转换为数值
    print("  ③ 处理 Installs 特征...")
    def parse_installs(installs_str):
        if pd.isna(installs_str) or installs_str == 'Free' or installs_str == 0:
            return 0
        installs_str = str(installs_str).replace('+', '').replace(',', '')
        try:
            return float(installs_str)
        except:
            return 0
    
    df_eng['Installs_numeric'] = df_eng['Installs'].apply(parse_installs)
    
    # 创建 Installs 分箱特征
    df_eng['Installs_bracket'] = pd.cut(df_eng['Installs_numeric'],
                                        bins=[0, 1000, 10000, 100000, 1000000, float('inf')],
                                        labels=['very_low', 'low', 'medium', 'high', 'very_high'],
                                        include_lowest=True)
    
    # 4. Price 特征工程 - 转换为数值
    print("  ④ 处理 Price 特征...")
    def parse_price(price_str):
        if pd.isna(price_str) or price_str == 'Free' or price_str == '0':
            return 0
        price_str = str(price_str).replace('$', '').strip()
        try:
            return float(price_str)
        except:
            return 0
    
    df_eng['Price_numeric'] = df_eng['Price'].apply(parse_price)
    
    # 创建 is_paid 特征（是否付费）
    df_eng['is_paid'] = (df_eng['Price_numeric'] > 0).astype(int)
    
    # 创建 Price 分箱特征
    df_eng['Price_bracket'] = pd.cut(df_eng['Price_numeric'],
                                     bins=[0, 0.01, 1, 5, float('inf')],
                                     labels=['free', 'cheap', 'medium', 'expensive'],
                                     include_lowest=True)
    
    # 5. 交互特征 - Reviews * Installs (受欢迎程度指标)
    print("  ⑤ 创建交互特征...")
    df_eng['Reviews_Installs_ratio'] = np.where(
        df_eng['Installs_numeric'] > 0,
        df_eng['Reviews_numeric'] / df_eng['Installs_numeric'],
        0
    )
    
    # 6. 交互特征 - Size * Price (应用价值指标)
    df_eng['Size_Price_product'] = df_eng['Size_numeric'] * df_eng['Price_numeric']
    
    # 7. 衍生特征 - 日期特征工程
    print("  ⑥ 处理时间特征...")
    df_eng['Last_Updated'] = pd.to_datetime(df_eng['Last Updated'], errors='coerce')
    df_eng['days_since_update'] = (pd.Timestamp('2026-03-02') - df_eng['Last_Updated']).dt.days
    df_eng['days_since_update'] = df_eng['days_since_update'].fillna(0).clip(0, 10000)
    
    # 创建时间更新分箱特征
    df_eng['update_freshness'] = pd.cut(df_eng['days_since_update'],
                                        bins=[0, 30, 180, 365, 1825, float('inf')],
                                        labels=['very_fresh', 'fresh', 'moderate', 'old', 'very_old'],
                                        include_lowest=True)
    
    # 8. 其他派生特征
    print("  ⑦ 创建其他衍生特征...")
    
    # Genres 数量
    df_eng['genres_count'] = df_eng['Genres'].str.split(';').str.len()
    
    # Content Rating 的风险等级
    content_risk = {
        'Everyone': 1,
        'Everyone 10+': 2,
        'Teen': 3,
        'Mature 17+': 4,
        'Adults only 18+': 5,
        'Unrated': 0
    }
    df_eng['content_risk_level'] = df_eng['Content Rating'].map(content_risk).fillna(0).astype(int)
    
    return df_eng


def prepare_engineered_classification_data(df_engineered, target_col='Rating'):
    """
    使用工程化特征准备分类数据
    
    参数:
        df_engineered (pd.DataFrame): 已进行特征工程的数据框
        target_col (str): 目标列名
        
    返回:
        tuple: (处理后的数据框, 选中的特征列表)
    """
    from app_rating_classifier.utils import categorize_rating, encode_features, StandardScaler, train_test_split, LabelEncoder
    
    # 选择要使用的特征
    selected_features = [
        # 原始特征
        'Category',
        'Type',
        'Content Rating',
        'Genres',
        'Android Ver',
        
        # 工程化特征
        'Reviews_bracket',
        'Size_bracket',
        'Installs_bracket',
        'Price_bracket',
        'is_paid',
        'update_freshness',
        'genres_count',
        'content_risk_level',
        
        # 数值特征
        'Reviews_numeric',
        'Size_numeric',
        'Installs_numeric',
        'Price_numeric',
        'days_since_update',
        'Reviews_Installs_ratio',
        'Size_Price_product'
    ]
    
    # 选择特征
    X = df_engineered[selected_features].copy()
    y = df_engineered[target_col].copy()
    
    # 编码所有分类特征
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
    
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        le_dict[col] = le
    
    # 填充缺失值
    X = X.fillna(0)
    
    # 将评分转换为分类标签
    y_classified = y.apply(categorize_rating)
    
    # 创建标签编码器
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y_classified)
    
    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 分层划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded,
        test_size=0.2,
        random_state=42,
        stratify=y_encoded
    )
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_classified': y_classified,
        'label_encoder': le_target,
        'feature_scaler': scaler,
        'class_names': le_target.classes_,
        'n_classes': len(le_target.classes_),
        'selected_features': selected_features,
        'feature_count': len(selected_features)
    }
