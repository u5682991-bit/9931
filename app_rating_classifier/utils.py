"""
数据处理和工具函数
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings

warnings.filterwarnings('ignore')


def load_data(file_path):
    """
    加载Excel数据文件
    
    参数:
        file_path (str): 数据文件路径
        
    返回:
        pd.DataFrame: 加载的数据
    """
    df = pd.read_excel(file_path)
    return df


def clean_data(df):
    """
    数据清洗：移除重复值，使用混合策略处理缺失值
    
    参数:
        df (pd.DataFrame): 原始数据
        
    返回:
        pd.DataFrame: 清洗后的数据
    """
    df_clean = df.copy()
    
    # 1. 移除重复值
    df_clean = df_clean.drop_duplicates()
    
    # 2. 混合策略处理缺失值
    
    # 2.1 删除 Rating 缺失的行（目标变量必须有值）
    df_clean = df_clean.dropna(subset=['Rating'])
    
    # 2.2 分类特征用众数填充
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_val = df_clean[col].mode()
            if len(mode_val) > 0:
                df_clean[col].fillna(mode_val[0], inplace=True)
            else:
                df_clean[col].fillna('Unknown', inplace=True)
    
    # 2.3 数值特征用中位数填充（如果有）
    numeric_cols = df_clean.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
    
    return df_clean


def encode_features(df, categorical_cols):
    """
    对分类特征进行标签编码
    
    参数:
        df (pd.DataFrame): 数据框
        categorical_cols (list): 分类列名列表
        
    返回:
        tuple: (编码后的数据框, 编码器字典)
    """
    df_encoded = df.copy()
    le_dict = {}
    
    for col in categorical_cols:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
        le_dict[col] = le
    
    return df_encoded, le_dict


def standardize_features(X_train, X_test):
    """
    对特征进行标准化
    
    参数:
        X_train (pd.DataFrame): 训练特征
        X_test (pd.DataFrame): 测试特征
        
    返回:
        tuple: (标准化后的训练特征, 标准化后的测试特征, 标准化器)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, scaler


def categorize_rating(rating):
    """
    将连续的评分转换为分类标签
    
    参数:
        rating (float): 评分值
        
    返回:
        str: 分类标签
    """
    if rating < 3.5:
        return '低分 (< 3.5)'
    elif rating < 4.0:
        return '中分 (3.5-4.0)'
    elif rating < 4.5:
        return '高分 (4.0-4.5)'
    else:
        return '很高分 (≥ 4.5)'


def prepare_classification_data(df_encoded, feature_cols, categorical_cols, target_col):
    """
    为分类模型准备数据
    
    参数:
        df_encoded (pd.DataFrame): 编码后的数据框
        feature_cols (list): 特征列名
        categorical_cols (list): 分类列名
        target_col (str): 目标列名
        
    返回:
        dict: 包含所有必要数据的字典
    """
    # 获取特征和目标
    X = df_encoded[feature_cols].copy()
    y = df_encoded[target_col].copy()
    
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
        'n_classes': len(le_target.classes_)
    }


def print_data_summary(data_dict):
    """
    打印数据摘要信息
    
    参数:
        data_dict (dict): 准备好的数据字典
    """
    print("\n" + "=" * 80)
    print("分类数据准备摘要")
    print("=" * 80)
    print(f"训练集大小: {data_dict['X_train'].shape}")
    print(f"测试集大小: {data_dict['X_test'].shape}")
    print(f"类别数量: {data_dict['n_classes']}")
    print(f"\n类别映射:")
    for i, name in enumerate(data_dict['class_names']):
        count = (data_dict['y_train'] == i).sum()
        pct = count / len(data_dict['y_train']) * 100
        print(f"  {i} -> {name}: {count} ({pct:.1f}%)")


def prepare_classification_data_with_feature_selection(df_encoded, all_feature_cols, categorical_cols, target_col, selected_features=None):
    """
    为分类模型准备数据，支持特征选择
    
    参数:
        df_encoded (pd.DataFrame): 编码后的数据框
        all_feature_cols (list): 所有特征列名
        categorical_cols (list): 分类列名
        target_col (str): 目标列名
        selected_features (list): 要选择的特征，如果为None则使用所有特征
        
    返回:
        dict: 包含所有必要数据的字典
    """
    # 获取特征和目标
    X = df_encoded[all_feature_cols].copy()
    y = df_encoded[target_col].copy()
    
    # 如果指定了特征选择，则只保留选中的特征
    if selected_features is not None:
        X = X[selected_features]
    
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
        'selected_features': selected_features if selected_features is not None else all_feature_cols
    }
