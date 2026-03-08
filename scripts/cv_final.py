#!/usr/bin/env python3
"""
最简化的交叉验证脚本 - 使用基础数据处理
"""

import sys
sys.path.insert(0, '/Users/zhangyi/Desktop/ind ass')

from app_rating_classifier.cross_validation import CrossValidationEvaluator
from app_rating_classifier.utils import load_data, clean_data, encode_features
from sklearn.preprocessing import StandardScaler
import numpy as np
from datetime import datetime

print("\n" + "="*80)
print("🚀 Google Play 应用评分预测 - 交叉验证运行")
print("="*80)
print(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

# 加载数据
file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
df = load_data(file_path)
print(f"📊 原始数据：{df.shape[0]} 行 × {df.shape[1]} 列")

df_clean = clean_data(df)
print(f"✅ 清理后数据：{df_clean.shape[0]} 行\n")

# 特征编码
categorical_features = ['Category', 'Type', 'Content Rating', 'Genres', 'Android Ver']
df_encoded, _ = encode_features(df_clean, categorical_features)

# ============ 分类任务 ============
print("="*80)
print("分类任务 - 5折交叉验证")
print("="*80)

feature_cols = [col for col in df_encoded.columns if col != 'Rating']
X_clf = df_encoded[feature_cols].values.astype(float)
y_clf = df_encoded['Rating'].values.astype(int)

# 标准化
scaler_clf = StandardScaler()
X_clf_scaled = scaler_clf.fit_transform(X_clf)

print(f"特征数：{X_clf_scaled.shape[1]}")
print(f"样本数：{X_clf_scaled.shape[0]}")
print(f"类别数：{len(np.unique(y_clf))}\n")

evaluator = CrossValidationEvaluator()
clf_results = {}

for model_name in ['LogisticRegression', 'RandomForest', 'XGBoost']:
    print(f"正在评估 {model_name}...")
    try:
        results = evaluator.evaluate_classification(X_clf_scaled, y_clf, model_name, n_splits=5)
        clf_results[model_name] = results
        print(f"✅ 准确率：{results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f}\n")
    except Exception as e:
        print(f"❌ 错误：{str(e)[:100]}\n")

# ============ 回归任务 ============
print("\n" + "="*80)
print("回归任务 - 5折交叉验证")
print("="*80)

feature_cols_reg = ['Category', 'Type', 'Content Rating', 'Genres',
                    'Reviews', 'Size', 'Installs', 'Price', 'Android Ver']
X_reg = df_encoded[feature_cols_reg].values.astype(float)
y_reg = df_encoded['Rating'].values

# 标准化
scaler_reg = StandardScaler()
X_reg_scaled = scaler_reg.fit_transform(X_reg)

print(f"特征数：{X_reg_scaled.shape[1]}")
print(f"样本数：{X_reg_scaled.shape[0]}")
print(f"目标范围：[{y_reg.min():.2f}, {y_reg.max():.2f}]\n")

reg_results = {}

for model_name in ['Ridge', 'RandomForest', 'XGBoost']:
    print(f"正在评估 {model_name}...")
    try:
        results = evaluator.evaluate_regression(X_reg_scaled, y_reg, model_name, n_splits=5)
        reg_results[model_name] = results
        print(f"✅ RMSE：{results['rmse_mean']:.4f} ± {results['rmse_std']:.4f}\n")
    except Exception as e:
        print(f"❌ 错误：{str(e)[:100]}\n")

# ============ 生成结果文档 ============
print("="*80)
print("保存结果")
print("="*80)

# 生成分类文档
if clf_results:
    best_clf = max(clf_results.items(), key=lambda x: x[1]['accuracy_mean'])
    clf_doc = f"""# 🎯 Classification - 分类任务（5折交叉验证）

## 🏆 最优方案：{best_clf[0]}

| 指标 | 数值 |
|-----|-----|
| **准确率** | **{best_clf[1]['accuracy_mean']:.4f}** ± {best_clf[1]['accuracy_std']:.4f} |
| **F1分数** | **{best_clf[1]['f1_weighted_mean']:.4f}** |

## 模型对比

| 模型 | 准确率 | F1分数 | 耗时 |
|------|--------|--------|------|
"""
    for model_name in sorted(clf_results.keys()):
        res = clf_results[model_name]
        mark = " ← 最优" if model_name == best_clf[0] else ""
        clf_doc += f"| {model_name} | {res['accuracy_mean']:.4f}±{res['accuracy_std']:.4f} | {res['f1_weighted_mean']:.4f} | {res['elapsed_time']:.2f}s |{mark}\n"
    
    clf_doc += f"\n---\n\n**更新时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    
    with open('/Users/zhangyi/Desktop/ind ass/docs/2_Classification.md', 'w') as f:
        f.write(clf_doc)
    print("✅ 已保存：docs/2_Classification.md")

# 生成回归文档
if reg_results:
    best_reg = min(reg_results.items(), key=lambda x: x[1]['rmse_mean'])
    reg_doc = f"""# 📉 Regression - 回归任务（5折交叉验证）

## 🏆 最优方案：{best_reg[0]}

| 指标 | 数值 |
|-----|-----|
| **RMSE** | **{best_reg[1]['rmse_mean']:.4f}** ± {best_reg[1]['rmse_std']:.4f} |
| **R²** | **{best_reg[1]['r2_mean']:.4f}** |

## 模型对比

| 模型 | RMSE | R² | 耗时 |
|------|------|-----|------|
"""
    for model_name in sorted(reg_results.keys()):
        res = reg_results[model_name]
        mark = " ← 最优" if model_name == best_reg[0] else ""
        reg_doc += f"| {model_name} | {res['rmse_mean']:.4f}±{res['rmse_std']:.4f} | {res['r2_mean']:.4f} | {res['elapsed_time']:.2f}s |{mark}\n"
    
    reg_doc += f"\n---\n\n**更新时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    
    with open('/Users/zhangyi/Desktop/ind ass/docs/3_Regression.md', 'w') as f:
        f.write(reg_doc)
    print("✅ 已保存：docs/3_Regression.md")

print("\n" + "="*80)
print("✅ 完成！")
print("="*80)
print(f"完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
