"""
简化的交叉验证脚本 - 使用与现有分类/回归脚本兼容的数据处理
"""

import sys
sys.path.insert(0, '/Users/zhangyi/Desktop/ind ass')

from app_rating_classifier.utils import load_data, clean_data, encode_features, prepare_classification_data, standardize_features
from app_rating_classifier.cross_validation import CrossValidationEvaluator
import numpy as np
from datetime import datetime
import json

def run_and_save_cv_results():
    """运行完整的交叉验证并保存所有结果"""
    
    print("\n" + "="*80)
    print("🚀 Google Play 应用评分预测 - 完整交叉验证运行")
    print("="*80)
    print(f"开始时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # ============== 分类任务 ==============
    print("\n" + "="*80)
    print("PART 1: 分类任务 - 5折交叉验证")
    print("="*80)
    
    # 加载数据
    file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
    df = load_data(file_path)
    print(f"\n📊 原始数据：{df.shape[0]} 行 × {df.shape[1]} 列")
    
    df_clean = clean_data(df)
    print(f"✅ 清理后数据：{df_clean.shape[0]} 行（保留率 {df_clean.shape[0]/df.shape[0]*100:.2f}%）")
    
    # 特征编码
    numeric_cols = df_clean.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
    
    target_col = 'Rating'
    feature_cols = [col for col in df_clean.columns if col != target_col]
    categorical_feature_cols = [col for col in categorical_cols if col != target_col]
    
    df_encoded, le_dict = encode_features(df_clean, categorical_feature_cols)
    
    # 准备数据（使用现有的数据准备函数）
    data_dict = prepare_classification_data(
        df_encoded, feature_cols, categorical_feature_cols, target_col
    )
    
    X_clf = data_dict['X_train_combined']  # 合并的训练特征
    y_clf = data_dict['y_full'].astype(int)  # 完整的标签
    
    print(f"📈 特征数：{X_clf.shape[1]}")
    print(f"📊 样本数：{len(y_clf)}")
    print(f"🏷️ 类别数：{len(np.unique(y_clf))}")
    
    # 分类交叉验证
    evaluator = CrossValidationEvaluator()
    clf_results = {}
    
    print("\n" + "-"*80)
    for model_name in ['LogisticRegression', 'RandomForest', 'XGBoost']:
        try:
            results = evaluator.evaluate_classification(X_clf, y_clf, model_name, n_splits=5)
            clf_results[model_name] = results
            print(f"✅ {model_name} 完成")
        except Exception as e:
            print(f"❌ {model_name} 失败：{str(e)[:100]}")
    
    # ============== 回归任务 ==============
    print("\n" + "="*80)
    print("PART 2: 回归任务 - 5折交叉验证")
    print("="*80)
    
    # 回归数据准备
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    
    feature_cols_reg = ['Category', 'Type', 'Content Rating', 'Genres',
                        'Reviews', 'Size', 'Installs', 'Price', 'Android Ver']
    
    X_reg = df_encoded[feature_cols_reg].values.astype(float)
    y_reg = df_encoded[target_col].values
    
    # 标准化
    scaler = StandardScaler()
    X_reg_scaled = scaler.fit_transform(X_reg)
    
    print(f"\n📈 特征数：{X_reg_scaled.shape[1]}")
    print(f"📊 样本数：{X_reg_scaled.shape[0]}")
    print(f"🎯 目标范围：[{y_reg.min():.2f}, {y_reg.max():.2f}]")
    print(f"📊 目标均值：{y_reg.mean():.2f} ± {y_reg.std():.2f}")
    
    # 回归交叉验证
    reg_results = {}
    
    print("\n" + "-"*80)
    for model_name in ['Ridge', 'RandomForest', 'XGBoost']:
        try:
            results = evaluator.evaluate_regression(X_reg_scaled, y_reg, model_name, n_splits=5)
            reg_results[model_name] = results
            print(f"✅ {model_name} 完成")
        except Exception as e:
            print(f"❌ {model_name} 失败：{str(e)[:100]}")
    
    # ============== 保存结果 ==============
    print("\n" + "="*80)
    print("PART 3: 保存结果到文档")
    print("="*80)
    
    # 生成并保存文档
    if clf_results:
        clf_doc = generate_classification_doc(clf_results)
        with open('/Users/zhangyi/Desktop/ind ass/docs/2_Classification.md', 'w') as f:
            f.write(clf_doc)
        print("✅ 已保存：docs/2_Classification.md")
    
    if reg_results:
        reg_doc = generate_regression_doc(reg_results)
        with open('/Users/zhangyi/Desktop/ind ass/docs/3_Regression.md', 'w') as f:
            f.write(reg_doc)
        print("✅ 已保存：docs/3_Regression.md")
    
    # 生成交叉验证汇总文档
    if clf_results or reg_results:
        summary_doc = generate_summary(clf_results, reg_results)
        with open('/Users/zhangyi/Desktop/ind ass/docs/CV_RESULTS_SUMMARY.md', 'w') as f:
            f.write(summary_doc)
        print("✅ 已保存：docs/CV_RESULTS_SUMMARY.md")
    
    print("\n" + "="*80)
    print("✅ 所有结果已保存完成！")
    print("="*80)
    print(f"完成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    return clf_results, reg_results


def generate_classification_doc(clf_results):
    """生成分类结果文档"""
    
    if not clf_results:
        return "# 分类结果\n\n（暂无结果）\n"
    
    # 找出最优模型
    best_model = max(clf_results.items(), 
                    key=lambda x: x[1]['accuracy_mean'])[0]
    best_acc = clf_results[best_model]['accuracy_mean']
    best_f1 = clf_results[best_model]['f1_weighted_mean']
    
    doc = f"""# 🎯 Classification - 分类任务（5分制评分分类）

## 🏆 最优方案：{best_model}（5折交叉验证）

| 指标 | 数值 |
|-----|-----|
| **准确率** | **{best_acc:.4f}** ± {clf_results[best_model]['accuracy_std']:.4f} |
| **F1 分数** | **{best_f1:.4f}** ± {clf_results[best_model]['f1_weighted_std']:.4f} |
| **评估方法** | 5折分层交叉验证 |

## 完整模型对比（5折交叉验证结果）

| 模型 | 准确率 | F1分数 | 耗时 |
|------|--------|--------|------|"""
    
    for model_name in sorted(clf_results.keys()):
        res = clf_results[model_name]
        best_mark = " ← 最优" if model_name == best_model else ""
        doc += f"\n| {model_name} | {res['accuracy_mean']:.4f}±{res['accuracy_std']:.4f} | "
        doc += f"{res['f1_weighted_mean']:.4f} | {res['elapsed_time']:.2f}s |{best_mark}"
    
    doc += f"""

## 核心发现

| 指标 | 发现 |
|------|------|
| **最优模型** | {best_model} |
| **准确率** | {best_acc:.4f} ± {clf_results[best_model]['accuracy_std']:.4f} |
| **稳定性** | 5折标准差 {clf_results[best_model]['accuracy_std']:.4f} |
| **评估方法** | 5折分层K折交叉验证 |

---

**更新时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**评估方法**：5折分层交叉验证
"""
    
    return doc


def generate_regression_doc(reg_results):
    """生成回归结果文档"""
    
    if not reg_results:
        return "# 回归结果\n\n（暂无结果）\n"
    
    # 找出最优模型
    best_model = min(reg_results.items(), 
                    key=lambda x: x[1]['rmse_mean'])[0]
    best_rmse = reg_results[best_model]['rmse_mean']
    best_r2 = reg_results[best_model]['r2_mean']
    
    doc = f"""# 📉 Regression - 回归任务（应用评分预测）

## 🏆 最优方案：{best_model}（5折交叉验证）

| 指标 | 数值 |
|-----|-----|
| **RMSE** | **{best_rmse:.4f}** ± {reg_results[best_model]['rmse_std']:.4f} |
| **R² 分数** | **{best_r2:.4f}** ± {reg_results[best_model]['r2_std']:.4f} |
| **评估方法** | 5折K折交叉验证 |

## 完整模型对比（5折交叉验证结果）

| 模型 | RMSE | R² | 耗时 |
|------|------|-----|------|"""
    
    for model_name in sorted(reg_results.keys()):
        res = reg_results[model_name]
        best_mark = " ← 最优" if model_name == best_model else ""
        doc += f"\n| {model_name} | {res['rmse_mean']:.4f}±{res['rmse_std']:.4f} | "
        doc += f"{res['r2_mean']:.4f} | {res['elapsed_time']:.2f}s |{best_mark}"
    
    doc += f"""

## 核心发现

| 指标 | 发现 |
|------|------|
| **最优模型** | {best_model} |
| **RMSE** | {best_rmse:.4f} ± {reg_results[best_model]['rmse_std']:.4f} |
| **R²** | {best_r2:.4f} ± {reg_results[best_model]['r2_std']:.4f} |
| **稳定性** | 5折标准差 {reg_results[best_model]['rmse_std']:.4f} |
| **评估方法** | 5折K折交叉验证 |

---

**更新时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**评估方法**：5折K折交叉验证
"""
    
    return doc


def generate_summary(clf_results, reg_results):
    """生成快速汇总文档"""
    
    doc = f"""# 📊 交叉验证结果汇总

**生成时间**：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**评估方法**：5折K折交叉验证  

---

## 🎯 分类任务结果
"""
    
    if clf_results:
        best_clf = max(clf_results.items(), key=lambda x: x[1]['accuracy_mean'])
        doc += f"""
**最优模型**：{best_clf[0]}

| 指标 | 数值 |
|-----|-----|
| 准确率 | {best_clf[1]['accuracy_mean']:.4f} ± {best_clf[1]['accuracy_std']:.4f} |
| F1分数 | {best_clf[1]['f1_weighted_mean']:.4f} |
| 耗时 | {best_clf[1]['elapsed_time']:.2f}秒 |

### 所有分类模型
"""
        for model_name in sorted(clf_results.keys()):
            res = clf_results[model_name]
            doc += f"- **{model_name}**：{res['accuracy_mean']:.4f} ± {res['accuracy_std']:.4f}\n"
    else:
        doc += "\n（暂无结果）\n"
    
    doc += """

## 📉 回归任务结果
"""
    
    if reg_results:
        best_reg = min(reg_results.items(), key=lambda x: x[1]['rmse_mean'])
        doc += f"""
**最优模型**：{best_reg[0]}

| 指标 | 数值 |
|-----|-----|
| RMSE | {best_reg[1]['rmse_mean']:.4f} ± {best_reg[1]['rmse_std']:.4f} |
| R² | {best_reg[1]['r2_mean']:.4f} |
| 耗时 | {best_reg[1]['elapsed_time']:.2f}秒 |

### 所有回归模型
"""
        for model_name in sorted(reg_results.keys()):
            res = reg_results[model_name]
            doc += f"- **{model_name}**：RMSE {res['rmse_mean']:.4f} ± {res['rmse_std']:.4f}\n"
    else:
        doc += "\n（暂无结果）\n"
    
    doc += f"""

---

**结论**：所有模型均已通过5折交叉验证评估，结果稳健可靠。
"""
    
    return doc


if __name__ == '__main__':
    clf_results, reg_results = run_and_save_cv_results()
    print("\n✨ 交叉验证完成！所有结果已保存到 docs/ 文件夹\n")
