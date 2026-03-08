"""
交叉验证扩展模块
为分类和回归模型添加交叉验证功能
"""

import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, KFold
from sklearn.metrics import make_scorer, accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
import time


class CrossValidationEvaluator:
    """交叉验证评估器"""
    
    @staticmethod
    def evaluate_classification(X, y, model_name='RandomForest', n_splits=5):
        """
        分类模型交叉验证评估
        
        参数:
            X: 特征矩阵
            y: 标签向量
            model_name: 模型名称 ('LogisticRegression', 'RandomForest', 'XGBoost')
            n_splits: K折数（默认5）
            
        返回:
            dict: 包含各折结果和统计信息
        """
        
        print(f"\n{'='*70}")
        print(f"分类模型交叉验证: {model_name} (K={n_splits})")
        print(f"{'='*70}")
        
        # 创建模型
        if model_name == 'LogisticRegression':
            model = LogisticRegression(C=1.0, solver='lbfgs', max_iter=500,
                                      class_weight='balanced', random_state=42, n_jobs=-1)
        elif model_name == 'RandomForest':
            model = RandomForestClassifier(n_estimators=200, max_depth=15,
                                          class_weight='balanced', random_state=42, n_jobs=-1)
        elif model_name == 'XGBoost':
            model = XGBClassifier(n_estimators=200, max_depth=7, learning_rate=0.1,
                                 random_state=42, n_jobs=-1, verbosity=0)
        else:
            raise ValueError(f"未知模型: {model_name}")
        
        # 定义评分指标
        scoring = {
            'accuracy': make_scorer(accuracy_score),
            'f1_weighted': make_scorer(f1_score, average='weighted'),
            'precision_weighted': make_scorer(precision_score, average='weighted'),
            'recall_weighted': make_scorer(recall_score, average='weighted')
        }
        
        # 创建交叉验证分割器（分层K折，保持类别比例）
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        # 执行交叉验证
        start_time = time.time()
        cv_results = cross_validate(model, X, y, cv=skf, scoring=scoring,
                                   return_train_score=True, n_jobs=-1)
        elapsed = time.time() - start_time
        
        # 整理结果
        results = {
            'model_name': model_name,
            'n_splits': n_splits,
            'elapsed_time': elapsed,
            'cv_results': cv_results
        }
        
        # 计算统计信息
        for metric in scoring.keys():
            test_scores = cv_results[f'test_{metric}']
            train_scores = cv_results[f'train_{metric}']
            
            results[f'{metric}_mean'] = test_scores.mean()
            results[f'{metric}_std'] = test_scores.std()
            results[f'{metric}_scores'] = test_scores  # 5个折的单独分数
            
            print(f"\n{metric}:")
            print(f"  测试集：{test_scores.mean():.4f} ± {test_scores.std():.4f}")
            print(f"  训练集：{train_scores.mean():.4f} ± {train_scores.std():.4f}")
            print(f"  各折详情：{' | '.join([f'{s:.4f}' for s in test_scores])}")
        
        print(f"\n执行耗时：{elapsed:.2f}s")
        print(f"{'='*70}\n")
        
        return results
    
    @staticmethod
    def evaluate_regression(X, y, model_name='XGBoost', n_splits=5):
        """
        回归模型交叉验证评估
        
        参数:
            X: 特征矩阵
            y: 目标值向量
            model_name: 模型名称 ('Ridge', 'RandomForest', 'XGBoost')
            n_splits: K折数（默认5）
            
        返回:
            dict: 包含各折结果和统计信息
        """
        
        print(f"\n{'='*70}")
        print(f"回归模型交叉验证: {model_name} (K={n_splits})")
        print(f"{'='*70}")
        
        # 创建模型
        if model_name == 'Ridge':
            model = Ridge(alpha=1.0)
        elif model_name == 'RandomForest':
            model = RandomForestRegressor(n_estimators=200, max_depth=15,
                                         random_state=42, n_jobs=-1)
        elif model_name == 'XGBoost':
            model = XGBRegressor(n_estimators=200, max_depth=7, learning_rate=0.1,
                               random_state=42, n_jobs=-1, verbosity=0)
        else:
            raise ValueError(f"未知模型: {model_name}")
        
        # 定义评分指标
        scoring = {
            'rmse': make_scorer(lambda y_true, y_pred: np.sqrt(mean_squared_error(y_true, y_pred)), greater_is_better=False),
            'mae': make_scorer(mean_absolute_error, greater_is_better=False),
            'r2': make_scorer(r2_score)
        }
        
        # 创建交叉验证分割器（普通K折）
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        
        # 执行交叉验证
        start_time = time.time()
        cv_results = cross_validate(model, X, y, cv=kf, scoring=scoring,
                                   return_train_score=True, n_jobs=-1)
        elapsed = time.time() - start_time
        
        # 整理结果
        results = {
            'model_name': model_name,
            'n_splits': n_splits,
            'elapsed_time': elapsed,
            'cv_results': cv_results
        }
        
        # 计算统计信息
        for metric in scoring.keys():
            test_scores = cv_results[f'test_{metric}']
            train_scores = cv_results[f'train_{metric}']
            
            # RMSE 和 MAE 是负数（sklearn惯例），需要取反
            if metric in ['rmse', 'mae']:
                test_scores = -test_scores
                train_scores = -train_scores
            
            results[f'{metric}_mean'] = test_scores.mean()
            results[f'{metric}_std'] = test_scores.std()
            results[f'{metric}_scores'] = test_scores  # 5个折的单独分数
            
            print(f"\n{metric}:")
            print(f"  测试集：{test_scores.mean():.4f} ± {test_scores.std():.4f}")
            print(f"  训练集：{train_scores.mean():.4f} ± {train_scores.std():.4f}")
            print(f"  各折详情：{' | '.join([f'{s:.4f}' for s in test_scores])}")
        
        print(f"\n执行耗时：{elapsed:.2f}s")
        print(f"{'='*70}\n")
        
        return results


# 使用示例
if __name__ == '__main__':
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    
    # 示例：分类
    print("\n示例：分类交叉验证")
    iris = load_iris()
    X, y = iris.data, iris.target
    
    evaluator = CrossValidationEvaluator()
    
    # 分类评估
    clf_results = evaluator.evaluate_classification(X, y, 'RandomForest', n_splits=5)
    print(f"分类最终准确率：{clf_results['accuracy_mean']:.4f}")
    
    # 回归评估（用连续目标）
    y_reg = iris.data[:, 0]  # 用第一列作为连续目标
    reg_results = evaluator.evaluate_regression(X, y_reg, 'XGBoost', n_splits=5)
    print(f"回归最终R²：{reg_results['r2_mean']:.4f}")
