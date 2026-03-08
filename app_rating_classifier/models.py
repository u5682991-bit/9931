"""
分类模型构建和超参数优化
"""

import numpy as np
import optuna
from optuna.pruners import MedianPruner
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report
import warnings

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)


class ClassificationPipeline:
    """
    分类模型流程管理类
    
    支持三种经典分类算法：
    1. 逻辑回归 (Logistic Regression)
    2. 随机森林 (Random Forest)
    3. XGBoost
    """
    
    def __init__(self, n_trials=100):
        """
        初始化分类流程
        参数:
            n_trials (int): 贝叶斯优化的试验次数，默认100
        """
        self.n_trials = n_trials
        self.models = {}
        self.results = {}
        self.studies = {}
        
    def optimize_logistic_regression(self, X_train, X_test, y_train, y_test):
        """
        逻辑回归的贝叶斯超参数优化
        
        参数:
            X_train, X_test: 训练和测试特征
            y_train, y_test: 训练和测试标签
            
        返回:
            dict: 包含最佳参数和性能指标的字典
        """
        print("\n[1/3] 优化逻辑回归（处理类别不平衡）...")
        start_time = time.time()
        
        def objective(trial):
            C = trial.suggest_float('C', 0.001, 100, log=True)
            solver = trial.suggest_categorical('solver', ['lbfgs', 'liblinear'])
            max_iter = trial.suggest_int('max_iter', 100, 500)
            
            model = LogisticRegression(C=C, solver=solver, max_iter=max_iter, 
                                      class_weight='balanced',  # 处理类别不平衡
                                      random_state=42, n_jobs=-1)
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            return score
        
        study = optuna.create_study(direction='maximize', pruner=MedianPruner())
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        
        best_params = study.best_trial.params
        best_score = study.best_trial.value
        
        # 用最佳参数训练最终模型
        lr_model = LogisticRegression(**best_params, class_weight='balanced', 
                                     random_state=42, n_jobs=-1)
        lr_model.fit(X_train, y_train)
        y_pred = lr_model.predict(X_test)
        
        elapsed = time.time() - start_time
        
        results = self._compute_metrics(y_test, y_pred, 'LogisticRegression')
        results['best_params'] = best_params
        results['best_trial_score'] = best_score
        results['elapsed_time'] = elapsed
        
        self.models['LogisticRegression'] = lr_model
        self.results['LogisticRegression'] = results
        self.studies['LogisticRegression'] = study
        
        print(f"  最佳准确率: {best_score:.4f}")
        print(f"  最佳参数: {best_params}")
        print(f"  训练耗时: {elapsed:.2f}s")
        
        return results
    
    def optimize_random_forest(self, X_train, X_test, y_train, y_test):
        """
        随机森林的贝叶斯超参数优化（处理类别不平衡）
        """
        print("\n[2/3] 优化随机森林（处理类别不平衡）...")
        start_time = time.time()
        
        def objective(trial):
            n_estimators = trial.suggest_int('n_estimators', 50, 300)
            max_depth = trial.suggest_int('max_depth', 5, 20)
            min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
            min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
            max_features = trial.suggest_categorical('max_features', ['sqrt', 'log2'])
            
            model = RandomForestClassifier(
                n_estimators=n_estimators, max_depth=max_depth,
                min_samples_split=min_samples_split, min_samples_leaf=min_samples_leaf,
                max_features=max_features, class_weight='balanced',  # 处理类别不平衡
                random_state=42, n_jobs=-1
            )
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            return score
        
        study = optuna.create_study(direction='maximize', pruner=MedianPruner())
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        
        best_params = study.best_trial.params
        best_score = study.best_trial.value
        
        rf_model = RandomForestClassifier(**best_params, class_weight='balanced', 
                                         random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        y_pred = rf_model.predict(X_test)
        
        elapsed = time.time() - start_time
        
        results = self._compute_metrics(y_test, y_pred, 'RandomForest')
        results['best_params'] = best_params
        results['best_trial_score'] = best_score
        results['elapsed_time'] = elapsed
        
        self.models['RandomForest'] = rf_model
        self.results['RandomForest'] = results
        self.studies['RandomForest'] = study
        
        print(f"  最佳准确率: {best_score:.4f}")
        print(f"  最佳参数: {best_params}")
        print(f"  训练耗时: {elapsed:.2f}s")
        
        return results
    
    def optimize_xgboost(self, X_train, X_test, y_train, y_test):
        """
        XGBoost 的贝叶斯超参数优化（处理类别不平衡）
        """
        print("\n[3/3] 优化 XGBoost（处理类别不平衡）...")
        start_time = time.time()
        
        # 计算类别权重
        from sklearn.utils.class_weight import compute_sample_weight
        sample_weights = compute_sample_weight('balanced', y_train)
        
        def objective(trial):
            n_estimators = trial.suggest_int('n_estimators', 50, 300)
            learning_rate = trial.suggest_float('learning_rate', 0.001, 0.5, log=True)
            max_depth = trial.suggest_int('max_depth', 3, 10)
            min_child_weight = trial.suggest_int('min_child_weight', 1, 10)
            subsample = trial.suggest_float('subsample', 0.5, 1.0)
            colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0)
            
            model = XGBClassifier(
                n_estimators=n_estimators, learning_rate=learning_rate,
                max_depth=max_depth, min_child_weight=min_child_weight,
                subsample=subsample, colsample_bytree=colsample_bytree,
                random_state=42, n_jobs=-1, verbosity=0
            )
            model.fit(X_train, y_train, sample_weight=sample_weights)  # 使用样本权重
            
            y_pred = model.predict(X_test)
            score = accuracy_score(y_test, y_pred)
            return score
        
        study = optuna.create_study(direction='maximize', pruner=MedianPruner())
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        
        best_params = study.best_trial.params
        best_score = study.best_trial.value
        
        xgb_model = XGBClassifier(**best_params, random_state=42, n_jobs=-1, verbosity=0)
        xgb_model.fit(X_train, y_train, sample_weight=sample_weights)  # 使用样本权重
        y_pred = xgb_model.predict(X_test)
        
        elapsed = time.time() - start_time
        
        results = self._compute_metrics(y_test, y_pred, 'XGBoost')
        results['best_params'] = best_params
        results['best_trial_score'] = best_score
        results['elapsed_time'] = elapsed
        
        self.models['XGBoost'] = xgb_model
        self.results['XGBoost'] = results
        self.studies['XGBoost'] = study
        
        print(f"  最佳准确率: {best_score:.4f}")
        print(f"  最佳参数: {best_params}")
        print(f"  训练耗时: {elapsed:.2f}s")
        
        return results
    
    def _compute_metrics(self, y_test, y_pred, model_name):
        """
        计算分类指标
        """
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        return {
            'model_name': model_name,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        }
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """
        训练所有三个模型
        
        参数:
            X_train, X_test: 训练和测试特征
            y_train, y_test: 训练和测试标签
        """
        print("\n" + "=" * 80)
        print("三个经典分类模型的贝叶斯超参数优化")
        print("=" * 80)
        
        self.optimize_logistic_regression(X_train, X_test, y_train, y_test)
        self.optimize_random_forest(X_train, X_test, y_train, y_test)
        self.optimize_xgboost(X_train, X_test, y_train, y_test)
        
        print("\n" + "=" * 80)
        print("所有模型优化完成！")
        print("=" * 80)
        
    def get_best_model(self):
        """
        获取性能最好的模型
        
        返回:
            tuple: (模型名称, 模型对象, 性能指标)
        """
        best_model_name = max(self.results.keys(), 
                             key=lambda x: self.results[x]['accuracy'])
        best_model = self.models[best_model_name]
        best_results = self.results[best_model_name]
        
        return best_model_name, best_model, best_results
    
    def print_summary(self):
        """
        打印模型性能汇总
        """
        print("\n" + "=" * 80)
        print("模型性能汇总")
        print("=" * 80)
        
        for model_name, results in self.results.items():
            print(f"\n{model_name}:")
            print(f"  准确率 (Accuracy):  {results['accuracy']:.4f}")
            print(f"  精确率 (Precision): {results['precision']:.4f}")
            print(f"  召回率 (Recall):    {results['recall']:.4f}")
            print(f"  F1 分数 (F1):       {results['f1_score']:.4f}")
            print(f"  优化耗时:           {results['elapsed_time']:.2f}s")
        
        best_name, _, best_results = self.get_best_model()
        print(f"\n✅ 最佳模型: {best_name}")
        print(f"   准确率: {best_results['accuracy']:.4f}")


# ============================================================================
# 回归模型类
# ============================================================================

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class RegressionPipeline:
    """
    回归模型流程管理类
    
    支持三种经典回归算法：
    1. 岭回归 (Ridge Regression)
    2. 随机森林回归 (Random Forest Regressor)
    3. XGBoost 回归 (XGBRegressor)
    """
    
    def __init__(self, n_trials=100):
        """
        初始化回归流程
        参数:
            n_trials (int): 贝叶斯优化的试验次数，默认100
        """
        self.n_trials = n_trials
        self.models = {}
        self.results = {}
        self.studies = {}
        
    def optimize_ridge_regression(self, X_train, X_test, y_train, y_test):
        """
        岭回归的贝叶斯超参数优化
        
        参数:
            X_train, X_test: 训练和测试特征
            y_train, y_test: 训练和测试目标值
            
        返回:
            dict: 包含最佳参数和性能指标的字典
        """
        start_time = time.time()
        
        def objective(trial):
            # 超参数搜索空间
            alpha = trial.suggest_float('alpha', 0.001, 100.0, log=True)
            
            # 训练模型
            model = Ridge(alpha=alpha, max_iter=10000)
            model.fit(X_train, y_train)
            
            # 预测和评估
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            return rmse
        
        # 创建学习器和研究
        sampler = optuna.samplers.TPESampler(seed=42)
        pruner = MedianPruner()
        study = optuna.create_study(
            direction='minimize',
            sampler=sampler,
            pruner=pruner
        )
        
        # 优化
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        
        # 获取最佳模型
        best_params = study.best_params
        best_model = Ridge(
            alpha=best_params['alpha'],
            max_iter=10000
        )
        best_model.fit(X_train, y_train)
        
        # 评估
        y_pred = best_model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        elapsed_time = time.time() - start_time
        
        results = {
            'model': best_model,
            'params': best_params,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'elapsed_time': elapsed_time
        }
        
        self.models['Ridge'] = best_model
        self.results['Ridge'] = results
        self.studies['Ridge'] = study
        
        return results
    
    def optimize_random_forest_regressor(self, X_train, X_test, y_train, y_test):
        """
        随机森林回归的贝叶斯超参数优化
        
        参数:
            X_train, X_test: 训练和测试特征
            y_train, y_test: 训练和测试目标值
            
        返回:
            dict: 包含最佳参数和性能指标的字典
        """
        start_time = time.time()
        
        def objective(trial):
            # 超参数搜索空间
            n_estimators = trial.suggest_int('n_estimators', 50, 300)
            max_depth = trial.suggest_int('max_depth', 5, 30)
            min_samples_split = trial.suggest_int('min_samples_split', 2, 20)
            min_samples_leaf = trial.suggest_int('min_samples_leaf', 1, 10)
            
            # 训练模型
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            
            # 预测和评估
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            return rmse
        
        # 创建学习器和研究
        sampler = optuna.samplers.TPESampler(seed=42)
        pruner = MedianPruner()
        study = optuna.create_study(
            direction='minimize',
            sampler=sampler,
            pruner=pruner
        )
        
        # 优化
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        
        # 获取最佳模型
        best_params = study.best_params
        best_model = RandomForestRegressor(
            n_estimators=best_params['n_estimators'],
            max_depth=best_params['max_depth'],
            min_samples_split=best_params['min_samples_split'],
            min_samples_leaf=best_params['min_samples_leaf'],
            random_state=42,
            n_jobs=-1
        )
        best_model.fit(X_train, y_train)
        
        # 评估
        y_pred = best_model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        elapsed_time = time.time() - start_time
        
        results = {
            'model': best_model,
            'params': best_params,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'elapsed_time': elapsed_time
        }
        
        self.models['RandomForest'] = best_model
        self.results['RandomForest'] = results
        self.studies['RandomForest'] = study
        
        return results
    
    def optimize_xgboost_regressor(self, X_train, X_test, y_train, y_test):
        """
        XGBoost 回归的贝叶斯超参数优化
        
        参数:
            X_train, X_test: 训练和测试特征
            y_train, y_test: 训练和测试目标值
            
        返回:
            dict: 包含最佳参数和性能指标的字典
        """
        start_time = time.time()
        
        def objective(trial):
            # 超参数搜索空间
            n_estimators = trial.suggest_int('n_estimators', 50, 500)
            max_depth = trial.suggest_int('max_depth', 3, 10)
            learning_rate = trial.suggest_float('learning_rate', 0.01, 0.3, log=True)
            subsample = trial.suggest_float('subsample', 0.5, 1.0)
            colsample_bytree = trial.suggest_float('colsample_bytree', 0.5, 1.0)
            
            # 训练模型
            model = XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                subsample=subsample,
                colsample_bytree=colsample_bytree,
                random_state=42,
                verbosity=0
            )
            model.fit(X_train, y_train)
            
            # 预测和评估
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            
            return rmse
        
        # 创建学习器和研究
        sampler = optuna.samplers.TPESampler(seed=42)
        pruner = MedianPruner()
        study = optuna.create_study(
            direction='minimize',
            sampler=sampler,
            pruner=pruner
        )
        
        # 优化
        study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)
        
        # 获取最佳模型
        best_params = study.best_params
        best_model = XGBRegressor(
            n_estimators=best_params['n_estimators'],
            max_depth=best_params['max_depth'],
            learning_rate=best_params['learning_rate'],
            subsample=best_params['subsample'],
            colsample_bytree=best_params['colsample_bytree'],
            random_state=42,
            verbosity=0
        )
        best_model.fit(X_train, y_train)
        
        # 评估
        y_pred = best_model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        elapsed_time = time.time() - start_time
        
        results = {
            'model': best_model,
            'params': best_params,
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'elapsed_time': elapsed_time
        }
        
        self.models['XGBoost'] = best_model
        self.results['XGBoost'] = results
        self.studies['XGBoost'] = study
        
        return results
    
    def train_all_models(self, X_train, X_test, y_train, y_test):
        """
        训练所有三个回归模型
        
        参数:
            X_train, X_test: 训练和测试特征
            y_train, y_test: 训练和测试目标值
        """
        print("\n" + "="*70)
        print("🚀 开始训练回归模型 (Regression Models)")
        print("="*70)
        
        print("\n[1/3] 优化岭回归 (Ridge Regression)...")
        self.optimize_ridge_regression(X_train, X_test, y_train, y_test)
        
        print("[2/3] 优化随机森林回归 (Random Forest Regressor)...")
        self.optimize_random_forest_regressor(X_train, X_test, y_train, y_test)
        
        print("[3/3] 优化 XGBoost 回归 (XGBoost Regressor)...")
        self.optimize_xgboost_regressor(X_train, X_test, y_train, y_test)
        
        print("\n✅ 所有模型训练完成！")
    
    def get_best_model(self):
        """
        获取性能最优的模型（基于最低 RMSE）
        
        返回:
            tuple: (模型名称, 模型对象, 性能指标字典)
        """
        best_name = min(self.results, key=lambda x: self.results[x]['rmse'])
        best_model = self.models[best_name]
        best_results = self.results[best_name]
        
        return best_name, best_model, best_results
    
    def print_summary(self):
        """
        打印模型性能汇总
        """
        print("\n" + "="*70)
        print("📊 回归模型性能汇总 (Regression Models Summary)")
        print("="*70)
        
        for model_name in ['Ridge', 'RandomForest', 'XGBoost']:
            if model_name not in self.results:
                continue
                
            results = self.results[model_name]
            print(f"\n{model_name}:")
            print(f"  均方根误差 (RMSE):  {results['rmse']:.4f}")
            print(f"  平均绝对误差 (MAE): {results['mae']:.4f}")
            print(f"  R² 分数 (R²):       {results['r2']:.4f}")
            print(f"  优化耗时:           {results['elapsed_time']:.2f}s")
        
        best_name, _, best_results = self.get_best_model()
        print(f"\n✅ 最佳模型: {best_name}")
        print(f"   RMSE: {best_results['rmse']:.4f}")
        print(f"   R²: {best_results['r2']:.4f}")


class VisualizationTools:
    """
    模型结果可视化工具
    包括分类混淆矩阵、回归预测散点图等
    """
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, class_names, model_name, save_path=None):
        """
        绘制分类混淆矩阵
        
        参数:
            y_true: 真实标签
            y_pred: 预测标签
            class_names: 类别名称列表
            model_name: 模型名称
            save_path: 保存路径（可选）
        """
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            from sklearn.metrics import confusion_matrix
            
            cm = confusion_matrix(y_true, y_pred)
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=class_names, yticklabels=class_names,
                       cbar_kws={'label': '数量'})
            plt.title(f'混淆矩阵 - {model_name}', fontsize=14, fontweight='bold')
            plt.ylabel('真实标签', fontsize=12)
            plt.xlabel('预测标签', fontsize=12)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✓ 混淆矩阵已保存: {save_path}")
            else:
                plt.show()
            
            plt.close()
        except ImportError:
            print("⚠️  需要安装 matplotlib 和 seaborn: pip install matplotlib seaborn")
    
    @staticmethod
    def plot_regression_prediction(y_true, y_pred, model_name, save_path=None):
        """
        绘制回归预测散点图
        
        参数:
            y_true: 真实值
            y_pred: 预测值
            model_name: 模型名称
            save_path: 保存路径（可选）
        """
        try:
            import matplotlib.pyplot as plt
            from sklearn.metrics import mean_squared_error, r2_score
            
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            r2 = r2_score(y_true, y_pred)
            
            plt.figure(figsize=(10, 8))
            
            # 散点图
            plt.scatter(y_true, y_pred, alpha=0.5, s=30)
            
            # 完美预测线
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='完美预测')
            
            plt.xlabel('真实值', fontsize=12)
            plt.ylabel('预测值', fontsize=12)
            plt.title(f'回归预测散点图 - {model_name}\nRMSE={rmse:.4f}, R²={r2:.4f}', 
                     fontsize=14, fontweight='bold')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✓ 预测散点图已保存: {save_path}")
            else:
                plt.show()
            
            plt.close()
        except ImportError:
            print("⚠️  需要安装 matplotlib: pip install matplotlib")
    
    @staticmethod
    def plot_regression_residuals(y_true, y_pred, model_name, save_path=None):
        """
        绘制回归残差图
        
        参数:
            y_true: 真实值
            y_pred: 预测值
            model_name: 模型名称
            save_path: 保存路径（可选）
        """
        try:
            import matplotlib.pyplot as plt
            
            residuals = y_true - y_pred
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # 残差分布直方图
            axes[0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
            axes[0].axvline(x=0, color='r', linestyle='--', lw=2)
            axes[0].set_xlabel('残差', fontsize=12)
            axes[0].set_ylabel('频率', fontsize=12)
            axes[0].set_title('残差分布直方图', fontsize=12, fontweight='bold')
            axes[0].grid(True, alpha=0.3)
            
            # 残差散点图
            axes[1].scatter(y_pred, residuals, alpha=0.5, s=30)
            axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
            axes[1].set_xlabel('预测值', fontsize=12)
            axes[1].set_ylabel('残差', fontsize=12)
            axes[1].set_title('残差散点图', fontsize=12, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
            
            plt.suptitle(f'残差分析 - {model_name}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✓ 残差图已保存: {save_path}")
            else:
                plt.show()
            
            plt.close()
        except ImportError:
            print("⚠️  需要安装 matplotlib: pip install matplotlib")
    
    @staticmethod
    def plot_model_comparison(results_dict, metric='accuracy', save_path=None):
        """
        绘制模型对比柱状图
        
        参数:
            results_dict: 结果字典 {模型名称: 指标值}
            metric: 指标名称 ('accuracy', 'rmse', 'r2' 等)
            save_path: 保存路径（可选）
        """
        try:
            import matplotlib.pyplot as plt
            
            models = list(results_dict.keys())
            values = list(results_dict.values())
            
            plt.figure(figsize=(10, 6))
            bars = plt.bar(models, values, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
            
            # 在柱子上标注数值
            for bar, val in zip(bars, values):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.4f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
            
            plt.ylabel(metric.upper(), fontsize=12)
            plt.xlabel('模型', fontsize=12)
            plt.title(f'模型性能对比 - {metric.upper()}', fontsize=14, fontweight='bold')
            plt.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✓ 对比图已保存: {save_path}")
            else:
                plt.show()
            
            plt.close()
        except ImportError:
            print("⚠️  需要安装 matplotlib: pip install matplotlib")

