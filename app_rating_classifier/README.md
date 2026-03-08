# 应用评分分类预测系统

## 项目概述

本项目实现了一个完整的应用评分分类预测系统，使用四个经典的分类算法和贝叶斯超参数优化技术。

### 项目结构

```
app_rating_classifier/
├── __init__.py              # 包初始化文件
├── utils.py                 # 数据处理和工具函数
├── models.py                # 分类模型和超参数优化
├── evaluation.py            # 模型评估和可视化
└── README.md                # 本文件

run_classification.py         # 主程序入口脚本
```

## 使用的分类算法

项目使用了四个经典的机器学习分类算法：

1. **逻辑回归 (Logistic Regression)**
   - 一个线性分类模型
   - 优化参数：C、求解器(solver)、最大迭代次数

2. **随机森林 (Random Forest)**
   - 集成学习方法，使用多个决策树
   - 优化参数：树数量、最大深度、最小样本分割数

3. **梯度提升 (Gradient Boosting)**
   - 逐步构建若干弱学习器，每次重点关注前一轮的错误
   - 优化参数：树数量、学习率、最大深度、子采样率

4. **支持向量机 (SVM)**
   - 寻找最大间隔的决策边界
   - 优化参数：正则化参数(C)、核函数、gamma值

## 超参数优化方法

使用 **Optuna** 库实现贝叶斯优化：
- 每个模型执行 **100 次试验**
- 使用 **MedianPruner** 进行早期停止
- 最大化 **准确率 (Accuracy)** 指标

## 主要特性

### 数据处理
- ✅ 自动数据清洗（移除重复值和缺失值）
- ✅ 分类特征编码（LabelEncoder）
- ✅ 特征标准化（StandardScaler）
- ✅ 分层划分训练/测试集（stratified split）

### 模型训练
- ✅ 贝叶斯超参数优化
- ✅ 自动模型对比
- ✅ 性能指标评估（准确率、精确率、召回率、F1分数）

### 评估与可视化
- ✅ 性能对比表格
- ✅ 模型性能可视化
- ✅ 混淆矩阵分析
- ✅ 详细分类报告

## 安装依赖

```bash
pip install pandas numpy scikit-learn optuna matplotlib seaborn openpyxl
```

## 使用方法

### 方式1：运行主程序

```bash
python run_classification.py
```

### 方式2：在 Jupyter Notebook 中使用

```python
from app_rating_classifier import ClassificationPipeline
from app_rating_classifier.utils import load_data, prepare_classification_data

# 加载和准备数据
df = load_data('data/DSML Individual Coursework Dataset2526.xlsx')
data_dict = prepare_classification_data(df, feature_cols, categorical_cols, target_col)

# 训练模型
pipeline = ClassificationPipeline(n_trials=100)
pipeline.train_all_models(
    data_dict['X_train'],
    data_dict['X_test'],
    data_dict['y_train'],
    data_dict['y_test']
)

# 查看结果
pipeline.print_summary()
```

### 方式3：自定义使用各个模块

```python
# 数据准备
from app_rating_classifier.utils import load_data, clean_data, encode_features

df = load_data('data.xlsx')
df_clean = clean_data(df)
df_encoded, le_dict = encode_features(df_clean, categorical_cols)

# 模型训练
from app_rating_classifier.models import ClassificationPipeline

pipeline = ClassificationPipeline(n_trials=50)
pipeline.optimize_logistic_regression(X_train, X_test, y_train, y_test)
pipeline.optimize_random_forest(X_train, X_test, y_train, y_test)
# ... 其他模型

# 评估
from app_rating_classifier.evaluation import ModelEvaluator

evaluator = ModelEvaluator(pipeline.models, pipeline.results, class_names)
evaluator.print_comparison_table()
```

## 输出文件

- `分类模型总结报告.md` - 模型训练和评估的总结报告

## 目标变量分类

应用评分被分为四个等级：
- **低分 (< 3.5)** - 类别 0
- **中分 (3.5-4.0)** - 类别 1
- **高分 (4.0-4.5)** - 类别 2
- **很高分 (≥ 4.5)** - 类别 3

## 性能指标说明

| 指标 | 说明 |
|-----|------|
| 准确率 (Accuracy) | 正确预测的样本比例 |
| 精确率 (Precision) | 预测为正类的样本中有多少真正是正类 |
| 召回率 (Recall) | 所有真实正类中有多少被正确预测 |
| F1 分数 | 精确率和召回率的调和平均值 |

## 注意事项

1. **数据要求**：输入数据需要是Excel文件（.xlsx格式）
2. **特征规模**：所有数值特征会自动进行标准化
3. **计算时间**：超参数优化可能需要数分钟时间（取决于数据大小）
4. **随机种子**：所有模型都使用固定的随机种子(42)以确保结果可重现

## 扩展建议

- 可以增加交叉验证(cross-validation)来获得更稳定的性能估计
- 可以集成更多的分类算法（如 XGBoost、LightGBM）
- 可以实现特征选择和特征工程的自动化
- 可以添加模型解释性分析（如SHAP值）

## 作者

Data Science Team

## 许可证

MIT License
