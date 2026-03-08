# 🚀 快速开始指南

## 📁 项目结构
```
项目根目录 (ind ass/)
├── scripts/                  ← 所有脚本放在这里
│   ├── 分类模型脚本/         ← 分类任务
│   ├── 回归模型脚本/         ← 回归任务
│   └── 分析工具/             ← 数据分析和可视化
├── docs/                    ← 所有文档
├── output/                  ← 所有输出
└── app_rating_classifier/   ← 核心代码包
```

## ⚡ 5分钟快速体验（推荐：先做EDA）

```bash
# 打开 Jupyter Notebook 进行数据探索
jupyter notebook scripts/分析工具/EDA_exploratory_data_analysis.ipynb

# 或者直接查看EDA分析结果文档
cat docs/EDA_Analysis_Results.md
```

## 📊 15分钟完整体验

```bash
# 1️⃣ 首先进行数据探索
jupyter notebook scripts/分析工具/EDA_exploratory_data_analysis.ipynb

# 2️⃣ 然后运行最优分类模型
python scripts/分类模型脚本/run_classification_plan_d.py

# 3️⃣ 运行最优回归模型
python scripts/回归模型脚本/run_regression.py

# 4️⃣ 生成所有可视化
python scripts/分析工具/visualize_classification.py
python scripts/分析工具/visualize_regression.py

# 5️⃣ 查看所有结果
open output/
```

## 🔍 查看文档（推荐阅读顺序）

```bash
# 1️⃣ EDA 分析结果（新增 ⭐）
cat docs/EDA_Analysis_Results.md

# 2️⃣ 模型结果汇总（新增 ⭐）
cat docs/Model_Results_Summary.md

# 3️⃣ 项目总览
cat docs/README.md

# 4️⃣ 项目结构说明
cat PROJECT_STRUCTURE.md

# 5️⃣ 查看所有可视化
open output/  # 混淆矩阵、散点图、残差分析、对比图表
```

## 📈 关键指标

| 任务 | 模型 | 准确率/RMSE | 推荐度 |
|------|------|--------|--------|
| 分类 | RandomForest | 56.79% | ⭐⭐⭐⭐⭐ |
| 回归 | XGBoost | 0.4926 | ⭐⭐⭐⭐ |

## 🎯 推荐脚本

### 立即运行（EDA 数据探索）⭐ 推荐先做
```bash
# 打开 Jupyter Notebook
jupyter notebook scripts/分析工具/EDA_exploratory_data_analysis.ipynb
```

### 立即运行（分类，最优）
```bash
python scripts/分类模型脚本/run_classification_plan_d.py
```

### 立即运行（回归，最优）
```bash
python scripts/回归模型脚本/run_regression.py
```

### 数据质量检查
```bash
python scripts/分析工具/data_quality_check.py
```

## 📂 所有脚本列表

### 分析工具（推荐先运行）
- `exploratory_data_analysis.py` - **EDA 探索性分析 ⭐ 新**
- `data_quality_check.py` - 检查数据质量和异常值
- `visualize_classification.py` - 生成分类混淆矩阵
- `visualize_regression.py` - 生成回归散点图和残差分析

### 分类脚本
- `run_classification.py` - 原始特征（准确率 55.26%）
- `run_classification_plan_a.py` - 特征选择（准确率 48.87%）
- `run_classification_plan_d.py` - **特征工程（准确率 56.79%）⭐**

### 回归脚本
- `run_regression.py` - **原始特征（RMSE 0.4926）⭐**
- `run_regression_plan_b.py` - 权重优化（RMSE 0.5136）
- `run_regression_plan_c.py` - 特征选择（RMSE 0.5013）
- `run_regression_plan_d.py` - 特征工程（RMSE 0.4988）

## 💡 常见问题

**Q: 脚本在哪里？**
A: 所有脚本都在 `scripts/` 文件夹中，按功能分类。

**Q: 如何查看结果？**
A: 所有可视化都在 `output/` 文件夹中（11 个 PNG 图表）。

**Q: 文档在哪里？**
A: 所有文档都在 `docs/` 文件夹中。

**Q: 最好的模型是哪个？**
A: 分类用 `run_classification_plan_d.py`（56.79% 准确率）。
   回归用 `run_regression.py`（RMSE 0.4926）。

**Q: 项目完成度？**
A: 90%（可部署状态）

---

更多信息请查看 `docs/README.md` 或 `PROJECT_STRUCTURE.md`
