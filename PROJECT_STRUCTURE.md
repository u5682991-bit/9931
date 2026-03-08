````markdown
# 📁 项目结构说明

## 项目目录树（已整理）

```
ind ass/
├── 📄 README.md
├── 📄 PROJECT_STRUCTURE.md
├── 📄 requirements.txt
├── 📄 .gitignore
│
├── 📁 app_rating_classifier/             # 核心 Python 包
│   ├── __init__.py
│   ├── cross_validation.py               # 交叉验证评估器
│   ├── evaluation.py                     # 评估与报告
│   ├── feature_engineering.py            # 特征工程
│   ├── models.py                         # 模型与训练逻辑
│   └── utils.py                          # 数据加载与清洗
│
├── 📁 data/                               # 原始数据
│   └── DSML Individual Coursework Dataset2526.xlsx
│
├── 📁 docs/                               # 论文/报告文档
│   ├── 1_EDA.md
│   ├── 2_Classification.md
│   ├── 3_Regression.md
│   ├── 4_DataProcessing.md
│   ├── 5_CrossValidation.md
│   ├── 6_FeatureImportance_Analysis.md
│   ├── 7_ClassImbalance_Solution.md
│   ├── 8_Verification_Report.md
│   ├── CV_COMPLETION_STATUS.md
│   ├── DOCUMENTS_SUMMARY.md
│   ├── FINAL_CHECKLIST.md
│   └── INDEX.md
│
├── 📁 output/                             # 输出图表与日志
│   ├── App_Rating_Prediction.ipynb
│   ├── 混淆矩阵_*.png
│   ├── 预测散点图_*.png
│   ├── 残差分析_*.png
│   ├── 模型RMSE对比.png
│   ├── 模型准确率对比.png
│   └── output.log
│
├── 📁 scripts/                            # 可执行脚本
│   ├── cv_final.py
│   ├── run_cv_and_save.py
│   ├── run_cv_simple.py
│   ├── run_cross_validation.py
│   ├── 分类模型脚本/
│   │   ├── run_classification.py
│   │   ├── run_classification_plan_a.py
│   │   └── run_classification_plan_d.py
│   ├── 回归模型脚本/
│   │   ├── run_regression.py
│   │   ├── run_regression_plan_b.py
│   │   ├── run_regression_plan_c.py
│   │   └── run_regression_plan_d.py
│   └── 分析工具/
│       ├── EDA_exploratory_data_analysis.ipynb
│       ├── data_quality_check.py
│       ├── visualize_classification.py
│       └── visualize_regression.py
```

## 结构整理要点

- ✅ 数据集已统一放入 `data/`
- ✅ 文档集中在 `docs/`
- ✅ 脚本全部归档在 `scripts/`
- ✅ 输出图表统一放入 `output/`

## 数据路径统一规则

- **代码读取数据统一使用：** `data/DSML Individual Coursework Dataset2526.xlsx`
- Notebook/脚本均已同步该路径

---

**最后更新**：2026-03-02

````
| `README.md` | 项目快速开始和概览 |
| `requirements.txt` | Python 依赖列表 |
| `.gitignore` | Git 忽略规则 |
| `PROJECT_STRUCTURE.md` | 本文件 |

### 核心模块 (app_rating_classifier/)

| 文件 | 说明 |
|------|------|
| `models.py` | 模型框架、优化和可视化工具（614+ 行） |
| `utils.py` | 数据加载、清理、特征编码 |
| `feature_engineering.py` | ABCD 四套特征工程方案 |
| `evaluation.py` | 模型性能评估和报告生成 |

### 脚本文件夹 (scripts/)

#### 分类脚本
- `run_classification.py` - 基础分类（方案 A）
- `run_classification_plan_a.py` - 特征选择（方案 C）
- `run_classification_plan_d.py` - **特征工程（方案 D）⭐ 推荐**

#### 回归脚本
- `run_regression.py` - **原始特征（方案 A）⭐ 推荐**
- `run_regression_plan_b.py` - 权重优化（方案 B）
- `run_regression_plan_c.py` - 特征选择（方案 C）
- `run_regression_plan_d.py` - 特征工程（方案 D）

#### 分析工具
- `EDA_exploratory_data_analysis.ipynb` - **📊 探索性数据分析 (Jupyter Notebook) ⭐ 新**
  - 包含13个分析单元
  - 数据预处理（转换字符串为数值）
  - 统计描述和分布分析
  - 相关性热力图
  - 散点图和回归线分析
  - 箱线图（分类特征分析）
  - 二维联合热力图
  - 特征重要性排序
  - 详细分析结果见 `docs/EDA_Analysis_Results.md`

- `data_quality_check.py` - 数据质量验证（缺失值、异常值、重复值）
- `visualize_classification.py` - 生成分类混淆矩阵
- `visualize_regression.py` - 生成回归散点图和残差分析

### 文档文件夹 (docs/)

| 文件 | 大小 | 说明 |
|------|------|------|
| `README.md` | 9.2 KB | 项目总览、快速开始、完成度统计 |
| `EDA_Analysis_Results.md` | 新 | 📊 EDA分析详细结果报告 ⭐ |
| `Model_Results_Summary.md` | 新 | 🎖️ 模型结果详细汇总（完整数值）⭐ |
| `分类模型.md` | 3.6 KB | 分类任务详细说明和四方案对比 |
| `回归模型.md` | 4.9 KB | 回归任务详细说明和四方案对比 |
| `数据处理.md` | 6.4 KB | 数据清理流程和特征工程说明 |
| `我的改进意见总结.md` | 10.1 KB | 12 个问题分析和改进建议 |
| `COMPLETION_REPORT.txt` | 12.1 KB | 项目完成总结 |
| `PROJECT_SUMMARY.txt` | 9.6 KB | 最终项目总结 |

### 输出文件夹 (output/)

#### 可视化 (11 个 PNG，300 DPI)
- **分类可视化** (4 个)
  - `混淆矩阵_LogisticRegression.png`
  - `混淆矩阵_RandomForest.png` ⭐
  - `混淆矩阵_XGBoost.png`
  - `模型准确率对比.png`

- **回归可视化** (7 个)
  - `预测散点图_Ridge.png`
  - `预测散点图_RandomForest.png`
  - `预测散点图_XGBoost.png` ⭐
  - `残差分析_Ridge.png`
  - `残差分析_RandomForest.png`
  - `残差分析_XGBoost.png`
  - `模型RMSE对比.png`

#### 其他输出
- `App_Rating_Prediction.ipynb` - Jupyter Notebook
- `output.log` - 运行日志

## 🚀 快速开始

### 5 分钟快览（EDA 探索）
```bash
# 打开 Jupyter Notebook 进行数据探索
jupyter notebook scripts/分析工具/EDA_exploratory_data_analysis.ipynb
```

### 15 分钟体验（建模）
```bash
cd scripts
jupyter notebook scripts/分析工具/EDA_exploratory_data_analysis.ipynb  # 数据探索
python 分类模型脚本/run_classification_plan_d.py      # 最优分类
python 回归模型脚本/run_regression.py                  # 最优回归
```

### 30 分钟深入（完整分析）
```bash
cd scripts
jupyter notebook ../分析工具/EDA_exploratory_data_analysis.ipynb    # 数据探索分析
python 分析工具/data_quality_check.py                  # 数据质量检查
python 分类模型脚本/run_classification_plan_d.py      # 最优分类
python 回归模型脚本/run_regression.py                  # 最优回归
python 分析工具/visualize_classification.py            # 分类可视化
python 分析工具/visualize_regression.py                # 回归可视化
open ../output/*.png                                    # 查看结果
```

## 📊 核心成果

### 分类任务 ⭐⭐⭐⭐⭐ (推荐部署)
```
模型：RandomForest + 特征工程
准确率：56.79%
F1 分数：0.5470
特征数：20 个
耗时：21.66 秒
脚本：scripts/分类模型脚本/run_classification_plan_d.py
```

### 回归任务 ⭐⭐⭐⭐ (备选参考)
```
模型：XGBoost + 原始特征
RMSE：0.4926
R² 分数：0.1049
特征数：9 个
耗时：9.50 秒
脚本：scripts/回归模型脚本/run_regression.py
```

## 📈 项目完成度

| 项目 | 完成度 | 说明 |
|------|--------|------|
| 数据处理 | 95% | 完成，可优化异常值处理 |
| 特征工程 | 85% | 完成，可添加日期特征 |
| 分类建模 | 95% | 三算法 × 四方案完整 |
| 回归建模 | 95% | 三算法 × 四方案完整 |
| 超参优化 | 100% | Bayesian 完整实现 |
| 可视化 | 90% | 11 个图表，缺特征重要性 |
| 文档 | 95% | 5 个核心文档完成 |
| 分析报告 | 95% | 12 个问题已识别分析 |
| **平均** | **90%** | **可部署状态** |

## 🎯 推荐行动

### 立即执行
✅ 运行分类模型：`python scripts/分类模型脚本/run_classification_plan_d.py`

### 今天改进 (30 分钟)
- 修复 Rating 异常值 (Rating > 5.0)
- 添加特征重要性分析
- 完善文档说明

### 本周优化 (可选)
- 尝试三分类方案 (可能提升准确率到 60%+)
- 添加日期特征工程
- 优化分类变量编码

## 📝 文档导航

```
开始阅读：docs/README.md
    ↓
分类详情：docs/分类模型.md
    ↓
回归详情：docs/回归模型.md
    ↓
数据工程：docs/数据处理.md
    ↓
改进建议：docs/我的改进意见总结.md
```

所有文档都包含快速导航链接，可随时切换。

---

**项目状态**：✅ 完成 (90% 完成度) - 可部署  
**推荐模型**：RandomForest + 特征工程 (56.79% 准确率)  
**最后更新**：2026年3月2日
