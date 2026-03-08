# 🔧 Data Processing - 数据清理和特征工程

## 数据处理流程

```
原始数据 (10,841行 × 13列)
    ↓ [1] 重复值处理
    ↓ [2] 缺失值处理（混合策略）
    ↓ [3] 特征编码（LabelEncoder）
    ↓ [4] 标准化（StandardScaler）
    ↓
清理后数据 (8,909行 × 13列) → 保留率 82.18%
    ↓ [5] 数据集分割 (80/20)
    ↓
训练集 (7,127) + 测试集 (1,782)
```

## 步骤1：重复值处理

**操作**：删除完全重复的行

```python
df.drop_duplicates(inplace=True)
# 结果：无重复值 ✅
```

## 步骤2：缺失值处理

| 列名 | 缺失率 | 处理方式 | 原因 |
|------|--------|---------|------|
| Rating | 13.6% | 删除 | 目标变量必须完整 |
| Reviews | 0% | 保留 | 无缺失 |
| Size | 0% | 保留 | 无缺失 |
| Installs | 0% | 保留 | 无缺失 |
| Price | 0% | 保留 | 无缺失 |
| 其他列 | 0% | 保留 | 无缺失 |

**结果**：
```
删除 932 行缺失 Rating 的样本
保留 9,909 行 → 再经过特征编码后得到 8,909 行
```

## 步骤3：特征编码

### 分类特征编码（LabelEncoder）

| 特征 | 类别数 | 编码范围 | 说明 |
|------|--------|---------|------|
| Category | 33 | 0-32 | 应用分类 |
| Type | 2 | 0-1 | Free/Paid |
| Content Rating | 6 | 0-5 | 年龄分级 |
| Genres | 120+ | 0-xxx | 应用类型（多标签） |
| Android Ver | 30+ | 0-xxx | 安卓版本 |
| Current Ver | N/A | 丢弃 | 难以编码（版本号） |
| App | 8,153 | 0-xxx | 丢弃（维度爆炸） |

### 数值特征（直接使用）

- `Reviews`：评论数（保留原值）
- `Size`：应用大小（保留原值）
- `Installs`：安装数（保留原值）
- `Price`：价格（保留原值）
- `Rating`：评分（目标变量）

## 步骤4：标准化

**方法**：StandardScaler（Z-score 标准化）

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 公式：z = (x - mean) / std
# 结果：均值 = 0，标准差 = 1
```

**适用特征**：
- 所有数值特征
- 所有编码后的分类特征

## 步骤5：特征工程（可选）

### 方案D 创建的交互特征

| 新特征 | 计算方法 | 业务含义 |
|--------|---------|---------|
| Reviews × Price | 评论数 × 价格 | 用户参与度 × 成本 |
| Installs × Size | 安装数 × 大小 | 流量成本 |
| Reviews / Installs | 评论数 / 安装数 | 评论比率 |
| Price × Category | 价格 × 分类 | 分类定价 |
| 高阶项（平方、开方） | 非线性变换 | 捕捉非线性关系 |

**结果**：特征数从 9-12 增加到 19-20

## 最终数据集统计

### 分类任务

| 指标 | 值 |
|------|-----|
| 样本数 | 8,909 |
| 训练集 | 7,127 (80%) |
| 测试集 | 1,782 (20%) |
| 特征维度 | 9-20（根据方案） |
| 目标类别 | 4（低/中/高/很高） |
| 类别分布 | 很高分占 74.5%（不平衡） |

### 回归任务

| 指标 | 值 |
|------|-----|
| 样本数 | 8,909 |
| 训练集 | 7,127 (80%) |
| 测试集 | 1,782 (20%) |
| 特征维度 | 8-19（根据方案） |
| 目标变量 | Rating (1-5，连续值) |
| 目标范围 | [1.0, 5.0] |

## 使用的列（分类任务 - 方案A）

```python
feature_columns = [
    'Category',           # 编码后
    'Type',              # 编码后
    'Content Rating',    # 编码后
    'Genres',            # 编码后
    'App',               # 编码后（注：方案A用）
    'Reviews',           # 数值
    'Size',              # 数值
    'Installs',          # 数值
    'Price',             # 数值
    'Android Ver',       # 编码后
    'Current Ver'        # 编码后
]
# 排除：Rating（目标）
```

## 使用的列（回归任务 - 方案A）

```python
feature_columns = [
    'Category',           # 编码后
    'Type',              # 编码后
    'Content Rating',    # 编码后
    'Genres',            # 编码后
    'Reviews',           # 数值
    'Size',              # 数值
    'Installs',          # 数值
    'Price',             # 数值
    'Android Ver',       # 编码后
]
# 排除：App（维度爆炸），Current Ver（难以编码），Rating（目标）
```

## 处理参数

| 参数 | 值 | 说明 |
|------|-----|------|
| 训练-测试分割比 | 80-20 | sklearn.model_selection.train_test_split |
| 随机种子 | 42 | 保证可重现性 |
| 缺失值处理 | 删除 | Rating 缺失的行 |
| 编码方法 | LabelEncoder | 分类特征 |
| 标准化方法 | StandardScaler | 所有数值特征 |
| 交叉验证 | K-Fold (K=5) | 模型评估 |

---

**数据来源**：Google Play Store Apps Dataset  
**数据大小**：899 KB (Excel)  
**更新时间**：2026年3月2日
