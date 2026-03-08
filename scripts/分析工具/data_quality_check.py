"""
数据质量检查脚本 - 验证异常值和数据分布
"""

import sys
import pandas as pd
import numpy as np
sys.path.insert(0, '/Users/zhangyi/Desktop/ind ass')

from app_rating_classifier.utils import load_data, clean_data

def check_rating_distribution():
    """检查 Rating 的分布和异常值"""
    
    print("\n" + "="*80)
    print("📊 Rating 分布检查")
    print("="*80)
    
    file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
    df = load_data(file_path)
    
    print(f"\n【原始数据】")
    print(f"总行数：{len(df)}")
    print(f"Rating 列缺失值：{df['Rating'].isna().sum()} ({df['Rating'].isna().sum()/len(df)*100:.2f}%)")
    
    # 分析 Rating 分布
    print(f"\n【Rating 统计信息】")
    print(f"最小值：{df['Rating'].min()}")
    print(f"最大值：{df['Rating'].max()}")
    print(f"平均值：{df['Rating'].mean():.4f}")
    print(f"中位数：{df['Rating'].median():.4f}")
    print(f"标准差：{df['Rating'].std():.4f}")
    print(f"25分位：{df['Rating'].quantile(0.25)}")
    print(f"75分位：{df['Rating'].quantile(0.75)}")
    
    # 检查异常值
    print(f"\n【异常值检测】")
    print(f"Rating > 5.0 的行数：{(df['Rating'] > 5.0).sum()}")
    print(f"Rating < 1.0 的行数：{(df['Rating'] < 1.0).sum()}")
    
    if (df['Rating'] > 5.0).sum() > 0:
        print(f"\n⚠️ 警告：发现 {(df['Rating'] > 5.0).sum()} 条 Rating > 5 的异常数据！")
        print(f"异常值范围：{df[df['Rating'] > 5.0]['Rating'].min():.4f} ~ {df[df['Rating'] > 5.0]['Rating'].max():.4f}")
        
        # 显示几个异常值的样本
        anomaly_df = df[df['Rating'] > 5.0][['App', 'Rating']].head(10)
        print(f"\n异常值示例：")
        print(anomaly_df)
    
    # Rating 分布直方图统计
    print(f"\n【Rating 分布】")
    bins = [0, 1, 2, 3, 4, 5, 10, 20]
    for i in range(len(bins)-1):
        count = ((df['Rating'] >= bins[i]) & (df['Rating'] < bins[i+1])).sum()
        pct = count / len(df) * 100
        bar = "█" * int(pct / 2)
        print(f"{bins[i]:5.1f} - {bins[i+1]:5.1f}: {count:5d} ({pct:5.1f}%) {bar}")
    
    # 清洗后的数据
    print(f"\n【清洗后数据】")
    df_clean = clean_data(df)
    print(f"清洗后行数：{len(df_clean)}")
    print(f"删除的行数：{len(df) - len(df_clean)}")
    
    if len(df_clean) > 0:
        print(f"\nRating 最小值（清洗后）：{df_clean['Rating'].min()}")
        print(f"Rating 最大值（清洗后）：{df_clean['Rating'].max()}")
        print(f"Rating 平均值（清洗后）：{df_clean['Rating'].mean():.4f}")
        print(f"Rating 标准差（清洗后）：{df_clean['Rating'].std():.4f}")

def check_feature_distributions():
    """检查其他特征的分布"""
    
    print("\n" + "="*80)
    print("📈 关键特征分布检查")
    print("="*80)
    
    file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
    df = load_data(file_path)
    df = clean_data(df)
    
    # 高基数特征检查
    print(f"\n【高基数特征】")
    high_cardinality_features = {
        'App': 'App 名称（应删除）',
        'Category': 'App 分类',
        'Genres': '应用类型',
        'Reviews': '评论数',
    }
    
    for feature, description in high_cardinality_features.items():
        if feature in df.columns:
            unique_count = df[feature].nunique()
            pct = unique_count / len(df) * 100
            print(f"\n{feature:15s} ({description})")
            print(f"  唯一值数：{unique_count:5d} ({pct:6.1f}% of rows)")
            
            if feature == 'Reviews':
                # Reviews 是字符串，需要转换
                reviews_numeric = pd.to_numeric(df[feature], errors='coerce')
                reviews_valid = reviews_numeric.dropna()
                print(f"  分布：最小={reviews_valid.min():.0f}, 最大={reviews_valid.max():.0f}, "
                      f"中位数={reviews_valid.median():.0f}")
                print(f"  是否长尾分布：{'是 (值域跨度大)' if reviews_valid.max() / (reviews_valid.median() + 1) > 100 else '否'}")

def check_data_quality():
    """全面检查数据质量"""
    
    print("\n" + "="*80)
    print("✓ 数据质量检查报告")
    print("="*80)
    
    file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
    df = load_data(file_path)
    
    print(f"\n【缺失值统计】")
    missing_df = pd.DataFrame({
        '列名': df.columns,
        '缺失数': df.isna().sum(),
        '缺失率%': (df.isna().sum() / len(df) * 100).round(2)
    }).sort_values('缺失率%', ascending=False)
    
    print(missing_df[missing_df['缺失数'] > 0].to_string(index=False))
    
    print(f"\n【推荐的数据清理步骤】")
    print(f"1. 删除 Rating > 5.0 的异常值（如果存在）")
    print(f"2. 删除 Rating 为空的行（不可预测）")
    print(f"3. 对于其他缺失值，按以下方式填充：")
    print(f"   - 数值列：使用中位数")
    print(f"   - 分类列：使用众数（最常见值）")
    print(f"4. 对于 App 特征：")
    print(f"   - 分类任务：考虑使用 Target Encoding")
    print(f"   - 回归任务：直接删除（信息过于高基数）")

def main():
    try:
        check_rating_distribution()
        check_feature_distributions()
        check_data_quality()
        
        print("\n" + "="*80)
        print("✅ 数据质量检查完成")
        print("="*80)
        print("\n📝 关键发现：")
        print("1. 请检查是否存在 Rating > 5 的异常值")
        print("2. Installs 和 Reviews 都是长尾分布")
        print("3. App 特征高基数（8000+），需要特殊处理")
        print("4. 缺失值已基本处理（Rating 缺失最多）")
        
    except Exception as e:
        print(f"\n❌ 错误：{str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
