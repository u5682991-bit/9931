"""
模型评估和可视化
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
import warnings

warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    分类模型评估类
    """
    
    def __init__(self, models, results, class_names):
        """
        初始化评估器
        
        参数:
            models (dict): 模型字典
            results (dict): 结果字典
            class_names (np.array): 类别名称
        """
        self.models = models
        self.results = results
        self.class_names = class_names
        
    def generate_comparison_table(self):
        """
        生成模型性能对比表
        
        返回:
            pd.DataFrame: 性能对比表
        """
        data = []
        for model_name, result in self.results.items():
            data.append({
                '模型': model_name,
                '准确率': result['accuracy'],
                '精确率': result['precision'],
                '召回率': result['recall'],
                'F1分数': result['f1_score']
            })
        
        df = pd.DataFrame(data)
        return df.sort_values('准确率', ascending=False)
    
    def print_comparison_table(self):
        """
        打印模型对比表
        """
        df = self.generate_comparison_table()
        print("\n" + "=" * 80)
        print("模型性能对比")
        print("=" * 80)
        print(df.to_string(index=False))
        
    def plot_model_comparison(self, figsize=(12, 6)):
        """
        绘制模型性能对比图
        
        参数:
            figsize: 图形大小
        """
        df = self.generate_comparison_table()
        
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('四个分类模型性能对比', fontsize=16, fontweight='bold')
        
        metrics = ['准确率', '精确率', '召回率', 'F1分数']
        axes_flat = axes.flatten()
        
        for idx, metric in enumerate(metrics):
            ax = axes_flat[idx]
            colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
            bars = ax.bar(df['模型'], df[metric], color=colors, alpha=0.8, edgecolor='black')
            ax.set_title(metric, fontsize=12, fontweight='bold')
            ax.set_ylabel('得分')
            ax.set_ylim([0, 1])
            ax.tick_params(axis='x', rotation=45)
            
            # 添加数值标签
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
            
            ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        return fig
    
    def plot_confusion_matrices(self, y_test, y_pred_dict, figsize=(16, 10)):
        """
        绘制混淆矩阵
        
        参数:
            y_test: 测试标签
            y_pred_dict: 预测结果字典
            figsize: 图形大小
        """
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('混淆矩阵对比', fontsize=16, fontweight='bold')
        axes_flat = axes.flatten()
        
        for idx, (model_name, y_pred) in enumerate(y_pred_dict.items()):
            cm = confusion_matrix(y_test, y_pred)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                       xticklabels=self.class_names,
                       yticklabels=self.class_names,
                       ax=axes_flat[idx], cbar=False)
            axes_flat[idx].set_title(model_name, fontsize=12, fontweight='bold')
            axes_flat[idx].set_ylabel('真实标签')
            axes_flat[idx].set_xlabel('预测标签')
        
        plt.tight_layout()
        return fig
    
    def print_classification_reports(self, y_test, y_pred_dict):
        """
        打印详细的分类报告
        
        参数:
            y_test: 测试标签
            y_pred_dict: 预测结果字典
        """
        print("\n" + "=" * 80)
        print("详细分类报告")
        print("=" * 80)
        
        for model_name, y_pred in y_pred_dict.items():
            print(f"\n{model_name}:")
            print("-" * 60)
            print(classification_report(y_test, y_pred, 
                                       target_names=self.class_names))


def generate_summary_report(pipeline, data_dict, output_file=None):
    """
    生成模型训练总结报告
    
    参数:
        pipeline: 分类流程对象
        data_dict: 数据字典
        output_file: 输出文件路径（可选）
    """
    report = []
    report.append("# 应用评分分类模型总结报告\n")
    report.append("## 执行摘要\n")
    report.append(f"- 数据集: 应用评分预测\n")
    report.append(f"- 训练样本: {data_dict['X_train'].shape[0]}\n")
    report.append(f"- 测试样本: {data_dict['X_test'].shape[0]}\n")
    report.append(f"- 特征数量: {data_dict['X_train'].shape[1]}\n")
    report.append(f"- 类别数量: {data_dict['n_classes']}\n\n")
    
    report.append("## 模型性能排名\n\n")
    report.append("| 模型 | 准确率 | 精确率 | 召回率 | F1分数 |\n")
    report.append("|------|--------|--------|--------|--------|\n")
    
    for model_name in sorted(pipeline.results.keys(), 
                            key=lambda x: pipeline.results[x]['accuracy'], 
                            reverse=True):
        r = pipeline.results[model_name]
        report.append(f"| {model_name} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1_score']:.4f} |\n")
    
    report.append("\n## 最优模型\n\n")
    best_name, _, best_results = pipeline.get_best_model()
    report.append(f"- 模型名称: {best_name}\n")
    report.append(f"- 准确率: {best_results['accuracy']:.4f}\n")
    report.append(f"- 优化耗时: {best_results['elapsed_time']:.2f}s\n")
    
    report_text = "".join(report)
    
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"\n报告已保存到: {output_file}")
    
    return report_text
