"""
分类模型可视化脚本 - 生成混淆矩阵
"""

import sys
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

from app_rating_classifier.utils import load_data, clean_data
from app_rating_classifier.feature_engineering import engineer_features, prepare_engineered_classification_data
from app_rating_classifier.models import ClassificationPipeline, VisualizationTools
import matplotlib.pyplot as plt

def main():
    print("\n" + "="*80)
    print("🎨 分类模型可视化 - 混淆矩阵")
    print("="*80)
    
    # 加载和准备数据
    print("\n📊 加载数据...")
    file_path = '/Users/zhangyi/Desktop/ind ass/data/DSML Individual Coursework Dataset2526.xlsx'
    df = load_data(file_path)
    
    print("🧹 清洗数据...")
    df_clean = clean_data(df)
    
    print("⚙️  特征工程...")
    df_engineered = engineer_features(df_clean)
    
    print("📋 准备分类数据...")
    data_dict = prepare_engineered_classification_data(df_engineered, target_col='Rating')
    
    # 训练模型
    print("\n🤖 训练分类模型（方案D）...")
    pipeline = ClassificationPipeline(n_trials=100)
    pipeline.train_all_models(
        data_dict['X_train'],
        data_dict['X_test'],
        data_dict['y_train'],
        data_dict['y_test']
    )
    
    pipeline.print_summary()
    
    # 生成可视化
    print("\n" + "="*80)
    print("📊 生成混淆矩阵可视化...")
    print("="*80)
    
    output_dir = '/Users/zhangyi/Desktop/ind ass/output'
    
    for model_name in ['LogisticRegression', 'RandomForest', 'XGBoost']:
        if model_name in pipeline.models:
            model = pipeline.models[model_name]
            y_pred = model.predict(data_dict['X_test'])
            
            # 保存混淆矩阵
            save_path = os.path.join(output_dir, f'混淆矩阵_{model_name}.png')
            print(f"\n▶ 生成 {model_name} 混淆矩阵...")
            VisualizationTools.plot_confusion_matrix(
                data_dict['y_test'],
                y_pred,
                data_dict['class_names'],
                model_name,
                save_path=save_path
            )

    # RandomForest 特征重要性可视化
    if 'RandomForest' in pipeline.models:
        print("\n▶ 生成 RandomForest 特征重要性图...")
        rf_model = pipeline.models['RandomForest']
        feature_names = data_dict.get('selected_features', [])
        importances = getattr(rf_model, 'feature_importances_', None)

        if importances is not None and len(feature_names) == len(importances):
            sorted_idx = importances.argsort()
            plt.figure(figsize=(10, max(6, len(feature_names) * 0.35)))
            plt.barh(range(len(feature_names)), importances[sorted_idx], color='steelblue')
            plt.yticks(range(len(feature_names)), [feature_names[i] for i in sorted_idx])
            plt.xlabel('Feature Importance')
            plt.title('RandomForest Feature Importance (Plan D)')
            plt.tight_layout()
            importance_path = os.path.join(output_dir, 'RandomForest_特征重要性.png')
            plt.savefig(importance_path, dpi=300)
            plt.show()
            print(f"✅ 已保存特征重要性图: {importance_path}")
        else:
            print("⚠️ 无法生成特征重要性图：特征数量与重要性长度不匹配")
    
    # 模型性能对比图
    print("\n▶ 生成模型性能对比图...")
    accuracy_dict = {}
    for model_name in ['LogisticRegression', 'RandomForest', 'XGBoost']:
        if model_name in pipeline.results:
            accuracy_dict[model_name] = pipeline.results[model_name]['accuracy']
    
    save_path = os.path.join(output_dir, '模型准确率对比.png')
    VisualizationTools.plot_model_comparison(accuracy_dict, metric='accuracy', save_path=save_path)
    
    print("\n" + "="*80)
    print("✅ 可视化完成！")
    print("="*80)
    print(f"\n📁 生成的文件：")
    print(f"   • 混淆矩阵_LogisticRegression.png")
    print(f"   • 混淆矩阵_RandomForest.png")
    print(f"   • 混淆矩阵_XGBoost.png")
    print(f"   • 模型准确率对比.png")
    print(f"   • RandomForest_特征重要性.png")
    print(f"\n💾 所有文件已保存到: {output_dir}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
