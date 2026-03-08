"""
应用评分分类预测包
"""

__version__ = "1.0.0"
__author__ = "Data Science Team"

from .models import ClassificationPipeline
from .utils import load_data, prepare_classification_data

__all__ = ['ClassificationPipeline', 'load_data', 'prepare_classification_data']
