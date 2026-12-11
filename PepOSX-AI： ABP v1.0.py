"""
多肽活性分类深度学习模型
模型新增交叉验证内部每折数据平衡，新增验证数据集按照正负例样本较小值1：1平衡，模型存储格式采用tf格式

功能：
1. 从CSV、xlsx读取多肽序列和活性标签
2. 数据预处理和探索性分析
3. 自动超参数优化
4. 训练可视化和模型训练
5. 关键氨基酸解释和活性预测
6. 模型保存和应用
"""
# 标准库
import os
import sys
import time
import json
import copy
import pickle
import re
import uuid
import random
import logging
import shutil
import platform
import itertools
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple
from logging.handlers import RotatingFileHandler
import importlib.util
import traceback
import gc
# 科学计算与数据处理
import numpy as np
import pandas as pd
import joblib
from scipy.stats import pearsonr
from typing import Dict, Any
# 机器学习 - TensorFlow/Keras
import tensorflow as tf
import tensorflow_addons as tfa
from tensorflow.keras import Model, backend as K
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Dense, Embedding, Conv1D, MaxPooling1D,
    Dropout, Flatten, Concatenate, GlobalAveragePooling1D,
    MultiHeadAttention, LayerNormalization, Add, Multiply,
    BatchNormalization
)
from tensorflow.keras.callbacks import (
    TensorBoard, ModelCheckpoint, EarlyStopping,
    ReduceLROnPlateau
)
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import register_keras_serializable

import keras_tuner as kt
from keras_tuner import Hyperband
from tensorflow.keras.saving import register_keras_serializable
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, KFold
)
from sklearn.preprocessing import (
    StandardScaler, MinMaxScaler, RobustScaler,
    MultiLabelBinarizer, LabelEncoder
)
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, f1_score,
    precision_score, recall_score, accuracy_score,
    precision_recall_fscore_support, classification_report,
    precision_recall_curve, roc_curve, auc,
    balanced_accuracy_score
)
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression

from sklearn.base import BaseEstimator,ClassifierMixin



# Imbalanced-learn
from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN, BorderlineSMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek
# from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

# 可视化
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from matplotlib_venn import venn2, venn3

# 超参数优化
from hyperopt import hp, fmin, tpe, STATUS_OK, Trials

# SHAP
import shap

# 生物信息学
from Bio.SeqUtils.ProtParam import ProteinAnalysis

# 自定义模块
import BaseLoading



# 设置中文字体支持_mac
# plt.rcParams['font.sans-serif'] = ['sans-serif']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Heiti TC', 'Microsoft YaHei', 'SimHei', 'sans-serif']
# plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号

# 设置中文字体支持_Linux
# import matplotlib.font_manager as fm
# # Font paths
# font_path_noto = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
# font_path_wqy = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"
# 
# # 加载字体
# if os.path.exists(font_path_noto):
#     fm.fontManager.addfont(font_path_noto)
# else:
#     print(f"找不到字体：{font_path_noto}")
# 
# if os.path.exists(font_path_wqy):
#     fm.fontManager.addfont(font_path_wqy)
# else:
#     print(f"找不到字体：{font_path_wqy}")
# plt.rcParams['font.sans-serif'] = ['Noto Sans CJK Regular', 'WenQuanYi Micro Hei','PingFang SC','Microsoft YaHei']
# plt.rcParams['axes.unicode_minus'] = False  # 确保可以显示负号

# 全局设置字体大小为小四号（约14点）
plt.rcParams.update({
    'font.size': 14,                # 基础字体大小
    'axes.titlesize': 16,           # 标题字体大小
    'axes.labelsize': 14,           # 轴标签字体大小
    'xtick.labelsize': 14,          # x轴刻度标签大小
    'ytick.labelsize': 14,          # y轴刻度标签大小
    'legend.fontsize': 14,          # 图例字体大小
    'figure.titlesize': 18          # 图表标题字体大小
})
# 设置随机种子，确保结果可重现
def set_global_seed(seed):
    """
    设置全局随机种子，确保TensorFlow结果可复现性
    参数:
        seed: 整数，要设置的种子值
    """
    # 设置Python内置random模块的种子
    random.seed(seed)
    # 设置NumPy的随机种子
    np.random.seed(seed)
    # 设置TensorFlow的随机种子
    tf.random.set_seed(seed)  # TensorFlow 2.x的方法
    # 设置环境变量，控制某些后端操作的随机性
    os.environ['PYTHONHASHSEED'] = str(seed)
set_global_seed(42)  # 选择一个固定种子

#-------------------------- 字体设置与顶层变量设置分界 --------------------------------------



DirDic={}
DirDic['Version']='1.0'
if platform.system() == "Darwin":  # macOS
    Sys='Mac'
    DirDic[Sys]={}
    DirDic[Sys]['Mark']='/'
else:
    Sys='Win'
    DirDic[Sys]={}
    #win路径
    DirDic[Sys]['Mark'] = '\\'

DirDic[Sys]['Dir']= os.path.join('BioPreModelConstruction', 'OptimizeLossandThredhold')


#-------------------------- 环境准备函数 --------------------------------------
def setup_training_environment(TrainParas):
    """
    初始化训练环境、创建目录结构和日志系统

    目录结构:
    DirDic[Sys]['Dir']/
    └── PeptideActivity_{timestamp}/
        ├── IntegratedModels/          # 存放整合模型相关数据
        │   ├── Models/
        │   ├── Figures/
        │   └── Evaluation/
        ├── {Activity1}/               # 根据实际加载的数据创建
        │   ├── Models/
        │   ├── Figures/
        │   ├── Logs/
        │   └── Hyper_tuning/
        ├── ...
        ├── training_config.json
        └── main.log

    参数:
        TrainParas: 训练参数字典

    返回:
        ModelPath: 模型根目录路径
        logger: 主日志记录器
    """
    # 获取基础目录
    base_dir = TrainParas.get("ModelPath", DirDic[Sys]['Dir'])

    # 创建带时间戳的根目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ModelPath = os.path.join(base_dir, f"PeptideActivity_{timestamp}")
    # ModelPath = os.path.join(base_dir, "PeptideActivity_20250519_150057")
    os.makedirs(ModelPath, exist_ok=True)

    # 创建集成模型目录
    integrated_dir = os.path.join(ModelPath, "IntegratedModels")
    os.makedirs(integrated_dir, exist_ok=True)

    # 创建集成模型的子目录
    for subdir in ["Models", "Figures", "Evaluation"]:
        os.makedirs(os.path.join(integrated_dir, subdir), exist_ok=True)

        # 设置日志记录器
    log_file = os.path.join(ModelPath, "main.log")
    logger = setup_logger(log_file)

    # 记录训练开始
    logger.info("=" * 80)
    logger.info(f"多肽活性预测模型训练 开始于 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)
    logger.info(f"训练结果将保存在: {ModelPath}")

    # 保存训练配置
    config_path = os.path.join(ModelPath, "training_config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(TrainParas, f, indent=2, ensure_ascii=False)
    logger.info(f"训练配置已保存至: {config_path}")

    return ModelPath, logger


def setup_logger(log_file, level=logging.INFO):
    """
    创建并配置日志记录器

    参数:
        log_file: 日志文件路径
        level: 日志级别

    返回:
        logger: 配置好的日志记录器
    """
    # 创建日志记录器
    logger = logging.getLogger("peptide_activity")
    logger.setLevel(level)

    # 避免重复处理程序
    if logger.handlers:
        for handler in logger.handlers:
            logger.removeHandler(handler)

            # 创建文件处理程序
    file_handler = RotatingFileHandler(
        log_file, maxBytes=10 * 1024 * 1024, backupCount=5, encoding='utf-8'
    )
    file_format = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_format)
    logger.addHandler(file_handler)

    # 创建控制台处理程序
    console_handler = logging.StreamHandler()
    console_format = logging.Formatter('%(levelname)s: %(message)s')
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    return logger


def create_activity_directory(activity, ModelPath, logger):
    """
    为单个活性创建目录结构

    参数:
        activity: 活性名称
        ModelPath: 模型根目录路径
        logger: 日志记录器

    返回:
        activity_dir: 活性目录路径
    """
    # 创建活性主目录
    activity_dir = os.path.join(ModelPath, activity)

    # 检查目录是否已存在
    if os.path.exists(activity_dir):
        logger.info(f"活性目录已存在: {activity_dir}")
        return activity_dir

        # 创建活性主目录
    os.makedirs(activity_dir, exist_ok=True)

    # 创建活性子目录
    for subdir in ["Models", "Figures", "Logs", "Hyper_tuning"]:
        os.makedirs(os.path.join(activity_dir, subdir), exist_ok=True)

    logger.info(f"已创建活性 '{activity}' 的目录结构: {activity_dir}")

    return activity_dir
def create_activity_directory_update(activity, ModelPath, logger):
    """
    为单个活性创建目录结构

    参数:
        activity: 活性名称
        ModelPath: 模型根目录路径
        logger: 日志记录器

    返回:
        activity_dir: 活性目录路径
    """
    # 创建活性主目录
    activity_dir = os.path.join(ModelPath, activity)

    # 检查目录是否已存在
    if os.path.exists(activity_dir):
        logger.info(f"活性目录已存在: {activity_dir}")
        FigureDir = os.path.join(activity_dir, "Figures_Update")
        os.makedirs(os.path.join(activity_dir, "Figures_Update"), exist_ok=True)
        return activity_dir,FigureDir

        # 创建活性主目录
    os.makedirs(activity_dir, exist_ok=True)

    # 创建活性子目录
    for subdir in ["Figures_Update"]:
        FigureDir=os.path.join(activity_dir, subdir)
        os.makedirs(os.path.join(activity_dir, subdir), exist_ok=True)

    logger.info(f"已创建活性 '{activity}' 的目录结构: {activity_dir}")

    return activity_dir,FigureDir
#-------------------------- 数据集加载与分析 --------------------------------------
def load_and_analyze_data(file_path, ModelPath, logger, visualize=True):
    """
    加载多肽数据并进行探索性分析

    处理特定格式的数据:
    - 'Sequence'列: 多肽序列
    - 'BioActivity'列: 逗号分隔的活性列表(英文或中文逗号)

    功能：
    1. 加载多肽序列及其活性数据
    2. 将逗号分隔的活性转换为二值矩阵
    3. 分析活性分布和基本统计信息
    4. 检查序列中的氨基酸是否都在编码库中
    5. 可视化活性分布（如果启用）

    参数:
        file_path: 数据文件路径 (.csv或.xlsx格式)
        ModelPath: 模型保存根目录
        logger: 日志记录器
        visualize: 是否生成可视化图表

    返回:
        data: 预处理后的数据DataFrame(包含原始列和二值活性列)
        all_activities: 所有活性名称列表
        activity_counts: 每个活性的正样本数量字典
    """

    logger.info(f"开始加载数据文件: {file_path}")

    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"数据文件不存在: {file_path}")

        # 根据文件扩展名加载数据
    file_extension = os.path.splitext(file_path)[1].lower()
    if file_extension == '.csv':
        data = pd.read_csv(file_path)
    elif file_extension in ['.xlsx', '.xls']:
        data = pd.read_excel(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {file_extension}，请提供.csv或.xlsx格式")

    logger.info(f"数据加载完成，原始数据形状: {data.shape}")

    # 检查数据基本结构和必要列
    required_columns = ['Sequence', 'BioActivity']
    missing_columns = [col for col in required_columns if col not in data.columns]
    if missing_columns:
        raise ValueError(f"数据中缺少必要列: {', '.join(missing_columns)}")

        # 数据基本信息
    logger.info(f"数据列: {', '.join(data.columns)}")
    logger.info(f"多肽序列数量: {len(data)}")

    # 检查并处理缺失值
    missing_values = data.isnull().sum()
    if missing_values.sum() > 0:
        logger.warning(f"数据中存在缺失值:\n{missing_values[missing_values > 0]}")

        # 对序列列的缺失值进行处理（删除）
        if missing_values['Sequence'] > 0:
            data = data.dropna(subset=['Sequence'])
            logger.info(f"删除了{missing_values['Sequence']}条缺失序列数据，剩余{len(data)}条")

            # 处理活性列缺失值
        if missing_values['BioActivity'] > 0:
            # 用空字符串填充缺失的活性
            data['BioActivity'] = data['BioActivity'].fillna('')
            logger.info(f"将{missing_values['BioActivity']}条缺失活性数据填充为空字符串")

    # 创建氨基酸到索引的映射
    token_to_index = {}
    _, AAsDict, _ = BaseLoading.AAsload(True, True)
    AAsList = AAsDict['AAsList']  # 获取基础库中氨基酸残基列表
    for i, aa in enumerate(AAsList):
        token_to_index[aa] = i + 1  # 避开0值（需用于填充标记）

    logger.info(f"加载了{len(token_to_index)}种氨基酸编码")

    # 检查序列中的氨基酸是否都在编码库中
    invalid_sequences = []
    for idx, seq in enumerate(data['Sequence']):
        for aa in seq:
            if aa not in token_to_index:
                invalid_sequences.append((idx, seq, aa))
                break

    if invalid_sequences:
        logger.warning(f"发现{len(invalid_sequences)}条序列包含非库内氨基酸，这些序列将被跳过")
        for idx, seq, aa in invalid_sequences[:10]:  # 只显示前10个
            logger.warning(f"行索引 {idx}，序列 '{seq}' 包含非库内氨基酸 '{aa}'")

        if len(invalid_sequences) > 10:
            logger.warning(f"... 另有 {len(invalid_sequences) - 10} 条序列包含非库内氨基酸")

            # 创建要保留的序列的索引
        valid_indices = [i for i in range(len(data)) if i not in [x[0] for x in invalid_sequences]]
        data = data.iloc[valid_indices].reset_index(drop=True)
        logger.info(f"删除非库内氨基酸序列后，剩余{len(data)}条数据")

    # 分析序列长度分布
    sequence_lengths = data['Sequence'].str.len()
    length_stats = {
        'min': sequence_lengths.min(),
        'max': sequence_lengths.max(),
        'mean': sequence_lengths.mean(),
        'median': sequence_lengths.median(),
        'std': sequence_lengths.std()
    }
    logger.info(f"序列长度统计: 最短={length_stats['min']}, 最长={length_stats['max']}, "
                f"平均={length_stats['mean']:.2f}, 中位数={length_stats['median']}, "
                f"标准差={length_stats['std']:.2f}")

    # 检查序列中的氨基酸构成
    all_aa = ''.join(data['Sequence'])
    aa_counter = Counter(all_aa)

    # 处理BioActivity列，提取所有活性类别
    # 同时支持英文逗号和中文逗号
    all_activities_list = []
    for activities_str in data['BioActivity']:
        if isinstance(activities_str, str) and activities_str.strip():
            # 替换中文逗号为英文逗号，然后拆分
            activities = re.split(r'[,，]', activities_str)
            all_activities_list.extend([act.strip() for act in activities if act.strip()])

    # 获取唯一活性并按频率排序
    activity_counts = Counter(all_activities_list)
    all_activities = sorted(activity_counts.keys(), key=lambda x: activity_counts[x], reverse=True)

    if not all_activities:
        logger.warning("未检测到任何活性数据，请检查'BioActivity'列是否正确")
        all_activities = []
        activity_counts = {}
    else:
        logger.info(f"检测到{len(all_activities)}个不同的活性类别")

        # 打印每个活性的频率
        activity_count_str = "\n".join([f"  {act}: {count} ({count / sum(activity_counts.values()) * 100:.2f}%)"
                                        for act, count in
                                        sorted(activity_counts.items(), key=lambda x: x[1], reverse=True)])
        logger.info(f"各活性出现频率:\n{activity_count_str}")

        # 将逗号分隔的活性转换为二值矩阵形式
        logger.info("将活性列表转换为二值矩阵...")

        # 创建活性二值列
        for activity in all_activities:
            data[activity] = 0  # 初始化为0

        # 填充活性值
        for idx, activities_str in enumerate(data['BioActivity']):
            if isinstance(activities_str, str) and activities_str.strip():
                activities = re.split(r'[,，]', activities_str)
                for act in activities:
                    act = act.strip()
                    if act in all_activities:
                        data.at[idx, act] = 1

                        # 更新活性计数为实际矩阵中的计数
        activity_counts = {activity: data[activity].sum() for activity in all_activities}

        # 打印每个活性的正样本数
        activity_count_str = "\n".join([f"  {act}: {count} ({count / len(data) * 100:.2f}%)"
                                        for act, count in
                                        sorted(activity_counts.items(), key=lambda x: x[1], reverse=True)])
        logger.info(f"各活性正样本数量:\n{activity_count_str}")

        # 计算活性相关性
        if len(all_activities) > 1:
            correlations = data[all_activities].corr()

            # 找出高相关性的活性对
            high_corr_pairs = []
            for i in range(len(all_activities)):
                for j in range(i + 1, len(all_activities)):
                    corr = correlations.iloc[i, j]
                    if abs(corr) > 0.7:  # 相关系数阈值
                        high_corr_pairs.append((all_activities[i], all_activities[j], corr))

            if high_corr_pairs:
                corr_str = "\n".join([f"  {a1} - {a2}: {corr:.3f}" for a1, a2, corr in high_corr_pairs])
                logger.info(f"发现高相关性活性对(|r| > 0.7):\n{corr_str}")

                # 创建数据可视化（如果启用）
    if visualize and len(all_activities) > 0:
        logger.info("生成数据可视化...")
        figures_dir = os.path.join(ModelPath, "DataExploration")
        os.makedirs(figures_dir, exist_ok=True)

        # 1. 序列长度分布图
        plt.figure(figsize=(10, 6))
        sns.histplot(sequence_lengths, bins=30, kde=True)
        plt.title("Peptide length distribution")
        plt.xlabel("Peptide length")
        plt.ylabel("Frequency")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        length_dist_path = os.path.join(figures_dir, "sequence_length_distribution.png")
        plt.savefig(length_dist_path, dpi=300)
        plt.close()
        TData = {
            'sequence_lengths': sequence_lengths,
            'figures_dir': figures_dir
        }
        joblib.dump(TData, os.path.join(figures_dir, 'sequence_length_data.joblib'), compress=0)
        logger.info(f"序列长度分布图已保存至: {length_dist_path}")

        # 2. 氨基酸组成分布
        plt.figure(figsize=(12, 6))
        aa_freq = {aa: count / len(all_aa) * 100 for aa, count in aa_counter.items()}
        sns.barplot(x=list(aa_freq.keys()), y=list(aa_freq.values()))
        plt.title("Amino acid composition")
        plt.xlabel("Amino acids")
        plt.ylabel("Percentage(%)")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        aa_dist_path = os.path.join(figures_dir, "amino_acid_distribution.png")
        plt.savefig(aa_dist_path, dpi=300)
        plt.close()
        TData = {
            'aa_counter': aa_counter,
            'all_aa': all_aa,
            'aa_freq': aa_freq,
            'figures_dir': figures_dir
        }
        joblib.dump(TData, os.path.join(figures_dir, 'amino_acid_composition_data.joblib'), compress=0)
        logger.info(f"氨基酸组成分布图已保存至: {aa_dist_path}")

        # 3. 活性分布图（top 30）
        plt.figure(figsize=(16, 8))
        activities_sorted = sorted(activity_counts.items(), key=lambda x: x[1], reverse=True)
        top_activities = activities_sorted[:min(30, len(activities_sorted))]

        sns.barplot(x=[a[0] for a in top_activities], y=[a[1] for a in top_activities])
        plt.title("TOP 30 activities")
        plt.xlabel("Activity")
        plt.ylabel("Positive samples")
        plt.xticks(rotation=90)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        activity_dist_path = os.path.join(figures_dir, "activity_distribution_top30.png")
        plt.savefig(activity_dist_path, dpi=300)
        plt.close()
        TData = {
            'activity_counts': activity_counts,
            'top_activities': top_activities,
            'figures_dir': figures_dir
        }

        joblib.dump(TData, os.path.join(figures_dir, 'activity_distribution_data.joblib'), compress=0)
        logger.info(f"活性分布图已保存至: {activity_dist_path}")

        # 4. 如果活性数大于1，生成相关性热图（top 30）
        if len(all_activities) > 1:
            top_activities_names = [a[0] for a in top_activities]
            if len(top_activities_names) > 1:
                plt.figure(figsize=(16, 14))
                sns.heatmap(data[top_activities_names].corr(),
                            annot=True, cmap='coolwarm', vmin=-1, vmax=1, center=0,
                            annot_kws={"size": 8})
                plt.title("TOP 30 activities related heat map")
                plt.tight_layout()
                corr_heatmap_path = os.path.join(figures_dir, "activity_correlation_heatmap_top30.png")
                plt.savefig(corr_heatmap_path, dpi=300)
                plt.close()
                TData = {
                    'data': data[top_activities_names],
                    'correlation_matrix': data[top_activities_names].corr(),
                    'top_activities_names': top_activities_names,
                    'figures_dir': figures_dir
                }
                joblib.dump(TData, os.path.join(figures_dir, 'activity_correlation_data.joblib'), compress=0)

                logger.info(f"活性相关性热图已保存至: {corr_heatmap_path}")

                # 5. 为前10个活性绘制序列长度箱线图
        if len(all_activities) > 0:
            top_activities_names = [a[0] for a in activities_sorted[:min(10, len(activities_sorted))]]
            plt.figure(figsize=(14, 8))

            # 准备数据
            box_data = []
            labels = []

            # 非活性序列
            non_active_lengths = sequence_lengths[data[top_activities_names].sum(axis=1) == 0]
            if len(non_active_lengths) > 0:
                box_data.append(non_active_lengths)
                labels.append("Non-active")

                # 各活性序列
            for activity in top_activities_names:
                active_lengths = sequence_lengths[data[activity] == 1]
                box_data.append(active_lengths)
                labels.append(activity)

                # 绘制箱线图
            plt.boxplot(box_data, labels=labels, patch_artist=True)
            plt.title("Peptide length distribution of different acitivities")
            plt.xlabel("Activity")
            plt.ylabel("Peptide length")
            plt.xticks(rotation=90)
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            length_by_activity_path = os.path.join(figures_dir, "sequence_length_by_activity_top10.png")
            plt.savefig(length_by_activity_path, dpi=300)
            plt.close()
            TData = {
                'top_activities_names': top_activities_names,
                'sequence_lengths': sequence_lengths,
                'data': data,
                'box_data': box_data,
                'labels': labels,
                'figures_dir': figures_dir
            }

            joblib.dump(TData, os.path.join(figures_dir, 'sequence_length_by_activity_data.joblib'), compress=0)
            logger.info(f"活性序列长度分布图已保存至: {length_by_activity_path}")

            # 6. 多活性肽的分布图
        activity_counts_per_peptide = data[all_activities].sum(axis=1)
        plt.figure(figsize=(12, 6))
        sns.countplot(x=activity_counts_per_peptide)
        plt.title("Number of activities per peptide")
        plt.xlabel("Number activities")
        plt.ylabel("Number of peptides")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        multi_activity_path = os.path.join(figures_dir, "multiple_activities_distribution.png")
        plt.savefig(multi_activity_path, dpi=300)
        plt.close()
        TData = {
            'activity_counts_per_peptide': activity_counts_per_peptide,
            'figures_dir': figures_dir
        }

        joblib.dump(TData, os.path.join(figures_dir, 'multiple_activities_distribution_data.joblib'), compress=0)
        logger.info(f"多活性肽分布图已保存至: {multi_activity_path}")

    token_to_index['<PAD>'] = 0  # 填充标记
    logger.info("数据加载和探索分析完成")

    return data, all_activities, activity_counts,token_to_index

#-------------------------- 序列清洗与准备 ----------------------------------------
def preprocess_sequences(data, TrainParas, logger):
    """
    预处理多肽序列，过滤掉无法计算理化特性的序列

    功能:
    1. 检查无效序列（非标准氨基酸）
    2. 过滤掉无法计算理化特性的序列

    参数:
        data: 包含多肽序列的DataFrame
        TrainParas: 训练参数字典
        logger: 日志记录器

    返回:
        clean_data: 预处理后的DataFrame，只包含可计算理化特性的序列
    """

    logger.info("开始预处理多肽序列...")

    # 复制数据，避免修改原始数据
    clean_data = data.copy()

    # 标准氨基酸字母表
    standard_aa = set("ACDEFGHIKLMNPQRSTVWY")

    # 初始化统计信息
    stats = {
        "original_count": len(clean_data),
        "non_standard_aa": 0,
        "final_count": 0
    }

    # 检测无效序列的索引
    invalid_indices = []
    invalid_reasons = {}

    for idx, row in clean_data.iterrows():
        seq = row["Sequence"]
        invalid_reason = []

        # 检查非标准氨基酸
        non_standard = set(seq) - standard_aa
        if non_standard:
            invalid_reason.append(f"含非标准氨基酸({','.join(non_standard)})")
            stats["non_standard_aa"] += 1

            # 如果有任何问题，添加到无效列表
        if invalid_reason:
            invalid_indices.append(idx)
            invalid_reasons[idx] = "; ".join(invalid_reason)

            # 移除无效序列
    if invalid_indices:
        # 记录被移除的序列
        removed_seqs_path = os.path.join(TrainParas.get("ModelPath", "."), "removed_sequences.csv")
        removed_df = clean_data.loc[invalid_indices].copy()
        removed_df["removal_reason"] = removed_df.index.map(lambda x: invalid_reasons.get(x, "未知原因"))
        removed_df.to_csv(removed_seqs_path, index=True)

        # 移除无效序列
        clean_data = clean_data.drop(invalid_indices)
        logger.info(f"移除了 {len(invalid_indices)} 条含有非标准氨基酸的序列，详情已保存到: {removed_seqs_path}")

        # 更新统计信息
    stats["final_count"] = len(clean_data)
    stats["removed_count"] = stats["original_count"] - stats["final_count"]

    # 记录处理结果
    logger.info(f"序列预处理完成: 原始序列 {stats['original_count']} 条")
    logger.info(f"  - 含非标准氨基酸序列: {stats['non_standard_aa']} 条")
    logger.info(f"最终保留 {stats['final_count']} 条序列 "
                f"(移除 {stats['removed_count']} 条, {stats['removed_count'] / stats['original_count']:.1%})")

    return clean_data
#-------------------------- 计算物理化学特性 --------------------------------------
def process_physicochemical_features(data, TrainParas, ModelPath, logger):
    """
    计算多肽序列的物理化学特性，并移除计算失败的序列

    功能：
    1. 计算多种物理化学特性（如疏水性、电荷、分子量等）
    2. 移除无法计算理化特性的序列
    3. 可选特性归一化
    4. 特性可视化（如相关性热图、分布图）
    5. 保存特性配置，便于后续预测

    参数:
        data: 包含多肽序列的DataFrame
        TrainParas: 训练参数字典
        ModelPath: 模型保存根目录
        logger: 日志记录器

    返回:
        clean_data: 清理后的DataFrame，移除了无法计算理化特性的序列
        physchem_data: 物理化学特性数组 [n_samples, n_features]
        seq_to_features_map: 序列到特征索引的映射字典
        physchem_config: 物理化学特性配置字典，包含特性名称、标准化参数等
    """

    # 复制数据，避免修改原始数据
    clean_data = data.copy()

    # 获取序列列表
    sequences = clean_data["Sequence"].values

    # 获取物理化学特性计算配置
    physchem_config = TrainParas.get("physicochemical_features", {})

    # 如果禁用物理化学特性，直接返回原始数据
    if not physchem_config.get("enabled", True):
        logger.info("物理化学特性计算已禁用")
        return clean_data, None, None, None

        # 获取要计算的特性列表
    selected_features = physchem_config.get("features", "all")

    # 定义所有可用的特性及其计算函数
    ALL_FEATURES = {
        "molecular_weight": lambda pa: pa.molecular_weight(),
        "aromaticity": lambda pa: pa.aromaticity(),
        "instability_index": lambda pa: pa.instability_index(),
        "isoelectric_point": lambda pa: pa.isoelectric_point(),
        "gravy": lambda pa: pa.gravy(),  # Grand average of hydropathy
        "hydrophobicity": lambda pa: pa.gravy(),  # 同义词，为了与配置参数匹配
        "secondary_alpha": lambda pa: pa.secondary_structure_fraction()[0],  # Alpha helix fraction
        "secondary_beta": lambda pa: pa.secondary_structure_fraction()[1],  # Beta sheet fraction
        "secondary_turn": lambda pa: pa.secondary_structure_fraction()[2],  # Turn fraction
        "molar_extinction_280": lambda pa: pa.molar_extinction_coefficient()[0],  # Assuming Cys reduced
        "molar_extinction_280_oxidized": lambda pa: pa.molar_extinction_coefficient()[1],  # Assuming Cys oxidized
        "charge_at_pH7": lambda pa: pa.charge_at_pH(7.0),  # Net charge at physiological pH
    }

    # 氨基酸成分百分比 - 改进的方法
    AA_LETTERS = "ACDEFGHIKLMNPQRSTVWY"

    # 创建一个函数来返回特定氨基酸的百分比
    def get_aa_percent(pa, amino_acid):
        try:
            aa_percent = pa.get_amino_acids_percent()
            return aa_percent.get(amino_acid, 0.0)
        except:
            return 0.0

            # 为每个氨基酸添加一个特性函数

    for amino_acid in AA_LETTERS:
        feature_name = f"percent_{amino_acid}"
        ALL_FEATURES[feature_name] = lambda pa, amino_acid = amino_acid: get_aa_percent(pa, amino_acid)

        # 如果指定了"all"，使用所有特性
    if selected_features == "all":
        selected_features = list(ALL_FEATURES.keys())
        # 否则，确保所有选定的特性都是可用的
    else:
        for feature in selected_features:
            if feature not in ALL_FEATURES:
                logger.warning(f"未知的物理化学特性: {feature}，将被忽略")
        selected_features = [f for f in selected_features if f in ALL_FEATURES]

        # 检查是否有有效的特性要计算
    if not selected_features:
        logger.warning("没有有效的物理化学特性要计算")
        return clean_data, None, None, None

    logger.info(f"开始计算{len(selected_features)}个物理化学特性: {', '.join(selected_features[:5])}..." +
                ("" if len(selected_features) <= 5 else f" 等共{len(selected_features)}个特性"))
    start_time = time.time()

    # 初始化特性数组
    n_samples = len(sequences)
    n_features = len(selected_features)
    physchem_data = np.zeros((n_samples, n_features))

    # 跟踪失败的序列索引
    failed_indices = []

    # 创建序列到特征索引的映射
    seq_to_features_map = {}
    original_to_new_index = {}  # 原始索引到新特征索引的映射

    # 计算特性
    for i, (idx, row) in enumerate(clean_data.iterrows()):
        seq = row["Sequence"]
        try:
            # 跳过无效序列
            if not seq or not isinstance(seq, str):
                failed_indices.append(idx)
                logger.debug(f"序列无效或非字符串类型: {seq}")
                continue

            # 处理序列，移除非标准氨基酸以适应ProteinAnalysis类
            clean_seq = ''.join([aa for aa in seq if aa in AA_LETTERS])

            # 如果清理后序列为空，跳过该序列
            if not clean_seq:
                failed_indices.append(idx)
                logger.debug(f"清理后序列为空: {seq}")
                continue

                # 创建ProteinAnalysis对象
            pa = ProteinAnalysis(clean_seq)

            # 检查是否所有特性都能计算成功
            feature_success = True
            for j, feature in enumerate(selected_features):
                try:
                    physchem_data[i, j] = ALL_FEATURES[feature](pa)
                except Exception as e:
                    # 如果任何特性计算失败，标记整个序列为失败
                    logger.debug(f"计算特性 {feature} 对序列 {seq} 失败: {str(e)}")
                    feature_success = False
                    break

            if not feature_success:
                failed_indices.append(idx)
                continue

                # 如果所有特性都计算成功，添加映射
            seq_to_features_map[seq] = i
            original_to_new_index[idx] = i

        except Exception as e:
            # 如果整个序列处理失败，记录错误
            logger.debug(f"处理序列 {seq} 失败: {str(e)}")
            failed_indices.append(idx)

            # 如果有失败的序列，移除它们
    if failed_indices:
        # 记录被移除的序列
        removed_seqs_path = os.path.join(ModelPath, "removed_physchem_sequences.csv")
        removed_df = clean_data.loc[failed_indices].copy()
        removed_df["removal_reason"] = "理化特性计算失败"
        removed_df.to_csv(removed_seqs_path, index=True)

        # 从数据中移除失败序列
        clean_data = clean_data.drop(failed_indices)
        logger.warning(f"由于理化特性计算失败，移除了 {len(failed_indices)} 条序列，详情已保存到: {removed_seqs_path}")

        # 重新整理特征数组，移除失败序列的特征
    if failed_indices:
        # 创建新的特征数组，只包含成功的序列
        valid_indices = [i for i in range(n_samples) if i in seq_to_features_map.values()]
        physchem_data = physchem_data[valid_indices]

        # 更新特征映射
        seq_to_features_map = {seq: i for i, seq in enumerate(clean_data["Sequence"].values)}

        # 特性归一化 - 根据顶层参数的设置
    normalization_method = physchem_config.get("normalization", "standard")
    scaler = None

    if normalization_method != "none":
        if normalization_method == "standard":
            logger.info("使用标准化(StandardScaler)归一化物理化学特性")
            scaler = StandardScaler()
        elif normalization_method == "minmax":
            logger.info("使用最小-最大(MinMaxScaler)归一化物理化学特性")
            scaler = MinMaxScaler()
        elif normalization_method == "robust":
            logger.info("使用稳健(RobustScaler)归一化物理化学特性")
            scaler = RobustScaler()
        else:
            logger.warning(f"未知的归一化方法: {normalization_method}，使用标准化(StandardScaler)")
            scaler = StandardScaler()

        physchem_data = scaler.fit_transform(physchem_data)
    else:
        logger.info("不进行物理化学特性归一化")

        # 更新特性配置，加入标准化参数
    physchem_config.update({
        "features": selected_features,
        "normalization": normalization_method,
        "n_features": n_features
    })

    # 如果使用了缩放器，保存其参数
    if scaler:
        if hasattr(scaler, 'mean_') and hasattr(scaler, 'scale_'):
            physchem_config["scaler_mean"] = scaler.mean_.tolist()
            physchem_config["scaler_scale"] = scaler.scale_.tolist()
        elif hasattr(scaler, 'min_') and hasattr(scaler, 'scale_'):
            physchem_config["scaler_min"] = scaler.min_.tolist()
            physchem_config["scaler_scale"] = scaler.scale_.tolist()

            # 保存特性配置
    config_path = os.path.join(ModelPath, "physicochemical_config.json")

    with open(config_path, 'w', encoding='utf-8') as f:
        # 替换任何不可JSON序列化的值
        json_safe_config = {k: (v if isinstance(v, (list, str, int, float, bool, type(None))) else str(v))
                            for k, v in physchem_config.items()}
        json.dump(json_safe_config, f, indent=2, ensure_ascii=False)
    logger.info(f"物理化学特性配置已保存至: {config_path}")

    # 创建物理化学特性可视化
    if physchem_config.get("feature_importance", True):  # 使用feature_importance作为是否生成可视化的标志
        logger.info("生成物理化学特性可视化...")
        figures_dir = os.path.join(ModelPath, "PhyschemFeatures")
        os.makedirs(figures_dir, exist_ok=True)

        # 创建特性的DataFrame，方便可视化
        physchem_df = pd.DataFrame(
            data=physchem_data,
            columns=selected_features
        )

        # 1. 特性分布图
        plt.figure(figsize=(15, 10))
        for i, feature in enumerate(selected_features):
            plt.subplot(int(np.ceil(n_features / 3)), 3, i + 1)
            sns.histplot(physchem_df[feature], kde=True)
            plt.title(feature)
            plt.tight_layout()

        dist_path = os.path.join(figures_dir, "physchem_distributions.png")
        plt.savefig(dist_path, dpi=300, bbox_inches='tight')
        plt.close()
        TData = {
            'selected_features': selected_features,
            'n_features': n_features,
            'physchem_df': physchem_df,
            'figures_dir': figures_dir
        }
        joblib.dump(TData, os.path.join(figures_dir, 'physchem_distributions_data.joblib'), compress=0)
        logger.info(f"物理化学特性分布图已保存至: {dist_path}")

        # 2. 特性相关性热图
        plt.figure(figsize=(14, 12))
        correlation_matrix = physchem_df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm',
                    vmin=-1, vmax=1, center=0, annot_kws={"size": 8})
        plt.title("physchem_correlations")
        plt.tight_layout()

        corr_path = os.path.join(figures_dir, "physchem_correlations.png")
        plt.savefig(corr_path, dpi=300, bbox_inches='tight')
        plt.close()
        TData = {
            'physchem_df': physchem_df,
            'correlation_matrix': correlation_matrix,
            'figures_dir': figures_dir
        }

        joblib.dump(TData, os.path.join(figures_dir, 'physchem_correlations_data.joblib'), compress=0)
        logger.info(f"物理化学特性相关性热图已保存至: {corr_path}")

        # 3. 序列长度与特性关系图（选择几个重要特性）
        seq_lengths = np.array([len(seq) for seq in clean_data["Sequence"]])
        key_features = ['molecular_weight', 'isoelectric_point', 'gravy', 'instability_index']
        key_features = [f for f in key_features if f in selected_features]

        if key_features:
            plt.figure(figsize=(16, 12))
            for i, feature in enumerate(key_features):
                if i >= 4:  # 最多显示4个特性
                    break
                plt.subplot(2, 2, i + 1)
                plt.scatter(seq_lengths, physchem_df[feature], alpha=0.5)
                plt.title(f"Peptide length vs {feature}")
                plt.xlabel("Peptide length")
                plt.ylabel(feature)
                plt.grid(True, alpha=0.3)
            plt.tight_layout()
            length_corr_path = os.path.join(figures_dir, "length_vs_physchem.png")
            plt.savefig(length_corr_path, dpi=300, bbox_inches='tight')
            plt.close()
            logger.info(f"序列长度与特性关系图已保存至: {length_corr_path}")
            TData = {
                'key_features': key_features,
                'seq_lengths': seq_lengths,
                'physchem_df': physchem_df,
                'figures_dir': figures_dir
            }

            joblib.dump(TData, os.path.join(figures_dir, 'length_vs_physchem_data.joblib'), compress=0)
            # 添加序列到特征索引映射的统计信息
    logger.info(f"成功计算了 {len(clean_data)} 条序列的理化特性 ({n_features} 个特征)")

    # 记录处理统计信息
    original_count = len(data)
    removed_count = original_count - len(clean_data)
    if removed_count > 0:
        logger.info(f"总结: 原始数据 {original_count} 条序列，"
                    f"移除 {removed_count} 条({removed_count / original_count:.1%})，"
                    f"最终保留 {len(clean_data)} 条")

    logger.info(f"物理化学特性计算完成，用时 {time.time() - start_time:.2f} 秒")

    return clean_data, physchem_data, seq_to_features_map, physchem_config



#-------------------------- 准备序列编码器 --------------------------------------
def prepare_sequence_encoders(sequences, TrainParas, ModelPath, token_to_index, logger):
    """
    准备多肽序列编码器和相关资源

    支持的编码方法:
    1. one_hot: 独热编码
    2. binary: 二进制编码
    3. integer: 整数编码
    4. embedding: 嵌入式编码(需预训练或训练中学习)
    5. blosum: BLOSUM矩阵编码

    参数:
        sequences: 多肽序列列表或数组
        TrainParas: 训练参数字典
        ModelPath: 模型保存根目录
        logger: 日志记录器

    返回:
        encoder_resources: 包含编码器及相关资源的字典
    """
    # 获取序列编码配置
    encoding_config = TrainParas.get("sequence_processing", {})
    # print('encoding_config定义前',encoding_config)
    # 确定序列最大长度（如果未指定，则使用数据中的最长序列）
    max_length = encoding_config.get("max_length", 100)
    if max_length <= 0:
        max_length = max(len(seq) for seq in sequences)
        logger.info(f"自动确定序列最大长度: {max_length}")
    else:
        logger.info(f"使用指定的序列最大长度: {max_length}")

        # 获取编码方法
    encoding_method = encoding_config.get("method", "one_hot")
    logger.info(f"序列编码方法: {encoding_method}")

    # 创建氨基酸到索引的映射
    # import BaseLoading
    # token_to_index = {}
    # _, AAsDict, _ = BaseLoading.AAsload(True, True)
    # AAsList = AAsDict['AAsList']  # 获取基础库中氨基酸残基列表
    # for i, aa in enumerate(AAsList):
    #     token_to_index[aa] = i + 1  # 避开0值（需用于填充标记）
    #
    # # 添加填充标记
    # token_to_index['<PAD>'] = 0

    # 获取词汇表大小
    vocab_size = len(token_to_index)
    logger.info(f"氨基酸词汇表大小: {vocab_size} (包括填充标记)")

    # 初始化编码器资源字典
    encoder_resources = {
        "method": encoding_method,
        "max_length": max_length,
        "vocab_size": vocab_size,
        "token_to_index": token_to_index,
        "padding_idx": 0
    }

    # 根据不同编码方法准备资源
    if encoding_method == "one_hot":
        # 一热编码不需要额外资源，只需指定维度
        encoder_resources["encoding_dim"] = vocab_size
        logger.info(f"一热编码维度: {vocab_size}")

    elif encoding_method == "binary":
        # 二进制编码需要确定位数
        bit_size = int(np.ceil(np.log2(vocab_size)))
        encoder_resources["bit_size"] = bit_size
        encoder_resources["encoding_dim"] = bit_size

        # 创建氨基酸到二进制表示的映射
        binary_dict = {}
        for aa, idx in token_to_index.items():
            # 将索引转换为二进制表示，并填充到指定位数
            binary = format(idx, f'0{bit_size}b')
            binary_dict[aa] = [int(bit) for bit in binary]

        encoder_resources["binary_dict"] = binary_dict
        logger.info(f"二进制编码位数: {bit_size}")

    elif encoding_method == "integer":
        # 整数编码直接使用氨基酸索引
        encoder_resources["encoding_dim"] = 1
        logger.info("使用整数编码，每个氨基酸映射为单个整数")

    elif encoding_method == "embedding":
        # 嵌入式编码需要确定嵌入维度
        embedding_dim = encoding_config.get("embedding_dim", 16)
        encoder_resources["embedding_dim"] = embedding_dim
        encoder_resources["encoding_dim"] = embedding_dim
        logger.info(f"嵌入式编码维度: {embedding_dim}")

        # 如果提供了预训练嵌入，加载它
        pretrained_embedding = encoding_config.get("pretrained_embedding", None)
        if pretrained_embedding and os.path.exists(pretrained_embedding):
            logger.info(f"加载预训练嵌入矩阵: {pretrained_embedding}")
            try:
                embed_matrix = np.load(pretrained_embedding)
                encoder_resources["embedding_matrix"] = embed_matrix
                logger.info(f"已加载预训练嵌入矩阵，形状: {embed_matrix.shape}")
            except Exception as e:
                logger.warning(f"加载预训练嵌入失败: {str(e)}")

    elif encoding_method == "blosum":
        # BLOSUM矩阵编码
        blosum_type = encoding_config.get("blosum_type", "BLOSUM62")
        logger.info(f"使用{blosum_type}矩阵编码")

        # BLOSUM62矩阵
        blosum62 = {
            'A': [4, -1, -2, -2, 0, -1, -1, 0, -2, -1, -1, -1, -1, -2, -1, 1, 0, -3, -2, 0],
            'R': [-1, 5, 0, -2, -3, 1, 0, -2, 0, -3, -2, 2, -1, -3, -2, -1, -1, -3, -2, -3],
            'N': [-2, 0, 6, 1, -3, 0, 0, 0, 1, -3, -3, 0, -2, -3, -2, 1, 0, -4, -2, -3],
            'D': [-2, -2, 1, 6, -3, 0, 2, -1, -1, -3, -4, -1, -3, -3, -1, 0, -1, -4, -3, -3],
            'C': [0, -3, -3, -3, 9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1],
            'Q': [-1, 1, 0, 0, -3, 5, 2, -2, 0, -3, -2, 1, 0, -3, -1, 0, -1, -2, -1, -2],
            'E': [-1, 0, 0, 2, -4, 2, 5, -2, 0, -3, -3, 1, -2, -3, -1, 0, -1, -3, -2, -2],
            'G': [0, -2, 0, -1, -3, -2, -2, 6, -2, -4, -4, -2, -3, -3, -2, 0, -2, -2, -3, -3],
            'H': [-2, 0, 1, -1, -3, 0, 0, -2, 8, -3, -3, -1, -2, -1, -2, -1, -2, -2, 2, -3],
            'I': [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4, 2, -3, 1, 0, -3, -2, -1, -3, -1, 3],
            'L': [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4, -2, 2, 0, -3, -2, -1, -2, -1, 1],
            'K': [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5, -1, -3, -1, 0, -1, -3, -2, -2],
            'M': [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5, 0, -2, -1, -1, -1, -1, 1],
            'F': [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6, -4, -2, -2, 1, 3, -1],
            'P': [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7, -1, -1, -4, -3, -2],
            'S': [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4, 1, -3, -2, -2],
            'T': [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5, -2, -2, 0],
            'W': [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11, 2, -3],
            'Y': [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7, -1],
            'V': [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4],
            '<PAD>': [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]  # 填充值
        }

        encoder_resources["blosum_matrix"] = blosum62
        encoder_resources["encoding_dim"] = len(blosum62['A'])
        logger.info(f"BLOSUM编码维度: {encoder_resources['encoding_dim']}")

    elif encoding_method == "esm":
        # ESM预训练模型特征编码 - 仅提供信息
        logger.warning("ESM编码需要额外的依赖，当前未启用")
        logger.info("回退到一热编码")
        encoder_resources["method"] = "one_hot"
        encoder_resources["encoding_dim"] = vocab_size

    else:
        logger.warning(f"未知的编码方法: {encoding_method}，回退到一热编码")
        encoder_resources["method"] = "one_hot"
        encoder_resources["encoding_dim"] = vocab_size

        # 保存编码器配置
    config_path = os.path.join(ModelPath, "sequence_encoder_config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        # 过滤掉不可JSON序列化的对象
        json_safe_config = {
            k: v for k, v in encoder_resources.items()
            if k not in ["esm_features", "embedding_matrix"] and isinstance(v, (
            dict, list, str, int, float, bool, type(None)))
        }
        json.dump(json_safe_config, f, indent=2, ensure_ascii=False)
    logger.info(f"序列编码配置已保存至: {config_path}")

    # 可视化编码表示（如果有嵌入）
    if encoding_method == "embedding" and "embedding_matrix" in encoder_resources:
        try:
            figures_dir = os.path.join(ModelPath, "EncodingVisualization")
            os.makedirs(figures_dir, exist_ok=True)

            embedding_matrix = encoder_resources["embedding_matrix"]

            # 使用t-SNE可视化嵌入
            tsne = TSNE(n_components=2, random_state=42)
            reduced_embeddings = tsne.fit_transform(embedding_matrix[1:])  # 跳过填充标记

            plt.figure(figsize=(12, 10))
            plt.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], alpha=0.7)

            # 标记氨基酸
            for i, aa in enumerate(token_to_index.keys()):
                if aa != "<PAD>":
                    plt.annotate(aa, (reduced_embeddings[i - 1, 0], reduced_embeddings[i - 1, 1]))

            plt.title("t-SNE visualization with amino acid embed")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            embed_viz_path = os.path.join(figures_dir, "amino_acid_embeddings.png")
            plt.savefig(embed_viz_path, dpi=300)
            plt.close()
            TData = {
                'reduced_embeddings': reduced_embeddings,
                'token_to_index': token_to_index,
                'figures_dir': figures_dir
            }

            joblib.dump(TData, os.path.join(figures_dir, 'amino_acid_embeddings_data.joblib'), compress=0)
            logger.info(f"氨基酸嵌入可视化已保存至: {embed_viz_path}")
        except Exception as e:
            logger.warning(f"生成嵌入可视化失败: {str(e)}")

    logger.info("序列编码准备完成")
    # print('encoding_config定义后',encoding_config)
    return encoder_resources


#--------------------------- 选择要训练的活性 -------------------------------------
def select_activities_for_training(data, all_activities, activity_counts, TrainParas, logger):
    """
    根据配置选择要训练的生物活性

    功能：
    1. 根据选择方法筛选活性:
       - 'all': 所有活性
       - 'top_n': 样本数最多的前N个活性
       - 'selected': 手动指定的活性列表
       - 'threshold': 满足样本数阈值的活性
    2. 应用样本数上限约束
    3. 分析每个活性的样本数量和分布
    4. 可选执行活性相关分析

    参数:
        data: 包含多肽序列和活性的DataFrame
        all_activities: 所有可用活性的列表
        activity_counts: 每个活性的正样本数量字典
        TrainParas: 训练参数字典
        logger: 日志记录器

    返回:
        selected_activities: 选定的活性列表
        activity_info: 活性相关信息字典，包含正负样本比例等
    """

    # 获取活性选择配置
    activity_selection = TrainParas.get("activity_selection", {})
    print(activity_selection)
    # 初始化活性信息字典
    activity_info = {
        "total_activities": len(all_activities),
        "selected_count": 0,
        "positive_samples": {},
        "negative_samples": {},
        "class_weights": {},
        "metrics": {}
    }

    logger.info(f"开始从{len(all_activities)}个活性中选择训练目标")

    # 获取选择方法
    method = activity_selection.get("method", "threshold")
    logger.info(f"活性选择方法: {method}")

    # 根据不同方法选择活性
    if method == "all":
        # 使用所有活性
        candidate_activities = all_activities
        logger.info(f"选择所有{len(candidate_activities)}个活性")

    elif method == "top_n":
        # 选择样本数最多的前N个活性
        top_n = activity_selection.get("top_n", 10)
        sorted_activities = sorted(all_activities, key=lambda x: activity_counts[x], reverse=True)
        candidate_activities = sorted_activities[:min(top_n, len(sorted_activities))]
        logger.info(f"选择样本数最多的前{len(candidate_activities)}个活性")

    elif method == "selected":
        # 用户指定的活性列表
        specified_activities = activity_selection.get("selected", [])

        # 检查指定的活性是否都存在
        missing_activities = [act for act in specified_activities if act not in all_activities]
        if missing_activities:
            logger.warning(f"以下指定的活性在数据中不存在: {', '.join(missing_activities)}")

            # 过滤出存在的活性
        candidate_activities = [act for act in specified_activities if act in all_activities]
        logger.info(f"根据用户指定，选择{len(candidate_activities)}个活性")

    elif method == "threshold":
        # 根据最低样本数阈值选择活性
        min_samples = activity_selection.get("min_samples", 200)

        filtered_activities = [act for act in all_activities
                               if activity_counts[act] >= min_samples]

        excluded_activities = [act for act in all_activities
                               if activity_counts[act] < min_samples]

        if excluded_activities:
            logger.info(f"以下活性因正样本数量少于{min_samples}而被排除: "
                        f"{', '.join([f'{act}({activity_counts[act]})' for act in excluded_activities[:10]])}")
            if len(excluded_activities) > 10:
                logger.info(f"... 另有 {len(excluded_activities) - 10} 个活性被排除")

        candidate_activities = filtered_activities
        logger.info(f"应用样本数阈值后，选择{len(candidate_activities)}个活性")

    else:
        logger.warning(f"未知的活性选择方法: {method}，使用所有活性")
        candidate_activities = all_activities

        # 应用样本数上限约束
    max_samples = activity_selection.get("max_samples", 10000)
    if max_samples > 0:
        # 先根据样本数排序
        sorted_candidates = sorted(candidate_activities, key=lambda x: activity_counts[x], reverse=True)

        # 找出样本总数超过上限的活性
        final_candidates = []
        for act in sorted_candidates:
            if activity_counts[act] <= max_samples:
                final_candidates.append(act)
            else:
                logger.info(f"活性 '{act}' 样本数({activity_counts[act]})超过上限({max_samples})，将被限制使用")
                # 可以选择完全排除或使用子采样，这里选择保留
                final_candidates.append(act)

        candidate_activities = final_candidates

        # 应用最大模型数量限制
    max_models = activity_selection.get("max_models", 50)
    if max_models > 0 and len(candidate_activities) > max_models:
        # 按样本数排序，选择前max_models个活性
        sorted_by_samples = sorted(candidate_activities, key=lambda x: activity_counts[x], reverse=True)
        candidate_activities = sorted_by_samples[:max_models]
        logger.info(f"由于模型数量限制({max_models})，仅选择样本数最多的前{max_models}个活性")

        # 选定最终活性列表
    selected_activities = candidate_activities

    # 如果没有活性被选中，提供警告
    if not selected_activities:
        logger.warning("没有活性满足选择条件，请调整选择参数或检查数据")
        return [], activity_info

    activity_info["selected_count"] = len(selected_activities)
    logger.info(f"最终选定{len(selected_activities)}个活性进行训练")

    # 为选定的活性计算样本分布
    for act in selected_activities:
        # 计算正负样本数
        positive_count = activity_counts[act]
        negative_count = len(data) - positive_count

        # 存储样本数
        activity_info["positive_samples"][act] = positive_count
        activity_info["negative_samples"][act] = negative_count

        # 计算类别权重
        # weight = N_samples / (n_classes * N_samples_for_class)
        n_samples = len(data)
        n_classes = 2  # 二分类

        pos_weight = n_samples / (n_classes * positive_count) if positive_count > 0 else 1.0
        neg_weight = n_samples / (n_classes * negative_count) if negative_count > 0 else 1.0

        activity_info["class_weights"][act] = {
            "positive": pos_weight,
            "negative": neg_weight,
            "pos_neg_ratio": positive_count / max(negative_count, 1)
        }

        # 记录日志
        logger.info(f"活性 '{act}': 正样本={positive_count}, 负样本={negative_count}, "
                    f"正负比=1:{negative_count / max(positive_count, 1):.1f}")

        # 执行活性相关分析，使用visualization设置决定是否执行可视化
    visualization_config = TrainParas.get("visualization", {})
    visualize = visualization_config.get("save_individual_plots", True)

    if len(selected_activities) > 1:
        logger.info("分析选定活性间的相关性...")

        # 计算相关性矩阵
        correlations = data[selected_activities].corr()

        # 找出高相关性的活性对
        high_corr_pairs = []
        for i in range(len(selected_activities)):
            for j in range(i + 1, len(selected_activities)):
                act1 = selected_activities[i]
                act2 = selected_activities[j]
                corr = correlations.loc[act1, act2]
                if abs(corr) > 0.5:  # 相关系数阈值
                    high_corr_pairs.append((act1, act2, corr))

        if high_corr_pairs:
            logger.info("发现以下活性对具有较高相关性(|r| > 0.5):")
            for act1, act2, corr in high_corr_pairs:
                logger.info(f"  {act1} - {act2}: r = {corr:.3f}")

                # 计算共现矩阵
                confusion = pd.crosstab(data[act1], data[act2])

                # 记录共现信息
                if "correlations" not in activity_info:
                    activity_info["correlations"] = {}

                    # 活性共现情况
                both_positive = int(confusion.loc[1, 1]) if 1 in confusion.index and 1 in confusion.columns else 0
                act1_only = int(confusion.loc[1, 0]) if 1 in confusion.index and 0 in confusion.columns else 0
                act2_only = int(confusion.loc[0, 1]) if 0 in confusion.index and 1 in confusion.columns else 0

                activity_info["correlations"][f"{act1}_{act2}"] = {
                    "correlation": corr,
                    "both_positive": both_positive,
                    "only_first": act1_only,
                    "only_second": act2_only
                }

                logger.info(f"    共有正样本: {both_positive}, 仅{act1}正样本: {act1_only}, "
                            f"仅{act2}正样本: {act2_only}")

                # 可视化选定的活性
    if visualize and len(selected_activities) > 0:
        # 创建可视化目录
        figures_dir = os.path.join(TrainParas.get("ModelPath", "."), "ActivitySelection")
        os.makedirs(figures_dir, exist_ok=True)

        # 选定活性的分布图
        plt.figure(figsize=(16, 8))
        sorted_activities = sorted(selected_activities,
                                   key=lambda x: activity_info["positive_samples"][x],
                                   reverse=True)

        # 正样本数据
        positive_counts = [activity_info["positive_samples"][act] for act in sorted_activities]

        # 绘制柱状图
        ax = sns.barplot(x=sorted_activities, y=positive_counts)

        # 添加正样本数量和比例标签
        for i, act in enumerate(sorted_activities):
            pos_count = activity_info["positive_samples"][act]
            pos_ratio = pos_count / len(data) * 100
            ax.text(i, pos_count + 5, f"{pos_count}\n({pos_ratio:.1f}%)",
                    ha='center', va='bottom', fontsize=8, rotation=0)

        plt.title(" ositive sample distribution of the selected activity")
        plt.xlabel("Activity")
        plt.ylabel("Positive sample number")
        plt.xticks(rotation=90)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        dist_path = os.path.join(figures_dir, "selected_activities_distribution.png")
        plt.savefig(dist_path, dpi=300)
        plt.close()
        TData = {
            'selected_activities': selected_activities,
            'activity_info': activity_info,
            'data': data,
            'figures_dir': figures_dir
        }

        joblib.dump(TData, os.path.join(figures_dir, 'selected_activities_distribution_data.joblib'), compress=0)
        logger.info(f"选定活性分布图已保存至: {dist_path}")

        # 如果活性数量大于1，绘制相关性热图
        if len(selected_activities) > 1:
            plt.figure(figsize=(14, 12))
            sns.heatmap(correlations, annot=True, cmap='coolwarm',
                        vmin=-1, vmax=1, center=0, fmt='.2f')
            plt.title("selected_activities_correlation")
            plt.tight_layout()
            corr_path = os.path.join(figures_dir, "selected_activities_correlation.png")
            plt.savefig(corr_path, dpi=300)
            plt.close()
            TData = {
                'correlations': correlations,
                'figures_dir': figures_dir
            }

            joblib.dump(TData, os.path.join(figures_dir, 'selected_activities_correlation_data.joblib'), compress=0)
            logger.info(f"活性相关性热图已保存至: {corr_path}")

            # 绘制活性重叠情况图（仅针对前10个活性）
        if len(selected_activities) > 1:
            # 限制为前10个活性
            top_activities = sorted_activities[:min(10, len(sorted_activities))]

            # 计算每个样本具有的活性数量
            activity_counts_per_sample = data[top_activities].sum(axis=1)

            plt.figure(figsize=(10, 6))
            sns.countplot(x=activity_counts_per_sample)
            plt.title("Activity number distribution possessed by samples (top 10 activities)")
            plt.xlabel("Number of activities")
            plt.ylabel("Number of samples")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()

            overlap_path = os.path.join(figures_dir, "activity_overlap_distribution.png")
            plt.savefig(overlap_path, dpi=300)
            plt.close()
            TData = {
                'top_activities': top_activities,
                'data': data,
                'activity_counts_per_sample': activity_counts_per_sample,
                'figures_dir': figures_dir
            }

            joblib.dump(TData, os.path.join(figures_dir, 'activity_overlap_distribution_data.joblib'), compress=0)
            logger.info(f"活性重叠分布图已保存至: {overlap_path}")

            # 尝试使用matplotlib_venn创建Venn图
            try:

                # 对于前2-3个活性，使用Venn图
                if 2 <= len(top_activities) <= 3:
                    plt.figure(figsize=(12, 10))

                    # 准备集合
                    sets = [set(data[data[act] == 1].index) for act in top_activities[:3]]
                    set_labels = top_activities[:3]

                    if len(sets) == 2:
                        venn2(sets, set_labels)
                        plt.title("Top 2 activities venn")
                    else:  # 3个
                        venn3(sets, set_labels)
                        plt.title("Top 3 activities venn")

                    plt.tight_layout()

                    venn_path = os.path.join(figures_dir, "activity_overlap_venn.png")
                    plt.savefig(venn_path, dpi=300)
                    plt.close()
                    TData = {
                        'data': data,
                        'top_activities': top_activities,
                        'sets': [set(data[data[act] == 1].index) for act in top_activities[:3]],
                        'set_labels': top_activities[:3],
                        'figures_dir': figures_dir
                    }

                    joblib.dump(TData, os.path.join(figures_dir, 'activity_overlap_venn_data.joblib'), compress=0)
                    logger.info(f"活性重叠Venn图已保存至: {venn_path}")
            except ImportError:
                logger.info("未安装matplotlib_venn，跳过Venn图生成")

    return selected_activities, activity_info
#-------------------------- 划分全局测试数据集 --------------------------------------
def split_global_test_set(data, physchem_data, seq_to_features_map, TrainParas, selected_activities, logger):
    """
    为多肽活性预测创建全局测试集，同时处理理化特征的分割
    功能:
    1. 根据配置的分割策略划分训练集和测试集
    2. 确保分层抽样（如果启用）考虑所有选定活性
    3. 同步划分理化特征数据
    4. 保存分割索引以供后续参考
    5. 可视化数据集分布

    参数:
        data: 预处理后的多肽数据 DataFrame
        physchem_data: 理化特征数组
        seq_to_features_map: 序列到特征索引的映射字典
        TrainParas: 训练参数字典
        selected_activities: 选定要预测的活性列表
        logger: 日志记录器

    返回:
        train_data: 训练数据集
        test_result: 测试数据集和相关信息的字典，包含特征、标签和理化特性
        split_info: 包含分割统计信息的字典
    """

    logger.info("开始划分全局测试集...")

    # 获取数据分割参数
    split_config = TrainParas.get("data_split", {})
    test_size = split_config.get("test_size", 0.2)
    stratify_enabled = split_config.get("stratify", True)
    random_seed = split_config.get("random_seed", 42)

    # 检查是否有足够的样本进行分割
    n_samples = len(data)
    if n_samples < 10:  # 极小数据集情况处理
        logger.warning(f"样本数量过少 ({n_samples})，无法进行有效划分。使用全部数据作为训练集。")
        return data.copy(), {
            "X_test": np.array([]),
            "y_test": np.array([]),
            "physchem_test": np.array([]) if physchem_data is not None else None,
            "test_indices": np.array([]),
            "remaining_indices": data.index
        }, {
            "train_size": n_samples,
            "test_size": 0,
            "stratify": False
        }

    logger.info(f"数据集总样本数: {n_samples}")
    logger.info(f"测试集比例: {test_size} (约 {int(n_samples * test_size)} 个样本)")

    # 准备分层抽样的目标变量（如果启用）
    if stratify_enabled and selected_activities:
        logger.info("使用分层抽样方式划分数据集")

        # 创建多标签层结构 - 每个样本的活性组合形成一个类别
        stratify_labels = []

        for _, row in data.iterrows():
            # 获取当前样本的活性组合
            sample_activities = []
            for activity in selected_activities:
                if activity in data.columns and row[activity] == 1:
                    sample_activities.append(activity)

                    # 创建活性组合标签
            if sample_activities:
                label = "+".join(sorted(sample_activities))
            else:
                label = "none"

            stratify_labels.append(label)

            # 转换为数组
        stratify_array = np.array(stratify_labels)

        # 检查层的大小，确保每个层至少有2个样本
        label_counts = pd.Series(stratify_array).value_counts()
        small_strata = label_counts[label_counts < 2].index.tolist()

        if small_strata:
            logger.warning(f"发现 {len(small_strata)} 个活性组合的样本数量不足2个，无法用于分层。"
                           f"这些组合将被合并到最大类中。")

            # 找出最大层
            max_label = label_counts.idxmax()

            # 合并小层到最大层
            for i, label in enumerate(stratify_array):
                if label in small_strata:
                    stratify_array[i] = max_label

                    # 打印层分布情况
        adjusted_counts = pd.Series(stratify_array).value_counts()
        logger.info(f"分层抽样层统计 (活性组合 -> 样本数):")
        for label, count in adjusted_counts.items():
            logger.info(f"  - {label}: {count} 个样本")

        stratify_param = stratify_array
    else:
        logger.info("使用随机抽样方式划分数据集")
        stratify_param = None

        # 划分训练集和测试集 - 使用索引
    train_indices, test_indices = train_test_split(
        np.arange(n_samples),
        test_size=test_size,
        random_state=random_seed,
        stratify=stratify_param
    )

    # 使用索引获取训练集和测试集
    train_data = data.iloc[train_indices].copy()
    test_data = data.iloc[test_indices].copy()

    # 为测试集准备特征和标签数组 - 方便后续评估
    X_test = test_data['Sequence'].values

    # 提取测试集的所有活性标签
    y_test = {}
    for activity in selected_activities:
        if activity in test_data.columns:
            y_test[activity] = test_data[activity].values

            # 将y_test转换为适合评估的数组格式
    y_test_array = np.zeros((len(test_indices), len(selected_activities)))
    for i, activity in enumerate(selected_activities):
        if activity in y_test:
            y_test_array[:, i] = y_test[activity]

            # 获取理化特征数据
    physchem_test = None

    if physchem_data is not None:
        # 提取测试集的理化特征
        physchem_test = np.zeros((len(test_indices), physchem_data.shape[1]))
        for i, seq in enumerate(X_test):
            if seq in seq_to_features_map:
                feature_idx = seq_to_features_map[seq]
                physchem_test[i] = physchem_data[feature_idx]

        logger.info(f"理化特征数据已同步划分: 测试集理化特征形状 {physchem_test.shape}")

        # 格式化测试数据结构，便于后续使用
    test_result = {
        "data": test_data,  # 完整的测试数据DataFrame
        "X_test": X_test,  # 测试集序列
        "y_test": y_test_array,  # 测试集标签数组
        "y_test_dict": y_test,  # 测试集标签字典(按活性)
        "physchem_test": physchem_test,  # 测试集理化特征
        "test_indices": test_indices,  # 测试集索引
    }

    # 汇总划分统计信息
    split_info = {
        "train_size": len(train_data),
        "test_size": len(test_data),
        "stratify": stratify_enabled,
        "test_ratio": len(test_data) / n_samples,
        "random_seed": random_seed,
        "train_indices": train_indices,  # 保存训练集索引，便于后续活性特定处理
    }

    # 保存划分结果
    split_dir = os.path.join(TrainParas.get("ModelPath", "."), "DataSplit")
    os.makedirs(split_dir, exist_ok=True)

    # 保存索引
    split_indices = {
        "train": train_indices.tolist(),
        "test": test_indices.tolist(),
        "timestamp": str(datetime.now()),
        "random_seed": random_seed,
        "test_size": test_size,
        "stratify": stratify_enabled
    }

    with open(os.path.join(split_dir, "split_indices.json"), "w", encoding="utf-8") as f:
        json.dump(split_indices, f, indent=4, ensure_ascii=False)

        # 创建和保存活性分布可视化
    if TrainParas.get("visualization", {}).get("save_individual_plots", True):
        plt.figure(figsize=(12, 8))

        # 计算每个活性在训练集和测试集中的比例
        activity_stats = []

        for activity in selected_activities:
            if activity in data.columns:
                train_pos = train_data[activity].sum()
                train_neg = len(train_data) - train_pos
                train_pos_ratio = train_pos / len(train_data) if len(train_data) > 0 else 0

                test_pos = test_data[activity].sum()
                test_neg = len(test_data) - test_pos
                test_pos_ratio = test_pos / len(test_data) if len(test_data) > 0 else 0

                activity_stats.append({
                    "Activity": activity,
                    "Train_Pos": train_pos,
                    "Train_Neg": train_neg,
                    "Train_Pos_Ratio": train_pos_ratio,
                    "Test_Pos": test_pos,
                    "Test_Neg": test_neg,
                    "Test_Pos_Ratio": test_pos_ratio,
                    "Ratio_Diff": abs(train_pos_ratio - test_pos_ratio)
                })

                # 创建DataFrame
        stats_df = pd.DataFrame(activity_stats)

        # 排序，保持一致顺序
        stats_df = stats_df.sort_values("Activity")

        # 绘制训练集和测试集的正样本比例对比
        plt.subplot(2, 1, 1)
        x = np.arange(len(stats_df))
        width = 0.35

        plt.bar(x - width / 2, stats_df["Train_Pos_Ratio"], width, label='Train')
        plt.bar(x + width / 2, stats_df["Test_Pos_Ratio"], width, label='Test')

        plt.xlabel('Activity')
        plt.ylabel('Ratio of positive to negative')
        plt.title('distribution differrence among positive and negative samples')
        plt.xticks(x, stats_df["Activity"], rotation=0)
        plt.legend()
        plt.tight_layout()

        # 绘制各活性比例差异
        plt.subplot(2, 1, 2)
        plt.bar(x, stats_df["Ratio_Diff"], color='orange')
        plt.axhline(y=0.05, color='r', linestyle='--', label='5% difference threshold')
        plt.xlabel('Activity')
        plt.ylabel('Proportional difference(absolute value)')
        plt.title('Activity distribution difference (training vs test set)')
        plt.xticks(x, stats_df["Activity"], rotation=0)
        plt.tight_layout()

        # 保存图表
        pth=os.path.join(split_dir, "split_distribution.png")
        plt.savefig(pth, dpi=300, bbox_inches='tight')
        plt.close()
        TData = {
            'data': data,
            'train_data': train_data,
            'test_data': test_data,
            'selected_activities': selected_activities,
            'split_dir': split_dir,
            'activity_stats': activity_stats,
            'stats_df': stats_df
        }

        joblib.dump(TData, os.path.join(split_dir, 'split_distribution_data.joblib'), compress=0)
        # 保存统计数据
        stats_df.to_csv(os.path.join(split_dir, "split_stats.csv"), index=False)

        logger.info(f"数据分割可视化和统计已保存至: {split_dir}")

        # 打印分割结果摘要
    logger.info(f"全局数据划分完成:")
    logger.info(f"  - 训练集: {len(train_data)} 个样本 ({len(train_data) / n_samples:.1%})")
    logger.info(f"  - 测试集: {len(test_data)} 个样本 ({len(test_data) / n_samples:.1%})")

    return train_data, test_result, split_info
#-------------------------- 准备当前活性测试数据集 --------------------------------------
def prepare_activity_dataset(train_data, physchem_data, seq_to_features_map, activity, TrainParas, activity_dir,
                             logger):
    """
    为特定活性准备原始训练数据集，包括序列数据和理化特性数据

    功能:
    1. 提取特定活性的训练样本
    2. 关联每个序列的理化特性数据
    3. 计算并记录样本不平衡统计信息
    4. 准备后续处理所需的基本信息

    参数:
        train_data: 全局训练数据集DataFrame
        physchem_data: 预计算的理化特征数组
        seq_to_features_map: 序列到特征索引的映射
        activity: 当前处理的活性名称
        TrainParas: 训练参数字典
        activity_dir: 当前活性的模型保存目录
        logger: 日志记录器

    返回:
        activity_data: 包含活性数据和元信息的字典
    """
    logger.info(f"为活性 '{activity}' 准备训练数据集...")
    start_time = time.time()

    # 1. 检查活性是否存在于数据集中
    if activity not in train_data.columns:
        logger.error(f"活性 '{activity}' 不存在于数据集中！")
        return None

        # 2. 提取当前活性的标签和特征
    X_sequence = train_data['Sequence'].values  # 序列特征
    y = train_data[activity].values  # 当前活性的标签

    # 3. 提取理化特性数据
    physchem_features = None
    if physchem_data is not None:
        logger.info(f"提取活性 '{activity}' 对应的理化特性数据...")
        physchem_features = np.zeros((len(X_sequence), physchem_data.shape[1]))
        missing_features_count = 0

        for i, seq in enumerate(X_sequence):
            if seq in seq_to_features_map:
                feature_idx = seq_to_features_map[seq]
                physchem_features[i] = physchem_data[feature_idx]
            else:
                missing_features_count += 1

        if missing_features_count > 0:
            logger.warning(
                f"有 {missing_features_count} 条序列({missing_features_count / len(X_sequence):.1%})缺少理化特性")

        logger.info(f"理化特性数据形状: {physchem_features.shape}")
    else:
        logger.info("没有提供理化特性数据，仅使用序列特征")

        # 4. 计算正负样本统计
    pos_count = np.sum(y == 1)
    neg_count = np.sum(y == 0)
    total_count = len(y)
    imbalance_ratio = neg_count / pos_count if pos_count > 0 else float('inf')

    logger.info(f"活性 '{activity}' 原始数据集统计:")
    logger.info(f"  - 总样本数: {total_count}")
    logger.info(f"  - 正样本数: {pos_count} ({pos_count / total_count:.1%})")
    logger.info(f"  - 负样本数: {neg_count} ({neg_count / total_count:.1%})")
    logger.info(f"  - 不平衡比例: {imbalance_ratio:.2f} : 1 (负:正)")

    # 5. 创建样本分布可视化
    if TrainParas.get("visualization", {}).get("save_individual_plots", True):
        plt.figure(figsize=(8, 6))

        # 原始数据分布
        sns.countplot(x=y, palette=['skyblue', 'salmon'])
        plt.title(f"Original data distribution - {activity}")
        plt.xlabel("Category (0= Negative, 1= Positive)")
        plt.ylabel("Number of samples")
        plt.xticks([0, 1], ['positive', 'negative'])
        for i, count in enumerate([neg_count, pos_count]):
            plt.text(i, count + 5, f"{count}", ha='center')

        plt.tight_layout()

        # 保存图表
        os.makedirs(os.path.join(activity_dir, "DataAnalysis"), exist_ok=True)
        dist_plot_path = os.path.join(activity_dir, "DataAnalysis", "class_distribution.png")
        plt.savefig(dist_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        TData = {
            'y': y,
            'activity': activity,
            'neg_count': neg_count,
            'pos_count': pos_count,
            'activity_dir': activity_dir
        }

        joblib.dump(TData, os.path.join(activity_dir, "DataAnalysis", 'class_distribution_data.joblib'), compress=0)
        logger.info(f"类别分布可视化已保存至: {dist_plot_path}")

        # 6. 准备返回的数据结构
    activity_data = {
        "X_sequence": X_sequence,  # 原始序列
        "y": y,  # 原始标签
        "physchem": physchem_features,  # 理化特性
        "pos_count": pos_count,  # 正样本数
        "neg_count": neg_count,  # 负样本数
        "total_count": total_count,  # 总样本数
        "imbalance_ratio": imbalance_ratio,  # 不平衡比例
        "activity": activity  # 活性名称
    }

    logger.info(f"活性 '{activity}' 的数据准备完成，用时 {time.time() - start_time:.2f} 秒")

    return activity_data
#-------------------------- 公共模型构建参数 --------------------------------------

# ------------------------- 全局自定义函数 -------------------------
@register_keras_serializable()
def padding_mask(x):
    """创建序列padding掩码"""
    return tf.not_equal(x, 0)

@register_keras_serializable()
def identity_layer(x):
    """用于形状检查的恒等映射"""
    return x
@register_keras_serializable()
class SinusoidalPositionEncoding(tf.keras.layers.Layer):
    def __init__(self, max_len, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
        self.embed_dim = embed_dim

    def call(self, inputs):
        def get_angles(pos, i, d_model):
            angle_rates = 1 / tf.pow(10000.0, (2 * (i // 2)) / tf.cast(d_model, dtype=tf.float32))
            return pos * angle_rates

        def positional_encoding(position, d_model):
            angle_rads = get_angles(
                tf.range(position, dtype=tf.float32)[:, tf.newaxis],
                tf.range(d_model, dtype=tf.float32)[tf.newaxis, :],
                d_model
            )
            sines = tf.math.sin(angle_rads[:, 0::2])
            cosines = tf.math.cos(angle_rads[:, 1::2])
            pos_encoding = tf.concat([sines, cosines], axis=-1)
            return tf.cast(pos_encoding[tf.newaxis, ...], dtype=tf.float32)

        pos_encoding = positional_encoding(self.max_len, self.embed_dim)
        batch_size = tf.shape(inputs)[0]
        multiples = tf.concat([tf.expand_dims(batch_size, axis=0), tf.ones([tf.rank(pos_encoding)], dtype=tf.int32)], axis=0)
        pos_encoding_tiled = tf.tile(pos_encoding, multiples)
        return inputs + pos_encoding_tiled

    def get_config(self):
        config = super().get_config()
        config.update({
            'max_len': self.max_len,
            'embed_dim': self.embed_dim
        })
        return config

@register_keras_serializable()
class AddPositionEncoding(tf.keras.layers.Layer):
    def __init__(self, position_embedding, **kwargs):
        super(AddPositionEncoding, self).__init__(**kwargs)
        self.position_embedding = position_embedding  # 存储原始列表或 Tensor

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        broadcasted_pos_encoding = tf.tile(
            tf.expand_dims(self.position_embedding, axis=0),
            [batch_size, 1, 1]
        )
        return inputs + broadcasted_pos_encoding

    def get_config(self):
        config = super().get_config()
        if isinstance(self.position_embedding, tf.Tensor):
            config['position_embedding'] = self.position_embedding.numpy().tolist()
        elif isinstance(self.position_embedding, list):  # 处理列表的情况
            config['position_embedding'] = self.position_embedding
        else:
            config['position_embedding'] = None # 处理其他情况
        return config

# def build_peptide_model(max_len, vocab_size, physchem_dim=0, model_params=None, TrainParas=None,include_attention_visualization=True):
#     """
#     构建肽序列预测模型，可在超参数优化和最终模型训练中共用
#
#     参数:
#         max_len: 最大序列长度
#         vocab_size: 词汇表大小
#         physchem_dim: 理化特性维度，如果为0则不使用理化特性输入
#         model_params: 模型参数字典，覆盖默认参数
#         TrainParas: 全局训练参数配置，用于获取默认参数
#
#     返回:
#         model: 构建好的模型
#     """
#
#     # 从TrainParas获取默认参数，如果提供了的话
#     if TrainParas is not None:
#         default_params = TrainParas.get("model_architecture", {})
#
#     params = default_params.copy()
#     if model_params:
#         params.update(model_params)
#
#     # 获取模型架构类型，默认为并行
#     model_architecture = params.get("ModelJoin", "parallel")        # 序列输入
#     sequence_input = tf.keras.layers.Input(shape=(max_len,), name="sequence_input")
#
#     # Embedding层
#     embedding_layer = tf.keras.layers.Embedding(
#         input_dim=vocab_size,
#         output_dim=params.get("embed_dim", 64),
#         mask_zero=True,
#         name="embedding"
#     )(sequence_input)
#
#     # 获取序列掩码，用于注意力机制中屏蔽padding
#     mask = tf.keras.layers.Lambda(padding_mask, name="padding_mask")(sequence_input)
#     # 序列特征处理分支
#     sequence_features = embedding_layer
#
#     # 位置编码（用于Transformer）- 修复批次维度处理
#     if params.get("transformer_enabled", True) and params.get("position_encoding", "learned") == "learned":
#         # 创建位置索引
#         positions = tf.range(start=0, limit=max_len, delta=1)
#         position_embedding = tf.keras.layers.Embedding(
#             input_dim=max_len,
#             output_dim=params.get("embed_dim", 64),
#             name="position_embedding"
#         )(positions)
#         # 使用自定义层
#         add_pos_encoding_layer = AddPositionEncoding(position_embedding)
#         sequence_features = add_pos_encoding_layer(sequence_features)
#
#     elif params.get("transformer_enabled", True) and params.get("position_encoding", "learned") == "sinusoidal":
#         # 正弦位置编码
#         # 修改后 → 传入 max_len 和 embed_dim
#         sinusoidal_layer = SinusoidalPositionEncoding(max_len, params["embed_dim"])
#         sequence_features = sinusoidal_layer(sequence_features)
#         # CNN分支
#
#
#
#     cnn_output = None
#     if params.get("cnn_enabled", True):
#         cnn_branches = []
#
#         # 多尺度卷积（处理不同长度的模式）
#         kernel_sizes = params.get("cnn_kernel_size", [3, 5, 7])
#         # 确保kernel_size是列表
#         if not isinstance(kernel_sizes, list):
#             kernel_sizes = [kernel_sizes]
#
#         for kernel_size in kernel_sizes:
#             conv_branch = sequence_features
#
#             # 支持多层CNN
#             for layer_idx in range(params.get("cnn_layers", 1)):
#                 conv_layer = tf.keras.layers.Conv1D(
#                     filters=params.get("cnn_filters", 128),
#                     kernel_size=kernel_size,
#                     padding="same",
#                     activation="relu",
#                     kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
#                     name=f"conv1d_{kernel_size}_layer{layer_idx + 1}"
#                 )(conv_branch)
#
#                 if params.get("batch_norm", True):
#                     conv_layer = tf.keras.layers.BatchNormalization(
#                         name=f"bn_conv_{kernel_size}_layer{layer_idx + 1}"
#                     )(conv_layer)
#
#                 conv_branch = conv_layer
#
#                 # 池化层
#             pool_size = params.get("cnn_pool_size", 3)
#             pool_layer = tf.keras.layers.MaxPooling1D(
#                 pool_size=pool_size,
#                 padding="same",
#                 name=f"maxpool_{kernel_size}"
#             )(conv_branch)
#
#             cnn_branches.append(pool_layer)
#
#             # 合并不同内核大小的卷积结果
#         if len(cnn_branches) > 1:
#             cnn_output = tf.keras.layers.Concatenate(axis=1, name="cnn_concat")(cnn_branches)
#         else:
#             cnn_output = cnn_branches[0]
#
#             # 应用dropout
#         cnn_output = tf.keras.layers.Dropout(
#             rate=params.get("dropout_rate", 0.1),
#             name="cnn_dropout"
#         )(cnn_output)
#
#         # 应用全局池化，消除序列长度维度，获得(batch_size, features)形状
#         cnn_output = tf.keras.layers.GlobalAveragePooling1D(name="cnn_global_pool")(cnn_output)
#
#         # 添加一个Lambda层确保我们有正确的形状
#         # 修改后 → 引用全局恒等函数
#         cnn_output = tf.keras.layers.Lambda(identity_layer, name="cnn_shape_check")(cnn_output)
#         # Transformer分支
#     transformer_output = None
#     # final_transformer_layer = None  # 用于存储最后一个transformer层输出，供后续可视化使用
#     attention_scores = None  # ① 先声明，保证作用域
#
#     attention_scores_list = []  # 保存各块的注意力权重
#
#     if params.get("transformer_enabled", True):
#         transformer_layer = sequence_features
#
#         # 构建多个Transformer块
#         for i in range(params.get("num_transformer_blocks", 2)):
#             # Transformer编码器块
#             attention_layer,attn_scores = tf.keras.layers.MultiHeadAttention(
#                 num_heads=params.get("num_heads", 4),
#                 key_dim=params.get("embed_dim", 64) // params.get("num_heads", 4),
#                 dropout=params.get("dropout_rate", 0.1),
#                 name=f"transformer_mha_{i + 1}"  # 原始名称保持不变
#             )(transformer_layer, transformer_layer,
#               attention_mask=tf.cast(mask[:, tf.newaxis, tf.newaxis, :], dtype=tf.float32),
#             return_attention_scores = True)
#
#             attention_scores_list.append(attn_scores)
#
#             # 第一个残差连接和层归一化
#             if params.get("use_residual", True):
#                 attention_output = tf.keras.layers.Add(name=f"transformer_res1_{i + 1}")(
#                     [transformer_layer, attention_layer])
#                 attention_output = tf.keras.layers.LayerNormalization(
#                     epsilon=1e-6,
#                     name=f"transformer_ln1_{i + 1}"
#                 )(attention_output)
#             else:
#                 attention_output = tf.keras.layers.LayerNormalization(
#                     epsilon=1e-6,
#                     name=f"transformer_ln1_{i + 1}"
#                 )(attention_layer)
#
#                 # 前馈网络
#             ffn = tf.keras.Sequential([
#                 tf.keras.layers.Dense(
#                     params.get("ff_dim", 128),
#                     activation="relu",
#                     kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
#                     name=f"transformer_ffn1_{i + 1}"
#                 ),
#                 tf.keras.layers.Dense(
#                     params.get("embed_dim", 64),
#                     kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
#                     name=f"transformer_ffn2_{i + 1}"
#                 ),
#                 tf.keras.layers.Dropout(params.get("dropout_rate", 0.1))
#             ], name=f"transformer_ffn_seq_{i + 1}")
#
#             ffn_output = ffn(attention_output)
#
#             # 第二个残差连接和层归一化
#             if params.get("use_residual", True):
#                 transformer_layer = tf.keras.layers.Add(name=f"transformer_res2_{i + 1}")(
#                     [attention_output, ffn_output])
#                 transformer_layer = tf.keras.layers.LayerNormalization(
#                     epsilon=1e-6,
#                     name=f"transformer_ln2_{i + 1}"
#                 )(transformer_layer)
#             else:
#                 transformer_layer = tf.keras.layers.LayerNormalization(
#                     epsilon=1e-6,
#                     name=f"transformer_ln2_{i + 1}"
#                 )(ffn_output)
#
#
#         # 取最后一个Transformer块的注意力权重作为可视化输出
#         attention_scores = attention_scores_list[-1]
#         # 应用全局池化获取序列特征表示，形状为(batch_size, features)
#         transformer_output = tf.keras.layers.GlobalAveragePooling1D(name="transformer_pool")(transformer_layer)
#
#         # 添加一个Lambda层确保我们有正确的形状
#         # transformer_shape_check
#         transformer_output = tf.keras.layers.Lambda(
#             identity_layer,  # 使用全局函数
#             name="transformer_shape_check"  # 保持名称不变
#         )(transformer_output)
#
#     else:
#         attention_scores = None
#     # 合并CNN和Transformer特征 - 确保都是2D形状(batch_size, features)
#     sequence_representation = None
#     if cnn_output is not None and transformer_output is not None:
#         # 使用concatenate合并特征
#         sequence_representation = tf.keras.layers.Concatenate(name="sequence_feature_concat")(
#             [cnn_output, transformer_output])
#     elif cnn_output is not None:
#         # 只使用CNN特征
#         sequence_representation = cnn_output
#     elif transformer_output is not None:
#         # 只使用Transformer特征
#         sequence_representation = transformer_output
#     else:
#         # 如果都没有启用，使用全局池化的嵌入表示
#         sequence_representation = tf.keras.layers.GlobalAveragePooling1D(name="embedding_pool")(embedding_layer)
#
#         # 添加一个Lambda层确保形状正确
#     sequence_representation = tf.keras.layers.Lambda(
#         identity_layer,  # 使用全局函数
#         name="sequence_representation_check"  # 保持名称不变
#     )(sequence_representation)
#     # 处理理化特性输入（如果有）
#     combined_features = sequence_representation
#     physchem_input = None
#     if physchem_dim > 0:
#         physchem_input = tf.keras.layers.Input(shape=(physchem_dim,), name="physchem_input")
#
#         # 理化特性处理分支
#         physchem_features = tf.keras.layers.Dense(
#             units=params.get("fusion_dense_units", 64),
#             activation="relu",
#             kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
#             name="physchem_dense"
#         )(physchem_input)
#
#         if params.get("batch_norm", True):
#             physchem_features = tf.keras.layers.BatchNormalization(name="physchem_bn")(physchem_features)
#
#         physchem_features = tf.keras.layers.Dropout(params.get("dropout_rate", 0.1))(physchem_features)
#
#         # 特征融合
#         fusion_method = params.get("fusion_method", "concat")
#         if fusion_method == "concat":
#             combined_features = tf.keras.layers.Concatenate(name="feature_fusion")(
#                 [sequence_representation, physchem_features])
#         elif fusion_method == "attention":
#             # 注意力融合
#             attention_weights = tf.keras.layers.Dense(
#                 1, activation="sigmoid", name="fusion_attention_weights"
#             )(sequence_representation)
#             seq_weighted = tf.keras.layers.Multiply(name="seq_weighted")([sequence_representation, attention_weights])
#             physchem_weighted = tf.keras.layers.Multiply(name="physchem_weighted")(
#                 [physchem_features, 1 - attention_weights])
#             combined_features = tf.keras.layers.Add(name="attention_fusion")([seq_weighted, physchem_weighted])
#         elif fusion_method == "gated":
#             # 门控融合
#             gate = tf.keras.layers.Dense(
#                 sequence_representation.shape[-1],
#                 activation="sigmoid",
#                 name="fusion_gate"
#             )(physchem_features)
#             physchem_proj = tf.keras.layers.Dense(
#                 sequence_representation.shape[-1],
#                 activation="tanh",
#                 name="physchem_projection"
#             )(physchem_features)
#             gated_features = tf.keras.layers.Multiply(name="gated_features")([physchem_proj, gate])
#             combined_features = tf.keras.layers.Add(name="gated_fusion")([sequence_representation, gated_features])
#         else:
#             # 默认使用连接
#             combined_features = tf.keras.layers.Concatenate(name="feature_fusion")(
#                 [sequence_representation, physchem_features])
#
#     # 确保combined_features形状正确
#     combined_features = tf.keras.layers.Lambda(
#         identity_layer,  # 使用全局函数
#         name="combined_features_check"  # 保持名称不变
#     )(combined_features)
#     # 分类头 - 多层前馈网络
#     # 获取每个全连接层的大小，默认为[256, 64]
#     fc_layers = params.get("fc_layers", [256, 64])
#
#     # 确保是列表
#     if not isinstance(fc_layers, list):
#         fc_layers = [fc_layers]
#
#     x = combined_features
#     for i, units in enumerate(fc_layers):
#         x = tf.keras.layers.Dense(
#             units=units,
#             activation="relu",
#             kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
#             name=f"fc{i + 1}"
#         )(x)
#
#         if params.get("batch_norm", True):
#             x = tf.keras.layers.BatchNormalization(name=f"bn_fc{i + 1}")(x)
#
#         x = tf.keras.layers.Dropout(rate=params.get("dropout_rate", 0.1), name=f"dropout_fc{i + 1}")(x)
#
#         # 输出层
#     output = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)
#
#     # 构建模型
#     if physchem_input is not None:
#         inputs = [sequence_input, physchem_input]
#     else:
#         inputs = [sequence_input]
#
#     if attention_scores is not None:
#         model = tf.keras.Model(inputs=inputs,
#                                outputs=[output, attention_scores],
#                                name="peptide_model_with_viz")
#     else:
#         model = tf.keras.Model(inputs=inputs, outputs=output, name="peptide_model")
#     return model

class CNNSelfAttention(tf.keras.layers.Layer):
    """CNN特征的自注意力层，类似于Transformer中的注意力机制"""

    def __init__(self, num_heads=4, key_dim=16, dropout=0.1, **kwargs):
        super(CNNSelfAttention, self).__init__(**kwargs)
        self.num_heads = num_heads
        self.key_dim = key_dim
        self.dropout = dropout

    def build(self, input_shape):
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=self.num_heads,
            key_dim=self.key_dim,
            dropout=self.dropout
        )
        super(CNNSelfAttention, self).build(input_shape)

    def call(self, inputs, training=None):
        # 输入形状: [batch_size, seq_len, features]
        attention_output, attention_scores = self.attention(
            inputs, inputs,
            return_attention_scores=True
        )
        return attention_output, attention_scores

    def get_config(self):
        config = super(CNNSelfAttention, self).get_config()
        config.update({
            'num_heads': self.num_heads,
            'key_dim': self.key_dim,
            'dropout': self.dropout
        })
        return config

def build_peptide_model(max_len, vocab_size, physchem_dim=0, model_params=None, TrainParas=None,
                        include_attention_visualization=True):
    """
    构建肽序列预测模型，支持多种架构

    参数:
        max_len: 最大序列长度
        vocab_size: 词汇表大小
        physchem_dim: 理化特性维度，如果为0则不使用理化特性输入
        model_params: 模型参数字典，覆盖默认参数
        TrainParas: 全局训练参数配置，用于获取默认参数
        include_attention_visualization: 是否包含注意力可视化

    返回:
        model: 构建好的模型
    """

    # 从TrainParas获取默认参数，如果提供了的话
    if TrainParas is not None:
        default_params = TrainParas.get("model_architecture", {})
    else:
        default_params = {}

    params = default_params.copy()
    if model_params:
        params.update(model_params)

    # 获取模型架构类型，默认为并行
    model_architecture = params.get("ModelJoin", "parallel")

    # 序列输入
    sequence_input = tf.keras.layers.Input(shape=(max_len,), name="sequence_input")

    # Embedding层
    embedding_layer = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=params.get("embed_dim", 64),
        mask_zero=True,
        name="embedding"
    )(sequence_input)

    # 获取序列掩码，用于注意力机制中屏蔽padding
    mask = tf.keras.layers.Lambda(padding_mask, name="padding_mask")(sequence_input)

    # 序列特征处理分支
    sequence_features = embedding_layer

    # 位置编码（用于Transformer和tandem模式）
    use_transformer = model_architecture in ["parallel", "tandem", "TransformerOnly"]

    if use_transformer and params.get("position_encoding", "learned") == "learned":
        # 创建位置索引
        positions = tf.range(start=0, limit=max_len, delta=1)
        position_embedding = tf.keras.layers.Embedding(
            input_dim=max_len,
            output_dim=params.get("embed_dim", 64),
            name="position_embedding"
        )(positions)
        # 使用自定义层
        add_pos_encoding_layer = AddPositionEncoding(position_embedding)
        sequence_features = add_pos_encoding_layer(sequence_features)
    elif use_transformer and params.get("position_encoding", "learned") == "sinusoidal":
        # 正弦位置编码
        sinusoidal_layer = SinusoidalPositionEncoding(max_len, params["embed_dim"])
        sequence_features = sinusoidal_layer(sequence_features)

    # CNN分支
    cnn_output = None
    attention_scores = None
    cnn_sequence_output = None  # 保存CNN序列输出用于串联架构

    use_cnn = model_architecture in ["parallel", "tandem", "CNNOnly"]

    if use_cnn:
        cnn_branches = []

        # 多尺度卷积（处理不同长度的模式）
        kernel_sizes = params.get("cnn_kernel_size", [3, 5, 7])
        # 确保kernel_size是列表
        if not isinstance(kernel_sizes, list):
            kernel_sizes = [kernel_sizes]

        for kernel_size in kernel_sizes:
            conv_branch = sequence_features

            # 支持多层CNN
            for layer_idx in range(params.get("cnn_layers", 1)):
                conv_layer = tf.keras.layers.Conv1D(
                    filters=params.get("cnn_filters", 128),
                    kernel_size=kernel_size,
                    padding="same",
                    activation="relu",
                    kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
                    name=f"conv1d_{kernel_size}_layer{layer_idx + 1}"
                )(conv_branch)

                if params.get("batch_norm", True):
                    conv_layer = tf.keras.layers.BatchNormalization(
                        name=f"bn_conv_{kernel_size}_layer{layer_idx + 1}"
                    )(conv_layer)

                conv_branch = conv_layer

            # 池化层 - 在串联模式下不使用池化保留序列长度
            if model_architecture != "tandem":
                pool_size = params.get("cnn_pool_size", 3)
                pool_layer = tf.keras.layers.MaxPooling1D(
                    pool_size=pool_size,
                    padding="same",
                    name=f"maxpool_{kernel_size}"
                )(conv_branch)
                cnn_branches.append(pool_layer)
            else:
                cnn_branches.append(conv_branch)

        # 合并不同内核大小的卷积结果
        if len(cnn_branches) > 1:
            cnn_sequence_output = tf.keras.layers.Concatenate(axis=-1, name="cnn_concat")(cnn_branches)
        else:
            cnn_sequence_output = cnn_branches[0]

        # 应用dropout
        cnn_sequence_output = tf.keras.layers.Dropout(
            rate=params.get("dropout_rate", 0.1),
            name="cnn_dropout"
        )(cnn_sequence_output)

        # 为CNNOnly模式添加自注意力层
        if model_architecture == "CNNOnly":
            # 添加自注意力层
            cnn_attn_layer, attn_scores = CNNSelfAttention(
                num_heads=params.get("num_heads", 4),
                key_dim=params.get("cnn_filters", 128) // params.get("num_heads", 4),
                dropout=params.get("dropout_rate", 0.1),
                name="cnn_self_attention"
            )(cnn_sequence_output)

            attention_scores = attn_scores

            # 残差连接和层归一化
            if params.get("use_residual", True):
                cnn_sequence_output = tf.keras.layers.Add(name="cnn_attn_residual")(
                    [cnn_sequence_output, cnn_attn_layer])
                cnn_sequence_output = tf.keras.layers.LayerNormalization(
                    epsilon=1e-6, name="cnn_attn_layernorm"
                )(cnn_sequence_output)
            else:
                cnn_sequence_output = tf.keras.layers.LayerNormalization(
                    epsilon=1e-6, name="cnn_attn_layernorm"
                )(cnn_attn_layer)

        # 如果不是串联模式，应用全局池化获得特征向量
        if model_architecture != "tandem":
            cnn_output = tf.keras.layers.GlobalAveragePooling1D(name="cnn_global_pool")(cnn_sequence_output)
            # 添加一个Lambda层确保形状正确
            cnn_output = tf.keras.layers.Lambda(identity_layer, name="cnn_shape_check")(cnn_output)

    # Transformer分支
    transformer_output = None
    attention_scores_list = []  # 保存各块的注意力权重

    if use_transformer:
        # 根据架构选择Transformer的输入
        if model_architecture == "tandem" and cnn_sequence_output is not None:
            transformer_layer = cnn_sequence_output  # CNN输出作为Transformer输入
        else:
            transformer_layer = sequence_features  # 直接使用嵌入表示

        # 构建多个Transformer块
        for i in range(params.get("num_transformer_blocks", 2)):
            # Transformer编码器块
            attention_layer, attn_scores = tf.keras.layers.MultiHeadAttention(
                num_heads=params.get("num_heads", 4),
                key_dim=transformer_layer.shape[-1] // params.get("num_heads", 4),
                dropout=params.get("dropout_rate", 0.1),
                name=f"transformer_mha_{i + 1}"
            )(transformer_layer, transformer_layer,
              attention_mask=tf.cast(mask[:, tf.newaxis, tf.newaxis, :], dtype=tf.float32),
              return_attention_scores=True)

            attention_scores_list.append(attn_scores)

            # 第一个残差连接和层归一化
            if params.get("use_residual", True):
                attention_output = tf.keras.layers.Add(name=f"transformer_res1_{i + 1}")(
                    [transformer_layer, attention_layer])
                attention_output = tf.keras.layers.LayerNormalization(
                    epsilon=1e-6,
                    name=f"transformer_ln1_{i + 1}"
                )(attention_output)
            else:
                attention_output = tf.keras.layers.LayerNormalization(
                    epsilon=1e-6,
                    name=f"transformer_ln1_{i + 1}"
                )(attention_layer)

            # 前馈网络
            ffn = tf.keras.Sequential([
                tf.keras.layers.Dense(
                    params.get("ff_dim", 128),
                    activation="relu",
                    kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
                    name=f"transformer_ffn1_{i + 1}"
                ),
                tf.keras.layers.Dense(
                    transformer_layer.shape[-1],  # 使用输入特征维度
                    kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
                    name=f"transformer_ffn2_{i + 1}"
                ),
                tf.keras.layers.Dropout(params.get("dropout_rate", 0.1))
            ], name=f"transformer_ffn_seq_{i + 1}")

            ffn_output = ffn(attention_output)

            # 第二个残差连接和层归一化
            if params.get("use_residual", True):
                transformer_layer = tf.keras.layers.Add(name=f"transformer_res2_{i + 1}")(
                    [attention_output, ffn_output])
                transformer_layer = tf.keras.layers.LayerNormalization(
                    epsilon=1e-6,
                    name=f"transformer_ln2_{i + 1}"
                )(transformer_layer)
            else:
                transformer_layer = tf.keras.layers.LayerNormalization(
                    epsilon=1e-6,
                    name=f"transformer_ln2_{i + 1}"
                )(ffn_output)

        # 取最后一个Transformer块的注意力权重作为可视化输出
        if attention_scores_list:
            attention_scores = attention_scores_list[-1]

        # 应用全局池化获取序列特征表示
        transformer_output = tf.keras.layers.GlobalAveragePooling1D(name="transformer_pool")(transformer_layer)
        transformer_output = tf.keras.layers.Lambda(identity_layer, name="transformer_shape_check")(transformer_output)

    # 合并特征 - 根据模型架构选择
    sequence_representation = None

    if model_architecture == "parallel":
        # 并行模式：拼接CNN和Transformer特征
        if cnn_output is not None and transformer_output is not None:
            sequence_representation = tf.keras.layers.Concatenate(name="sequence_feature_concat")(
                [cnn_output, transformer_output])
        elif cnn_output is not None:
            sequence_representation = cnn_output
        elif transformer_output is not None:
            sequence_representation = transformer_output
    elif model_architecture == "tandem":
        # 串联模式：只使用Transformer的输出（已经包含了CNN处理过的信息）
        sequence_representation = transformer_output
    elif model_architecture == "CNNOnly":
        # 仅CNN模式
        sequence_representation = cnn_output
    elif model_architecture == "TransformerOnly":
        # 仅Transformer模式
        sequence_representation = transformer_output

    # 如果都没有特征，使用全局池化的嵌入表示
    if sequence_representation is None:
        sequence_representation = tf.keras.layers.GlobalAveragePooling1D(name="embedding_pool")(embedding_layer)

    # 添加一个Lambda层确保形状正确
    sequence_representation = tf.keras.layers.Lambda(
        identity_layer,
        name="sequence_representation_check"
    )(sequence_representation)

    # 处理理化特性输入（如果有）
    combined_features = sequence_representation
    physchem_input = None
    if physchem_dim > 0:
        physchem_input = tf.keras.layers.Input(shape=(physchem_dim,), name="physchem_input")

        # 理化特性处理分支
        physchem_features = tf.keras.layers.Dense(
            units=params.get("fusion_dense_units", 64),
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
            name="physchem_dense"
        )(physchem_input)

        if params.get("batch_norm", True):
            physchem_features = tf.keras.layers.BatchNormalization(name="physchem_bn")(physchem_features)

        physchem_features = tf.keras.layers.Dropout(params.get("dropout_rate", 0.1))(physchem_features)

        # 特征融合
        fusion_method = params.get("fusion_method", "concat")
        if fusion_method == "concat":
            combined_features = tf.keras.layers.Concatenate(name="feature_fusion")(
                [sequence_representation, physchem_features])
        elif fusion_method == "attention":
            # 注意力融合
            attention_weights = tf.keras.layers.Dense(
                1, activation="sigmoid", name="fusion_attention_weights"
            )(sequence_representation)
            seq_weighted = tf.keras.layers.Multiply(name="seq_weighted")([sequence_representation, attention_weights])
            physchem_weighted = tf.keras.layers.Multiply(name="physchem_weighted")(
                [physchem_features, 1 - attention_weights])
            combined_features = tf.keras.layers.Add(name="attention_fusion")([seq_weighted, physchem_weighted])
        elif fusion_method == "gated":
            # 门控融合
            gate = tf.keras.layers.Dense(
                sequence_representation.shape[-1],
                activation="sigmoid",
                name="fusion_gate"
            )(physchem_features)
            physchem_proj = tf.keras.layers.Dense(
                sequence_representation.shape[-1],
                activation="tanh",
                name="physchem_projection"
            )(physchem_features)
            gated_features = tf.keras.layers.Multiply(name="gated_features")([physchem_proj, gate])
            combined_features = tf.keras.layers.Add(name="gated_fusion")([sequence_representation, gated_features])
        else:
            # 默认使用连接
            combined_features = tf.keras.layers.Concatenate(name="feature_fusion")(
                [sequence_representation, physchem_features])

    # 确保combined_features形状正确
    combined_features = tf.keras.layers.Lambda(
        identity_layer,
        name="combined_features_check"
    )(combined_features)

    # 分类头 - 多层前馈网络
    # 获取每个全连接层的大小，默认为[256, 64]
    fc_layers = params.get("fc_layers", [256, 64])

    # 确保是列表
    if not isinstance(fc_layers, list):
        fc_layers = [fc_layers]

    x = combined_features
    for i, units in enumerate(fc_layers):
        x = tf.keras.layers.Dense(
            units=units,
            activation="relu",
            kernel_regularizer=tf.keras.regularizers.l2(params.get("l2_reg", 0.01)),
            name=f"fc{i + 1}"
        )(x)

        if params.get("batch_norm", True):
            x = tf.keras.layers.BatchNormalization(name=f"bn_fc{i + 1}")(x)

        x = tf.keras.layers.Dropout(rate=params.get("dropout_rate", 0.1), name=f"dropout_fc{i + 1}")(x)

    # 输出层
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="output")(x)

    # 构建模型
    if physchem_input is not None:
        inputs = [sequence_input, physchem_input]
    else:
        inputs = [sequence_input]

    if attention_scores is not None and include_attention_visualization:
        model = tf.keras.Model(inputs=inputs,
                               outputs=[output, attention_scores],
                               name="peptide_model_with_viz")
    else:
        model = tf.keras.Model(inputs=inputs, outputs=output, name="peptide_model")
    return model


def configure_optimizer(optimizer_name, learning_rate, optimizer_params=None, logger=None):
    """
    配置优化器，确保返回优化器对象而非字符串

    参数:
        optimizer_name: 优化器名称
        learning_rate: 学习率
        optimizer_params: 额外的优化器参数
        logger: 日志记录器

    返回:
        配置好的优化器对象
    """
    if optimizer_params is None:
        optimizer_params = {}

    if logger:
        logger.info(f"配置优化器: {optimizer_name}, 学习率: {learning_rate}")

        # 直接创建优化器对象
    if optimizer_name.lower() == 'adam':
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name.lower() == 'adamw':
        try:
            if hasattr(tf.keras.optimizers, 'legacy') and hasattr(tf.keras.optimizers.legacy, 'AdamW'):
                optimizer = tf.keras.optimizers.legacy.AdamW(learning_rate=learning_rate)
            else:
                optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
                if logger:
                    logger.warning("AdamW不可用，使用Adam替代")
        except Exception as e:
            if logger:
                logger.warning(f"创建AdamW失败: {str(e)}，使用Adam替代")
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name.lower() == 'sgd':
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    elif optimizer_name.lower() == 'rmsprop':
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        if logger:
            logger.warning(f"未知优化器类型: {optimizer_name}，使用Adam")
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        # 添加clipnorm如果指定
    if 'clipnorm' in optimizer_params and optimizer_params['clipnorm'] > 0:
        optimizer.clipnorm = optimizer_params['clipnorm']

    if logger:
        logger.info(f"创建优化器完成，类型: {type(optimizer).__name__}")

    return optimizer
def check_optimization_libraries(logger):
    """检查超参数优化库的可用性"""
    # 检查hyperopt
    try:
        from hyperopt import hp, fmin, tpe, STATUS_OK, Trials
        hyperopt_available = True
    except ImportError:
        hyperopt_available = False
        logger.warning("hyperopt库未安装，将无法使用贝叶斯优化")

        # 检查bayes_opt
    try:
        from bayes_opt import BayesianOptimization
        bayesopt_available = True
    except ImportError:
        bayesopt_available = False
        if not hyperopt_available:
            logger.warning("bayes_opt库未安装，无法进行贝叶斯优化")

    return hyperopt_available, bayesopt_available

#这里插入evaluate函数
def evaluate_hyperparameter_set(params, eval_context):
    """
    评估单个超参数组合的性能

    参数:
        params: 要评估的超参数组合
        eval_context: 包含评估所需数据和资源的字典

    返回:
        result: 评估结果字典
    """
    # 解包评估参数
    X_train = eval_context['X_train']
    X_val = eval_context['X_val']
    y_train = eval_context['y_train']
    y_val = eval_context['y_val']
    physchem_train = eval_context['physchem_train']
    physchem_val = eval_context['physchem_val']
    encoder_resources = eval_context['encoder_resources']
    primary_metric = eval_context['primary_metric']
    logger = eval_context['logger']

    # 获取顶层训练参数(如果有)
    train_paras = eval_context.get('train_paras', {})

    try:
        # 提取超参数
        data_params = params.get("data_preparation", {})
        balance_method = data_params.get("balance_method", "auto")
        balance_ratio = data_params.get("balance_ratio", 1.0)
        model_params = params.get("model_architecture", {})
        train_params = params.get("training", {})
        batch_size = train_params.get("batch_size", 32)
        learning_rate = train_params.get("learning_rate", 1e-4)
        optimizer_name = train_params.get("optimizer", "adam")
        optimizer_params = train_params.get("optimizer_params", {})

        # 获取注意力可视化配置 - 优先使用传入的参数，如果没有则从顶层配置获取
        include_visualization_attention = model_params.get(
            "include_visualization_attention",
            train_paras.get("model_architecture", {}).get("include_visualization_attention", False)
        )

        # 确保模型参数包含注意力设置
        model_params["include_visualization_attention"] = include_visualization_attention

        # 记录开始时间
        param_start_time = time.time()
        logger.info(f"开始评估超参数组合: 平衡方法={balance_method}, 平衡比例={balance_ratio}, "
                    f"batch={batch_size}, lr={learning_rate}, 包含注意力可视化={include_visualization_attention}")

        # 1. 根据当前参数平衡数据
        balanced_data = balance_training_data(X_train, y_train, balance_method, balance_ratio, logger)

        X_train_balanced = balanced_data['X_balanced']
        y_balanced = balanced_data['y_balanced']
        balanced_indices = balanced_data['indices']

        # 2. 准备模型输入数据
        max_len = encoder_resources.get("max_len", 100)
        token_to_index = encoder_resources.get("token_to_index", {})
        X_train_encoded = encode_sequences(X_train_balanced, max_len, token_to_index, encoder_resources)
        X_val_encoded = encode_sequences(X_val, max_len, token_to_index, encoder_resources)

        # 确保标签形状正确
        y_balanced = np.asarray(y_balanced).reshape(-1)  # 确保是1D数组
        y_val = np.asarray(y_val).reshape(-1)  # 确保是1D数组

        # 添加调试日志
        logger.info(f"数据形状检查 - X_train_encoded: {X_train_encoded.shape}, y_balanced: {y_balanced.shape}")
        logger.info(f"数据形状检查 - X_val_encoded: {X_val_encoded.shape}, y_val: {y_val.shape}")

        # 准备理化特性数据(如果有)
        balanced_physchem_train = None
        if physchem_train is not None:
            balanced_physchem_train = physchem_train[balanced_indices]
            logger.info(f"理化特性数据形状 - balanced_physchem_train: {balanced_physchem_train.shape}")

            # 确保批次大小合理
        actual_batch_size = min(batch_size, len(X_train_encoded))
        if actual_batch_size != batch_size:
            logger.warning(f"批次大小({batch_size})大于训练样本数({len(X_train_encoded)})，调整为: {actual_batch_size}")

            # 3. 构建和训练模型
        # 使用新的模型构建函数，支持注意力可视化
        full_model = build_peptide_model(
            max_len=max_len,
            vocab_size=len(token_to_index) + 1,  # +1 for padding token
            physchem_dim=balanced_physchem_train.shape[1] if balanced_physchem_train is not None else 0,
            model_params=model_params,
            include_attention_visualization=include_visualization_attention  # 传递注意力可视化参数
        )
        # 训练子模型：只取第 0 个输出（概率）
        if len(full_model.outputs) > 1:
            model = tf.keras.Model(inputs=full_model.inputs,
                                   outputs=full_model.outputs[0],
                                   name="probability_submodel")
        else:
            model = full_model



            # 配置优化器 - 修改为直接使用TF对象
        if optimizer_name.lower() == 'adam':
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_name.lower() == 'adamw':
            # 尝试不同版本的AdamW
            try:
                if hasattr(tf.keras.optimizers, 'legacy') and hasattr(tf.keras.optimizers.legacy, 'AdamW'):
                    optimizer = tf.keras.optimizers.legacy.AdamW(learning_rate=learning_rate)
                else:
                    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
                    logger.warning("使用Adam代替AdamW")
            except Exception as e:
                logger.warning(f"创建AdamW失败: {str(e)}，使用Adam替代")
                optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_name.lower() == 'sgd':
            optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        elif optimizer_name.lower() == 'rmsprop':
            optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
        elif optimizer_name.lower() == 'radam':
            # 如果不确定是否安装了tensorflow_addons，使用Adam替代
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
            logger.warning("使用Adam代替RAdam，确保更好的兼容性")
        else:
            logger.warning(f"未知优化器: {optimizer_name}，使用Adam")
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

            # 确认优化器类型
        logger.info(f"确认优化器类型: {type(optimizer).__name__}")

        # 防御性检查 - 确保优化器不是字符串
        if isinstance(optimizer, str):
            logger.error(f"优化器是字符串: {optimizer}，将使用默认Adam")
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

            # 编译模型 - 添加注意力相关指标
        metrics_list = ['accuracy', tf.keras.metrics.AUC(name='auc'),
                        tf.keras.metrics.Recall(name='recall'),
                        tf.keras.metrics.Precision(name='precision')]

        # 如果包含注意力层，可能需要特殊处理
        attention_metrics = []
        if include_visualization_attention:
            try:
                # 如果有定义的注意力指标函数，可以在这里添加
                # 例如：attention_metrics.append(CustomAttentionMetric())
                pass
            except Exception as e:
                logger.warning(f"添加注意力指标时出错: {str(e)}")

                # 合并所有指标
        metrics_list.extend(attention_metrics)

        model.compile(
            optimizer=optimizer,  # 直接使用优化器对象
            loss='binary_crossentropy',
            metrics=metrics_list
        )

        # 确保优化器是正确的对象类型
        def ensure_optimizer_is_object(model, optimizer_name, learning_rate, logger):
            """确保模型的优化器是正确的对象而非字符串"""
            # 检查当前优化器
            current_optimizer = model.optimizer

            # 如果优化器未定义或者是字符串，重新编译模型
            if current_optimizer is None or isinstance(current_optimizer, str):
                logger.warning(f"优化器不正确: {current_optimizer}，重新创建")

                # 创建新的优化器对象
                if optimizer_name.lower() == 'adam':
                    new_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
                elif optimizer_name.lower() == 'adamw':
                    if hasattr(tf.keras.optimizers, 'legacy') and hasattr(tf.keras.optimizers.legacy, 'AdamW'):
                        new_optimizer = tf.keras.optimizers.legacy.AdamW(learning_rate=learning_rate)
                    else:
                        new_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
                else:
                    new_optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

                    # 重新编译模型
                model.compile(
                    optimizer=new_optimizer,
                    loss='binary_crossentropy',
                    metrics=metrics_list  # 使用相同的度量列表
                )

                logger.info(f"模型重新编译，新优化器类型: {type(model.optimizer).__name__}")

            return model

            # 创建优化的数据集

        def create_optimized_dataset(inputs, labels, batch_size, is_training=True):
            """创建高性能的tf.data.Dataset"""
            # 创建数据集
            dataset = tf.data.Dataset.from_tensor_slices((tuple(inputs), labels))

            # 根据是否是训练阶段添加不同的优化
            if is_training:
                # 训练集可以打乱
                buffer_size = len(labels)
                buffer_size = min(buffer_size, 10000)  # 限制缓冲区大小以避免内存问题
                dataset = dataset.shuffle(buffer_size=buffer_size, seed=42)

                # 设置批处理大小
            dataset = dataset.batch(batch_size)

            # 并行处理和预取优化
            dataset = dataset.prefetch(tf.data.AUTOTUNE)

            return dataset

        # 早停回调
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_auc',
            patience=5,
            restore_best_weights=True,
            mode='max'
        )

        # 准备输入数据
        train_inputs = [X_train_encoded]
        val_inputs = [X_val_encoded]

        if balanced_physchem_train is not None:
            train_inputs.append(balanced_physchem_train)
            val_inputs.append(physchem_val)

            # 检查是否是问题场景
        should_skip_dataset_api = balance_method in ['mixed', 'undersample'] and optimizer_name.lower() == 'adamw'

        # 智能选择训练方法
        if not should_skip_dataset_api:
            try:
                # 确保优化器正确
                model = ensure_optimizer_is_object(model, optimizer_name, learning_rate, logger)

                # 创建优化的数据集
                train_dataset = create_optimized_dataset(train_inputs, y_balanced, actual_batch_size, is_training=True)
                val_dataset = create_optimized_dataset(val_inputs, y_val, actual_batch_size, is_training=False)

                # 使用数据集API训练
                logger.info("使用tf.data.Dataset API进行训练")
                history = model.fit(
                    train_dataset,
                    epochs=10,
                    validation_data=val_dataset,
                    callbacks=[early_stopping],
                    verbose=0
                )
                logger.info("Dataset API训练成功完成")

            except Exception as ds_error:
                # 如果Dataset API失败，记录错误并回退
                logger.warning(f"Dataset API训练失败: {str(ds_error)}，回退到标准fit方法")

                # 重新确保优化器正确
                model = ensure_optimizer_is_object(model, optimizer_name, learning_rate, logger)

                # 常规训练方法
                history = model.fit(
                    train_inputs,
                    y_balanced,
                    validation_data=(val_inputs, y_val),
                    epochs=10,
                    batch_size=actual_batch_size,
                    callbacks=[early_stopping],
                    verbose=0
                )
        else:
            # 直接使用标准fit方法
            logger.info("对于mixed/undersample + adamw组合，跳过Dataset API，使用标准fit方法")
            history = model.fit(
                train_inputs,
                y_balanced,
                validation_data=(val_inputs, y_val),
                epochs=10,
                batch_size=actual_batch_size,
                callbacks=[early_stopping],
                verbose=0
            )

            # 4. 评估模型
        val_metrics = {
            'val_loss': min(history.history['val_loss']),
            'val_accuracy': max(history.history['val_accuracy']),
            'val_auc': max(history.history['val_auc']),
            'val_recall': max(history.history['val_recall']),
            'val_precision': max(history.history['val_precision'])
        }

        # 计算F1分数
        val_precision = np.array(history.history['val_precision'])
        val_recall = np.array(history.history['val_recall'])
        val_f1 = 2 * val_precision * val_recall / (val_precision + val_recall + 1e-7)
        val_metrics['val_f1'] = max(val_f1)

        # 提取注意力权重(如果模型包含注意力层)
        attention_info = {}
        if include_visualization_attention:
            try:
                # 选择少量验证样本用于注意力分析
                max_samples = 3
                val_sample_indices = np.random.choice(
                    len(X_val), min(max_samples, len(X_val)), replace=False)

                # 准备样本数据
                X_val_sample = [X_val[i] for i in val_sample_indices]
                X_val_sample_encoded = encode_sequences(X_val_sample, max_len, token_to_index, encoder_resources)

                # 准备理化特性数据(如果有)
                physchem_val_sample = None
                if physchem_val is not None:
                    physchem_val_sample = physchem_val[val_sample_indices]

                    # 准备模型输入
                val_sample_inputs = [X_val_sample_encoded]
                if physchem_val_sample is not None:
                    val_sample_inputs.append(physchem_val_sample)

                    # 获取注意力权重
                attention_weights = None
                attention_layer = None

                # 查找模型中的注意力层
                for layer in full_model.layers:
                    if 'attention' in layer.name.lower():
                        attention_layer = layer
                        break

                if attention_layer is not None:
                    # 创建用于获取注意力输出的函数
                    attention_model = tf.keras.Model(
                        inputs=full_model.inputs,
                        outputs=attention_layer.output
                    )

                    # 获取注意力输出
                    attention_output = attention_model.predict(val_sample_inputs, verbose=0)

                    # 处理注意力输出
                    if isinstance(attention_output, (list, tuple)):
                        attention_output = attention_output[0]  # 取第一路 = 权重
                    attention_weights = np.asarray(attention_output)
                        # 记录注意力信息
                    attention_info['has_attention'] = True
                    # 计算平均注意力
                    if attention_weights.ndim == 4:  # [batch, heads, L, L] 或 [heads, L, L]
                        attention_weights = attention_weights.mean(axis=1) if attention_weights.shape[
                                                                                  0] == 1 else attention_weights.mean(
                            axis=0)
                    if attention_weights.ndim == 3:  # [batch, L, L]
                        position_importance = attention_weights.mean(axis=(0, 2))
                    elif attention_weights.ndim == 2:  # [L, L]
                        position_importance = attention_weights.mean(axis=0)
                    else:  # 1 维向量或其他
                        position_importance = attention_weights
                    # 提取重要位置
                    if position_importance is not None:
                        top_positions = np.argsort(position_importance)[-3:]
                        attention_info['top_positions'] = top_positions.tolist()
                        attention_info['mean_attention'] = float(np.mean(position_importance))
                else:
                    attention_info['has_attention'] = False
                    logger.warning("模型中未找到注意力层")
            except Exception as e:
                logger.warning(f"处理注意力权重时出错: {str(e)}")
                attention_info['has_attention'] = False
                attention_info['error'] = str(e)
        else:
            attention_info['has_attention'] = False

            # 计算执行时间
        execution_time = time.time() - param_start_time

        # 5. 汇总结果
        result = {
            'params': params,
            'val_metrics': val_metrics,
            'balance_stats': {
                'original_pos': np.sum(y_train == 1),
                'original_neg': np.sum(y_train == 0),
                'balanced_pos': np.sum(y_balanced == 1),
                'balanced_neg': np.sum(y_balanced == 0),
            },
            'execution_time': execution_time,
            'attention_info': attention_info  # 添加注意力信息
        }

        # 记录当前最优指标
        score = val_metrics.get(primary_metric, 0)
        if primary_metric == 'val_loss':
            score = -score

        logger.info(f"参数评估完成: {primary_metric}={score:.4f}, 执行时间={execution_time:.1f}秒")

        # 如果有注意力信息，也记录下来
        if attention_info.get('has_attention', False):
            top_pos = attention_info.get('top_positions', [])
            mean_attn = attention_info.get('mean_attention', 0)
            logger.info(f"注意力分析: 平均注意力={mean_attn:.3f}, 重要位置={top_pos}")

        return result

    except Exception as e:
        logger.error(f"评估超参数时出错: {str(e)}")
        logger.error(traceback.format_exc())  # 打印完整错误堆栈

        # 返回无效的评估结果
        return {
            'params': params,
            'val_metrics': {primary_metric: 0.0},
            'balance_stats': {},
            'execution_time': 0.0,
            'error': str(e),
            'attention_info': {'has_attention': False}  # 添加空的注意力信息
        }

def encode_sequences(sequences, max_len, token_to_index, encoder_resources):
    """
    将氨基酸序列编码为模型输入

    参数:
        sequences: 氨基酸序列列表
        max_len: 最大序列长度
        token_to_index: 氨基酸到索引的映射
        encoder_resources: 编码器资源

    返回:
        encoded_sequences: 编码后的序列
    """
    # 如果encoder_resources提供了自定义编码函数，则使用它
    if "encode_function" in encoder_resources and callable(encoder_resources["encode_function"]):
        return encoder_resources["encode_function"](sequences)

        # 否则使用基本的编码逻辑
    encoded = []
    for seq in sequences:
        # 将序列转换为索引
        encoded_seq = [token_to_index.get(aa, 0) for aa in seq]
        encoded.append(encoded_seq)

        # 填充序列
    padded = pad_sequences(encoded, maxlen=max_len, padding='post')
    return padded


def balance_training_data(X_train, y_train, balance_method, balance_ratio, logger):
    """
    根据指定的平衡方法和比例平衡训练数据，自动调整不合理的参数组合

    参数:
        X_train: 训练序列
        y_train: 训练标签
        balance_method: 平衡方法
        balance_ratio: 平衡比例
        logger: 日志记录器

    返回:
        字典: 包含平衡后的数据和索引
    """
    # 准备用于重采样的索引数组
    indices = np.arange(len(X_train))
    X_resampling = indices.reshape(-1, 1)  # 将索引转为二维数组，用于重采样

    pos_count = np.sum(y_train == 1)
    neg_count = np.sum(y_train == 0)

    logger.info(f"原始数据: 正样本={pos_count}个, 负样本={neg_count}个, 比例={neg_count / pos_count:.2f}:1")

    # 计算平衡策略，增加智能调整逻辑
    if balance_method == "undersample":
        # 欠采样时，负样本数不能超过原始负样本数
        target_neg = min(int(pos_count * balance_ratio), neg_count)
        target_pos = pos_count  # 保持正样本不变

        if target_neg >= neg_count:
            logger.warning(f"欠采样目标负样本数({target_neg})不能大于原始负样本数({neg_count})，已自动调整")
            target_neg = neg_count

        sampling_strategy = {0: target_neg, 1: target_pos}

        logger.info(
            f"调整后的欠采样目标: 正样本={target_pos}个, 负样本={target_neg}个, 比例={target_neg / target_pos:.2f}:1")

    elif balance_method in ["oversample", "smote", "mixed"]:
        # 过采样时，正样本数不能过度膨胀
        target_pos = min(int(neg_count / balance_ratio), max(pos_count, int(neg_count * 0.9)))
        target_neg = neg_count  # 保持负样本不变

        # 设置合理上限，避免生成过多样本
        max_pos = neg_count * 3  # 设置一个上限，例如不超过负样本的3倍
        if target_pos > max_pos:
            logger.warning(f"过采样目标正样本数({target_pos})过大，限制为{max_pos}个")
            target_pos = max_pos

        sampling_strategy = {0: target_neg, 1: target_pos}

        logger.info(
            f"调整后的过采样目标: 正样本={target_pos}个, 负样本={target_neg}个, 比例={target_neg / target_pos:.2f}:1")

    elif balance_method == "auto":
        # 自动模式下根据不平衡程度决定，但不明确指定具体数量
        sampling_strategy = "auto"

        # 仍然记录一些信息
        imbalance_ratio = neg_count / pos_count if pos_count > 0 else float('inf')
        logger.info(f"自动平衡模式: 不平衡比例={imbalance_ratio:.2f}:1")
    else:
        # 其他情况使用默认
        sampling_strategy = "auto"

    try:
        if balance_method == "auto":
            # 根据不平衡比例自动选择
            imbalance_ratio = neg_count / pos_count if pos_count > 0 else float('inf')
            if imbalance_ratio <= 3:
                # 基本平衡，不处理
                X_balanced_indices = X_resampling
                y_balanced = y_train
                logger.info("数据基本平衡，不做处理")
            elif imbalance_ratio <= 10:
                # 中度不平衡，使用过采样
                sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
                logger.info("中度不平衡，使用简单过采样")
            else:
                # 严重不平衡，使用混合策略
                if pos_count >= 5:
                    sampler = SMOTETomek(sampling_strategy=sampling_strategy, random_state=42)
                    X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
                    logger.info("严重不平衡，使用SMOTETomek混合策略")
                else:
                    sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
                    X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
                    logger.info("严重不平衡但正样本太少，使用简单过采样")

        elif balance_method == "undersample":
            sampler = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
            X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
            logger.info("使用随机欠采样平衡数据")

        elif balance_method == "oversample":
            sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
            X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
            logger.info("使用随机过采样平衡数据")

        elif balance_method == "smote":
            if pos_count >= 5:
                sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
                logger.info("使用SMOTE过采样平衡数据")
            else:
                logger.warning("SMOTE需要至少5个正样本，改用普通过采样")
                sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)

        elif balance_method == "mixed":
            if pos_count >= 5:
                sampler = SMOTETomek(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
                logger.info("使用SMOTETomek混合策略平衡数据")
            else:
                logger.warning("混合策略需要至少5个正样本，改用普通过采样")
                sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)

        else:
            # 默认不处理
            logger.info("不使用数据平衡方法")
            X_balanced_indices = X_resampling
            y_balanced = y_train

            # 记录平衡后的样本分布
        balanced_pos = np.sum(y_balanced == 1)
        balanced_neg = np.sum(y_balanced == 0)
        logger.info(
            f"平衡后数据: 正样本={balanced_pos}个, 负样本={balanced_neg}个, 比例={balanced_neg / balanced_pos:.2f}:1")

    except Exception as e:
        logger.warning(f"数据平衡过程出错: {str(e)}，使用原始数据继续")
        X_balanced_indices = X_resampling
        y_balanced = y_train

        # 获取平衡后的实际序列和索引
    balanced_indices = X_balanced_indices.flatten().astype(int)
    X_balanced = X_train[balanced_indices]

    return {
        'X_balanced': X_balanced,
        'y_balanced': y_balanced,
        'indices': balanced_indices
    }


def random_search(search_space, eval_context, max_trials, max_time, start_time, logger):
    """
    执行随机超参数搜索

    参数:
        search_space: 超参数搜索空间
        eval_context: 评估上下文
        max_trials: 最大试验次数
        max_time: 最大搜索时间(秒)
        start_time: 搜索开始时间
        logger: 日志记录器

    返回:
        best_params: 最佳超参数
        all_results: 所有评估结果
    """
    # 获取顶层训练参数中的注意力可视化配置
    train_paras = eval_context.get('train_paras', {})
    include_visualization_attention = train_paras.get("model_architecture", {}).get("include_visualization_attention",
                                                                                    False)

    # 跟踪所有评估的结果
    all_results = []
    best_score = -float('inf')  # 对于最大化指标
    best_params = None
    primary_metric = eval_context['primary_metric']

    # 函数用于从搜索空间中随机抽样
    def sample_from_space(space):
        if isinstance(space, (list, tuple)):
            return random.choice(space)
        elif isinstance(space, dict):
            return {k: sample_from_space(v) for k, v in space.items()}
        else:
            return space

    logger.info(f"开始随机搜索，最大试验次数: {max_trials}")

    for trial in range(max_trials):
        if time.time() - start_time > max_time:
            logger.info(f"超过最大时间限制({max_time}秒)，停止搜索")
            break

            # 随机抽取参数
        params = sample_from_space(search_space)

        # 确保模型参数中包含注意力可视化设置
        if "model_architecture" not in params:
            params["model_architecture"] = {}

            # 保留原始注意力配置，如果没有则使用顶层配置
        if "include_visualization_attention" not in params["model_architecture"]:
            params["model_architecture"]["include_visualization_attention"] = include_visualization_attention

            # 评估参数
        result = evaluate_hyperparameter_set(params, eval_context)
        all_results.append(result)

        # 更新最佳结果
        score = result['val_metrics'].get(primary_metric, 0)
        if primary_metric == 'val_loss':
            score = -score

        if score > best_score:
            best_score = score
            best_params = params
            logger.info(f"找到新的最佳参数: {primary_metric}={best_score:.4f}")

            # 记录是否包含注意力层
            has_attention = result.get('attention_info', {}).get('has_attention', False)
            if has_attention:
                logger.info("新的最佳模型包含有效的注意力层")

    logger.info(f"随机搜索完成，共评估 {len(all_results)} 个参数组合")

    return best_params, all_results


def grid_search(search_space, eval_context, max_time, start_time, logger):
    """
    执行网格超参数搜索

    参数:
        search_space: 超参数搜索空间
        eval_context: 评估上下文
        max_time: 最大搜索时间(秒)
        start_time: 搜索开始时间
        logger: 日志记录器

    返回:
        best_params: 最佳超参数
        all_results: 所有评估结果
    """
    # 获取顶层训练参数中的注意力可视化配置
    train_paras = eval_context.get('train_paras', {})
    include_visualization_attention = train_paras.get("model_architecture", {}).get("include_visualization_attention",
                                                                                    False)

    # 跟踪所有评估的结果
    all_results = []
    best_score = -float('inf')  # 对于最大化指标
    best_params = None
    primary_metric = eval_context['primary_metric']

    # 构建参数网格
    param_grid = []

    # 提取数据准备参数
    data_methods = search_space.get("data_preparation", {}).get("balance_method", ["auto"])
    data_ratios = search_space.get("data_preparation", {}).get("balance_ratio", [1.0])

    # 提取模型架构参数
    model_params = {}
    model_param_values = []
    model_param_names = []

    for k, v in search_space.get("model_architecture", {}).items():
        if isinstance(v, list) and v:
            model_param_names.append(k)
            model_param_values.append(v)

    model_combinations = list(itertools.product(*model_param_values)) if model_param_values else [()]

    # 提取训练参数
    train_params = {}
    train_param_values = []
    train_param_names = []

    for k, v in search_space.get("training", {}).items():
        if isinstance(v, list) and v:
            train_param_names.append(k)
            train_param_values.append(v)

    train_combinations = list(itertools.product(*train_param_values)) if train_param_values else [()]

    # 组合所有参数
    for method in data_methods:
        for ratio in data_ratios:
            for model_combo in model_combinations:
                for train_combo in train_combinations:
                    # 创建模型参数字典
                    model_dict = {
                        name: value for name, value in zip(model_param_names, model_combo)
                    }

                    # 确保模型字典中包含注意力可视化设置
                    if "include_visualization_attention" not in model_dict:
                        model_dict["include_visualization_attention"] = include_visualization_attention

                        # 创建训练参数字典
                    train_dict = {
                        name: value for name, value in zip(train_param_names, train_combo)
                    }

                    # 创建完整参数集
                    params = {
                        "data_preparation": {
                            "balance_method": method,
                            "balance_ratio": ratio
                        },
                        "model_architecture": model_dict,
                        "training": train_dict
                    }

                    param_grid.append(params)

    logger.info(f"网格搜索准备完成，共 {len(param_grid)} 个参数组合")

    # 执行网格搜索
    for i, params in enumerate(param_grid):
        if time.time() - start_time > max_time:
            logger.info(f"超过最大时间限制({max_time}秒)，停止搜索")
            break

        logger.info(f"评估网格参数组合 [{i + 1}/{len(param_grid)}]")
        result = evaluate_hyperparameter_set(params, eval_context)
        all_results.append(result)

        # 更新最佳结果
        score = result['val_metrics'].get(primary_metric, 0)
        if primary_metric == 'val_loss':
            score = -score

        if score > best_score:
            best_score = score
            best_params = params
            logger.info(f"找到新的最佳参数: {primary_metric}={best_score:.4f}")

            # 记录是否包含注意力层
            has_attention = result.get('attention_info', {}).get('has_attention', False)
            if has_attention:
                logger.info("新的最佳模型包含有效的注意力层")

    logger.info(f"网格搜索完成，共评估 {len(all_results)} 个参数组合")

    return best_params, all_results


def bayesian_search(search_space, eval_context, max_trials, logger):
    """
    执行贝叶斯超参数搜索

    参数:
        search_space: 超参数搜索空间
        eval_context: 评估上下文
        max_trials: 最大试验次数
        logger: 日志记录器

    返回:
        best_params: 最佳超参数
        all_results: 所有评估结果
    """
    # 获取顶层训练参数中的注意力可视化配置
    train_paras = eval_context.get('train_paras', {})
    include_visualization_attention = train_paras.get("model_architecture", {}).get("include_visualization_attention",
                                                                                    False)

    try:
        from hyperopt import hp, fmin, tpe, STATUS_OK, Trials
    except ImportError:
        logger.error("hyperopt库未安装，无法执行贝叶斯优化")
        return None, []

    primary_metric = eval_context['primary_metric']

    # 将搜索空间转换为hyperopt格式
    hp_space = {}

    # 转换数据准备参数
    data_prep_space = search_space.get("data_preparation", {})
    if "balance_method" in data_prep_space and isinstance(data_prep_space["balance_method"], list):
        hp_space["balance_method"] = hp.choice("balance_method", data_prep_space["balance_method"])

    if "balance_ratio" in data_prep_space and isinstance(data_prep_space["balance_ratio"], list):
        hp_space["balance_ratio"] = hp.choice("balance_ratio", data_prep_space["balance_ratio"])

        # 转换模型架构参数
    model_space = search_space.get("model_architecture", {})
    for key, values in model_space.items():
        if isinstance(values, list):
            hp_space[f"model_{key}"] = hp.choice(f"model_{key}", values)

            # 添加注意力可视化参数（如果不在搜索空间中）
    if "include_visualization_attention" not in model_space:
        # 不进行搜索，直接使用固定值
        hp_space["model_include_visualization_attention"] = include_visualization_attention

        # 转换训练参数
    train_space = search_space.get("training", {})
    for key, values in train_space.items():
        if isinstance(values, list):
            hp_space[f"train_{key}"] = hp.choice(f"train_{key}", values)

            # 定义目标函数

    def objective(hp_params):
        # 将hyperopt参数转回我们的格式
        params = {
            "data_preparation": {},
            "model_architecture": {},
            "training": {}
        }

        # 填充数据准备参数
        if "balance_method" in hp_params:
            params["data_preparation"]["balance_method"] = hp_params["balance_method"]

        if "balance_ratio" in hp_params:
            params["data_preparation"]["balance_ratio"] = hp_params["balance_ratio"]

            # 填充模型参数
        for key in model_space.keys():
            hp_key = f"model_{key}"
            if hp_key in hp_params:
                params["model_architecture"][key] = hp_params[hp_key]

                # 添加注意力可视化参数
        if "model_include_visualization_attention" in hp_params:
            params["model_architecture"]["include_visualization_attention"] = hp_params[
                "model_include_visualization_attention"]
        else:
            params["model_architecture"]["include_visualization_attention"] = include_visualization_attention

            # 填充训练参数
        for key in train_space.keys():
            hp_key = f"train_{key}"
            if hp_key in hp_params:
                params["training"][key] = hp_params[hp_key]

                # 评估参数
        result = evaluate_hyperparameter_set(params, eval_context)

        # 获取优化指标
        score = result['val_metrics'].get(primary_metric, 0)
        if primary_metric == 'val_loss':
            score = score  # hyperopt默认做最小化
        else:
            score = -score  # 取负值转为最小化问题

        # 记录是否有有效注意力层
        has_attention = result.get('attention_info', {}).get('has_attention', False)

        return {'loss': score, 'status': STATUS_OK, 'result': result, 'has_attention': has_attention}

    logger.info(f"开始贝叶斯搜索，最大试验次数: {max_trials}")

    # 执行贝叶斯优化
    trials = Trials()
    best = fmin(
        fn=objective,
        space=hp_space,
        algo=tpe.suggest,
        max_evals=max_trials,
        trials=trials
    )

    # 收集所有结果
    all_results = []
    for trial in trials.trials:
        if 'result' in trial['result']:
            all_results.append(trial['result']['result'])

            # 从trials中获取最佳参数
    best_trial_idx = np.argmin([t['result']['loss'] for t in trials.trials])
    best_trial = trials.trials[best_trial_idx]
    best_params = best_trial['result']['result']['params']

    # 检查最佳模型是否有注意力层
    has_attention = best_trial['result'].get('has_attention', False)

    best_score = -best_trial['result']['loss'] if primary_metric != 'val_loss' else best_trial['result']['loss']
    logger.info(f"贝叶斯搜索完成，最佳参数得分: {primary_metric}={best_score:.4f}")

    if has_attention:
        logger.info("最佳模型包含有效的注意力层")

    return best_params, all_results


def analyze_hyperparameter_importance(all_results, primary_metric, output_dir, logger):
    """
    分析超参数对模型性能的影响，计算超参数重要性

    参数:
        all_results: 超参数搜索结果列表
        primary_metric: 主要优化指标
        output_dir: 输出目录
        logger: 日志记录器

    返回:
        hp_importance: 超参数重要性字典
    """

    logger.info("开始超参数重要性分析...")

    if len(all_results) < 5:
        logger.warning("样本过少，无法进行可靠的超参数重要性分析")
        return {}

    try:
        # 提取参数和评分
        param_values = []
        scores = []
        attention_status = []  # 新增：跟踪注意力层状态

        for result in all_results:
            # 如果结果无效，跳过
            if primary_metric not in result['val_metrics']:
                continue

            score = result['val_metrics'][primary_metric]
            if primary_metric == 'val_loss':
                score = -score  # 转换为越大越好

            scores.append(score)

            params = result['params']

            # 提取扁平化参数
            flat_params = {}

            # 数据准备参数
            data_params = params.get("data_preparation", {})
            for k, v in data_params.items():
                flat_params[f"data_{k}"] = str(v)

                # 模型参数
            model_params = params.get("model_architecture", {})
            for k, v in model_params.items():
                flat_params[f"model_{k}"] = str(v)

                # 训练参数
            train_params = params.get("training", {})
            for k, v in train_params.items():
                flat_params[f"train_{k}"] = str(v)

                # 确保注意力可视化参数被包含
            if "model_include_visualization_attention" not in flat_params:
                attention_value = model_params.get("include_visualization_attention", False)
                flat_params["model_include_visualization_attention"] = str(attention_value)

            param_values.append(flat_params)

            # 提取注意力信息
            attention_info = result.get('attention_info', {})
            has_attention = attention_info.get('has_attention', False)
            attention_status.append(1 if has_attention else 0)

            # 创建DataFrame
        df = pd.DataFrame(param_values)

        # 如果样本不足或参数不足，返回空结果
        if len(df) < 5 or len(df.columns) < 2:
            logger.warning("有效样本或参数数量不足，无法进行超参数重要性分析")
            return {}

            # 添加得分列
        df['score'] = scores

        # 添加注意力状态列
        df['has_attention'] = attention_status

        # 计算相关性
        hp_importance = {}

        # 对每个超参数计算与性能的相关性
        for col in df.columns:
            if col in ['score', 'has_attention']:
                continue

                # 尝试将参数值转换为数值类型
            try:
                df[f"{col}_numeric"] = pd.to_numeric(df[col], errors='coerce')
                corr = df[[f"{col}_numeric", 'score']].corr().iloc[0, 1]
                if not np.isnan(corr):
                    hp_importance[col] = abs(corr)
            except:
                # 如果不能转换为数值，计算分类变量的影响
                # 使用方差分析
                try:
                    from sklearn.feature_selection import f_regression

                    # 创建哑变量
                    dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)

                    if dummies.shape[1] > 0:
                        f_values, p_values = f_regression(dummies, df['score'])
                        # 使用平均F值作为重要性度量
                        hp_importance[col] = np.mean(f_values)
                except:
                    logger.warning(f"无法计算参数 {col} 的重要性")

                    # 新增：计算注意力状态与性能的相关性
        if len(set(df['has_attention'])) > 1:  # 确保有变化
            try:
                attention_corr = df[['has_attention', 'score']].corr().iloc[0, 1]
                if not np.isnan(attention_corr):
                    hp_importance['has_attention'] = abs(attention_corr)
                    logger.info(f"注意力状态与性能的相关系数: {attention_corr:.4f}")
            except Exception as e:
                logger.warning(f"计算注意力状态与性能相关性时出错: {str(e)}")

                # 可视化超参数重要性
        if hp_importance:
            # 绘制超参数重要性图
            plt.figure(figsize=(10, 6))
            importance_df = pd.DataFrame({
                'Hyperparameter': list(hp_importance.keys()),
                'Importance': list(hp_importance.values())
            })
            importance_df = importance_df.sort_values('Importance', ascending=False)

            plt.barh(importance_df['Hyperparameter'], importance_df['Importance'])
            plt.xlabel('Importance Score')
            plt.ylabel('Hyperparameter')
            plt.title('Hyperparameter Importance')
            plt.tight_layout()

            # 保存图表
            importance_plot_path = os.path.join(output_dir, 'hyperparameter_importance.png')
            plt.savefig(importance_plot_path)
            plt.close()
            TData = {
                'hp_importance': hp_importance,
                'output_dir': output_dir,
                'importance_df': importance_df
            }
            joblib.dump(TData, os.path.join(output_dir, 'hyperparameter_importance_data.joblib'), compress=0)
            logger.info(f"超参数重要性分析完成并保存至 {importance_plot_path}")

            # 新增：创建注意力层重要性的专用图表
            if 'has_attention' in hp_importance or 'model_include_visualization_attention' in hp_importance:
                try:
                    # 分析有无注意力层的性能差异
                    attention_performance = df.groupby('has_attention')['score'].agg(['mean', 'std', 'count'])

                    plt.figure(figsize=(8, 6))
                    bars = plt.bar(['No Attention', 'With Attention'],
                                   attention_performance['mean'],
                                   yerr=attention_performance['std'])

                    # 添加每个组的样本数量
                    for i, bar in enumerate(bars):
                        plt.text(bar.get_x() + bar.get_width() / 2.,
                                 bar.get_height() + 0.02,
                                 f'n={int(attention_performance["count"].iloc[i])}',
                                 ha='center')

                    plt.ylabel(f'{primary_metric} (Higher is Better)')
                    plt.title('Performance Comparison: Models With vs Without Attention')
                    plt.grid(True, linestyle='--', alpha=0.7)

                    attention_plot_path = os.path.join(output_dir, 'attention_impact.png')
                    plt.savefig(attention_plot_path)
                    plt.close()
                    TData = {
                        'attention_performance': attention_performance,
                        'primary_metric': primary_metric,
                        'output_dir': output_dir
                    }
                    joblib.dump(TData, os.path.join(output_dir, 'attention_impact_data.joblib'), compress=0)
                    logger.info(f"注意力层影响分析完成并保存至 {attention_plot_path}")
                except Exception as e:
                    logger.warning(f"创建注意力影响图表时出错: {str(e)}")

        return hp_importance

    except Exception as e:
        logger.error(f"超参数重要性分析出错: {str(e)}")
        return {}


def visualize_optimization_results(all_results, primary_metric, output_dir, logger):
    """
    可视化超参数优化结果

    参数:
        all_results: 超参数搜索结果列表
        primary_metric: 主要优化指标
        output_dir: 输出目录
        logger: 日志记录器
    """

    try:
        if len(all_results) < 2:
            logger.warning("样本过少，无法生成有意义的可视化")
            return

        logger.info("生成超参数优化结果可视化...")

        # 提取结果
        scores = []
        trial_nums = []
        execution_times = []
        has_attention = []  # 新增：跟踪每个试验是否有注意力层

        for i, result in enumerate(all_results):
            score = result['val_metrics'].get(primary_metric, 0)
            if primary_metric == 'val_loss':
                score = -score  # 转换为越大越好

            scores.append(score)
            trial_nums.append(i + 1)
            execution_times.append(result.get('execution_time', 0))

            # 提取注意力信息
            attention_info = result.get('attention_info', {})
            has_attention.append(attention_info.get('has_attention', False))

            # 1. 优化进度图
        plt.figure(figsize=(12, 6))

        # 当前得分
        plt.subplot(1, 2, 1)

        # 使用不同颜色标记有无注意力层的试验
        for i, (x, y, attn) in enumerate(zip(trial_nums, scores, has_attention)):
            color = 'b' if not attn else 'g'
            label = 'Without Attention' if i == 0 and not attn else (
                'With Attention' if i == 0 and attn else None)
            plt.plot(x, y, 'o', color=color, label=label)

            # 连接得分点
        plt.plot(trial_nums, scores, 'k-', alpha=0.5)

        # 计算移动平均
        window_size = min(5, len(scores))
        if window_size > 1:
            moving_avg = np.convolve(scores, np.ones(window_size) / window_size, mode='valid')
            plt.plot(trial_nums[window_size - 1:], moving_avg, 'r-', label=f'{window_size}-Trial Moving Avg')

            # 标记最佳得分
        best_idx = np.argmax(scores)
        plt.plot(trial_nums[best_idx], scores[best_idx], 'r*', markersize=15, label='Best Score')

        plt.xlabel('Trial Number')
        plt.ylabel(f'{primary_metric} (Higher is Better)')
        plt.title('Hyperparameter Optimization Progress')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.7)

        # 运行时间分布
        plt.subplot(1, 2, 2)
        plt.hist(execution_times, bins=10, alpha=0.7)
        plt.xlabel('Execution Time (seconds)')
        plt.ylabel('Count')
        plt.title('Trial Execution Time Distribution')
        plt.grid(True, linestyle='--', alpha=0.7)

        plt.tight_layout()
        progress_plot_path = os.path.join(output_dir, 'optimization_progress.png')
        plt.savefig(progress_plot_path)
        plt.close()
        TData = {
            'trial_nums': trial_nums,
            'scores': scores,
            'has_attention': has_attention,
            'primary_metric': primary_metric,
            'execution_times': execution_times,
            'output_dir': output_dir,
            'best_trial_index': np.argmax(scores)
        }
        joblib.dump(TData, os.path.join(output_dir, 'optimization_progress_data.joblib'), compress=0)

        # 2. 参数分布与性能关系图
        # 提取频繁出现的参数
        param_values = {}

        for result in all_results:
            params = result['params']

            # 处理数据准备参数
            data_params = params.get("data_preparation", {})
            for k, v in data_params.items():
                key = f"data_{k}"
                if key not in param_values:
                    param_values[key] = []
                param_values[key].append(str(v))

                # 处理训练参数
            train_params = params.get("training", {})
            for k, v in train_params.items():
                key = f"train_{k}"
                if key not in param_values:
                    param_values[key] = []
                param_values[key].append(str(v))

                # 处理模型参数，特别是注意力参数
            model_params = params.get("model_architecture", {})
            for k, v in model_params.items():
                key = f"model_{k}"
                if key not in param_values:
                    param_values[key] = []
                param_values[key].append(str(v))

                # 添加注意力状态参数
        param_values['has_attention'] = [str(x) for x in has_attention]

        # 选择最多出现5种不同值的参数进行可视化
        plot_params = []
        for k, v in param_values.items():
            if 2 <= len(set(v)) <= 5:
                plot_params.append(k)

                # 确保注意力参数被包含（如果有变化）
        if 'has_attention' in param_values and len(set(param_values['has_attention'])) > 1:
            if 'has_attention' not in plot_params:
                plot_params.append('has_attention')

        if 'model_include_visualization_attention' in param_values and len(
                set(param_values['model_include_visualization_attention'])) > 1:
            if 'model_include_visualization_attention' not in plot_params:
                plot_params.append('model_include_visualization_attention')

                # 如果有合适的参数，生成箱线图
        if plot_params:
            # 优先处理注意力相关参数
            attn_params = [p for p in plot_params if 'attention' in p]
            other_params = [p for p in plot_params if 'attention' not in p]
            sorted_params = attn_params + other_params

            for param in sorted_params[:5]:  # 最多展示5个参数的关系图
                plt.figure(figsize=(10, 6))

                # 准备数据
                plot_data = []
                for i, result in enumerate(all_results):
                    params = result['params']

                    # 获取参数值
                    if param == 'has_attention':
                        value = has_attention[i]
                    else:
                        param_type, param_name = param.split('_', 1)
                        if param_type == 'data':
                            value = params.get("data_preparation", {}).get(param_name, "N/A")
                        elif param_type == 'train':
                            value = params.get("training", {}).get(param_name, "N/A")
                        elif param_type == 'model':
                            value = params.get("model_architecture", {}).get(param_name, "N/A")
                        else:
                            value = "N/A"

                    score = result['val_metrics'].get(primary_metric, 0)
                    if primary_metric == 'val_loss':
                        score = -score

                    plot_data.append({
                        'parameter': str(value),
                        'score': score
                    })

                df = pd.DataFrame(plot_data)

                # 绘制箱线图
                sns.boxplot(x='parameter', y='score', data=df)
                param_title = param
                if param == 'has_attention':
                    param_title = 'Attention Layer Status'
                elif param == 'model_include_visualization_attention':
                    param_title = 'Include Visualization Attention'

                plt.xlabel(param_title.replace('_', ' ').title())
                plt.ylabel(f'{primary_metric} (Higher is Better)')
                plt.title(f'Impact of {param_title.replace("_", " ").title()} on Performance')
                plt.grid(True, linestyle='--', alpha=0.7)

                plt.tight_layout()
                param_plot_path = os.path.join(output_dir, f'param_impact_{param}.png')
                plt.savefig(param_plot_path)
                plt.close()
                TData = {
                    'all_results': all_results,
                    'param': param,
                    'has_attention': has_attention,
                    'primary_metric': primary_metric,
                    'output_dir': output_dir,
                    'plot_data': plot_data,
                    'df': df
                }

                joblib.dump(TData, os.path.join(output_dir, f'param_impact_{param}_data.joblib'), compress=0)
                # 3. 注意力特定分析 - 如果有足够的注意力数据
        attention_trials = [i for i, attn in enumerate(has_attention) if attn]
        if len(attention_trials) >= 2:
            try:
                # 提取注意力权重分析
                attention_metrics = []
                for i in attention_trials:
                    result = all_results[i]
                    attention_info = result.get('attention_info', {})
                    if attention_info.get('has_attention', False):
                        attention_metrics.append({
                            'trial': i + 1,
                            'score': scores[i],
                            'mean_attention': attention_info.get('mean_attention', 0),
                            'top_positions': attention_info.get('top_positions', [])
                        })

                if attention_metrics:
                    # 绘制平均注意力值与性能的散点图
                    plt.figure(figsize=(10, 6))
                    x = [m['mean_attention'] for m in attention_metrics]
                    y = [m['score'] for m in attention_metrics]
                    plt.scatter(x, y)

                    # 添加趋势线
                    if len(x) > 2:
                        z = np.polyfit(x, y, 1)
                        p = np.poly1d(z)
                        plt.plot(x, p(x), "r--", alpha=0.8)

                    plt.xlabel('Mean Attention Value')
                    plt.ylabel(f'{primary_metric} (Higher is Better)')
                    plt.title('Relationship Between Attention Intensity and Model Performance')
                    plt.grid(True, linestyle='--', alpha=0.7)

                    plt.tight_layout()
                    attention_plot_path = os.path.join(output_dir, 'attention_performance_relationship.png')
                    plt.savefig(attention_plot_path)
                    plt.close()
                    TData = {
                        'attention_metrics': attention_metrics,
                        'x': x,
                        'y': y,
                        'primary_metric': primary_metric,
                        'output_dir': output_dir,
                        'trend_line_params': z.tolist() if len(x) > 2 else None
                    }

                    joblib.dump(TData, os.path.join(output_dir, 'attention_performance_relationship_data.joblib'),
                                compress=0)
                    # 分析重要位置数据
                    position_counts = {}
                    for m in attention_metrics:
                        for pos in m.get('top_positions', []):
                            if pos not in position_counts:
                                position_counts[pos] = 0
                            position_counts[pos] += 1

                    if position_counts:
                        plt.figure(figsize=(12, 6))
                        positions = sorted(position_counts.keys())
                        counts = [position_counts[p] for p in positions]

                        plt.bar(positions, counts)
                        plt.xlabel('Sequence Position')
                        plt.ylabel('Frequency in Top Attention Positions')
                        plt.title('Most Important Positions According to Attention Mechanism')
                        plt.xticks(positions)
                        plt.grid(True, linestyle='--', alpha=0.7)

                        plt.tight_layout()
                        positions_plot_path = os.path.join(output_dir, 'attention_important_positions.png')
                        plt.savefig(positions_plot_path)
                        plt.close()
                        TData = {
                            'position_counts': position_counts,
                            'positions': sorted(position_counts.keys()),
                            'counts': [position_counts[p] for p in sorted(position_counts.keys())],
                            'output_dir': output_dir
                        }

                        joblib.dump(TData, os.path.join(output_dir, 'attention_important_positions_data.joblib'),
                                    compress=0)
                        logger.info(f"注意力分析图表已保存至 {output_dir} 目录")
            except Exception as e:
                logger.warning(f"生成注意力分析图表时出错: {str(e)}")

        logger.info(f"优化结果可视化完成并保存至 {output_dir} 目录")

    except Exception as e:
        logger.error(f"生成优化结果可视化时出错: {str(e)}")



def save_optimization_results(best_params, all_results, hp_importance, output_dir, activity, logger):
    """
    保存超参数优化结果

    参数:
        best_params: 最佳超参数
        all_results: 所有评估结果
        hp_importance: 超参数重要性
        output_dir: 输出目录
        activity: 活性名称
        logger: 日志记录器
    """

    try:
        logger.info("保存超参数优化结果...")

        # 1. 保存最佳参数
        best_params_path = os.path.join(output_dir, f'best_params.json')
        with open(best_params_path, 'w') as f:
            json.dump(best_params, f, indent=2)

            # 2. 保存超参数重要性
        if hp_importance:
            importance_path = os.path.join(output_dir, f'hyperparameter_importance.json')
            with open(importance_path, 'w') as f:
                json.dump(hp_importance, f, indent=2)

                # 3. 保存所有结果的摘要
        summary_data = []
        for i, result in enumerate(all_results):
            # 提取参数
            params = result['params']
            metrics = result['val_metrics']
            execution_time = result.get('execution_time', 0)

            # 提取注意力信息
            attention_info = result.get('attention_info', {})
            has_attention = attention_info.get('has_attention', False)
            mean_attention = attention_info.get('mean_attention', None)
            top_positions = attention_info.get('top_positions', [])

            # 创建摘要行
            summary_row = {
                'trial': i + 1,
                'execution_time': execution_time,
                'has_attention': has_attention
            }

            # 添加注意力指标（如果有）
            if has_attention:
                if mean_attention is not None:
                    summary_row['mean_attention'] = mean_attention
                if top_positions:
                    # 将位置列表转换为字符串，便于CSV存储
                    summary_row['important_positions'] = str(top_positions)

                    # 添加指标
            for metric, value in metrics.items():
                summary_row[metric] = value

                # 添加关键参数
            # 数据准备参数
            data_params = params.get("data_preparation", {})
            for k, v in data_params.items():
                summary_row[f'data_{k}'] = v

                # 训练参数中的关键参数
            train_params = params.get("training", {})
            for k in ['batch_size', 'learning_rate', 'optimizer']:
                if k in train_params:
                    summary_row[f'train_{k}'] = train_params[k]

                    # 关键模型参数
            model_params = params.get("model_architecture", {})
            key_model_params = ['embed_dim', 'cnn_enabled', 'transformer_enabled', 'num_heads', 'dropout_rate']

            # 添加注意力可视化参数
            if 'include_visualization_attention' not in key_model_params:
                key_model_params.append('include_visualization_attention')

            for k in key_model_params:
                if k in model_params:
                    summary_row[f'model_{k}'] = model_params[k]

            summary_data.append(summary_row)

            # 创建摘要DataFrame并保存
        if summary_data:
            summary_df = pd.DataFrame(summary_data)
            summary_path = os.path.join(output_dir, f'trials_summary.csv')
            summary_df.to_csv(summary_path, index=False)

            # 保存最佳试验的详细信息
            best_trial_idx = summary_df['val_auc'].idxmax()
            if not pd.isna(best_trial_idx):
                best_trial = all_results[int(best_trial_idx)]
                best_trial_path = os.path.join(output_dir, f'best_trial_details.json')

                # 复制一份防止修改原始数据
                best_trial_copy = copy.deepcopy(best_trial)

                # 转换NumPy数组为列表，以便JSON序列化
                for k, v in best_trial_copy.items():
                    if isinstance(v, dict):
                        for kk, vv in v.items():
                            if hasattr(vv, 'tolist'):
                                best_trial_copy[k][kk] = vv.tolist()

                with open(best_trial_path, 'w') as f:
                    json.dump(best_trial_copy, f, indent=2)

                    # 记录最佳模型的注意力状态
                has_attention = best_trial.get('attention_info', {}).get('has_attention', False)
                if has_attention:
                    logger.info("最佳模型包含有效的注意力层")

                    # 保存最佳模型的注意力分析（如果有）
                    attention_info = best_trial.get('attention_info', {})
                    if attention_info and attention_info.get('has_attention', False):
                        attention_path = os.path.join(output_dir, f'best_model_attention_analysis.json')
                        with open(attention_path, 'w') as f:
                            # 确保数据可以被JSON序列化
                            attention_copy = copy.deepcopy(attention_info)
                            for k, v in attention_copy.items():
                                if hasattr(v, 'tolist'):
                                    attention_copy[k] = v.tolist()
                            json.dump(attention_copy, f, indent=2)

                            # 4. 创建优化运行的元数据
        metadata = {
            'activity': activity,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'total_trials': len(all_results),
            'best_score': max([r['val_metrics'].get('val_auc', 0) for r in all_results]) if all_results else 0,
            'optimization_completed': True,
            'attention_enabled': best_params.get('model_architecture', {}).get('include_visualization_attention', False)
        }

        # 添加注意力相关统计信息
        attention_results = [r for r in all_results if r.get('attention_info', {}).get('has_attention', False)]
        if attention_results:
            metadata['attention_trials_count'] = len(attention_results)

            # 计算有注意力和无注意力模型的平均性能
            attention_scores = [r['val_metrics'].get('val_auc', 0) for r in attention_results]
            no_attention_results = [r for r in all_results if
                                    not r.get('attention_info', {}).get('has_attention', False)]
            no_attention_scores = [r['val_metrics'].get('val_auc', 0) for r in no_attention_results]

            if attention_scores:
                metadata['mean_attention_score'] = sum(attention_scores) / len(attention_scores)
            if no_attention_scores:
                metadata['mean_no_attention_score'] = sum(no_attention_scores) / len(no_attention_scores)

        metadata_path = os.path.join(output_dir, f'optimization_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        logger.info(f"优化结果已保存到 {output_dir}")

    except Exception as e:
        logger.error(f"保存优化结果时出错: {str(e)}")


def optimize_hyperparameters_for_activity(activity, activity_data, encoder_resources, TrainParas, hyper_tuning_dir,
                                          logger):
    """
    为指定活性执行超参数优化，寻找最佳模型配置

    功能:
    1. 根据配置的搜索空间和算法，对模型超参数进行系统化搜索
    2. 在每个超参数组合上构建并评估模型
    3. 追踪并返回最佳参数组合
    4. 分析超参数重要性，了解哪些参数对性能影响最大
    5. 支持注意力可视化层的配置

    参数:
        activity: 活性名称
        activity_data: 活性数据字典(来自prepare_activity_dataset)
        encoder_resources: 序列编码器资源
        TrainParas: 训练参数配置
        hyper_tuning_dir: 超参数优化结果保存目录
        logger: 日志记录器

    返回:
        best_params: 最佳超参数组合
        hyperparameter_importance: 超参数重要性评估结果
    """

    # 检查是否有可用的超参数优化库
    hyperopt_available, bayesopt_available = check_optimization_libraries(logger)

    # 确保输出目录存在
    os.makedirs(hyper_tuning_dir, exist_ok=True)

    logger.info(f"为活性 '{activity}' 开始超参数优化...")
    start_time = time.time()

    # 1. 获取超参数搜索配置
    search_config = TrainParas.get("hyperparameter_optimization", {})
    search_algorithm = search_config.get("search_algorithm", "random")
    max_trials = search_config.get("trials_per_activity", 20)
    max_time = search_config.get("max_time_per_activity", 3600)  # 默认1小时
    optimization_metrics = search_config.get("optimization_metrics", ["val_auc"])
    primary_metric = search_config.get("primary_metric", "val_auc")

    # 如果指定贝叶斯优化但库不可用，回退到随机搜索
    if search_algorithm == "bayesian" and not (hyperopt_available or bayesopt_available):
        search_algorithm = "random"
        logger.warning("贝叶斯优化库不可用，回退到随机搜索")

        # 2. 获取搜索空间定义
    search_space = TrainParas.get("hyperparameter_search_space", {})

    # 从活性数据中获取序列和标签
    X_sequence = activity_data["X_sequence"]
    y = activity_data["y"]
    physchem_features = activity_data["physchem"]

    # 为超参数搜索划分内部训练集和验证集
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_sequence, y, np.arange(len(X_sequence)),
        test_size=0.2,
        random_state=42,
        stratify=y if len(np.unique(y)) > 1 else None
    )

    # 如果有理化特性，同步划分
    physchem_train, physchem_val = None, None
    if physchem_features is not None:
        physchem_train = physchem_features[idx_train]
        physchem_val = physchem_features[idx_val]

        # 检查并添加注意力可视化配置
    include_visualization_attention = TrainParas.get("model_architecture", {}).get("include_visualization_attention",
                                                                                   False)

    # 创建用于评估函数的Top-level参数副本，确保包含注意力配置
    eval_train_paras = copy.deepcopy(TrainParas)

    # 确保模型架构中包含注意力可视化设置
    if "model_architecture" not in eval_train_paras:
        eval_train_paras["model_architecture"] = {}

    eval_train_paras["model_architecture"]["include_visualization_attention"] = include_visualization_attention

    # 准备评估函数的参数
    eval_params = {
        'X_train': X_train,
        'X_val': X_val,
        'y_train': y_train,
        'y_val': y_val,
        'physchem_train': physchem_train,
        'physchem_val': physchem_val,
        'encoder_resources': encoder_resources,
        'primary_metric': primary_metric,
        'logger': logger,
        'train_paras': eval_train_paras  # 传递完整的训练参数配置
    }

    # 3. 执行超参数搜索
    if search_algorithm == "random":
        best_params, all_results = random_search(search_space, eval_params, max_trials, max_time, start_time, logger)
    elif search_algorithm == "grid":
        best_params, all_results = grid_search(search_space, eval_params, max_time, start_time, logger)
    elif search_algorithm == "bayesian" and hyperopt_available:
        best_params, all_results = bayesian_search(search_space, eval_params, max_trials, logger)
    else:
        logger.warning(f"未知的搜索算法 '{search_algorithm}'，使用随机搜索")
        best_params, all_results = random_search(search_space, eval_params, max_trials, max_time, start_time, logger)

        # 4. 如果没有找到有效的参数，使用默认值
    if best_params is None:
        logger.warning("没有找到有效的参数组合，使用默认参数")
        # 创建默认参数，确保包含注意力可视化设置
        model_architecture = copy.deepcopy(TrainParas.get("model_architecture", {}))
        model_architecture["include_visualization_attention"] = include_visualization_attention

        best_params = {
            "data_preparation": {
                "balance_method": "auto",
                "balance_ratio": 1.0
            },
            "model_architecture": model_architecture,
            "training": TrainParas.get("training", {})
        }
    else:
        # 确保最佳参数中包含注意力可视化设置
        if "model_architecture" not in best_params:
            best_params["model_architecture"] = {}

            # 如果最佳参数中没有指定注意力可视化，使用顶层配置
        if "include_visualization_attention" not in best_params["model_architecture"]:
            best_params["model_architecture"]["include_visualization_attention"] = include_visualization_attention

            # 5. 分析超参数重要性
    hp_importance = analyze_hyperparameter_importance(all_results, primary_metric, hyper_tuning_dir, logger)

    # 6. 可视化超参数优化结果
    visualize_optimization_results(all_results, primary_metric, hyper_tuning_dir, logger)

    # 7. 保存超参数优化结果
    save_optimization_results(best_params, all_results, hp_importance, hyper_tuning_dir, activity, logger)

    logger.info(f"超参数优化完成，最佳参数已保存，总耗时: {time.time() - start_time:.1f}秒")

    return best_params, hp_importance
#--------------------------根据最佳超参数准备数据集用于最终模型训练--------------------------------------
def prepare_balanced_data_with_params(activity_data, data_preparation_params, logger):
    """根据超参数优化确定的最佳数据准备参数，创建平衡的训练数据集"""

    # 获取原始数据
    X_train = activity_data["X_sequence"]
    y_train = activity_data["y"]
    physchem_features = activity_data.get("physchem")

    # 获取初始正负样本统计信息
    pos_count_original = np.sum(y_train == 1)
    neg_count_original = np.sum(y_train == 0)
    total_original = len(y_train)

    # 获取数据平衡参数，使用默认值填充缺失参数
    balance_method = data_preparation_params.get("balance_method", "auto")
    balance_ratio = data_preparation_params.get("balance_ratio", 1.0)

    logger.info(f"使用数据平衡方法: {balance_method}, 平衡比例: {balance_ratio}")
    logger.info(f"原始数据: 总样本数={total_original}, 正样本={pos_count_original}, 负样本={neg_count_original}, "
                f"正负比例=1:{neg_count_original / pos_count_original if pos_count_original > 0 else 'inf':.2f}")

    # 准备用于重采样的索引数组
    indices = np.arange(len(X_train))
    X_resampling = indices.reshape(-1, 1)  # 将索引转为二维数组，用于重采样

    # 计算平衡策略 - 修改这部分，与balance_training_data保持一致
    if balance_method == "undersample":
        # 欠采样时，负样本数不能超过原始负样本数
        target_neg = min(int(pos_count_original * balance_ratio), neg_count_original)
        target_pos = pos_count_original  # 保持正样本不变

        sampling_strategy = {0: target_neg, 1: target_pos}
        logger.info(f"根据平衡比例设置目标负样本数: {target_neg}")

    elif balance_method in ["oversample", "smote", "mixed"]:
        # 过采样时，正样本数不能过度膨胀
        target_pos = min(int(neg_count_original / balance_ratio),
                         max(pos_count_original, int(neg_count_original * 0.9)))
        target_neg = neg_count_original  # 保持负样本不变

        # 设置合理上限，避免生成过多样本
        max_pos = neg_count_original * 3  # 不超过负样本的3倍
        if target_pos > max_pos:
            logger.warning(f"过采样目标正样本数({target_pos})过大，限制为{max_pos}个")
            target_pos = max_pos

        sampling_strategy = {0: target_neg, 1: target_pos}
        logger.info(f"根据平衡比例设置目标正样本数: {target_pos}")

    elif balance_method == "auto":
        # 自动模式下根据不平衡程度决定
        sampling_strategy = "auto"
        logger.info("使用自动平衡策略")
    else:
        # 默认使用自动模式
        sampling_strategy = "auto"
        logger.info("未知平衡方法，使用自动平衡策略")

        # 应用平衡方法
    try:
        # 类似balance_training_data的实现...
        if balance_method == "none" or (pos_count_original == 0 or neg_count_original == 0):
            # 如果指定不平衡，或者数据集中只有一种类别，保持原样
            logger.info("保持原始数据不变")
            X_balanced_indices = X_resampling
            y_balanced = y_train
        elif balance_method == "auto":
            # 根据不平衡比例自动选择
            imbalance_ratio = neg_count_original / pos_count_original if pos_count_original > 0 else float('inf')

            if imbalance_ratio <= 3:
                # 基本平衡，不处理
                logger.info("数据基本平衡，不需要平衡处理")
                X_balanced_indices = X_resampling
                y_balanced = y_train
            elif imbalance_ratio <= 10:
                # 中度不平衡，使用过采样
                logger.info("检测到中度不平衡，使用随机过采样")
                sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
            else:
                # 严重不平衡，使用混合策略
                if pos_count_original >= 5:  # SMOTE需要至少5个样本
                    logger.info("检测到严重不平衡，使用SMOTE和Tomek Links混合策略")
                    sampler = SMOTETomek(sampling_strategy=sampling_strategy, random_state=42)
                    X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
                else:
                    logger.info("检测到严重不平衡，但正样本过少，使用随机过采样")
                    sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
                    X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)

        elif balance_method == "undersample":
            # 下采样负样本
            logger.info("使用随机下采样")
            sampler = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
            X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)

        elif balance_method == "oversample":
            # 过采样正样本
            logger.info("使用随机过采样")
            sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
            X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)

        elif balance_method == "smote":
            # SMOTE过采样
            if pos_count_original >= 5:  # SMOTE需要至少5个样本
                logger.info("使用SMOTE过采样")
                sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
            else:
                logger.warning("SMOTE需要至少5个正样本，改用普通过采样")
                sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)

        elif balance_method == "mixed":
            # 混合策略(SMOTE + Tomek Links)
            if pos_count_original >= 5:  # SMOTE需要至少5个样本
                logger.info("使用SMOTE和Tomek Links混合平衡策略")
                sampler = SMOTETomek(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)
            else:
                logger.warning("混合策略需要至少5个正样本，改用普通过采样")
                sampler = RandomOverSampler(sampling_strategy=sampling_strategy, random_state=42)
                X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_train)

        else:
            # 未知方法，使用原始数据
            logger.warning(f"未知的平衡方法: {balance_method}，使用原始数据")
            X_balanced_indices = X_resampling
            y_balanced = y_train

    except Exception as e:
        logger.error(f"数据平衡过程出错: {str(e)}，使用原始数据继续")
        X_balanced_indices = X_resampling
        y_balanced = y_train
    # 获取平衡后的实际序列和索引
    balanced_indices = X_balanced_indices.flatten().astype(int)
    X_balanced = X_train[balanced_indices]

    # 准备理化特性数据(如果有)
    physchem_balanced = None
    if physchem_features is not None:
        physchem_balanced = physchem_features[balanced_indices]

    # 计算平衡后的统计信息
    pos_count_balanced = np.sum(y_balanced == 1)
    neg_count_balanced = np.sum(y_balanced == 0)
    total_balanced = len(y_balanced)

    # 记录平衡结果
    logger.info(f"平衡后数据: 总样本数={total_balanced}, 正样本={pos_count_balanced}, 负样本={neg_count_balanced}, "  
                f"正负比例=1:{neg_count_balanced / pos_count_balanced if pos_count_balanced > 0 else 'inf':.2f}")

    # 返回平衡后的数据
    balanced_data = {
        "X_train": X_balanced,
        "y_train": y_balanced,
        "physchem_train": physchem_balanced,
        "indices": balanced_indices,
        "pos_count": pos_count_balanced,
        "neg_count": neg_count_balanced,
        "original_pos_count": pos_count_original,
        "original_neg_count": neg_count_original,
        "balance_method": balance_method,
        "balance_ratio": balance_ratio
    }

    return balanced_data,pos_count_balanced,neg_count_balanced

def prepare_balanced_data_with_params_test(activity_data, data_preparation_params, logger):
    """根据超参数优化确定的最佳数据准备参数，创建平衡的训练数据集"""

    # 获取原始数据
    X_test = activity_data["X_sequence"]
    y_test = activity_data["y"]
    physchem_features = activity_data['physchem']

    # 获取初始正负样本统计信息
    pos_count_original = np.sum(y_test == 1)
    neg_count_original = np.sum(y_test == 0)
    total_original = len(y_test)

    # 获取数据平衡参数，使用默认值填充缺失参数
    balance_method = data_preparation_params.get("balance_method", "auto")
    balance_ratio = data_preparation_params.get("balance_ratio", 1.0)

    logger.info(f"使用数据平衡方法: {balance_method}, 平衡比例: {balance_ratio}")
    logger.info(f"原始数据: 总样本数={total_original}, 正样本={pos_count_original}, 负样本={neg_count_original}, "
                f"正负比例=1:{neg_count_original / pos_count_original if pos_count_original > 0 else 'inf':.2f}")

    # 准备用于重采样的索引数组
    indices = np.arange(len(X_test))
    X_resampling = indices.reshape(-1, 1)  # 将索引转为二维数组，用于重采样

    # 计算平衡策略 - 使用欠采样来平衡正样本与阴性样本

    # 欠采样时，负样本数不能超过原始负样本数
    # target_neg = min(int(pos_count_original * balance_ratio), neg_count_original)
    if pos_count_original<=neg_count_original:#选择与少数类一致的数量作为目标列。
        target_pos=pos_count_original
    else:
        target_pos=neg_count_original

    sampling_strategy = {0: target_pos, 1: target_pos}
    logger.info(f"根据平衡比例设置目标负样本数: {target_pos}")
    sampler = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=42)
    X_balanced_indices, y_balanced = sampler.fit_resample(X_resampling, y_test)

    # 获取平衡后的实际序列和索引
    balanced_indices = X_balanced_indices.flatten().astype(int)
    X_balanced = X_test[balanced_indices]

    # 准备理化特性数据(如果有)
    physchem_balanced = None
    if physchem_features is not None:
        physchem_balanced = physchem_features[balanced_indices]

    # 计算平衡后的统计信息
    pos_count_balanced = np.sum(y_balanced == 1)
    neg_count_balanced = np.sum(y_balanced == 0)
    total_balanced = len(y_balanced)

    logger.info(
        f"平衡后测试数据: 总样本数={total_balanced}, 阳性样本={pos_count_balanced}, 阴性样本={neg_count_balanced}, "
        f"阳性:阴性比例=1:{neg_count_balanced / pos_count_balanced:.2f}")

    # 返回平衡后的测试数据
    balanced_test_data = {
        "X_test": X_balanced,
        "y_test": y_balanced,
        "physchem_test": physchem_balanced,
        "indices": balanced_indices,
        "pos_count": pos_count_balanced,
        "neg_count": neg_count_balanced,
        "original_pos_count": pos_count_original,
        "original_neg_count": neg_count_original,
        "balance_method": "undersample",
        "balance_ratio": 1.0
    }

    return balanced_test_data,pos_count_balanced,neg_count_balanced


#-------------------------- 最终模型的训练与集成--------------------------------------
def create_ensemble_model(fold_models,
                          ensemble_method,
                          X_train,
                          physchem_train,
                          encoder_resources,
                          models_dir,
                          activity,
                          logger,
                          fold_metrics=None,
                          primary_metric=None):
    """
    ensemble_method : 'average' | 'vote'
    若 fold_metrics & primary_metric 给出，则用最优折的注意力张量挂到第二输出。
    """
    logger.info(f"创建 {ensemble_method} 集成模型…")
    if not fold_models:
        logger.error("无可用模型进行集成")
        return None

    # ---------- 1. 代表折选择（用于可视化） ----------
    if fold_metrics and primary_metric:
        best_fold = max(fold_metrics,
                        key=lambda k: fold_metrics[k][primary_metric])
    else:
        best_fold = list(fold_models.keys())[0]
    logger.info(f"代表折用于注意力可视化: fold {best_fold}")

    rep_model_src = fold_models[best_fold]
    first_model   = rep_model_src                   # 仅用于确定输入形状

    has_physchem = X_train is not None and physchem_train is not None
    # ---------- 2. 输入层 ----------
    if has_physchem:
        seq_input = tf.keras.layers.Input(
            first_model.inputs[0].shape[1:],
            name=f"ensemble_seq_input"  # 唯一名称
        )
        physchem_input = tf.keras.layers.Input(
            first_model.inputs[1].shape[1:],
            name=f"ensemble_physchem_input"  # 唯一名称
        )
        inputs = [seq_input, physchem_input]
    else:
        seq_input = tf.keras.layers.Input(
            first_model.inputs[0].shape[1:],
            name=f"ensemble_seq_input"  # 唯一名称
        )
        inputs = [seq_input]

        # ---------- 3. 子模型预测（概率） ----------
    prob_preds = []
    for fold_name, model in fold_models.items():
        clone = tf.keras.models.clone_model(model)
        clone.set_weights(model.get_weights())
        # === 新增：为克隆的模型本身赋予唯一名称 ===
        clone._name = f"clone_{fold_name}_{model.name}"  # 例如: clone_fold1_peptide_model_with_viz
        prob_preds.append(clone(inputs)[0] if isinstance(clone(inputs), (list, tuple)) else clone(inputs))

    if ensemble_method.lower() == "average":
        ensemble_prob = (tf.keras.layers.Average(name="ensemble_avg")(prob_preds)
                         if len(prob_preds) > 1 else prob_preds[0])
    elif ensemble_method.lower() == "vote":
        ensemble_prob = (tf.keras.layers.Average(name="ensemble_vote")(prob_preds)
                         if len(prob_preds) > 1 else prob_preds[0])
    else:
        logger.warning(f"未知集成方法 {ensemble_method}，返回首模型")
        return first_model

    prob_output = tf.keras.layers.Lambda(identity_layer, name='prob')(ensemble_prob)
    # ---------- 4. 代表折注意力 ----------
    rep_clone = tf.keras.models.clone_model(rep_model_src)
    rep_clone.set_weights(rep_model_src.get_weights())
    rep_out = rep_clone(inputs)
    rep_attn  = None
    if isinstance(rep_out, (list, tuple)) and len(rep_out) > 1:
        rep_attn = tf.stop_gradient(rep_out[1])          # 仅可视化，无梯度
        attn_output = tf.keras.layers.Lambda(identity_layer, name='attn')(rep_attn)
        outputs = [prob_output, attn_output]
        losses  = {'prob': 'binary_crossentropy'}
        metrics = {'prob': ['accuracy',
                            tf.keras.metrics.AUC(name='auc'),
                            tf.keras.metrics.Recall(name='recall'),
                            tf.keras.metrics.Precision(name='precision')]}
    else:
        outputs = prob_output
        losses  = 'binary_crossentropy'
        metrics = ['accuracy',
                   tf.keras.metrics.AUC(name='auc'),
                   tf.keras.metrics.Recall(name='recall'),
                   tf.keras.metrics.Precision(name='precision')]

    # ---------- 5. 构建 & 编译 ----------
    ensemble_model = tf.keras.models.Model(inputs=inputs,
                                           outputs=outputs,
                                           name=f"{ensemble_method}_ensemble_with_attn")
    ensemble_model.compile(optimizer='adam', loss=losses, metrics=metrics)
    # # 步骤 2：构建集成模型后恢复原层名
    # for layer in ensemble_model.layers:
    #     if layer.name.startswith("temp_"):
    #         layer._name = "_".join(layer.name.split("_")[2:])  # 移除 temp_fold1_
    #     elif layer.name.startswith("best_temp_"):
    #         layer._name = f"best_{'_'.join(layer.name.split('_')[2:])}"  # 改为 best_...
    # # 验证层名唯一性
    # layer_names = [layer.name for layer in ensemble_model.layers]
    # if len(layer_names) != len(set(layer_names)):
    #     duplicate_names = [name for name in layer_names if layer_names.count(name) > 1]
    #     raise ValueError(f"层名重复: {duplicate_names}")
    logger.info(f"{ensemble_method.capitalize()} 集成模型完成（含注意力输出: {rep_attn is not None}）")
    return ensemble_model


# --------------------------------------------------------------------------- #
#  Stacking 集成                                                               #
# --------------------------------------------------------------------------- #
def create_stacking_ensemble(fold_models,
                             fold_val_preds,
                             fold_val_true,
                             X_train,
                             y_train,
                             physchem_train,
                             encoder_resources,
                             models_dir,
                             activity,
                             logger,
                             fold_metrics=None,
                             primary_metric=None):
    """
    构建 stacking+逻辑回归元模型；将“最优折”的注意力输出附加到最终模型。
    返回 (stacking_model, best_threshold)
    """
    logger.info("创建 Stacking 集成模型…")

    # ---------- 1. 训练 sklearn 元模型 ----------
    meta_X = np.column_stack([fold_val_preds[f] for f in sorted(fold_val_preds)])
    meta_y = np.concatenate([fold_val_true[f] for f in sorted(fold_val_true)])

    meta_clf = LogisticRegression(C=1.0, solver='liblinear')
    meta_clf.fit(meta_X, meta_y)

    meta_prob = meta_clf.predict_proba(meta_X)[:, 1]
    p, r, th = precision_recall_curve(meta_y, meta_prob)
    f1 = 2 * p * r / (p + r + 1e-7)
    idx = np.argmax(f1)
    best_thr = th[idx] if idx < len(th) else 0.5

    # ---------- 2. 输入层 ----------
    first_model = list(fold_models.values())[0]
    has_physchem = X_train is not None and physchem_train is not None
    if has_physchem:
        seq_input      = tf.keras.layers.Input(first_model.inputs[0].shape[1:], name="sequence_input")
        physchem_input = tf.keras.layers.Input(first_model.inputs[1].shape[1:], name="physchem_input")
        inputs         = [seq_input, physchem_input]
    else:
        seq_input = tf.keras.layers.Input(first_model.inputs[0].shape[1:], name="sequence_input")
        inputs    = [seq_input]

    # ---------- 3. 基础模型概率 ----------
    base_probs = []
    for m in fold_models.values():
        c = tf.keras.models.clone_model(m); c.set_weights(m.get_weights())
        o = c(inputs); o = o[0] if isinstance(o, (list, tuple)) else o
        base_probs.append(o)
    concat_prob = (tf.keras.layers.Concatenate(axis=1)(base_probs)
                   if len(base_probs) > 1 else
                   tf.keras.layers.Reshape((1,))(base_probs[0]))

    # ---------- 4. 元模型层 ----------
    w = meta_clf.coef_[0].reshape(-1, 1)
    b = meta_clf.intercept_[0]
    ensemble_prob = tf.keras.layers.Dense(
        1, activation='sigmoid', trainable=False,
        kernel_initializer=tf.keras.initializers.Constant(w),
        bias_initializer=tf.keras.initializers.Constant(b),
        name='meta_dense')(concat_prob)

    prob_output = tf.keras.layers.Lambda(identity_layer, name='prob')(ensemble_prob)
    # ---------- 5. 代表折注意力 ----------
    if fold_metrics and primary_metric:
        best_fold = max(fold_metrics,key=lambda k: fold_metrics[k][primary_metric])
    else:
        best_fold = list(fold_models.keys())[0]
    logger.info(f"代表折用于注意力可视化: fold {best_fold}")

    rep_model_src = fold_models[best_fold]
    rep_clone = tf.keras.models.clone_model(rep_model_src)
    rep_clone.set_weights(rep_model_src.get_weights())
    rep_out = rep_clone(inputs)
    rep_attn = None
    if isinstance(rep_out, (list, tuple)) and len(rep_out) > 1:
        rep_attn = tf.stop_gradient(rep_out[1])
        attn_output = tf.keras.layers.Lambda(identity_layer, name='attn')(rep_attn)
        outputs = [prob_output, attn_output]
        losses  = {'prob': 'binary_crossentropy'}
        metrics = {'prob': ['accuracy',
                            tf.keras.metrics.AUC(name='auc'),
                            tf.keras.metrics.Recall(name='recall'),
                            tf.keras.metrics.Precision(name='precision')]}
    else:
        outputs = prob_output
        losses  = 'binary_crossentropy'
        metrics = ['accuracy',
                   tf.keras.metrics.AUC(name='auc'),
                   tf.keras.metrics.Recall(name='recall'),
                   tf.keras.metrics.Precision(name='precision')]

    # ---------- 6. 构建 & 编译 ----------
    stacking_model = tf.keras.models.Model(inputs=inputs,
                                           outputs=outputs,
                                           name="stacking_ensemble_with_attn")
    stacking_model.compile(optimizer='adam', loss=losses, metrics=metrics)

    # ---------- 7. 保存 sklearn 元模型 ----------
    meta_path = os.path.join(models_dir, f"{activity}_meta_model.pkl")
    with open(meta_path, 'wb') as f:
        pickle.dump(meta_clf, f)

    logger.info(f"Stacking 集成完成（最佳阈值 {best_thr:.4f}，含注意力输出: {rep_attn is not None}）")
    return stacking_model, best_thr




def encode_sequences(sequences, max_len, token_to_index, encoder_resources):
    """
    将氨基酸序列编码为数字向量表示
    参数:
        sequences: 氨基酸序列列表
        max_len: 最大序列长度
        token_to_index: 氨基酸字符到索引的映射字典
        encoder_resources: 编码资源字典，包含其他编码相关参数
    返回:
        encoded_sequences: 编码后的序列数组
    """
    # 获取填充方式
    pad_truncate = encoder_resources.get("pad_truncate", "post")
    # 初始化编码序列数组
    encoded_sequences = np.zeros((len(sequences), max_len), dtype=np.int32)
    # 对每个序列进行编码
    for i, seq in enumerate(sequences):
        seq = seq.upper()  # 转为大写
        # 编码序列，未知字符用1表示（0通常保留用于填充）
        encoded_seq = [token_to_index.get(aa, 1) for aa in seq]
        # 根据最大长度截断或填充
        if len(encoded_seq) > max_len:
            # 截断
            if pad_truncate == "pre":
                encoded_seq = encoded_seq[-max_len:]
            else:
                encoded_seq = encoded_seq[:max_len]
                # 填充
        if len(encoded_seq) < max_len:
            if pad_truncate == "pre":
                # 前置填充
                encoded_sequences[i, -len(encoded_seq):] = encoded_seq
            else:
                # 后置填充
                encoded_sequences[i, :len(encoded_seq)] = encoded_seq
        else:
            encoded_sequences[i] = encoded_seq
    return encoded_sequences


def extract_attention_weights(model,
                              X_sample,
                              physchem_sample=None,
                              encoder_resources=None,
                              logger=None,
                              max_samples=5):
    """
    基于 *新模型结构* 提取自注意力权重：
    - 若模型输出为 [y_pred, attention_scores]，直接使用第二个张量
    - 若模型只输出 y_pred（模型未启用 Transformer），返回空占位

    参数
    ----
    model : tf.keras.Model
        已训练好的模型
    X_sample : list[str] | np.ndarray
        原始肽序列 或 已编码序列
    physchem_sample : np.ndarray | None
        理化特性样本，若模型未使用可为 None
    encoder_resources : dict | None
        包含 max_len, token_to_index 等信息的字典
    logger : logging.Logger | None
        日志记录器；若为空，用 print 代替
    max_samples : int
        最多处理多少条样本（避免一次性可视化过多）

    Returns
    -------
    dict
        {
          "sequences":              原始序列(前 max_samples 条),
          "encoded_sequences":      编码后的序列,
          "raw_weights":            process_attention_weights 的输出列表
                                    ( 若无 attention_scores，则为 None ),
          "full_matrices":          同上,
          "position_importance":    同上
        }
    """
    # ---------- 日志 ----------
    if logger is None:                        # 简易 logger
        class _L:
            info = warning = error = print
        logger = _L()

    # ---------- 限制样本数 ----------
    X_sample = X_sample[:max_samples]
    if physchem_sample is not None:
        physchem_sample = physchem_sample[:max_samples]

    # ---------- 编码 / 还原原始序列 ----------
    if encoder_resources and not isinstance(X_sample[0][0], (int, np.integer)):
        max_len = encoder_resources.get("max_len", 100)
        token_to_index = encoder_resources.get("token_to_index", {})
        X_encoded = encode_sequences(X_sample, max_len, token_to_index, encoder_resources)
        original_sequences = X_sample
    else:                                    # 已经是 int 编码
        X_encoded = X_sample
        if encoder_resources:
            original_sequences = [decode_sequence(seq, encoder_resources) for seq in X_encoded]
        else:
            original_sequences = ["Unknown"]*len(X_encoded)

    # ---------- 构造输入 ----------
    inputs = [np.asarray(X_encoded)]
    if physchem_sample is not None:
        inputs.append(np.asarray(physchem_sample))

    # ---------- 直接从模型输出获取注意力 ----------
    preds = model.predict(inputs, verbose=0)
    attention_available = False
    if isinstance(preds, (list, tuple)) and len(preds) > 1 and preds[1] is not None:
        attention_scores_batch = preds[1]
        attention_available = True
        logger.info(f"直接取得注意力张量，形状: {attention_scores_batch.shape}")
    else:
        logger.warning("模型未输出 attention_scores (可能未启用 Transformer)")

    # ---------- 按样本处理 ----------
    all_attention_data = []
    for idx in range(len(X_encoded)):
        if attention_available:
            raw = attention_scores_batch[idx]          # shape (heads?, seq, seq) / (seq, seq)
            processed = process_attention_weights(raw, logger)
        else:
            processed = {"full_matrix": None, "position_importance": None}
        all_attention_data.append(processed)

    # ---------- 统一返回 ----------
    return {
        "sequences": original_sequences,
        "encoded_sequences": list(X_encoded),
        "raw_weights": all_attention_data,
        "full_matrices": [d["full_matrix"] for d in all_attention_data],
        "position_importance": [d["position_importance"] for d in all_attention_data]
    }

def advanced_row_importance(attention_matrix):
    """
    综合多种指标的关注他人度计算
    """
    # 1. 非对角线权重和
    non_diagonal_sum = attention_matrix.copy()
    np.fill_diagonal(non_diagonal_sum, 0)
    row_sums = non_diagonal_sum.sum(axis=1)
    # 2. 非零权重数量
    non_zero_count = np.count_nonzero(non_diagonal_sum, axis=1)
    # 3. 最大非对角线权重
    max_weights = np.max(non_diagonal_sum, axis=1)
    # 综合指标（可调整权重）
    row_imp = (
            0.4 * row_sums / (row_sums.max() + 1e-10) +
            0.3 * non_zero_count / non_zero_count.max() +
            0.3 * max_weights / (max_weights.max() + 1e-10)
    )

    return row_imp


def process_attention_weights(weights, logger=None):
    """
    将注意力权重标准化为二维矩阵并计算各位置重要性。

    支持输入格式
    -----------------
    1. ndarray, shape = (seq, seq)                —— 单头
    2. ndarray, shape = (heads, seq, seq)         —— 多头
    3. list[np.ndarray(seq, seq)]                 —— 旧式多头列表

    返回字段
    -------
    {
      "full_matrix"       : (seq, seq) ndarray
      "position_importance": (seq,)  ndarray  —— 列和 & 行和平均值，已归一化
      "column_importance" : (seq,)  ndarray  —— 被关注度
      "row_importance"    : (seq,)  ndarray  —— 关注他人度
      "self_attention"    : (seq,)  ndarray  —— 对角线
    }
    """

    # ===== 关键修复：强制所有中间数组可写 =====
    def make_writable(arr):
        """确保数组可写（防止只读视图）"""
        arr_copy = np.copy(arr)
        arr_copy.setflags(write=True)
        return arr_copy
        # ---------- logger ----------
    if logger is None:
        class _L:
            info = warning = error = print
        logger = _L()

    # ---------- 将任意格式转换为 (seq, seq) ----------
    # 新增：强制转换为可写数组
    if isinstance(weights, np.ndarray) and not weights.flags.writeable:
        weights = np.copy(weights)  # 创建可写副本
    if isinstance(weights, np.ndarray):
        if weights.ndim == 3:                      # (heads, seq, seq)
            logger.info(f"检测到多头 ndarray，头数: {weights.shape[0]}")
            attention_matrix = weights.mean(axis=0)
        elif weights.ndim == 2:                    # (seq, seq)
            attention_matrix = weights
        else:
            raise ValueError(f"不支持的 ndarray 维度: {weights.shape}")
    elif isinstance(weights, list):
        if all(isinstance(w, np.ndarray) and w.ndim == 2 for w in weights):
            logger.info(f"检测到 list 多头，头数: {len(weights)}")
            attention_matrix = np.mean(weights, axis=0)
        else:
            raise ValueError("list 格式异常，元素应为 (seq, seq) ndarray")
    else:
        raise TypeError("weights 必须为 ndarray 或 list[np.ndarray]")

    # 新增：确保 attention_matrix 可写
    attention_matrix = np.asarray(attention_matrix).copy()
    attention_matrix.setflags(write=True)
        # ---------- 确保为二维方阵 ----------
    if attention_matrix.ndim != 2 or attention_matrix.shape[0] != attention_matrix.shape[1]:
        raise ValueError(f"注意力矩阵形状非法: {attention_matrix.shape}")

    seq_len = attention_matrix.shape[0]
    full_matrix = attention_matrix.copy()
        # ---------- 计算位置重要性 ----------
    # 计算后立即复制并设置可写
    col_imp = make_writable(attention_matrix.sum(axis=0))  # 原第51行
    # row_imp = make_writable(attention_matrix.sum(axis=1))  # 原第52行
    row_imp=advanced_row_importance(attention_matrix) #综合多种指标的关注他人度计算
    self_att = make_writable(np.diag(attention_matrix))  # 原第53行（错误发生行）

    # 归一化时再次确保可写
    position_importance = make_writable((col_imp + row_imp) / 2.0)

    # 修复原第55-63行（归一化操作）
    if position_importance.sum() > 0:
        position_importance = make_writable(position_importance / position_importance.sum())
    if col_imp.sum() > 0:
        col_imp = make_writable(col_imp / col_imp.sum())
    if row_imp.sum() > 0:
        row_imp = make_writable(row_imp / row_imp.sum())
    if self_att.sum() > 0:
        self_att = make_writable(self_att / self_att.sum())  # 原第63行错误行修复

    logger.info(f"已计算位置重要性，序列长度: {seq_len}")

    return {
        "full_matrix":        full_matrix,
        "position_importance": position_importance,
        "column_importance":   col_imp,
        "row_importance":      row_imp,
        "self_attention":      self_att
    }

def decode_sequence(encoded_seq, encoder_resources):
    """
    将编码后的序列解码为原始序列

    参数:
        encoded_seq: 编码后的序列
        encoder_resources: 编码资源

    返回:
        原始序列
    """
    # 获取索引到标记的映射
    index_to_token = encoder_resources.get("index_to_token")
    if not index_to_token and "token_to_index" in encoder_resources:
        # 如果没有提供反向索引，从token_to_index构建
        index_to_token = {idx: token for token, idx in encoder_resources["token_to_index"].items()}

        # 解码序列，忽略填充符（0）
    decoded_seq = ''.join([index_to_token.get(idx, '') for idx in encoded_seq if idx > 0])
    return decoded_seq


def create_optimizer_with_clip(optimizer_name, learning_rate, clip_norm=None, logger=None):
    """
    创建带有梯度裁剪功能的优化器，简化版本

    参数:
        optimizer_name: 优化器名称
        learning_rate: 学习率
        clip_norm: 梯度裁剪范数，None表示不裁剪
        logger: 日志记录器

    返回:
        配置好的优化器
    """
    # 基本优化器配置
    optimizer_config = {'learning_rate': learning_rate}

    # 如果指定了裁剪范数，直接添加到配置中
    if clip_norm is not None and clip_norm > 0:
        optimizer_config['clipnorm'] = clip_norm

        # 创建优化器
    try:
        if optimizer_name.lower() == 'adam':
            optimizer = tf.keras.optimizers.Adam(**optimizer_config)
        elif optimizer_name.lower() == 'adamw':
            # 尝试使用标准优化器，如果不可用则回退
            try:
                optimizer = tf.keras.optimizers.AdamW(**optimizer_config)
            except (AttributeError, ImportError):
                try:
                    optimizer = tf.keras.optimizers.experimental.AdamW(**optimizer_config)
                except (AttributeError, ImportError):
                    if logger:
                        logger.warning("AdamW不可用，使用Adam替代")
                    optimizer = tf.keras.optimizers.Adam(**optimizer_config)
        elif optimizer_name.lower() == 'sgd':
            optimizer_config['momentum'] = 0.9
            optimizer = tf.keras.optimizers.SGD(**optimizer_config)
        elif optimizer_name.lower() == 'rmsprop':
            optimizer = tf.keras.optimizers.RMSprop(**optimizer_config)
        elif optimizer_name.lower() == 'radam':
            try:
                import tensorflow_addons as tfa
                optimizer = tfa.optimizers.RectifiedAdam(**optimizer_config)
            except ImportError:
                if logger:
                    logger.warning("tensorflow_addons未安装，无法使用RectifiedAdam，改用Adam")
                optimizer = tf.keras.optimizers.Adam(**optimizer_config)
        else:
            if logger:
                logger.warning(f"未知的优化器类型 {optimizer_name}，使用Adam")
            optimizer = tf.keras.optimizers.Adam(**optimizer_config)

            # 日志记录
        if logger:
            logger.info(f"已创建优化器: {optimizer_name}, 类型: {type(optimizer).__name__}")

        return optimizer
    except Exception as e:
        if logger:
            logger.error(f"创建优化器出错: {str(e)}，使用默认Adam")
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)


def train_with_cross_validation(activity_data, activity, encoder_resources,
                                best_params, final_model_config, models_dir, logger, train_paras=None):
    """
    使用交叉验证训练活性预测模型，兼容顶层参数配置

    参数:
        activity_data: 活性数据集，需在交叉验证折后再进行平衡，且验证数据集不应该平衡。 平衡后的训练数据字典，包含X_train, y_train, physchem_train等
        activity: 活性名称
        encoder_resources: 序列编码资源
        best_params: 最佳超参数
        final_model_config: 最终模型训练配置
        models_dir: 模型保存目录
        logger: 日志记录器
        train_paras: 顶层训练参数配置

    返回:
        model: 最终集成模型
        threshold: 最佳决策阈值
        metrics: 交叉验证性能指标
        attention_weights: 注意力权重(如果有)
    """
    # ===== 1. 初始化设置 =====
    # 设置目录和参数配置
    figures_dir = setup_directories(models_dir, activity, logger)
    params = setup_configuration(train_paras, final_model_config, best_params)

    # 提取关键配置
    primary_metric = params["primary_metric"]
    threshold_metric = params["threshold_metric"]
    all_metrics = params["all_metrics"]
    n_splits = params["cv_config"]["n_splits"]
    stratified = params["cv_config"]["stratified"]
    ensemble_method = params["cv_config"]["ensemble_method"]
    save_all_folds = params["cv_config"]["save_all_folds"]
    training_config = params["train_config"]["training_config"]
    mode = params["train_config"]['training_config']['early_stopping']['mode']

    # 提取训练数据
    X_train = activity_data["X_sequence"]
    y_train = activity_data["y"]
    physchem_train = activity_data['physchem']

    # 获取编码器资源
    max_len = encoder_resources.get("max_len", 100)
    token_to_index = encoder_resources.get("token_to_index", {})

    # ===== 2. 准备交叉验证 =====
    # 创建交叉验证分割器
    split_generator = create_cross_validator(X_train, y_train, n_splits, stratified, logger)

    # 准备存储每折模型的预测和性能
    fold_models = {}
    fold_thresholds = {}
    fold_val_preds = {}
    fold_val_true = {}
    fold_metrics = {}
    fold_attention_weights = {}
    fold_histories = {}

    # ===== 3. 执行交叉验证训练 =====
    for fold, (train_idx, val_idx) in enumerate(split_generator, 1):
        fold_start_time = time.time()
        logger.info(f"训练第{fold}/{n_splits}折...")
        # 设置随机种子
        set_random_seeds(42 + fold)
        # 划分数据
        X_fold_train_raw, X_fold_val_raw, y_fold_train_raw, y_fold_val_raw, physchem_fold_train_raw, physchem_fold_val_raw = \
            split_fold_data(X_train, y_train, physchem_train, train_idx, val_idx)
        # 对划分后的训练数据集进行数据平衡
        fold_train_data={
            "X_sequence": X_fold_train_raw,  # 原始序列
            "y": y_fold_train_raw,  # 原始标签
            "physchem": physchem_fold_train_raw,  # 理化特性
        }
        balanced_data_train,pos_count_train_balanced,neg_count_train_balanced= prepare_balanced_data_with_params(
            fold_train_data, best_params.get("data_preparation", {}), logger
        )
        X_fold_train=balanced_data_train["X_train"]
        y_fold_train=balanced_data_train["y_train"]
        physchem_fold_train=balanced_data_train["physchem_train"]

        # 对划分后的验证数据集进行数据平衡
        fold_val_data = {
            "X_sequence": X_fold_val_raw,  # 原始序列
            "y": y_fold_val_raw,  # 原始标签
            "physchem": physchem_fold_val_raw,  # 理化特性
        }
        balanced_data_val, pos_count_val_balanced, neg_count_val_balanced = prepare_balanced_data_with_params_test(
            fold_val_data, best_params.get("data_preparation", {}), logger
        )
        X_fold_val = balanced_data_val["X_test"]
        y_fold_val = balanced_data_val["y_test"]
        physchem_fold_val = balanced_data_val["physchem_test"]

        # 编码序列
        X_fold_train_encoded = encode_sequences(X_fold_train, max_len, token_to_index, encoder_resources)
        X_fold_val_encoded = encode_sequences(X_fold_val, max_len, token_to_index, encoder_resources)

        # 构建和编译模型
        fold_model = build_and_compile_model(
            X_fold_train_encoded, physchem_fold_train,
            max_len, token_to_index,
            params["train_config"]["model_params"],
            params["train_config"]["train_params"],
            training_config, all_metrics, logger,train_paras)

        # 配置回调函数
        callbacks,monitor = setup_training_callbacks(
            params, fold, activity, models_dir, X_fold_train,
            save_all_folds, logger)


        # 准备输入数据
        train_inputs, val_inputs = prepare_model_inputs(
            X_fold_train_encoded, X_fold_val_encoded,
            physchem_fold_train, physchem_fold_val)

        # 配置训练参数
        batch_size = params["train_config"]["train_params"].get(
            "batch_size", training_config.get("batch_size", 32))
        epochs = params["train_config"]["epochs"]
        es_patience = params["train_config"]["patience"]

        # 启用混合精度(如果配置)
        # setup_mixed_precision(training_config, logger)

        # 训练模型
        try:
            # 尝试使用优化的Dataset API
            history = train_with_dataset_api(
                fold_model, train_inputs, y_fold_train,
                val_inputs, y_fold_val, batch_size, epochs,
                callbacks, logger)
        except Exception as e:
            # 回退到标准fit方法
            logger.warning(f"使用Dataset API训练失败: {str(e)}，回退到标准fit方法")
            history = train_with_standard_fit(
                fold_model, train_inputs, y_fold_train,
                val_inputs, y_fold_val, batch_size, epochs,
                callbacks)

        fold_histories[fold] = history

        # 评估模型
        fold_val_pred = evaluate_model(fold_model, val_inputs)
        fold_val_preds[fold] = fold_val_pred
        fold_val_true[fold] = y_fold_val

        # 计算最佳阈值
        best_threshold = find_optimal_threshold(
            y_fold_val, fold_val_pred, threshold_metric, logger)
        fold_thresholds[fold] = best_threshold

        # 计算性能指标
        fold_metrics[fold] = calculate_fold_metrics(
            y_fold_val, fold_val_pred, best_threshold,
            all_metrics, history, primary_metric,monitor, mode,logger)

        # 提取注意力权重

        fold_attention_weights[fold] = extract_attention_weights_for_fold(
            fold_model, X_fold_val, physchem_fold_val, encoder_resources, logger)

            # 生成可视化
        if params["vis_config"]["save_plots"]:
            generate_fold_visualizations(
                fold, activity, figures_dir, fold_metrics,
                fold_val_true, fold_val_preds, fold_attention_weights,
                fold_histories, params, encoder_resources, logger)

            # 保存模型
        fold_models[fold] = fold_model

        # 记录训练时间
        fold_end_time = time.time()
        logger.info(f"第{fold}折训练完成，耗时: {(fold_end_time - fold_start_time) / 60:.2f}分钟")

        # ===== 4. 整合交叉验证结果 =====
    metrics_dict = aggregate_cv_metrics(fold_metrics, all_metrics, logger)

    # ===== 5. 创建最终集成模型 =====
    final_model, final_threshold = create_final_model(
        fold_models, fold_metrics, fold_val_preds, fold_val_true,
        ensemble_method, primary_metric, X_train, physchem_train,
        encoder_resources, models_dir, activity, logger,y_train)

    # ===== 6. 保存最终模型和元数据 =====：迁移至顶层函数进行保存
    # save_final_model_and_metadata(
    #     final_model, final_threshold, activity, models_dir,
    #     metrics_dict, fold_metrics, best_params,
    #     params["train_config"]["train_params"], ensemble_method, logger)

    # ===== 7. 生成整体可视化 =====
    if params["vis_config"]["save_plots"]:
        generate_summary_visualizations(
            activity, figures_dir, fold_metrics, fold_val_true, fold_val_preds,
            y_train, fold_histories, metrics_dict, params, logger)

        # ===== 8. 提取最终模型的注意力权重 =====
    attention_weights = extract_final_model_attention(
        final_model, X_train, physchem_train, encoder_resources,
        figures_dir, params, activity, logger)

    # ===== 9. 记录完成信息 =====
    logger.info(f"{activity}活性交叉验证训练完成")
    logger.info(f"最终模型阈值: {final_threshold:.4f}")
    logger.info(f"交叉验证平均性能: AUC={metrics_dict['auc']:.4f}±{metrics_dict['std_metrics']['auc_std']:.4f}, " +
                f"F1={metrics_dict['f1']:.4f}±{metrics_dict['std_metrics']['f1_std']:.4f}")

    return final_model, final_threshold, metrics_dict, attention_weights


# ===== 子函数实现 =====

def setup_directories(models_dir, activity, logger):
    """设置必要的目录"""
    logger.info(f"启动{activity}活性的交叉验证训练流程...")
    os.makedirs(models_dir, exist_ok=True)

    # 创建图表目录
    figures_dir = os.path.join(models_dir, "figures", activity)
    os.makedirs(figures_dir, exist_ok=True)

    return figures_dir


def setup_configuration(train_paras, final_model_config, best_params):
    """设置并返回所有配置参数"""
    # 如果没有提供全局参数，使用默认配置
    if train_paras is None:
        train_paras = {
            "metrics": {
                "primary": "auc",
                "threshold_metric": "f1",
                "all_metrics": ["accuracy", "precision", "recall", "f1", "auc"]
            },
            "visualization": {
                "save_individual_plots": True,
                "plot_roc_curves": True,
                "plot_precision_recall": True,
                "plot_confusion_matrix": True,
                "plot_training_history": True
            },
            "training": {
                "batch_size": 32,
                "learning_rate": 1e-4,
                "optimizer": "adam",
                "early_stopping": {
                    "monitor": "val_auc",
                    "patience": 10,
                    "restore_best": True,
                    "mode": "max"
                },
                "lr_scheduler": {
                    "type": "reduceonplateau",
                    "factor": 0.2,
                    "patience": 5,
                    "min_lr": 1e-6
                },
                "mixed_precision": False
            }
        }

        # 提取各种配置
    metrics_config = train_paras.get("metrics", {})
    primary_metric = metrics_config.get("primary", "auc")
    threshold_metric = metrics_config.get("threshold_metric", "f1")
    all_metrics = metrics_config.get("all_metrics", ["accuracy", "precision", "recall", "f1", "auc"])

    vis_config = train_paras.get("visualization", {})
    save_plots = vis_config.get("save_individual_plots", True)
    plot_roc = vis_config.get("plot_roc_curves", True)
    plot_pr = vis_config.get("plot_precision_recall", True)
    plot_cm = vis_config.get("plot_confusion_matrix", True)
    plot_history = vis_config.get("plot_training_history", True)
    font_size = train_paras.get("FontSize", 12)

    cv_config = final_model_config.get("cross_validation", {})
    n_splits = cv_config.get("n_splits", 5)
    stratified = cv_config.get("stratified", True)
    save_all_folds = cv_config.get("save_all_folds", False)
    ensemble_method = cv_config.get("ensemble_method", "average")

    epochs = final_model_config.get("epochs", 100)
    patience = final_model_config.get("patience", 20)

    model_params = best_params.get("model_architecture", {})
    train_params = best_params.get("training", {})

    training_config = train_paras.get("training", {})

    return {
        "primary_metric": primary_metric,
        "threshold_metric": threshold_metric,
        "all_metrics": all_metrics,
        "vis_config": {
            "save_plots": save_plots,
            "plot_roc": plot_roc,
            "plot_pr": plot_pr,
            "plot_cm": plot_cm,
            "plot_history": plot_history,
            "font_size": font_size
        },
        "cv_config": {
            "n_splits": n_splits,
            "stratified": stratified,
            "save_all_folds": save_all_folds,
            "ensemble_method": ensemble_method
        },
        "train_config": {
            "epochs": epochs,
            "patience": patience,
            "model_params": model_params,
            "train_params": train_params,
            "training_config": training_config
        }
    }


def create_cross_validator(X_train, y_train, n_splits, stratified, logger):
    """创建适当的交叉验证分割器"""
    if stratified and len(np.unique(y_train)) > 1:
        kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        split_generator = kf.split(X_train, y_train)
        logger.info(f"使用分层{n_splits}折交叉验证")
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        split_generator = kf.split(X_train)
        logger.info(f"使用普通{n_splits}折交叉验证")

    return split_generator


def set_random_seeds(seed):
    """设置随机种子以确保可重复性"""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    random.seed(seed)


def split_fold_data(X_train, y_train, physchem_train, train_idx, val_idx):
    """划分单折的训练集和验证集数据"""
    # 分割序列和标签
    X_fold_train, X_fold_val = X_train[train_idx], X_train[val_idx]
    y_fold_train, y_fold_val = y_train[train_idx], y_train[val_idx]

    # 处理理化特性数据(如果有)
    physchem_fold_train, physchem_fold_val = None, None
    if physchem_train is not None:
        physchem_fold_train = physchem_train[train_idx]
        physchem_fold_val = physchem_train[val_idx]

    return X_fold_train, X_fold_val, y_fold_train, y_fold_val, physchem_fold_train, physchem_fold_val


def create_safe_optimizer(optimizer_name, learning_rate, clip_norm=None, logger=None):
    """创建优化器对象，确保不会返回字符串"""
    optimizer_name = optimizer_name.lower()

    # 创建基础优化器
    if optimizer_name == 'adam':
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name == 'adamw':
        # 在M1/M2 Mac上，优先使用legacy版本
        try:
            if hasattr(tf.keras.optimizers, 'legacy') and hasattr(tf.keras.optimizers.legacy, 'AdamW'):
                optimizer = tf.keras.optimizers.legacy.AdamW(learning_rate=learning_rate)
                if logger:
                    logger.info("使用legacy.AdamW优化器")
            else:
                optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
                if logger:
                    logger.warning("AdamW不可用，使用Adam替代")
        except Exception as e:
            if logger:
                logger.warning(f"创建AdamW失败: {str(e)}，使用Adam")
            optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif optimizer_name == 'sgd':
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    elif optimizer_name == 'rmsprop':
        optimizer = tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    else:
        if logger:
            logger.warning(f"未知优化器: {optimizer_name}，使用Adam")
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

        # 添加梯度裁剪
    if clip_norm is not None and clip_norm > 0:
        optimizer.clipnorm = clip_norm
        if logger:
            logger.info(f"已设置梯度裁剪: clipnorm={clip_norm}")

            # 确认创建的是优化器对象而非字符串
    if isinstance(optimizer, str):
        if logger:
            logger.error(f"优化器仍然是字符串: {optimizer}，强制使用Adam")
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)

    if logger:
        logger.info(f"已创建优化器: {optimizer_name}, 类型: {type(optimizer).__name__}")

    return optimizer
def add_prefix_if_needed(monitor: str, prefix: str) -> str:
    """
    如果传入 monitor 名称里没有前缀，就把 prefix 插进去
    prefix 形如 'output_'   monitor 形如 'val_auc'
    结果: 'val_output_auc'
    """
    if not prefix:
        return monitor

    if monitor.startswith("val_"):
        # val_auc -> val_output_auc
        return "val_" + prefix + monitor[4:]
    else:
        # auc -> output_auc
        return prefix + monitor

def build_and_compile_model(X_fold_train_encoded, physchem_fold_train, max_len, token_to_index,
                            model_params, train_params, training_config, all_metrics, logger,train_paras):
    """构建并编译模型"""
    # 构建模型
    physchem_dim = physchem_fold_train.shape[1] if physchem_fold_train is not None else 0
    fold_model = build_peptide_model(
        max_len=max_len,
        vocab_size=len(token_to_index) + 1,
        physchem_dim=physchem_dim,
        model_params=model_params,
        TrainParas=train_paras
    )

    # 获取优化器参数
    optimizer_name = train_params.get("optimizer", training_config.get("optimizer", "adam"))
    learning_rate = train_params.get("learning_rate", training_config.get("learning_rate", 1e-4))
    clip_norm = training_config.get("clip_gradient_norm", None)

    # 创建安全的优化器
    optimizer = create_safe_optimizer(optimizer_name, learning_rate, clip_norm, logger)

    # 单输出: prefix 设空串
    metric_prefix = fold_model.output_names[0] + "_" if isinstance(fold_model.output, list) else ""
    # 把它塞进 params，后面的回调会用到
    model_params["metric_prefix"] = metric_prefix  # ← 仅放一处即可
    # 配置模型指标
    # ── 2⃣ 选择 loss / metrics 列表 ────────────────
    keras_metrics = ['accuracy']
    if 'auc' in all_metrics:  # all_metrics 由外层决定
        keras_metrics.append(tf.keras.metrics.AUC(name='auc'))
    if 'recall' in all_metrics:
        keras_metrics.append(tf.keras.metrics.Recall(name='recall'))
    if 'precision' in all_metrics:
        keras_metrics.append(tf.keras.metrics.Precision(name='precision'))


    # 编译模型
    fold_model.compile(
        optimizer=optimizer,
        loss=['binary_crossentropy',None],
        loss_weights=[1.0, 0.0],
        metrics=[keras_metrics,None]
    )

    # 编译后检查优化器类型
    if hasattr(fold_model, 'optimizer'):
        optimizer_type = type(fold_model.optimizer).__name__
        logger.info(f"编译后的优化器类型: {optimizer_type}")

        # 如果优化器是字符串，重新编译
        if isinstance(fold_model.optimizer, str):
            logger.error(f"编译后优化器为字符串: {fold_model.optimizer}，重新编译")
            # 强制使用Adam优化器
            fold_model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
                loss=['binary_crossentropy', None],
                loss_weights=[1.0, 0.0],
                metrics=[keras_metrics,None]
            )


    return fold_model


def setup_training_callbacks(params, fold, activity, models_dir, X_fold_train, save_all_folds, logger):
    """配置训练回调函数"""
    callbacks = []

    # 提取参数
    training_config = params["train_config"]["training_config"]
    train_params = params["train_config"]["train_params"]
    epochs = params["train_config"]["epochs"]
    # ← 读取刚才塞进去的前缀
    metric_prefix = params["train_config"]["model_params"].get("metric_prefix", "")
    # 获取早停配置
    primary_metric = params["primary_metric"]
    monitor_raw = training_config.get("early_stopping", {}) \
        .get("monitor", f"val_{primary_metric}")
    monitor = add_prefix_if_needed(monitor_raw, metric_prefix)
    es_patience = training_config.get("early_stopping", {}) \
        .get("patience", params["train_config"]["patience"])
    restore_best = training_config.get("early_stopping", {}) \
        .get("restore_best", True)
    es_mode = training_config.get("early_stopping", {}) \
        .get("mode", "max")
    callbacks.append(
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=es_patience,
            restore_best_weights=restore_best,
            mode=es_mode
        )
    )
    # ─── 学习率调度器 ─────────────────
    lr_cfg = training_config.get("lr_scheduler", {})
    lr_type = lr_cfg.get("type", "reduceonplateau").lower()
    lr_factor = lr_cfg.get("factor", 0.2)
    lr_patience = lr_cfg.get("patience", es_patience // 2)
    min_lr = lr_cfg.get("min_lr", 1e-6)
    learning_rate = train_params.get("learning_rate",
                                     training_config.get("learning_rate", 1e-4))


    # 配置学习率调度器
    if lr_type.lower() == "reduceonplateau":
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=lr_factor,
            patience=lr_patience,
            min_lr=min_lr,
            mode=es_mode
        )
        callbacks.append(reduce_lr)
        logger.info(f"使用ReduceLROnPlateau学习率调度器，monitor={monitor}, factor={lr_factor}")

    elif lr_type.lower() == "cosine":
        # 计算总训练步数
        batch_size = train_params.get("batch_size", training_config.get("batch_size", 32))
        steps_per_epoch = len(X_fold_train) // batch_size + 1
        total_steps = epochs * steps_per_epoch

        # 余弦退火学习率
        cosine_decay = tf.keras.optimizers.schedules.CosineDecayRestarts(
            initial_learning_rate=learning_rate,
            first_decay_steps=total_steps,
            alpha=min_lr / learning_rate  # 最小学习率比例
        )

        # 创建学习率监控回调
        lr_monitor = tf.keras.callbacks.LearningRateScheduler(
            lambda epoch: cosine_decay(epoch * steps_per_epoch)
        )
        callbacks.append(lr_monitor)
        logger.info(f"使用余弦退火学习率调度器，初始学习率={learning_rate}, 最小学习率={min_lr}")

    elif lr_type.lower() == "warmup":
        # 获取预热步数
        warmup_steps = training_config.get("lr_warmup_steps", 1000)
        batch_size = train_params.get("batch_size", training_config.get("batch_size", 32))
        steps_per_epoch = len(X_fold_train) // batch_size + 1
        total_steps = epochs * steps_per_epoch

        # 定义预热+衰减的学习率函数
        def warmup_cosine_decay_fn(epoch, lr):
            step = epoch * steps_per_epoch
            if step < warmup_steps:
                # 线性预热
                return learning_rate * (step / warmup_steps)
            else:
                # 余弦衰减
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
                return learning_rate * (min_lr / learning_rate +
                                        cosine_decay * (1 - min_lr / learning_rate))

        lr_scheduler = tf.keras.callbacks.LearningRateScheduler(warmup_cosine_decay_fn)
        callbacks.append(lr_scheduler)
        logger.info(f"使用预热+余弦衰减学习率调度器，预热步数={warmup_steps}")

        # 模型检查点
    if save_all_folds:
        checkpoint_path = os.path.join(models_dir, f"{activity}_fold{fold}_best.h5")
        model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
            checkpoint_path,
            monitor=monitor,
            save_best_only=True,
            mode=es_mode
        )
        callbacks.append(model_checkpoint)

    return callbacks,monitor


def prepare_model_inputs(X_fold_train_encoded, X_fold_val_encoded, physchem_fold_train, physchem_fold_val):
    """准备模型输入数据"""
    train_inputs = [X_fold_train_encoded]
    val_inputs = [X_fold_val_encoded]

    if physchem_fold_train is not None:
        train_inputs.append(physchem_fold_train)
        val_inputs.append(physchem_fold_val)

    return train_inputs, val_inputs


def setup_mixed_precision(training_config, logger):
    """设置混合精度训练(如果配置)"""
    if training_config.get("mixed_precision", False):
        try:
            # 检测MacOS和特定硬件
            import platform
            is_mac = platform.system() == 'Darwin'

            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            logger.info("已启用混合精度训练(float16)")
        except Exception as e:
            logger.warning(f"启用混合精度训练失败: {str(e)}")


def create_optimized_dataset_fold(inputs, labels, batch_size, is_training=True):
    """创建高性能数据集"""
    # 创建数据集
    dataset = tf.data.Dataset.from_tensor_slices((tuple(inputs), labels))

    # 增加性能优化
    options = tf.data.Options()
    options.experimental_optimization.map_parallelization = True
    options.threading.private_threadpool_size = 4  # 使用4个线程
    options.threading.max_intra_op_parallelism = 1
    dataset = dataset.with_options(options)

    # 如果是训练集，打乱数据
    if is_training:
        buffer_size = min(len(labels), 5000)  # 较小的缓冲区以提高性能
        dataset = dataset.shuffle(buffer_size=buffer_size, seed=42, reshuffle_each_iteration=True)

        # 设置批处理大小并启用性能优化
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def train_with_dataset_api(fold_model, train_inputs, y_fold_train, val_inputs, y_fold_val,
                           batch_size, epochs, callbacks, logger):
    """使用Dataset API训练模型"""
    # 创建训练和验证数据集
    train_dataset = create_optimized_dataset_fold(train_inputs, y_fold_train, batch_size, is_training=True)
    val_dataset = create_optimized_dataset_fold(val_inputs, y_fold_val, batch_size, is_training=False)

    # 检查优化器类型
    if isinstance(fold_model.optimizer, str):
        raise TypeError(f"优化器为字符串: {fold_model.optimizer}，Dataset API可能失败")

        # 使用Dataset API训练
    logger.info("使用Dataset API进行训练")
    history = fold_model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )
    logger.info("Dataset API训练完成")

    return history


def train_with_standard_fit(fold_model, train_inputs, y_fold_train, val_inputs, y_fold_val,
                            batch_size, epochs, callbacks):
    """使用标准fit方法训练模型"""
    # 使用标准fit方法
    history = fold_model.fit(
        train_inputs,
        y_fold_train,
        validation_data=(val_inputs, y_fold_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    return history


def evaluate_model(fold_model, val_inputs):
    """在验证集上评估模型"""
    # 获取模型预测
    fold_val_pred = fold_model.predict(val_inputs, verbose=0)
    if isinstance(fold_val_pred, list):
        return fold_val_pred[0]
    else:
        return fold_val_pred



def find_optimal_threshold(y_fold_val, fold_val_pred, threshold_metric, logger):
    """找到最佳决策阈值"""
    # 根据指定指标优化决策阈值
    if threshold_metric == 'f1':
        precision, recall, thresholds_pr = precision_recall_curve(y_fold_val, fold_val_pred)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-7)
        best_idx = np.argmax(f1_scores)
        best_threshold = thresholds_pr[best_idx] if best_idx < len(thresholds_pr) else 0.5
    else:
        # 使用optimize_threshold函数来优化指定的指标(如果可用)
        try:
            best_threshold = optimize_threshold(y_fold_val, fold_val_pred, threshold_metric)
        except:
            # 如果optimize_threshold函数不可用，使用F1作为后备
            precision, recall, thresholds_pr = precision_recall_curve(y_fold_val, fold_val_pred)
            f1_scores = 2 * precision * recall / (precision + recall + 1e-7)
            best_idx = np.argmax(f1_scores)
            best_threshold = thresholds_pr[best_idx] if best_idx < len(thresholds_pr) else 0.5
            logger.warning(f"无法使用{threshold_metric}优化阈值，回退到F1优化")

    return best_threshold

def find_history_key(hist_dict: dict, target: str) -> str:
    """
    在 history.history 里找一个与 target 等价的 key。
    规则：
      • 完全匹配优先
      • 若 target 形如 'val_auc'，接受任何以 'val_' 开头并且以 'auc' 结尾的 key
      • 若 target 没有 'val_' 前缀，也容忍对方带 or 不带
    如找不到则返回 target（调用方再自行兜底）
    """
    if target in hist_dict:
        return target

    # 构造集合：去掉前缀便于比较
    def strip_val(k): return k[4:] if k.startswith("val_") else k
    tgt_core = strip_val(target)

    for k in hist_dict.keys():
        if strip_val(k) == tgt_core:       # 后缀一致
            if target.startswith("val_") == k.startswith("val_"):
                return k                   # val_/非 val_ 状态也一致
    return target


def calculate_fold_metrics(y_fold_val, fold_val_pred, best_threshold, all_metrics, history, primary_metric, monitor, mode, logger):
    """计算当前折的性能指标"""
    # ---------- (1) 找到 history 里真正的 key ----------
    hist_key = find_history_key(history.history, monitor)

    # ---------- (2) 计算二分类结果 ----------
    y_pred_binary = (fold_val_pred >= best_threshold).astype(int)
    # ---------- (3) 选最佳轮次 ----------
    if hist_key in history.history:
        if mode == 'max':
            best_epoch = np.argmax(history.history[hist_key])
        else:  # mode == 'min'
            best_epoch = np.argmin(history.history[hist_key])
        logger.info(f"最佳轮次: {best_epoch + 1}，{hist_key} = {history.history[hist_key][best_epoch]:.4f}")
    else:
        logger.warning(f"在 history 中找不到指标 {monitor} (已尝试 {hist_key})，使用最后一轮")
        best_epoch = len(next(iter(history.history.values()))) - 1
        best_epoch = max(best_epoch, 0)

    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_fold_val, y_pred_binary).ravel()

    # 计算各项指标
    fold_metric = {
        'accuracy': accuracy_score(y_fold_val, y_pred_binary),
        'precision': precision_score(y_fold_val, y_pred_binary, zero_division=0),
        'recall': recall_score(y_fold_val, y_pred_binary, zero_division=0),
        'f1': f1_score(y_fold_val, y_pred_binary, zero_division=0),
        'auc': roc_auc_score(y_fold_val, fold_val_pred) if len(np.unique(y_fold_val)) > 1 else 0,
        'threshold': best_threshold,
        'best_epoch': best_epoch + 1,
        'confusion_matrix': [[tn, fp], [fn, tp]]
    }

    # 添加其他指标(如果有)
    for metric in all_metrics:
        if metric not in fold_metric and metric == 'specificity':
            fold_metric[metric] = tn / (tn + fp) if (tn + fp) > 0 else 0
        elif metric not in fold_metric and metric == 'balanced_accuracy':
            fold_metric[metric] = balanced_accuracy_score(y_fold_val, y_pred_binary)

            # 记录本折性能
    log_line = f"本折验证性能: "
    log_metrics = []
    for metric in all_metrics:
        if metric in fold_metric:
            log_metrics.append(f"{metric}={fold_metric[metric]:.4f}")
    log_line += ", ".join(log_metrics)
    log_line += f", 阈值={best_threshold:.4f}, 最佳轮次={best_epoch + 1}"
    logger.info(log_line)

    return fold_metric


def extract_attention_weights_for_fold(fold_model, X_fold_val, physchem_fold_val, encoder_resources, logger):
    """提取当前折模型的注意力权重"""

    sample_size = min(3, len(X_fold_val))
    sample_X = X_fold_val[:sample_size]
    sample_physchem = physchem_fold_val[:sample_size] if physchem_fold_val is not None else None

    fold_attention_weights = extract_attention_weights(
        model=fold_model,
        X_sample=sample_X,
        physchem_sample=sample_physchem,
        encoder_resources=encoder_resources,
        logger=logger
    )
    return fold_attention_weights



def generate_fold_visualizations(fold, activity, figures_dir, fold_metrics, fold_val_true,
                                 fold_val_preds, fold_attention_weights, fold_histories, params,
                                 encoder_resources, logger):
    """为当前折生成可视化"""
    # 提取配置
    vis_config = params["vis_config"]
    font_size = vis_config["font_size"]

    # 创建折图表目录
    fold_figures_dir = os.path.join(figures_dir, f"fold_{fold}")
    os.makedirs(fold_figures_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    history = fold_histories[fold]
    primary_metric = params["primary_metric"]

    # 训练历史图
    if vis_config["plot_history"]:
        try:
            plt.figure(figsize=(12, 5))
            plt.rcParams.update({'font.size': font_size})

            # 损失曲线
            plt.subplot(1, 2, 1)
            plt.plot(history.history['loss'], label='Training Loss')
            plt.plot(history.history['val_loss'], label='Validation Loss')
            best_epoch = fold_metrics[fold]['best_epoch'] - 1  # 调整为0-索引
            plt.axvline(x=best_epoch, color='r', linestyle='--', label='Best Epoch')
            plt.title(f'{activity} Fold {fold} - Loss Curves')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()

            # 主要指标曲线
            plt.subplot(1, 2, 2)
            metric_key = primary_metric.lower()
            train_metric_key = metric_key if metric_key in history.history else f"{metric_key}"
            val_metric_key = f"val_{metric_key}" if f"val_{metric_key}" in history.history else f"val_{train_metric_key}"

            if train_metric_key in history.history:
                plt.plot(history.history[train_metric_key], label=f'Training {primary_metric.upper()}')
            if val_metric_key in history.history:
                plt.plot(history.history[val_metric_key], label=f'Validation {primary_metric.upper()}')

            plt.axvline(x=best_epoch, color='r', linestyle='--', label='Best Epoch')
            plt.title(f'{activity} Fold {fold} - {primary_metric.upper()} Curves')
            plt.xlabel('Epoch')
            plt.ylabel(primary_metric.upper())
            plt.legend()

            plt.tight_layout()
            pth=os.path.join(fold_figures_dir, f"{activity}_fold{fold}_training_history_{timestamp}.png")
            plt.savefig(pth,
                        dpi=300)
            plt.close()
            TData = {
                'train_loss': history.history['loss'],
                'val_loss': history.history['val_loss'],
                'train_metric': history.history.get(train_metric_key, []),
                'val_metric': history.history.get(val_metric_key, []),
                'best_epoch': fold_metrics[fold]['best_epoch'] - 1,
                'activity': activity,
                'fold': fold,
                'primary_metric': primary_metric,
                'font_size': font_size,
                'timestamp': timestamp
            }
            joblib.dump(TData, pth+ "-.joblib", compress=0)

        except Exception as e:
            logger.warning(f"生成训练历史图表时出错: {str(e)}")

            # ROC曲线
    if vis_config["plot_roc"] and 'auc' in params["all_metrics"]:
        try:
            fpr, tpr, _ = roc_curve(fold_val_true[fold], fold_val_preds[fold])
            roc_auc = roc_auc_score(fold_val_true[fold], fold_val_preds[fold]) if len(
                np.unique(fold_val_true[fold])) > 1 else 0

            plt.figure(figsize=(8, 6))
            plt.rcParams.update({'font.size': font_size})
            plt.plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
            plt.plot([0, 1], [0, 1], 'k--', lw=2)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'{activity} Fold {fold} - ROC Curve')
            plt.legend(loc="lower right")
            pth=os.path.join(fold_figures_dir, f"{activity}_fold{fold}_roc_curve_{timestamp}.png")
            plt.savefig(pth, dpi=300)
            plt.close()
            TData = {
                'fpr': fpr,
                'tpr': tpr,
                'roc_auc': roc_auc,
                'activity': activity,
                'fold': fold,
                'font_size': font_size,
                'timestamp': timestamp
            }
            joblib.dump(TData, pth+ "-.joblib", compress=0)
        except Exception as e:
            logger.warning(f"生成ROC曲线时出错: {str(e)}")

            # 精确率-召回率曲线
    if vis_config["plot_pr"]:
        try:
            precision, recall, _ = precision_recall_curve(fold_val_true[fold], fold_val_preds[fold])
            f1_scores = 2 * precision * recall / (precision + recall + 1e-7)
            max_f1_idx = np.argmax(f1_scores)
            max_f1 = f1_scores[max_f1_idx]

            plt.figure(figsize=(8, 6))
            plt.rcParams.update({'font.size': font_size})
            plt.plot(recall, precision, lw=2, label=f'PR curve (F1 = {max_f1:.4f})')
            plt.scatter(recall[max_f1_idx], precision[max_f1_idx], marker='o', color='red',
                        label=f'Best threshold (F1={max_f1:.4f})')
            plt.axhline(y=sum(fold_val_true[fold]) / len(fold_val_true[fold]), color='r', linestyle='--',
                        label=f'Baseline (Pos rate={sum(fold_val_true[fold]) / len(fold_val_true[fold]):.4f})')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'{activity} Fold {fold} - Precision-Recall Curve')
            plt.legend(loc="lower left")
            plt.savefig(os.path.join(fold_figures_dir, f"{activity}_fold{fold}_pr_curve_{timestamp}.png"), dpi=300)
            plt.close()
            TData = {
                'recall': recall,
                'precision': precision,
                'max_f1': max_f1,
                'max_f1_idx': max_f1_idx,
                'baseline_pos_rate': sum(fold_val_true[fold]) / len(fold_val_true[fold]),
                'activity': activity,
                'fold': fold,
                'font_size': font_size,
                'timestamp': timestamp
            }
            joblib.dump(TData, os.path.join(fold_figures_dir, f"{activity}_fold{fold}_pr_curve_{timestamp}.png") + "-.joblib", compress=0)

        except Exception as e:
            logger.warning(f"生成精确率-召回率曲线时出错: {str(e)}")

            # 混淆矩阵
    if vis_config["plot_cm"]:
        try:
            cm = np.array(fold_metrics[fold]['confusion_matrix'])
            plt.figure(figsize=(8, 6))
            plt.rcParams.update({'font.size': font_size})

            # 使用seaborn绘制更漂亮的混淆矩阵
            try:
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                            xticklabels=['Negative', 'Positive'],
                            yticklabels=['Negative', 'Positive'])
            except ImportError:
                plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                plt.colorbar()
                plt.xticks([0, 1], ['Negative', 'Positive'])
                plt.yticks([0, 1], ['Negative', 'Positive'])

                # 在单元格中添加数值
                thresh = cm.max() / 2.
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        plt.text(j, i, format(cm[i, j], 'd'),
                                 ha="center", va="center",
                                 color="white" if cm[i, j] > thresh else "black")

            plt.xlabel('Predicted label')
            plt.ylabel('True label')
            plt.title(f'{activity} Fold {fold} - Confusion Matrix')
            plt.tight_layout()
            plt.savefig(os.path.join(fold_figures_dir, f"{activity}_fold{fold}_confusion_matrix_{timestamp}.png"),
                        dpi=300)
            plt.close()
            TData = {
                'confusion_matrix': np.array(fold_metrics[fold]['confusion_matrix']),
                'activity': activity,
                'fold': fold,
                'font_size': font_size
            }
            joblib.dump(TData, os.path.join(fold_figures_dir, f"{activity}_fold{fold}_confusion_matrix_{timestamp}.png") + "-.joblib", compress=0)
        except Exception as e:
            logger.warning(f"生成混淆矩阵时出错: {str(e)}")

    attn = fold_attention_weights.get(fold)
    has_real_attn = (
            attn is not None
            and isinstance(attn, dict)
            and any(m is not None for m in attn.get("full_matrices", []))
    )
    if vis_config.get("plot_attention", True) and has_real_attn:
        try:
            visualize_attention_weights(
                    attention_weights=fold_attention_weights[fold],
                    encoder_resources=encoder_resources,
                    save_dir=fold_figures_dir,
                    activity=f"{activity}_fold{fold}",
                    timestamp=timestamp,
                    logger=logger
                )
        except Exception as e:
            logger.warning(f"生成注意力可视化时出错: {str(e)}")


def aggregate_cv_metrics(fold_metrics, all_metrics, logger):
    """整合交叉验证的性能指标"""
    # 计算整体指标
    all_metrics_values = {}
    all_metrics_stds = {}

    # 先收集每个指标的全部值
    for metric in all_metrics + ['threshold', 'best_epoch']:
        if metric in fold_metrics[1]:  # 检查第一折是否有这个指标
            values = [fold_metrics[fold][metric] for fold in fold_metrics]
            all_metrics_values[metric] = np.mean(values)
            all_metrics_stds[metric] = np.std(values)

            # 创建符合train_final_model返回格式的统一指标字典
    metrics_dict = {
        # 基本性能指标
        'accuracy': all_metrics_values.get('accuracy', 0),
        'precision': all_metrics_values.get('precision', 0),
        'recall': all_metrics_values.get('recall', 0),
        'f1': all_metrics_values.get('f1', 0),
        'auc': all_metrics_values.get('auc', 0),
        'threshold': all_metrics_values.get('threshold', 0.5),

        # 训练相关信息
        'best_epoch': all_metrics_values.get('best_epoch', 0),  # 记录平均最佳轮次
        'best_epoch_per_fold': {fold: fold_metrics[fold].get('best_epoch', 0) for fold in fold_metrics},  # 每折的最佳轮次

        # 交叉验证特定信息
        'cv_folds': len(fold_metrics),  # 交叉验证折数
        'model_type': 'ensemble',  # 标记这是一个集成模型
        'fold_info': {fold: {
            'threshold': fold_metrics[fold]['threshold'],
            'auc': fold_metrics[fold]['auc'],
            'f1': fold_metrics[fold]['f1'],
            'accuracy': fold_metrics[fold]['accuracy'],
            'precision': fold_metrics[fold]['precision'],
            'recall': fold_metrics[fold]['recall'],
            'best_epoch': fold_metrics[fold].get('best_epoch', 0)
        } for fold in fold_metrics},

        # 指标的标准差，有助于评估模型稳定性
        'std_metrics': {
            'accuracy_std': all_metrics_stds.get('accuracy', 0),
            'precision_std': all_metrics_stds.get('precision', 0),
            'recall_std': all_metrics_stds.get('recall', 0),
            'f1_std': all_metrics_stds.get('f1', 0),
            'auc_std': all_metrics_stds.get('auc', 0),
            'best_epoch_std': all_metrics_stds.get('best_epoch', 0)
        },
    }

    # 添加其他指标(如果有)
    for metric in all_metrics:
        if metric not in metrics_dict and metric in all_metrics_values:
            metrics_dict[metric] = all_metrics_values[metric]
            if f"{metric}_std" not in metrics_dict['std_metrics'] and metric in all_metrics_stds:
                metrics_dict['std_metrics'][f"{metric}_std"] = all_metrics_stds[metric]

                # 记录交叉验证总体性能
    logger.info(f"交叉验证总体性能: AUC={metrics_dict['auc']:.4f}±{metrics_dict['std_metrics']['auc_std']:.4f}, " +
                f"F1={metrics_dict['f1']:.4f}±{metrics_dict['std_metrics']['f1_std']:.4f}, " +
                f"平均阈值={metrics_dict['threshold']:.4f}")

    return metrics_dict

def create_final_model(fold_models,
                       fold_metrics,
                       fold_val_preds,
                       fold_val_true,
                       ensemble_method,
                       primary_metric,
                       X_train,
                       physchem_train,
                       encoder_resources,
                       models_dir,
                       activity,
                       logger,
                       y_train):
    """
    基于指定的 ensemble_method 创建最终模型。
    现在会把 fold_metrics & primary_metric 传下去，让子函数自动挑选
    验证表现最佳的折模型的注意力张量挂到输出。
    """
    final_model     = None
    final_threshold = None

    # 合并全部验证集标签与预测，用于全局阈值估计
    all_val_true  = np.concatenate([fold_val_true[f]  for f in fold_val_true])
    all_val_preds = np.concatenate([fold_val_preds[f] for f in fold_val_preds])


    if ensemble_method.lower() == "average":
        # ------------------------------------------------------------------
        final_model = create_ensemble_model(
            fold_models,
            "average",
            X_train,
            physchem_train,
            encoder_resources,
            models_dir,
            activity,
            logger,
            fold_metrics=fold_metrics,
            primary_metric=primary_metric
        )
        logger.info("已创建 average 集成模型")

        precision, recall, ths = precision_recall_curve(all_val_true, all_val_preds)
        f1 = 2 * precision * recall / (precision + recall + 1e-7)
        idx = np.argmax(f1)
        final_threshold = ths[idx] if idx < len(ths) else 0.5
        logger.info(f"集成模型最佳阈值: {final_threshold:.4f}")

    elif ensemble_method.lower() == "vote":
        # ------------------------------------------------------------------
        final_model = create_ensemble_model(
            fold_models,
            "vote",
            X_train,
            physchem_train,
            encoder_resources,
            models_dir,
            activity,
            logger,
            fold_metrics=fold_metrics,
            primary_metric=primary_metric
        )
        final_threshold = 0.5    # 投票固定阈值
        logger.info("已创建 vote 集成模型，阈值=0.5")

    elif ensemble_method.lower() == "stacking":
        # ------------------------------------------------------------------
        final_model, final_threshold = create_stacking_ensemble(
            fold_models,
            fold_val_preds,
            fold_val_true,
            X_train,
            y_train,
            physchem_train,
            encoder_resources,
            models_dir,
            activity,
            logger,
            fold_metrics=fold_metrics,
            primary_metric=primary_metric
        )
        logger.info(f"已创建 stacking 集成模型，阈值={final_threshold:.4f}")

    else:
        raise ValueError(f"未知集成方法 {ensemble_method}")

    # 确保最终模型含有可视化注意力层（安全检查）
    ensure_visualization_attention_layer(final_model, logger)

    # except Exception as e:
    #     logger.error(f"创建 {ensemble_method} 集成模型失败，改用最佳单折模型: {e}")
    #     best_fold = max(fold_metrics,
    #                     key=lambda k: fold_metrics[k][primary_metric])
    #     final_model     = fold_models[best_fold]
    #     final_threshold = fold_metrics[best_fold]['threshold']
    #     logger.info(f"使用 fold {best_fold} 作为最终模型 "
    #                 f"({primary_metric}={fold_metrics[best_fold][primary_metric]:.4f})")
    #     ensure_visualization_attention_layer(final_model, logger)

    return final_model, final_threshold

def ensure_visualization_attention_layer(model, logger):
    """
    确保模型中存在名称为 'visualization_attention' 的层，
    指向可视化用的注意力张量（通常是模型的第 2 个输出）。

    运行策略
    --------
    1. 若已存在该层 —> OK
    2. 否则，若有名为 'attn' 的层 —> 仅记录别名 OK
    3. 否则，若模型 outputs>1 —> 用 Lambda 包装 outputs[1]，
       取名 'visualization_attention' 并重建 Model
    4. 否则 —> 打日志警告
    """
    # -------- 1. 检测现成层 --------
    layer_names = [l.name for l in model.layers]
    if "visualization_attention" in layer_names:
        logger.info("模型已包含 visualization_attention 层")
        return model

    if "attn" in layer_names:
        logger.info("模型包含 'attn' 层，视为可视化注意力层")
        return model

    # -------- 2. 尝试从第二输出自动挂接 --------
    if isinstance(model.outputs, (list, tuple)) and len(model.outputs) > 1:
        attn_tensor = model.outputs[1]
        logger.info("模型有第二输出，自动挂接 visualization_attention 层")


        vis_layer = tf.keras.layers.Lambda(identity_layer, name="visualization_attention")(attn_tensor)
        # 重新构建一个带该层的新模型（不改变原权重）
        new_outputs = list(model.outputs) + [vis_layer]
        new_model = tf.keras.models.Model(inputs=model.inputs,
                                          outputs=new_outputs,
                                          name=model.name)
        # 复制编译状态（若有）
        if model.optimizer:
            new_model.compile(optimizer=model.optimizer,
                              loss=model.loss,
                              metrics=model.metrics)

        logger.info("已为模型添加 visualization_attention 层")
        return new_model

    # -------- 3. 仍未发现注意力 --------
    logger.warning("模型缺失可视化注意力层，且无法自动添加；"
                   "请确认模型结构或在构建时显式包含该层")
    return model




def save_final_model_and_metadata(final_model, final_threshold, activity, models_dir,
                                  metrics_dict, fold_metrics, best_params, train_params,
                                  ensemble_method, logger):
    """保存最终模型和元数据，并记录注意力层信息"""
    # 确保模型目录存在
    model_dir = os.path.join(models_dir, activity)
    os.makedirs(model_dir, exist_ok=True)

    # 保存模型
    final_model_path = os.path.join(model_dir, f"{activity}_final_model")
    final_model.save(final_model_path,save_format='tf')
    logger.info(f"最终模型已保存到: {final_model_path}")

    # 获取模型结构信息
    model_summary = []
    final_model.summary(print_fn=lambda x: model_summary.append(x))

    # 检查和记录注意力层信息
    attention_layers = []
    for layer in final_model.layers:
        if any(name in layer.name.lower() for name in
               ['attention', 'attn', 'self_attention', 'multihead', 'visualization_attention']):
            attention_layers.append({
                "name": layer.name,
                "type": layer.__class__.__name__,
                "trainable": layer.trainable,
                "shape": str(getattr(layer, 'output_shape', 'Unknown'))
            })

            # 检查复合层中的注意力层
    for layer in final_model.layers:
        if hasattr(layer, 'layers'):
            for sublayer in layer.layers:
                if any(name in sublayer.name.lower() for name in
                       ['attention', 'attn', 'self_attention', 'multihead', 'visualization_attention']):
                    attention_layers.append({
                        "name": f"{layer.name}/{sublayer.name}",
                        "type": sublayer.__class__.__name__,
                        "trainable": sublayer.trainable,
                        "shape": str(getattr(sublayer, 'output_shape', 'Unknown'))
                    })

                    # 保存模型元数据（包括阈值和交叉验证结果）
    metadata = {
        'activity': activity,
        'threshold': float(final_threshold),
        'cv_metrics': {str(k): v for k, v in fold_metrics.items()},  # 确保字典键是字符串
        'avg_metrics': metrics_dict,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_params': best_params,
        'train_params': train_params,
        'ensemble_method': ensemble_method,
        'model_info': {
            'attention_layers': attention_layers,
            'model_summary': '\n'.join(model_summary)
        }
    }

    # 保存为pickle格式
    metadata_path = os.path.join(model_dir, f"{activity}_model_metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)
    logger.info(f"模型元数据已保存到: {metadata_path}")

    # 同时保存为JSON格式，方便查看
    try:
        # 创建一个NumpyEncoder类来处理numpy类型
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                                    np.int16, np.int32, np.int64, np.uint8,
                                    np.uint16, np.uint32, np.uint64)):
                    return int(obj)
                elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, (np.ndarray,)):
                    return obj.tolist()
                elif isinstance(obj, np.bool_):
                    return bool(obj)
                return json.JSONEncoder.default(self, obj)

        json_path = os.path.join(model_dir, f"{activity}_model_metadata.json")
        with open(json_path, 'w') as f:
            json.dump(metadata, f, indent=2, cls=NumpyEncoder)
        logger.info(f"模型元数据JSON版本已保存到: {json_path}")
    except Exception as e:
        logger.warning(f"保存JSON格式元数据时出错: {str(e)}")


def generate_summary_visualizations(activity, figures_dir, fold_metrics, fold_val_true, fold_val_preds,
                                    y_train, fold_histories, metrics_dict, params, logger):
    """生成交叉验证的汇总可视化"""
    summary_figures_dir = os.path.join(figures_dir, "summary")
    os.makedirs(summary_figures_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    vis_config = params["vis_config"]
    font_size = vis_config["font_size"]
    all_metrics = params["all_metrics"]
    primary_metric = params["primary_metric"]

    # 绘制所有折的ROC曲线
    if vis_config["plot_roc"] and 'auc' in all_metrics:
        try:
            plt.figure(figsize=(10, 8))
            plt.rcParams.update({'font.size': font_size})

            # 绘制每折的ROC曲线
            mean_fpr = np.linspace(0, 1, 100)
            tprs = []
            aucs = []

            for fold in fold_metrics:
                # 计算当前折的ROC曲线
                fpr, tpr, _ = roc_curve(fold_val_true[fold], fold_val_preds[fold])
                auc_value = fold_metrics[fold]['auc']

                # 插值到统一的FPR值
                interp_tpr = np.interp(mean_fpr, fpr, tpr)
                interp_tpr[0] = 0.0
                tprs.append(interp_tpr)
                aucs.append(auc_value)

                # 绘制当前折的ROC曲线
                plt.plot(fpr, tpr, alpha=0.3, lw=1,
                         label=f'Fold {fold} (AUC = {auc_value:.3f})')

                # 计算平均ROC曲线
            mean_tpr = np.mean(tprs, axis=0)
            mean_tpr[-1] = 1.0
            mean_auc = np.mean(aucs)
            std_auc = np.std(aucs)

            # 绘制平均ROC曲线
            plt.plot(mean_fpr, mean_tpr, 'b-', lw=2,
                     label=f'Mean ROC (AUC = {mean_auc:.3f} ± {std_auc:.3f})')

            # 绘制置信区间
            std_tpr = np.std(tprs, axis=0)
            tprs_upper = np.minimum(mean_tpr + std_tpr, 1)
            tprs_lower = np.maximum(mean_tpr - std_tpr, 0)
            plt.fill_between(mean_fpr, tprs_lower, tprs_upper, color='grey', alpha=0.2,
                             label=f'± 1 std. dev.')

            # 绘制参考线
            plt.plot([0, 1], [0, 1], 'k--', lw=2)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'{activity} - Cross-Validation ROC Curves')
            plt.legend(loc="lower right")
            plt.grid(alpha=0.3)
            plt.savefig(os.path.join(summary_figures_dir, f"{activity}_cv_roc_curves_{timestamp}.png"), dpi=300)
            plt.close()
            TData = {
                'fold_metrics': fold_metrics,
                'fold_val_true': fold_val_true,
                'fold_val_preds': fold_val_preds,
                'activity': activity,
                'summary_figures_dir': summary_figures_dir,
                'timestamp': timestamp,
                'mean_fpr': mean_fpr.tolist(),
                'mean_tpr': mean_tpr.tolist(),
                'mean_auc': float(mean_auc),
                'std_auc': float(std_auc),
                'tprs': [tpr.tolist() for tpr in tprs],
                'aucs': aucs
            }

            joblib.dump(TData, os.path.join(summary_figures_dir, f"{activity}_cv_roc_curves_{timestamp}_data.joblib"),
                        compress=0)
            logger.info(f"已保存交叉验证ROC曲线汇总图")
        except Exception as e:
            logger.warning(f"生成交叉验证ROC曲线汇总图时出错: {str(e)}")

            # 绘制所有折的PR曲线
    if vis_config["plot_pr"]:
        try:
            plt.figure(figsize=(10, 8))
            plt.rcParams.update({'font.size': font_size})

            # 准备数据
            all_precisions = []
            all_recalls = []
            all_f1s = []
            mean_recall = np.linspace(0, 1, 100)

            # 绘制每折的PR曲线
            for fold in fold_metrics:
                # 计算当前折的PR曲线
                precision, recall, _ = precision_recall_curve(fold_val_true[fold], fold_val_preds[fold])
                f1_scores = 2 * precision * recall / (precision + recall + 1e-7)
                max_f1 = np.max(f1_scores)

                # 保存数据用于计算平均值
                # 确保插值方向正确 - 召回率通常是单调下降的
                if recall[0] < recall[-1]:  # 如果不是单调的，反转数组
                    precision = precision[::-1]
                    recall = recall[::-1]

                    # 插值到统一的召回率值
                interp_precision = np.interp(mean_recall, recall[::-1], precision[::-1])
                all_precisions.append(interp_precision)
                all_recalls.append(recall)
                all_f1s.append(max_f1)

                # 绘制当前折的PR曲线
                plt.plot(recall, precision, alpha=0.3, lw=1,
                         label=f'Fold {fold} (F1 = {max_f1:.3f})')

                # 计算平均PR曲线
            mean_precision = np.mean(all_precisions, axis=0)
            mean_f1 = np.mean(all_f1s)
            std_f1 = np.std(all_f1s)

            # 绘制平均PR曲线
            plt.plot(mean_recall, mean_precision, 'b-', lw=2,
                     label=f'Mean PR (F1 = {mean_f1:.3f} ± {std_f1:.3f})')

            # 绘制置信区间
            std_precision = np.std(all_precisions, axis=0)
            precisions_upper = np.minimum(mean_precision + std_precision, 1)
            precisions_lower = np.maximum(mean_precision - std_precision, 0)
            plt.fill_between(mean_recall, precisions_lower, precisions_upper,
                             color='grey', alpha=0.2, label=f'± 1 std. dev.')

            # 绘制基准线（随机模型）
            baseline = sum(y_train) / len(y_train)  # 正例比例
            plt.axhline(y=baseline, color='r', linestyle='--',
                        label=f'Baseline (Pos rate={baseline:.3f})')

            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'{activity} - Cross-Validation Precision-Recall Curves')
            plt.legend(loc="lower left")
            plt.grid(alpha=0.3)
            plt.savefig(os.path.join(summary_figures_dir, f"{activity}_cv_pr_curves_{timestamp}.png"), dpi=300)
            plt.close()
            TData = {
                'fold_metrics': fold_metrics,
                'fold_val_true': fold_val_true,
                'fold_val_preds': fold_val_preds,
                'activity': activity,
                'summary_figures_dir': summary_figures_dir,
                'timestamp': timestamp,
                'mean_recall': mean_recall.tolist(),
                'mean_precision': mean_precision.tolist(),
                'mean_f1': float(mean_f1),
                'std_f1': float(std_f1),
                'all_precisions': [prec.tolist() for prec in all_precisions],
                'all_f1s': all_f1s,
                'baseline_positive_rate': float(baseline)
            }

            joblib.dump(TData, os.path.join(summary_figures_dir, f"{activity}_cv_pr_curves_{timestamp}_data.joblib"),
                        compress=0)
            logger.info(f"已保存交叉验证PR曲线汇总图")
        except Exception as e:
            logger.warning(f"生成交叉验证PR曲线汇总图时出错: {str(e)}")

            # 绘制各折性能对比图
    try:
        # 准备数据
        folds = list(fold_metrics.keys())
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        metrics_to_plot = [m for m in metrics_to_plot if m in fold_metrics[folds[0]]]

        if metrics_to_plot:
            fig, ax = plt.subplots(figsize=(12, 6))
            plt.rcParams.update({'font.size': font_size})

            # 设置位置
            x = np.arange(len(metrics_to_plot))
            width = 0.8 / len(folds)  # 调整柱状图宽度

            # 颜色映射
            colors = plt.cm.tab10(np.linspace(0, 1, len(folds)))

            # 绘制每折的性能
            for i, fold in enumerate(folds):
                values = [fold_metrics[fold][metric] for metric in metrics_to_plot]
                ax.bar(x + i * width - 0.4 + width / 2, values, width,
                       label=f'Fold {fold}', color=colors[i], alpha=0.7)

                # 添加平均性能
            avg_values = [metrics_dict[metric] for metric in metrics_to_plot]
            ax.plot(x, avg_values, 'k--', marker='o', markersize=8, linewidth=2,
                    label='Average', alpha=0.8)

            # 添加标签
            ax.set_xlabel('Metrics')
            ax.set_ylabel('Score')
            ax.set_title(f'{activity} - Cross-Validation Performance Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels([m.upper() for m in metrics_to_plot])
            ax.legend()
            ax.grid(axis='y', alpha=0.3)

            # 添加数值标签
            for i, metric in enumerate(metrics_to_plot):
                ax.text(i, avg_values[i] + 0.02, f'{avg_values[i]:.3f}',
                        ha='center', va='bottom', fontsize=10, fontweight='normal')

            plt.tight_layout()
            plt.savefig(os.path.join(summary_figures_dir, f"{activity}_cv_performance_comparison_{timestamp}.png"),
                        dpi=300)
            plt.close()
            TData = {
                'metrics_to_plot': metrics_to_plot,
                'folds': folds,
                'fold_metrics': fold_metrics,
                'metrics_dict': metrics_dict,
                'activity': activity,
                'summary_figures_dir': summary_figures_dir,
                'timestamp': timestamp,
                'avg_values': avg_values,
                'individual_fold_values': {
                    fold: [fold_metrics[fold][metric] for metric in metrics_to_plot]
                    for fold in folds
                }
            }

            joblib.dump(TData, os.path.join(summary_figures_dir,
                                            f"{activity}_cv_performance_comparison_{timestamp}_data.joblib"),
                        compress=0)

            logger.info(f"已保存交叉验证性能对比图")
        else:
            logger.warning("没有共同的指标用于绘制性能对比图")
    except Exception as e:
        logger.warning(f"生成性能对比图时出错: {str(e)}")

        # 绘制训练历史汇总 - 损失曲线
    try:
        plt.figure(figsize=(10, 6))
        plt.rcParams.update({'font.size': font_size})

        # 绘制每折的训练损失曲线
        max_epochs = max([len(fold_histories[fold].history['loss']) for fold in fold_histories])

        # 确保所有历史数据长度一致（填充较短的历史记录）
        aligned_train_losses = []
        aligned_val_losses = []

        for fold in fold_histories:
            train_loss = fold_histories[fold].history['loss']
            val_loss = fold_histories[fold].history['val_loss']

            # 绘制当前折的损失曲线
            epochs = range(1, len(train_loss) + 1)
            plt.plot(epochs, train_loss, alpha=0.3, linestyle='-',
                     label=f'Fold {fold} - Train')
            plt.plot(epochs, val_loss, alpha=0.3, linestyle='--',
                     label=f'Fold {fold} - Val')

            # 将其扩展到最大轮次长度
            padded_train = train_loss + [np.nan] * (max_epochs - len(train_loss))
            padded_val = val_loss + [np.nan] * (max_epochs - len(val_loss))

            aligned_train_losses.append(padded_train)
            aligned_val_losses.append(padded_val)

            # 计算平均损失（忽略NaN值）
        mean_train_loss = np.nanmean(aligned_train_losses, axis=0)
        mean_val_loss = np.nanmean(aligned_val_losses, axis=0)

        # 绘制平均损失曲线
        epochs = range(1, max_epochs + 1)
        plt.plot(epochs, mean_train_loss, 'b-', linewidth=2,
                 label='Mean Train Loss')
        plt.plot(epochs, mean_val_loss, 'r-', linewidth=2,
                 label='Mean Val Loss')

        plt.title(f'{activity} - Cross-Validation Loss Curves')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend(loc='upper right')
        plt.grid(alpha=0.3)
        plt.savefig(os.path.join(summary_figures_dir, f"{activity}_cv_loss_curves_{timestamp}.png"), dpi=300)
        plt.close()
        TData = {
            'fold_histories': {fold: {
                'train_loss': fold_histories[fold].history['loss'],
                'val_loss': fold_histories[fold].history['val_loss']
            } for fold in fold_histories},
            'max_epochs': max_epochs,
            'activity': activity,
            'summary_figures_dir': summary_figures_dir,
            'timestamp': timestamp,
            'mean_train_loss': mean_train_loss.tolist(),
            'mean_val_loss': mean_val_loss.tolist(),
            'aligned_train_losses': [lst for lst in aligned_train_losses],
            'aligned_val_losses': [lst for lst in aligned_val_losses]
        }

        joblib.dump(TData, os.path.join(summary_figures_dir, f"{activity}_cv_loss_curves_{timestamp}_data.joblib"),
                    compress=0)
        logger.info(f"已保存交叉验证损失曲线图")

        # 如果有主要指标，也绘制指标曲线
        if primary_metric in fold_histories[1].history or f'val_{primary_metric}' in fold_histories[1].history:
            plt.figure(figsize=(10, 6))
            plt.rcParams.update({'font.size': font_size})

            # 准备数据
            aligned_train_metrics = []
            aligned_val_metrics = []

            for fold in fold_histories:
                # 寻找主要指标
                train_metric_key = primary_metric
                val_metric_key = f'val_{primary_metric}'

                # 如果找不到，尝试转换为小写
                if train_metric_key not in fold_histories[fold].history:
                    train_metric_key = train_metric_key.lower()
                    val_metric_key = f'val_{train_metric_key}'

                    # 如果仍然找不到，跳过
                if train_metric_key not in fold_histories[fold].history or val_metric_key not in fold_histories[
                    fold].history:
                    continue

                train_metric = fold_histories[fold].history[train_metric_key]
                val_metric = fold_histories[fold].history[val_metric_key]

                # 绘制当前折的指标曲线
                epochs = range(1, len(train_metric) + 1)
                plt.plot(epochs, train_metric, alpha=0.3, linestyle='-')
                plt.plot(epochs, val_metric, alpha=0.3, linestyle='--')

                # 将其扩展到最大轮次长度
                padded_train = train_metric + [np.nan] * (max_epochs - len(train_metric))
                padded_val = val_metric + [np.nan] * (max_epochs - len(val_metric))

                aligned_train_metrics.append(padded_train)
                aligned_val_metrics.append(padded_val)

                # 如果有有效数据
            if aligned_train_metrics and aligned_val_metrics:
                # 计算平均指标
                mean_train_metric = np.nanmean(aligned_train_metrics, axis=0)
                mean_val_metric = np.nanmean(aligned_val_metrics, axis=0)

                # 绘制平均指标曲线
                plt.plot(epochs, mean_train_metric, 'b-', linewidth=2,
                         label=f'Mean Train {primary_metric.upper()}')
                plt.plot(epochs, mean_val_metric, 'r-', linewidth=2,
                         label=f'Mean Val {primary_metric.upper()}')

                plt.title(f'{activity} - Cross-Validation {primary_metric.upper()} Curves')
                plt.xlabel('Epoch')
                plt.ylabel(primary_metric.upper())
                plt.legend(loc='best')
                plt.grid(alpha=0.3)
                plt.savefig(os.path.join(summary_figures_dir, f"{activity}_cv_{primary_metric}_curves_{timestamp}.png"),
                            dpi=300)
                plt.close()
                TData = {
                    'fold_histories': {fold: {
                        f'train_{primary_metric}': fold_histories[fold].history.get(primary_metric,
                                                                                    fold_histories[fold].history.get(
                                                                                        primary_metric.lower(), [])),
                        f'val_{primary_metric}': fold_histories[fold].history.get(f'val_{primary_metric}',
                                                                                  fold_histories[fold].history.get(
                                                                                      f'val_{primary_metric.lower()}',
                                                                                      []))
                    } for fold in fold_histories},
                    'max_epochs': max_epochs,
                    'activity': activity,
                    'primary_metric': primary_metric,
                    'summary_figures_dir': summary_figures_dir,
                    'timestamp': timestamp,
                    'mean_train_metric': mean_train_metric.tolist() if 'mean_train_metric' in locals() else None,
                    'mean_val_metric': mean_val_metric.tolist() if 'mean_val_metric' in locals() else None,
                    'aligned_train_metrics': [lst for lst in aligned_train_metrics] if aligned_train_metrics else None,
                    'aligned_val_metrics': [lst for lst in aligned_val_metrics] if aligned_val_metrics else None
                }

                joblib.dump(TData, os.path.join(summary_figures_dir,
                                                f"{activity}_cv_{primary_metric}_curves_{timestamp}_data.joblib"),
                            compress=0)
                logger.info(f"已保存交叉验证{primary_metric.upper()}曲线图")
    except Exception as e:
        logger.warning(f"生成训练历史汇总图时出错: {str(e)}")


def extract_final_model_attention(final_model, X_train, physchem_train, encoder_resources,
                                  figures_dir, params, activity, logger):
    """从最终模型中提取增强版注意力权重并可视化"""
    attention_weights = None


    # 获取可视化配置
    vis_config = params.get("vis_config", {})
    max_samples = vis_config.get("max_attention_samples", 5)

    # 选择示例数据
    sample_size = min(max_samples, len(X_train))
    sample_indices = np.random.choice(len(X_train), sample_size, replace=False)
    sample_X = [X_train[i] for i in sample_indices]

    # 处理理化特性数据
    if physchem_train is not None:
        if isinstance(physchem_train, np.ndarray):
            sample_physchem = physchem_train[sample_indices]
        else:
            # 处理列表类型的理化特性数据
            sample_physchem = [physchem_train[i] for i in sample_indices]
    else:
        sample_physchem = None

    logger.info(f"正在从最终模型提取{sample_size}个样本的注意力权重...")

    # 使用增强版的注意力权重提取函数
    attention_weights = extract_attention_weights(
        model=final_model,
        X_sample=sample_X,
        physchem_sample=sample_physchem,
        encoder_resources=encoder_resources,
        logger=logger,
        max_samples=sample_size  # 确保一致的样本数量
    )

    # 如果成功提取，生成增强版可视化
    if attention_weights and vis_config.get("plot_attention", True):
        # 创建特定的最终模型注意力目录
        final_attention_dir = os.path.join(figures_dir, "final_attention")
        os.makedirs(final_attention_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        logger.info("生成最终模型注意力权重可视化...")

        # 使用增强版的注意力可视化函数
        visualize_attention_weights(
            attention_weights=attention_weights,
            encoder_resources=encoder_resources,
            save_dir=final_attention_dir,
            activity=f"{activity}_final",
            timestamp=timestamp,
            logger=logger,
            max_seqs=sample_size
        )

        # 检查是否有预测与注意力权重的相关性分析需求
        if vis_config.get("analyze_attention_correlation", False):
            try:
                logger.info("分析注意力权重与预测的相关性...")
                analyze_attention_prediction_correlation(
                    final_model, sample_X, sample_physchem,
                    attention_weights, final_attention_dir,
                    f"{activity}_final", timestamp, logger
                )
            except Exception as e:
                logger.warning(f"分析注意力与预测相关性时出错: {str(e)}")

        logger.info(f"注意力可视化已保存到: {final_attention_dir}")


    return attention_weights


def analyze_attention_prediction_correlation(model, X_samples, physchem_samples,
                                             attention_data, save_dir, activity_name,
                                             timestamp, logger):
    """
    分析注意力权重与模型预测的相关性

    参数:
        model: 训练好的模型
        X_samples: 样本序列数据
        physchem_samples: 理化特性数据
        attention_data: 提取的注意力数据
        save_dir: 保存目录
        activity_name: 活性名称
        timestamp: 时间戳
        logger: 日志记录器
    """
    # 确保有注意力数据
    if not attention_data or "position_importance" not in attention_data:
        logger.warning("没有足够的注意力数据进行相关性分析")
        return

    try:
        # 为每个样本做预测
        predictions = []
        for i, seq in enumerate(X_samples):
            # 准备输入数据
            if isinstance(seq, str):
                # 编码序列
                from tensorflow.keras.preprocessing.sequence import pad_sequences
                token_to_index = attention_data.get("token_to_index", {})
                max_len = attention_data.get("max_len", 100)

                # 如果没有编码资源，跳过
                if not token_to_index:
                    logger.warning("缺少序列编码资源，无法完成相关性分析")
                    return

                    # 编码序列
                encoded_seq = [token_to_index.get(aa, 0) for aa in seq]
                padded_seq = pad_sequences([encoded_seq], maxlen=max_len, padding='post')[0]

                # 准备模型输入
                if physchem_samples is not None:
                    physchem = physchem_samples[i]
                    model_input = [np.array([padded_seq]), np.array([physchem])]
                else:
                    model_input = np.array([padded_seq])
            else:
                # 序列已经是编码好的
                if physchem_samples is not None:
                    physchem = physchem_samples[i]
                    model_input = [np.array([seq]), np.array([physchem])]
                else:
                    model_input = np.array([seq])

                    # 获取预测
            pred = model.predict(model_input, verbose=0)
            predictions.append(float(pred[0][0]))

            # 相关性分析
        plt.figure(figsize=(12, 8))

        # 对每个样本分析注意力-预测相关性
        for i, pred in enumerate(predictions):
            if i >= len(attention_data["position_importance"]):
                continue

                # 获取位置重要性
            pos_importance = attention_data["position_importance"][i]

            # 创建散点图
            plt.subplot(2, 3, i + 1)
            plt.scatter(range(len(pos_importance)), pos_importance,
                        c=np.repeat(pred, len(pos_importance)),
                        cmap='coolwarm', alpha=0.7)

            # 添加颜色条
            cbar = plt.colorbar()
            cbar.set_label('Predicted values')

            # 设置标题和标签
            plt.title(f'sample {i + 1} (predicted: {pred:.4f})')
            plt.xlabel('AA position')
            plt.ylabel('self-attention importance')

            # 限制轴范围使图表更清晰
            plt.ylim(0, max(pos_importance) * 1.1)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"{activity_name}_attention_prediction_correlation_{timestamp}.png"),
                    dpi=300)
        plt.close()
        TData = {
            'predictions': predictions,
            'attention_data': {
                'position_importance': attention_data["position_importance"]
            },
            'activity_name': activity_name,
            'save_dir': save_dir,
            'timestamp': timestamp,
            'plot_details': [
                {
                    'sample_index': i,
                    'prediction': pred,
                    'position_importance': attention_data["position_importance"][i].tolist()
                }
                for i, pred in enumerate(predictions)
                if i < len(attention_data["position_importance"])
            ]
        }

        joblib.dump(TData,
                    os.path.join(save_dir, f"{activity_name}_attention_prediction_correlation_{timestamp}_data.joblib"),
                    compress=0)
        logger.info("注意力权重与预测相关性分析已完成")
    except Exception as e:
        logger.warning(f"进行注意力-预测相关性分析时出错: {str(e)}")

        logger.debug(traceback.format_exc())


    #--------------------------训练单一模型原来的旧函数（视情况删除）--------------------------------------
def transformer_encoder_block(embed_dim, num_heads, ff_dim, rate=0.1, use_residual=True, name_prefix="transformer"):
    """
    构建Transformer编码器块

    参数:
        embed_dim: 嵌入维度
        num_heads: 注意力头数
        ff_dim: 前馈网络维度
        rate: Dropout率
        use_residual: 是否使用残差连接
        name_prefix: 层名称前缀

    返回:
        encoder_block: Transformer编码器层
    """

    def encoder_block(inputs, padding_mask=None):
        # 多头自注意力
        attention_output = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
            name=f"{name_prefix}_attention"
        )(inputs, inputs, attention_mask=padding_mask)

        # 注意力输出的Dropout
        attention_output = tf.keras.layers.Dropout(rate)(attention_output)

        # 第一个残差连接和层归一化
        if use_residual:
            add1 = tf.keras.layers.Add()([inputs, attention_output])
            layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)(add1)
        else:
            layernorm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)(attention_output)

            # 前馈网络
        ffn_output = tf.keras.Sequential([
            tf.keras.layers.Dense(ff_dim, activation="relu", name=f"{name_prefix}_ffn1"),
            tf.keras.layers.Dense(embed_dim, name=f"{name_prefix}_ffn2")
        ])(layernorm1)

        # 前馈网络的Dropout
        ffn_output = tf.keras.layers.Dropout(rate)(ffn_output)

        # 第二个残差连接和层归一化
        if use_residual:
            add2 = tf.keras.layers.Add()([layernorm1, ffn_output])
            layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)(add2)
        else:
            layernorm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)(ffn_output)

        return layernorm2

    return encoder_block


def optimize_threshold(y_true, y_pred_proba, metric_name='f1'):
    """
    根据指定的评估指标优化预测阈值

    参数:
        y_true: 真实标签
        y_pred_proba: 预测概率
        metric_name: 用于优化的指标名称，支持 'f1', 'accuracy', 'precision', 'recall', 'balanced_accuracy'

    返回:
        最佳阈值
    """


    # 确保输入是numpy数组
    y_true = np.array(y_true)
    y_pred_proba = np.array(y_pred_proba)

    # 生成阈值范围，增加密度以提高优化精度
    thresholds = np.linspace(0.01, 0.99, 99)

    # 为不同阈值计算指定的指标
    scores = []
    for threshold in thresholds:
        y_pred = (y_pred_proba >= threshold).astype(int)

        if metric_name.lower() == 'f1':
            score = f1_score(y_true, y_pred, zero_division=0)
        elif metric_name.lower() == 'accuracy':
            score = accuracy_score(y_true, y_pred)
        elif metric_name.lower() == 'precision':
            score = precision_score(y_true, y_pred, zero_division=0)
        elif metric_name.lower() == 'recall':
            score = recall_score(y_true, y_pred, zero_division=0)
        elif metric_name.lower() == 'balanced_accuracy':
            score = balanced_accuracy_score(y_true, y_pred)
        else:
            # 默认使用F1
            score = f1_score(y_true, y_pred, zero_division=0)

        scores.append(score)

        # 找到最佳阈值
    best_idx = np.argmax(scores)
    best_threshold = thresholds[best_idx]

    return best_threshold


def visualize_attention_weights(attention_weights, encoder_resources, save_dir, activity, timestamp, logger,
                                max_seqs=3):
    """
    可视化注意力权重 - 增强版，兼容新旧数据结构

    参数:
        attention_weights: 注意力权重数据
        encoder_resources: 序列编码资源
        save_dir: 图表保存目录
        activity: 活性名称
        timestamp: 时间戳
        logger: 日志记录器
        max_seqs: 最大可视化序列数量
    """

    if attention_weights is None or not isinstance(attention_weights, dict):
        logger.warning("注意力权重为空或格式不正确，无法生成可视化")
        return

        # 创建注意力可视化目录
    attn_dir = os.path.join(save_dir, "attention")
    os.makedirs(attn_dir, exist_ok=True)

    # 获取反向索引以解码序列
    index_to_token = encoder_resources.get("index_to_token", {})
    if not index_to_token and "token_to_index" in encoder_resources:
        # 如果没有提供反向索引，从token_to_index构建
        index_to_token = {idx: token for token, idx in encoder_resources["token_to_index"].items()}

        # 检查新旧数据结构
    is_new_format = "full_matrices" in attention_weights or "raw_weights" in attention_weights

    # 遍历所有需要可视化的序列（限制数量）
    num_seqs = min(max_seqs, len(attention_weights.get("sequences", [])))

    for seq_idx in range(num_seqs):
        try:
            # 获取序列数据
            orig_seq = attention_weights.get("sequences", [])[seq_idx]
            encoded_seq = attention_weights.get("encoded_sequences", [])[seq_idx]

            # 解码序列获取氨基酸标签
            if isinstance(orig_seq, str) and len(orig_seq) > 0:
                # 原始序列是字符串，直接使用
                aa_labels = list(orig_seq)
                seq_len = len(aa_labels)
            else:
                # 原始序列不可用或不是字符串，尝试解码
                decoded_seq = []
                for idx in encoded_seq:
                    if idx > 0:  # 跳过填充标记
                        token = index_to_token.get(idx, f"{idx}")
                        decoded_seq.append(token)
                aa_labels = decoded_seq
                seq_len = len(decoded_seq)

            if seq_len == 0:
                logger.warning(f"序列 {seq_idx + 1} 长度为0，跳过可视化")
                continue

                # ====== 处理注意力矩阵和位置重要性 ======
            # 兼容新旧数据结构获取注意力矩阵
            attention_matrix = None
            position_importance = None

            if is_new_format:
                # 新格式 - 首先检查full_matrices
                if "full_matrices" in attention_weights and attention_weights["full_matrices"][seq_idx] is not None:
                    attention_matrix = attention_weights["full_matrices"][seq_idx]
                    # 然后检查raw_weights中的full_matrix
                elif "raw_weights" in attention_weights and seq_idx < len(attention_weights["raw_weights"]):
                    raw_data = attention_weights["raw_weights"][seq_idx]
                    if isinstance(raw_data, dict) and "full_matrix" in raw_data:
                        attention_matrix = raw_data["full_matrix"]

                        # 获取位置重要性
                if "position_importance" in attention_weights and attention_weights["position_importance"][
                    seq_idx] is not None:
                    position_importance = attention_weights["position_importance"][seq_idx]
                elif "raw_weights" in attention_weights and seq_idx < len(attention_weights["raw_weights"]):
                    raw_data = attention_weights["raw_weights"][seq_idx]
                    if isinstance(raw_data, dict) and "position_importance" in raw_data:
                        position_importance = raw_data["position_importance"]

                        # 回退到旧格式
            if attention_matrix is None:
                weights = attention_weights.get("weights", [])[seq_idx]

                if isinstance(weights, list):
                    # 多头注意力 - 计算平均值
                    numpy_weights = []
                    for w in weights:
                        if isinstance(w, tf.Tensor):
                            numpy_weights.append(w[:seq_len, :seq_len].numpy())
                        else:
                            numpy_weights.append(w[:seq_len, :seq_len])
                    attention_matrix = np.mean(numpy_weights, axis=0)
                else:
                    # 单头注意力
                    if isinstance(weights, tf.Tensor):
                        attention_matrix = weights[:seq_len, :seq_len].numpy()
                    else:
                        attention_matrix = weights[:seq_len, :seq_len]

                        # 如果仍然没有注意力矩阵，记录错误并跳过
            if attention_matrix is None:
                logger.warning(f"无法获取序列 {seq_idx + 1} 的注意力矩阵，跳过可视化")
                continue

                # 确保注意力矩阵维度正确
            attention_matrix = attention_matrix[:seq_len, :seq_len]

            # 如果没有位置重要性数据，从注意力矩阵计算
            if position_importance is None:
                # 计算每个位置的重要性
                col_importance = np.sum(attention_matrix, axis=0)
                row_importance = np.sum(attention_matrix, axis=1)
                position_importance = (col_importance + row_importance) / 2
                # 归一化
                position_importance = position_importance / np.sum(position_importance)
            else:
                # 确保位置重要性维度正确
                position_importance = position_importance[:seq_len]

                # ====== 1. 绘制注意力矩阵热图 ======
            plt.figure(figsize=(max(10, seq_len / 2), 8))

            # 设置热图参数
            sns.heatmap(
                attention_matrix,
                cmap="viridis",
                xticklabels=aa_labels[:seq_len],
                yticklabels=aa_labels[:seq_len],
                annot=seq_len <= 15,  # 仅在序列较短时显示数值
                fmt=".3f" if seq_len <= 15 else "",
                linewidths=0.5 if seq_len <= 20 else 0,
                cbar_kws={"shrink": 0.8, "label": "Attention Weight"}
            )

            # 添加网格线使氨基酸边界更清晰
            if seq_len <= 20:
                for j in range(seq_len + 1):
                    plt.axhline(y=j, color='white', linewidth=0.5)
                    plt.axvline(x=j, color='white', linewidth=0.5)

            plt.title(f"{activity} - Attention Weights for Sequence {seq_idx + 1}")
            plt.tight_layout()
            plt.savefig(os.path.join(attn_dir, f"{activity}_attention_matrix_seq{seq_idx + 1}_{timestamp}.png"),
                        dpi=300)
            plt.close()
            TData = {
                'attention_matrix': attention_matrix,
                'seq_len': seq_len,
                'aa_labels': aa_labels,
                'seq_idx': seq_idx,
                'activity': activity,
                'timestamp': timestamp
            }
            joblib.dump(TData, os.path.join(attn_dir, f"{activity}_attention_matrix_seq{seq_idx + 1}_{timestamp}.png") + "-.joblib", compress=0)
            # ====== 2. 绘制位置重要性条形图 ======
            plt.figure(figsize=(max(8, seq_len / 1.5), 5))

            # 使用渐变色展示重要性
            colors = plt.cm.viridis(position_importance / max(position_importance))
            bars = plt.bar(range(seq_len), position_importance, color=colors)

            # 设置x轴标签
            plt.xticks(range(seq_len), aa_labels[:seq_len], rotation=0 if seq_len > 10 else 0)
            plt.xlabel('Amino Acid Position')
            plt.ylabel('Position Importance')
            plt.title(f'{activity} - Position Importance for Sequence {seq_idx + 1}')

            # 突出显示重要位置
            threshold = np.mean(position_importance) + 0.5 * np.std(position_importance)
            for i, v in enumerate(position_importance):
                if v >= threshold:
                    plt.text(i, v, f"{v:.4f}", ha='center', va='bottom', rotation=90 if seq_len > 15 else 0)

            plt.tight_layout()
            plt.savefig(os.path.join(attn_dir, f"{activity}_position_importance_seq{seq_idx + 1}_{timestamp}.png"),
                        dpi=300)
            plt.close()
            TData = {
                'position_importance': position_importance,
                'seq_len': seq_len,
                'aa_labels': aa_labels,
                'seq_idx': seq_idx,
                'activity': activity,
                'timestamp': timestamp
            }
            joblib.dump(TData, os.path.join(attn_dir, f"{activity}_position_importance_seq{seq_idx + 1}_{timestamp}.png") + "-.joblib", compress=0)
            # ====== 3. 如果有多头注意力，绘制多头注意力图 ======
            if "weights" in attention_weights and isinstance(attention_weights["weights"][seq_idx], list):
                weights = attention_weights["weights"][seq_idx]
                num_heads = min(4, len(weights))  # 限制最多显示4个头

                if num_heads > 1:
                    fig, axes = plt.subplots(num_heads, 1, figsize=(max(10, seq_len / 2), 2 * num_heads))

                    if num_heads == 1:
                        axes = [axes]  # 确保axes是列表

                    for head_idx, head_weights in enumerate(weights[:num_heads]):
                        # 转换为numpy数组并裁剪
                        if isinstance(head_weights, tf.Tensor):
                            attn_weights = head_weights[:seq_len, :seq_len].numpy()
                        else:
                            attn_weights = head_weights[:seq_len, :seq_len]

                            # 创建热图
                        sns.heatmap(
                            attn_weights,
                            ax=axes[head_idx],
                            cmap='viridis',
                            xticklabels=aa_labels[:seq_len],
                            yticklabels=aa_labels[:seq_len],
                            annot=seq_len <= 10,
                            fmt=".2f" if seq_len <= 10 else ""
                        )
                        axes[head_idx].set_title(f'Attention Head {head_idx + 1}')

                    plt.tight_layout()
                    plt.savefig(
                        os.path.join(attn_dir, f"{activity}_multihead_attention_seq{seq_idx + 1}_{timestamp}.png"),
                        dpi=300)
                    plt.close()
                    TData = {
                        'attention_weights': attention_weights["weights"][seq_idx],
                        'num_heads': min(4, len(attention_weights["weights"][seq_idx])),
                        'seq_len': seq_len,
                        'aa_labels': aa_labels,
                        'seq_idx': seq_idx,
                        'activity': activity,
                        'timestamp': timestamp
                    }
                    joblib.dump(TData, os.path.join(attn_dir, f"{activity}_multihead_attention_seq{seq_idx + 1}_{timestamp}.png") + "-.joblib", compress=0)
                    # ====== 4. 新增: 若有不同类型的重要性指标，绘制比较图 ======
            has_comparison_data = False
            col_imp, row_imp, self_imp = None, None, None

            # 检查是否有不同类型的重要性指标
            if is_new_format and "raw_weights" in attention_weights and seq_idx < len(attention_weights["raw_weights"]):
                raw_data = attention_weights["raw_weights"][seq_idx]
                if isinstance(raw_data, dict):
                    if all(k in raw_data for k in ["column_importance", "row_importance", "self_attention"]):
                        col_imp = raw_data["column_importance"][:seq_len]
                        row_imp = raw_data["row_importance"][:seq_len]
                        self_imp = raw_data["self_attention"][:seq_len]
                        has_comparison_data = True

                        # 如果没有现成数据，从注意力矩阵计算
            if not has_comparison_data and attention_matrix is not None:
                # 列和 - 被关注度
                col_imp = np.sum(attention_matrix, axis=0)
                col_imp = col_imp / np.sum(col_imp)

                # 行和 - 关注他人度
                row_imp = np.sum(attention_matrix, axis=1)
                row_imp = row_imp / np.sum(row_imp)

                # 对角线 - 自注意力
                self_imp = np.diag(attention_matrix)
                if np.sum(self_imp) > 0:
                    self_imp = self_imp / np.sum(self_imp)

                has_comparison_data = True

                # 绘制比较图
            if has_comparison_data:
                plt.figure(figsize=(max(10, seq_len / 1.5), 6))

                x = np.arange(seq_len)
                width = 0.25

                plt.bar(x - width, col_imp, width, label='Attention from others', color='skyblue')
                plt.bar(x, row_imp, width, label='Attention to others', color='lightgreen')
                plt.bar(x + width, self_imp, width, label='Attention strength', color='salmon')

                plt.xlabel('AA position')
                plt.ylabel('Normalized importance')
                plt.title(f"{activity} - MD importance comparison of AA positions (Sequence {seq_idx + 1})")
                plt.xticks(x, aa_labels[:seq_len], rotation=0 if seq_len > 10 else 0)
                plt.legend()
                plt.tight_layout()
                plt.savefig(
                    os.path.join(attn_dir, f"{activity}_importance_comparison_seq{seq_idx + 1}_{timestamp}.png"),
                    dpi=300)
                plt.close()
                TData = {
                    'col_imp': col_imp,
                    'row_imp': row_imp,
                    'self_imp': self_imp,
                    'seq_len': seq_len,
                    'aa_labels': aa_labels,
                    'seq_idx': seq_idx,
                    'activity': activity,
                    'timestamp': timestamp
                }
                joblib.dump(TData, os.path.join(attn_dir, f"{activity}_importance_comparison_seq{seq_idx + 1}_{timestamp}.png") + "-.joblib", compress=0)
                # 热图版本
                plt.figure(figsize=(max(8, seq_len * 0.4), 4))

                importance_types = ["Attention from others", "Attention to others", "Attention strength"]
                importance_matrix = np.vstack([col_imp, row_imp, self_imp])

                sns.heatmap(
                    importance_matrix,
                    cmap="YlOrRd",
                    xticklabels=aa_labels[:seq_len],
                    yticklabels=importance_types,
                    annot=seq_len <= 15,
                    fmt=".3f" if seq_len <= 15 else "",
                    cbar_kws={"shrink": 0.8, "label": "importance score"}
                )

                plt.title(f"{activity} - AA position imortance heat-map (Sequence {seq_idx + 1})")
                plt.tight_layout()
                plt.savefig(os.path.join(attn_dir, f"{activity}_importance_heatmap_seq{seq_idx + 1}_{timestamp}.png"),
                            dpi=300)
                plt.close()
                TData = {
                    'col_imp': col_imp,
                    'row_imp': row_imp,
                    'self_imp': self_imp,
                    'seq_len': seq_len,
                    'aa_labels': aa_labels,
                    'importance_types': ["被关注度", "关注他人度", "自注意力强度"],
                    'seq_idx': seq_idx,
                    'activity': activity,
                    'timestamp': timestamp
                }
                joblib.dump(TData, os.path.join(attn_dir, f"{activity}_importance_heatmap_seq{seq_idx + 1}_{timestamp}.png") + "-.joblib", compress=0)
        except Exception as e:
            logger.warning(f"可视化序列 {seq_idx + 1} 的注意力权重时出错: {str(e)}")

            logger.debug(traceback.format_exc())

    logger.info(f"已生成 {num_seqs} 个序列的注意力可视化")
    return

#--------训练单一模型-------------
def train_final_model(balanced_data, activity, encoder_resources,
                      best_params, final_model_config, models_dir, logger, train_paras=None):
    """
    训练单一最终模型，严格遵循顶层配置参数和统一的指标字典格式，
    并增强注意力权重分析功能

    参数:
        balanced_data: 平衡后的训练数据字典
        activity: 活性名称
        encoder_resources: 序列编码资源
        best_params: 最佳超参数
        final_model_config: 最终模型训练配置
        models_dir: 模型保存目录
        logger: 日志记录器
        train_paras: 顶层训练参数配置

    返回:
        model: 训练好的模型
        threshold: 最佳决策阈值
        metrics: 验证集性能指标
        attention_weights: 注意力权重(如果有)
    """
    # ===== 1. 初始化设置 =====
    logger.info(f"开始训练 {activity} 活性的最终单一模型...")

    # 设置目录和参数配置
    figures_dir = setup_directories(models_dir, activity, logger)
    attention_dir = os.path.join(figures_dir, "attention")
    os.makedirs(attention_dir, exist_ok=True)

    params = setup_configuration_final(train_paras, final_model_config, best_params)

    # 提取关键配置
    primary_metric = params["primary_metric"]
    threshold_metric = params["threshold_metric"]
    all_metrics = params["all_metrics"]
    training_config = params["train_config"]["training_config"]
    repeat_runs = final_model_config.get("repeat_runs", 3)

    # 提取训练数据
    X_train = balanced_data["X_train"]
    y_train = balanced_data["y_train"]
    physchem_train = balanced_data.get("physchem_train")

    # 获取编码器资源
    max_len = encoder_resources.get("max_len", 100)
    token_to_index = encoder_resources.get("token_to_index", {})

    # ===== 2. 准备训练和验证集 =====
    # 从训练集分出验证集
    val_size = final_model_config.get("validation_split", 0.1)
    X_train_split, X_val, y_train_split, y_val, physchem_train_split, physchem_val = split_train_val_data(
        X_train, y_train, physchem_train, val_size, logger)

    # ===== 3. 准备记录最佳模型 =====
    best_val_score = -float('inf') if params["train_config"]["training_config"].get("early_stopping", {}).get("mode",
                                                                                                              "max") == "max" else float(
        'inf')
    best_model = None
    best_run_metrics = None
    best_threshold = 0.5
    best_attention_weights = None
    best_history = None

    # ===== 4. 执行多次训练运行 =====
    for run in range(repeat_runs):
        run_start_time = time.time()
        logger.info(f"开始训练运行 {run + 1}/{repeat_runs}...")

        # 设置随机种子
        set_random_seeds(42 + run)

        # 编码序列
        X_train_encoded = encode_sequences(X_train_split, max_len, token_to_index, encoder_resources)
        X_val_encoded = encode_sequences(X_val, max_len, token_to_index, encoder_resources)

        # 构建和编译模型
        model = build_and_compile_model(
            X_train_encoded, physchem_train_split,
            max_len, token_to_index,
            params["train_config"]["model_params"],
            params["train_config"]["train_params"],
            training_config, all_metrics, logger,
            train_paras  # 添加顶层参数，确保可视化注意力层的添加
        )

        # 配置回调函数
        callbacks = setup_training_callbacks_for_run(
            params, run, activity, models_dir, X_train_split, logger)

        # 准备输入数据
        train_inputs, val_inputs = prepare_model_inputs(
            X_train_encoded, X_val_encoded,
            physchem_train_split, physchem_val)

        # 配置训练参数
        batch_size = params["train_config"]["train_params"].get(
            "batch_size", training_config.get("batch_size", 32))
        epochs = params["train_config"]["epochs"]

        # 启用混合精度(如果配置)
        setup_mixed_precision(training_config, logger)

        # 训练模型
        history = train_model(
            model, train_inputs, y_train_split,
            val_inputs, y_val, batch_size,
            epochs, callbacks, logger)

        # 评估模型
        val_pred = evaluate_model(model, val_inputs)

        # 计算最佳阈值
        run_threshold = find_optimal_threshold(
            y_val, val_pred, threshold_metric, logger)

        # 计算性能指标
        metrics_dict = calculate_metrics_for_run(
            y_val, val_pred, run_threshold,
            all_metrics, history, primary_metric,
            val_size, repeat_runs, logger)

        # 使用增强版函数提取注意力权重
        try:
            # 对验证集提取注意力权重
            logger.info(f"提取第{run + 1}次运行的注意力权重...")

            # 选择部分验证样本用于注意力分析
            max_attention_samples = params["vis_config"].get("max_attention_samples", 5)
            val_sample_indices = np.random.choice(
                len(X_val), min(max_attention_samples, len(X_val)), replace=False)
            X_val_sample = [X_val[i] for i in val_sample_indices]
            y_val_sample = y_val[val_sample_indices]

            # 提取注意力权重
            attention_weights = extract_attention_weights(
                model, X_val_sample,
                physchem_val[val_sample_indices] if physchem_val is not None else None,
                encoder_resources, logger, max_attention_samples
            )

            # 记录预测结果与真实标签
            if attention_weights is not None:
                attention_weights["true_labels"] = y_val_sample.tolist()
                attention_weights["predictions"] = val_pred[val_sample_indices].tolist()
        except Exception as e:
            logger.warning(f"提取注意力权重时出错: {str(e)}")
            attention_weights = None

            # 生成增强的可视化
        if params["vis_config"]["save_plots"] and attention_weights is not None:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                run_attention_dir = os.path.join(attention_dir, f"run_{run + 1}")
                os.makedirs(run_attention_dir, exist_ok=True)

                # 使用增强版可视化注意力权重函数
                visualize_attention_weights(
                    attention_weights, encoder_resources,
                    run_attention_dir, f"{activity}_run{run + 1}",
                    timestamp, logger, max_attention_samples
                )

                # 如果配置了注意力-预测相关性分析
                if params["vis_config"].get("analyze_attention_correlation", False):
                    analyze_attention_prediction_correlation(
                        model, X_val_sample,
                        physchem_val[val_sample_indices] if physchem_val is not None else None,
                        attention_weights, run_attention_dir,
                        f"{activity}_run{run + 1}", timestamp, logger
                    )

                logger.info(f"第{run + 1}次运行的注意力可视化已生成")
            except Exception as e:
                logger.warning(f"生成注意力可视化时出错: {str(e)}")

                logger.debug(traceback.format_exc())

                # 检查是否是最佳运行
        es_mode = params["train_config"]["training_config"].get("early_stopping", {}).get("mode", "max")
        val_score = metrics_dict[primary_metric]
        if update_best_model(val_score, best_val_score, es_mode):
            best_val_score = val_score
            best_model = model
            best_run_metrics = metrics_dict
            best_threshold = run_threshold
            best_attention_weights = attention_weights
            best_history = history

            # 对最佳模型进行特别的注意力分析
            try:
                logger.info("对最佳模型进行详细的注意力分析...")
                best_attention_dir = os.path.join(attention_dir, "best_model")
                os.makedirs(best_attention_dir, exist_ok=True)

                # 使用完整验证集进行注意力分析
                max_best_samples = min(10, len(X_val))  # 对最佳模型使用更多样本
                best_sample_indices = np.random.choice(len(X_val), max_best_samples, replace=False)

                # 使用独立的注意力分析函数
                analyze_model_attention(
                    best_model,
                    [X_val[i] for i in best_sample_indices],
                    physchem_val[best_sample_indices] if physchem_val is not None else None,
                    encoder_resources, best_attention_dir,
                    f"{activity}_best_model", logger, max_best_samples
                )
            except Exception as e:
                logger.warning(f"对最佳模型进行注意力分析时出错: {str(e)}")

                # 记录运行时间
        run_end_time = time.time()
        logger.info(f"运行 {run + 1} 完成，耗时: {(run_end_time - run_start_time) / 60:.2f}分钟")

        # ===== 5. 如果没有有效模型，使用最后一个 =====
    if best_model is None:
        logger.warning(f"未找到有效的最佳{activity}模型，使用最后一个训练的模型")
        best_model = model
        best_run_metrics = metrics_dict
        best_threshold = run_threshold
        best_attention_weights = attention_weights

        # ===== 6. 记录最终结果 =====
    logger.info(f"完成{activity}最终模型训练, 重复运行{repeat_runs}次")
    logger.info(f"最佳{primary_metric}: {best_val_score:.4f}")
    logger.info(
        f"最佳模型指标: " + ", ".join([f"{metric}={best_run_metrics.get(metric, 0):.4f}" for metric in all_metrics]))

    # ===== 7. 在最终模型上执行一次完整的注意力分析 =====
    try:
        logger.info("对最终模型执行完整注意力分析...")
        final_attention_dir = os.path.join(figures_dir, "final_attention")
        os.makedirs(final_attention_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 对训练集和验证集样本都进行分析
        train_sample_size = min(5, len(X_train))
        train_indices = np.random.choice(len(X_train), train_sample_size, replace=False)
        train_samples = [X_train[i] for i in train_indices]
        train_physchem = physchem_train[train_indices] if physchem_train is not None else None

        val_sample_size = min(5, len(X_val))
        val_indices = np.random.choice(len(X_val), val_sample_size, replace=False)
        val_samples = [X_val[i] for i in val_indices]
        val_physchem = physchem_val[val_indices] if physchem_val is not None else None

        # 对训练集样本进行分析
        train_attention = extract_attention_weights(
            best_model, train_samples, train_physchem,
            encoder_resources, logger, train_sample_size
        )

        if train_attention is not None:
            visualize_attention_weights(
                train_attention, encoder_resources, final_attention_dir,
                f"{activity}_final_train", timestamp, logger, train_sample_size
            )

            # 对验证集样本进行分析
        val_attention = extract_attention_weights(
            best_model, val_samples, val_physchem,
            encoder_resources, logger, val_sample_size
        )

        if val_attention is not None:
            visualize_attention_weights(
                val_attention, encoder_resources, final_attention_dir,
                f"{activity}_final_val", timestamp, logger, val_sample_size
            )

            # 分别分析正确分类和错误分类样本的注意力
        try:
            logger.info("分别分析正确分类和错误分类样本的注意力...")
            # 获取验证集的预测结果
            val_preds = (evaluate_model(best_model, prepare_model_inputs(
                encode_sequences(X_val, max_len, token_to_index, encoder_resources),
                None, physchem_val, None)[0]) > best_threshold).astype(int)

            # 找出正确和错误分类的样本
            correct_indices = np.where(val_preds == y_val)[0]
            incorrect_indices = np.where(val_preds != y_val)[0]

            if len(correct_indices) > 0:
                # 取最多5个正确分类样本
                correct_sample_size = min(5, len(correct_indices))
                correct_sample_indices = np.random.choice(correct_indices, correct_sample_size, replace=False)

                # 提取样本
                correct_samples = [X_val[i] for i in correct_sample_indices]
                correct_physchem = physchem_val[correct_sample_indices] if physchem_val is not None else None

                # 提取注意力权重
                correct_attention = extract_attention_weights(
                    best_model, correct_samples, correct_physchem,
                    encoder_resources, logger, correct_sample_size
                )

                # 可视化
                if correct_attention is not None:
                    visualize_attention_weights(
                        correct_attention, encoder_resources, final_attention_dir,
                        f"{activity}_correct_prediction", timestamp, logger, correct_sample_size
                    )

            if len(incorrect_indices) > 0:
                # 取最多5个错误分类样本
                incorrect_sample_size = min(5, len(incorrect_indices))
                incorrect_sample_indices = np.random.choice(incorrect_indices, incorrect_sample_size, replace=False)

                # 提取样本
                incorrect_samples = [X_val[i] for i in incorrect_sample_indices]
                incorrect_physchem = physchem_val[incorrect_sample_indices] if physchem_val is not None else None

                # 提取注意力权重
                incorrect_attention = extract_attention_weights(
                    best_model, incorrect_samples, incorrect_physchem,
                    encoder_resources, logger, incorrect_sample_size
                )

                # 可视化
                if incorrect_attention is not None:
                    visualize_attention_weights(
                        incorrect_attention, encoder_resources, final_attention_dir,
                        f"{activity}_incorrect_prediction", timestamp, logger, incorrect_sample_size
                    )
        except Exception as e:
            logger.warning(f"分析正确和错误预测样本的注意力时出错: {str(e)}")

    except Exception as e:
        logger.warning(f"最终注意力分析时出错: {str(e)}")

    return best_model, best_threshold, best_run_metrics, best_attention_weights

# ===== 子函数实现 =====

def split_train_val_data(X_train, y_train, physchem_train, val_size, logger):
    """从训练集中分割出验证集"""
    logger.info(f"从训练集分割{val_size:.0%}的数据作为验证集")

    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=val_size, random_state=42, stratify=y_train
    )

    # 分割理化特性数据（如果有）
    physchem_train_split, physchem_val = None, None
    if physchem_train is not None:
        physchem_train_split, physchem_val = train_test_split(
            physchem_train, test_size=val_size, random_state=42
        )

    return X_train_split, X_val, y_train_split, y_val, physchem_train_split, physchem_val


def train_model(model, train_inputs, y_train, val_inputs, y_val, batch_size, epochs, callbacks, logger):
    """训练模型并返回训练历史"""
    logger.info(f"开始训练 - 批大小: {batch_size}, 最大轮次: {epochs}")

    try:
        # 尝试使用优化的Dataset API
        train_dataset = create_optimized_dataset_fold(train_inputs, y_train, batch_size, is_training=True)
        val_dataset = create_optimized_dataset_fold(val_inputs, y_val, batch_size, is_training=False)

        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        logger.info("使用Dataset API完成训练")
    except Exception as e:
        # 回退到标准fit方法
        logger.warning(f"使用Dataset API训练失败: {str(e)}，回退到标准fit方法")
        history = model.fit(
            train_inputs,
            y_train,
            validation_data=(val_inputs, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

    return history


def calculate_metrics_for_run(y_val, val_pred, threshold, all_metrics, history, primary_metric, val_size, repeat_runs,
                              logger):
    """计算当前运行的性能指标"""
    # 使用阈值进行二分类
    y_pred_binary = (val_pred >= threshold).astype(int)

    # 找到最佳轮次
    monitor = f"val_{primary_metric}" if f"val_{primary_metric}" in history.history else f"val_{primary_metric.lower()}"

    if monitor not in history.history:
        monitor = "val_loss"
        logger.warning(f"找不到{primary_metric}指标，使用val_loss代替")

    best_epoch = np.argmax(history.history[monitor]) if 'val_auc' in monitor else np.argmin(history.history[monitor])

    # 计算混淆矩阵
    cm = confusion_matrix(y_val, y_pred_binary)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)

    # 创建统一的指标字典
    metrics_dict = {
        # 基本性能指标
        'accuracy': accuracy_score(y_val, y_pred_binary),
        'precision': precision_score(y_val, y_pred_binary, zero_division=0),
        'recall': recall_score(y_val, y_pred_binary, zero_division=0),
        'f1': f1_score(y_val, y_pred_binary, zero_division=0),
        'auc': roc_auc_score(y_val, val_pred) if len(np.unique(y_val)) > 1 else 0,
        'threshold': threshold,

        # 训练相关信息
        'best_epoch': best_epoch + 1,  # 记录最佳训练轮次
        'best_epoch_per_fold': None,  # 单一模型没有每折信息

        # 交叉验证特定信息
        'cv_folds': None,  # 单一模型没有交叉验证
        'model_type': 'single',  # 标记这是一个单一模型
        'fold_info': None,  # 单一模型没有折信息

        # 为了保持结构一致，也包含标准差字段
        'std_metrics': {
            'accuracy_std': 0.0,
            'precision_std': 0.0,
            'recall_std': 0.0,
            'f1_std': 0.0,
            'auc_std': 0.0,
            'best_epoch_std': 0.0
        },

        # 单一模型特有信息
        'validation_split': val_size,  # 验证集比例
        'repeat_runs': repeat_runs,  # 重复训练次数
        'confusion_matrix': [[tn, fp], [fn, tp]]  # 保存混淆矩阵
    }

    # 添加其他指标(如果有)
    for metric in all_metrics:
        if metric not in metrics_dict and metric == 'specificity':
            metrics_dict[metric] = tn / (tn + fp) if (tn + fp) > 0 else 0
        elif metric not in metrics_dict and metric == 'balanced_accuracy':
            metrics_dict[metric] = balanced_accuracy_score(y_val, y_pred_binary)

            # 记录日志
    log_line = f"运行验证性能: "
    log_metrics = []
    for metric in all_metrics:
        if metric in metrics_dict:
            log_metrics.append(f"{metric}={metrics_dict[metric]:.4f}")
    log_line += ", ".join(log_metrics)
    log_line += f", 阈值={threshold:.4f}, 最佳轮次={best_epoch + 1}"
    logger.info(log_line)

    return metrics_dict


def setup_training_callbacks_for_run(params, run, activity, models_dir, X_train, logger):
    """配置单次训练运行的回调函数"""
    callbacks = []

    # 提取参数
    training_config = params["train_config"]["training_config"]
    train_params = params["train_config"]["train_params"]
    epochs = params["train_config"]["epochs"]

    # 获取早停配置
    early_stopping_config = training_config.get("early_stopping", {})
    primary_metric = params["primary_metric"]
    monitor = early_stopping_config.get("monitor", f"val_{primary_metric}")
    es_patience = early_stopping_config.get("patience", params["train_config"]["patience"])
    restore_best = early_stopping_config.get("restore_best", True)
    es_mode = early_stopping_config.get("mode", "max")

    # 早停回调
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=es_patience,
        restore_best_weights=restore_best,
        mode=es_mode
    )
    callbacks.append(early_stopping)

    # 获取学习率调度器配置
    lr_config = training_config.get("lr_scheduler", {})
    lr_type = lr_config.get("type", "reduceonplateau")
    lr_factor = lr_config.get("factor", 0.2)
    lr_patience = lr_config.get("patience", es_patience // 2)
    min_lr = lr_config.get("min_lr", 1e-6)
    learning_rate = train_params.get("learning_rate", training_config.get("learning_rate", 1e-4))

    # 配置学习率调度器
    if lr_type.lower() == "reduceonplateau":
        reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=lr_factor,
            patience=lr_patience,
            min_lr=min_lr,
            mode=es_mode
        )
        callbacks.append(reduce_lr)
        logger.info(f"使用ReduceLROnPlateau学习率调度器，monitor={monitor}, factor={lr_factor}")

    elif lr_type.lower() == "cosine":
        # 计算总训练步数
        batch_size = train_params.get("batch_size", training_config.get("batch_size", 32))
        steps_per_epoch = len(X_train) // batch_size + 1
        total_steps = epochs * steps_per_epoch

        # 余弦退火学习率
        cosine_decay = tf.keras.optimizers.schedules.CosineDecayRestarts(
            initial_learning_rate=learning_rate,
            first_decay_steps=total_steps,
            alpha=min_lr / learning_rate  # 最小学习率比例
        )

        # 创建学习率监控回调
        lr_monitor = tf.keras.callbacks.LearningRateScheduler(
            lambda epoch: cosine_decay(epoch * steps_per_epoch)
        )
        callbacks.append(lr_monitor)
        logger.info(f"使用余弦退火学习率调度器，初始学习率={learning_rate}, 最小学习率={min_lr}")

    elif lr_type.lower() == "warmup":
        # 获取预热步数
        warmup_steps = training_config.get("lr_warmup_steps", 1000)
        batch_size = train_params.get("batch_size", training_config.get("batch_size", 32))
        steps_per_epoch = len(X_train) // batch_size + 1
        total_steps = epochs * steps_per_epoch

        # 定义预热+衰减的学习率函数
        def warmup_cosine_decay_fn(epoch, lr):
            step = epoch * steps_per_epoch
            if step < warmup_steps:
                # 线性预热
                return learning_rate * (step / warmup_steps)
            else:
                # 余弦衰减
                progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                cosine_decay = 0.5 * (1 + np.cos(np.pi * progress))
                return learning_rate * (min_lr / learning_rate +
                                        cosine_decay * (1 - min_lr / learning_rate))

        lr_scheduler = tf.keras.callbacks.LearningRateScheduler(warmup_cosine_decay_fn)
        callbacks.append(lr_scheduler)
        logger.info(f"使用预热+余弦衰减学习率调度器，预热步数={warmup_steps}")

        # 模型检查点
    checkpoint_path = os.path.join(models_dir, f"{activity}_run{run + 1}_best.h5")
    model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        monitor=monitor,
        save_best_only=True,
        mode=es_mode
    )
    callbacks.append(model_checkpoint)

    return callbacks


def extract_attention_weights_for_run(model, X_train_encoded, physchem_train_split, encoder_resources, logger):
    """提取当前运行的注意力权重"""
    try:
        sample_size = min(5, len(X_train_encoded))
        sample_indices = np.random.choice(len(X_train_encoded), sample_size, replace=False)
        sample_X = X_train_encoded[sample_indices]
        sample_physchem = physchem_train_split[sample_indices] if physchem_train_split is not None else None

        attention_weights = extract_attention_weights(
            model=model,
            X_sample=sample_X,
            physchem_sample=sample_physchem,
            encoder_resources=encoder_resources,
            logger=logger
        )
        return attention_weights
    except Exception as e:
        logger.warning(f"提取注意力权重时出错: {str(e)}")
        return None


def generate_run_visualizations(run, activity, figures_dir, metrics_dict, y_val, val_pred,
                                attention_weights, history, params, encoder_resources, logger):
    """生成当前运行的可视化"""
    # 提取配置
    vis_config = params["vis_config"]
    font_size = vis_config["font_size"]

    # 创建运行图表目录
    run_figures_dir = os.path.join(figures_dir, f"run_{run + 1}")
    os.makedirs(run_figures_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    primary_metric = params["primary_metric"]
    threshold = metrics_dict["threshold"]
    y_pred_binary = (val_pred >= threshold).astype(int)

    # 训练历史图
    if vis_config["plot_history"]:
        try:
            plt.figure(figsize=(12, 5))
            plt.rcParams.update({'font.size': font_size})

            # 损失曲线
            plt.subplot(1, 2, 1)
            plt.plot(history.history['loss'], label='Training Loss')
            plt.plot(history.history['val_loss'], label='Validation Loss')
            best_epoch = metrics_dict['best_epoch'] - 1  # 调整为0-索引
            plt.axvline(x=best_epoch, color='r', linestyle='--', label='Best Epoch')
            plt.title(f'{activity} - Loss Curves')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()

            # 主要指标曲线
            plt.subplot(1, 2, 2)
            metric_key = primary_metric.lower()
            train_metric_key = metric_key if metric_key in history.history else f"{metric_key}"
            val_metric_key = f"val_{metric_key}" if f"val_{metric_key}" in history.history else f"val_{train_metric_key}"

            if train_metric_key in history.history:
                plt.plot(history.history[train_metric_key], label=f'Training {primary_metric.upper()}')
            if val_metric_key in history.history:
                plt.plot(history.history[val_metric_key], label=f'Validation {primary_metric.upper()}')

            plt.axvline(x=best_epoch, color='r', linestyle='--', label='Best Epoch')
            plt.title(f'{activity} - {primary_metric.upper()} Curves')
            plt.xlabel('Epoch')
            plt.ylabel(primary_metric.upper())
            plt.legend()

            plt.tight_layout()
            plt.savefig(os.path.join(run_figures_dir, f"{activity}_training_history_{timestamp}.png"), dpi=300)
            plt.close()
            TData = {
                'history_loss': history.history['loss'],
                'history_val_loss': history.history.get('val_loss', None),
                'best_epoch_index': metrics_dict['best_epoch'] - 1,
                'primary_metric': primary_metric,
                'activity': activity,
                'font_size': font_size,
                'run_figures_dir': run_figures_dir,
                'timestamp': timestamp,
                # Determine primary metric keys with fallback logic:
                'train_metric_values': history.history.get(primary_metric.lower()) or history.history.get(
                    primary_metric),
                'val_metric_values': history.history.get(f'val_{primary_metric.lower()}') or history.history.get(
                    f'val_{primary_metric}'),
            }
            joblib.dump(TData, os.path.join(run_figures_dir, f"{activity}_training_history_{timestamp}.png") + "-.joblib", compress=0)
        except Exception as e:
            logger.warning(f"生成训练历史图表时出错: {str(e)}")

            # ROC曲线
    if vis_config["plot_roc"] and 'auc' in params["all_metrics"]:
        try:
            fpr, tpr, _ = roc_curve(y_val, val_pred)
            roc_auc = roc_auc_score(y_val, val_pred) if len(np.unique(y_val)) > 1 else 0

            plt.figure(figsize=(8, 6))
            plt.rcParams.update({'font.size': font_size})
            plt.plot(fpr, tpr, lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
            plt.plot([0, 1], [0, 1], 'k--', lw=2)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'{activity} - ROC Curve')
            plt.legend(loc="lower right")
            plt.savefig(os.path.join(run_figures_dir, f"{activity}_roc_curve_{timestamp}.png"), dpi=300)
            plt.close()
            TData = {
                'fpr': fpr,
                'tpr': tpr,
                'roc_auc': roc_auc,
                'y_val': y_val,
                'val_pred': val_pred,
                'font_size': font_size,
                'activity': activity,
                'run_figures_dir': run_figures_dir,
                'timestamp': timestamp
            }
            joblib.dump(TData, os.path.join(run_figures_dir, f"{activity}_roc_curve_{timestamp}.png") + "-.joblib", compress=0)
        except Exception as e:
            logger.warning(f"生成ROC曲线时出错: {str(e)}")

            # 精确率-召回率曲线
    if vis_config["plot_pr"]:
        try:
            precision, recall, _ = precision_recall_curve(y_val, val_pred)
            f1_scores = 2 * precision * recall / (precision + recall + 1e-7)
            max_f1_idx = np.argmax(f1_scores)
            max_f1 = f1_scores[max_f1_idx]

            plt.figure(figsize=(8, 6))
            plt.rcParams.update({'font.size': font_size})
            plt.plot(recall, precision, lw=2, label=f'PR curve (F1 = {max_f1:.4f})')
            plt.scatter(recall[max_f1_idx], precision[max_f1_idx], marker='o', color='red',
                        label=f'Best threshold (F1={max_f1:.4f})')
            plt.axhline(y=sum(y_val) / len(y_val), color='r', linestyle='--',
                        label=f'Baseline (Pos rate={sum(y_val) / len(y_val):.4f})')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('Recall')
            plt.ylabel('Precision')
            plt.title(f'{activity} - Precision-Recall Curve')
            plt.legend(loc="lower left")
            plt.savefig(os.path.join(run_figures_dir, f"{activity}_pr_curve_{timestamp}.png"), dpi=300)
            plt.close()
            TData = {
                'precision': precision,
                'recall': recall,
                'f1_scores': f1_scores,
                'max_f1_idx': max_f1_idx,
                'max_f1': max_f1,
                'baseline_pos_rate': sum(y_val) / len(y_val),
                'y_val': y_val,
                'val_pred': val_pred,
                'font_size': font_size,
                'activity': activity,
                'run_figures_dir': run_figures_dir,
                'timestamp': timestamp
            }
            joblib.dump(TData, os.path.join(run_figures_dir, f"{activity}_pr_curve_{timestamp}.png") + "-.joblib", compress=0)
        except Exception as e:
            logger.warning(f"生成精确率-召回率曲线时出错: {str(e)}")

            # 混淆矩阵
    if vis_config["plot_cm"]:
        try:
            cm = confusion_matrix(y_val, y_pred_binary)
            plt.figure(figsize=(8, 6))
            plt.rcParams.update({'font.size': font_size})

            # 使用seaborn绘制更漂亮的混淆矩阵
            try:
                import seaborn as sns
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                            xticklabels=['Negative', 'Positive'],
                            yticklabels=['Negative', 'Positive'])
            except ImportError:
                plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                plt.colorbar()
                plt.xticks([0, 1], ['Negative', 'Positive'])
                plt.yticks([0, 1], ['Negative', 'Positive'])

                # 在单元格中添加数值
                thresh = cm.max() / 2.
                for i in range(cm.shape[0]):
                    for j in range(cm.shape[1]):
                        plt.text(j, i, format(cm[i, j], 'd'),
                                 ha="center", va="center",
                                 color="white" if cm[i, j] > thresh else "black")

            plt.xlabel('Predicted label')
            plt.ylabel('True label')
            plt.title(f'{activity} - Confusion Matrix')
            plt.tight_layout()
            plt.savefig(os.path.join(run_figures_dir, f"{activity}_confusion_matrix_{timestamp}.png"), dpi=300)
            plt.close()
            TData = {
                'confusion_matrix': cm,
                'y_val': y_val,
                'y_pred_binary': y_pred_binary,
                'font_size': font_size,
                'activity': activity,
                'run_figures_dir': run_figures_dir,
                'timestamp': timestamp
            }
            joblib.dump(TData, os.path.join(run_figures_dir, f"{activity}_confusion_matrix_{timestamp}.png") + "-.joblib", compress=0)
        except Exception as e:
            logger.warning(f"生成混淆矩阵时出错: {str(e)}")

            # 如果有注意力权重，绘制注意力可视化
    if attention_weights is not None and vis_config.get("plot_attention", True):
        try:
            visualize_attention_weights(
                attention_weights=attention_weights,
                encoder_resources=encoder_resources,
                save_dir=run_figures_dir,
                activity=activity,
                timestamp=timestamp,
                logger=logger
            )
        except Exception as e:
            logger.warning(f"生成注意力可视化时出错: {str(e)}")


def update_best_model(val_score, best_val_score, es_mode):
    """根据评估模式确定是否更新最佳模型"""
    if es_mode == 'max':
        return val_score > best_val_score
    else:  # min mode
        return val_score < best_val_score


def save_best_model_and_config(model, models_dir, activity, metrics_dict, model_params, train_params,
                               threshold, encoder_resources, final_model_config, logger):
    """保存最佳模型和配置信息"""
    try:
        # 保存模型
        best_model_path = os.path.join(models_dir, f"{activity}_best_model.h5")
        model.save(best_model_path)
        logger.info(f"已保存最佳模型到 {best_model_path}")

        # 保存模型配置信息
        model_info = {
            "activity": activity,
            "metrics": metrics_dict,
            "model_params": model_params,
            "train_params": train_params,
            "threshold": threshold,
            "encoder_resources": {k: v for k, v in encoder_resources.items() if k != 'tokenizer'},
            "training_config": final_model_config,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        with open(os.path.join(models_dir, f"{activity}_model_info.pkl"), 'wb') as f:
            pickle.dump(model_info, f)
        logger.info(f"已保存模型配置信息到 {os.path.join(models_dir, f'{activity}_model_info.pkl')}")
    except Exception as e:
        logger.error(f"保存最佳模型和配置信息时出错: {str(e)}")


def setup_directories(models_dir, activity, logger):
    """设置模型和图表目录"""
    os.makedirs(models_dir, exist_ok=True)

    # 创建图表目录
    figures_dir = os.path.join(models_dir, "figures", activity)
    os.makedirs(figures_dir, exist_ok=True)
    logger.info(f"已创建目录: {figures_dir}")

    return figures_dir


def setup_configuration_final(train_paras, final_model_config, best_params):
    """设置训练参数配置"""
    # 如果没有提供全局参数，使用默认配置
    if train_paras is None:
        train_paras = {
            "metrics": {
                "primary": "auc",
                "threshold_metric": "f1",
                "all_metrics": ["accuracy", "precision", "recall", "f1", "auc"]
            },
            "visualization": {
                "save_individual_plots": True,
                "plot_roc_curves": True,
                "plot_precision_recall": True,
                "plot_confusion_matrix": True,
                "plot_training_history": True
            },
            "training": {
                "batch_size": 32,
                "learning_rate": 1e-4,
                "optimizer": "adam",
                "early_stopping": {
                    "monitor": "val_auc",
                    "patience": 10,
                    "restore_best": True,
                    "mode": "max"
                },
                "lr_scheduler": {
                    "type": "reduceonplateau",
                    "factor": 0.2,
                    "patience": 5,
                    "min_lr": 1e-6
                },
                "mixed_precision": False
            }
        }

        # 获取指标配置
    metrics_config = train_paras.get("metrics", {})
    primary_metric = metrics_config.get("primary", "auc")
    threshold_metric = metrics_config.get("threshold_metric", "f1")
    all_metrics = metrics_config.get("all_metrics", ["accuracy", "precision", "recall", "f1", "auc"])

    # 获取可视化配置
    vis_config = train_paras.get("visualization", {})
    save_plots = vis_config.get("save_individual_plots", True)
    plot_roc = vis_config.get("plot_roc_curves", True)
    plot_pr = vis_config.get("plot_precision_recall", True)
    plot_cm = vis_config.get("plot_confusion_matrix", True)
    plot_history = vis_config.get("plot_training_history", True)
    plot_feature_importance = vis_config.get("plot_feature_importance", True)
    font_size = train_paras.get("FontSize", 12)  # 字体大小

    # 从best_params中提取模型和训练参数
    model_params = best_params.get("model_architecture", {})
    train_params = best_params.get("training", {})

    # 整合配置
    params = {
        "primary_metric": primary_metric,
        "threshold_metric": threshold_metric,
        "all_metrics": all_metrics,
        "vis_config": {
            "save_plots": save_plots,
            "plot_roc": plot_roc,
            "plot_pr": plot_pr,
            "plot_cm": plot_cm,
            "plot_history": plot_history,
            "plot_feature_importance": plot_feature_importance,
            "font_size": font_size
        },
        "train_config": {
            "epochs": final_model_config.get("epochs", 100),
            "patience": final_model_config.get("patience", 20),
            "model_params": model_params,
            "train_params": train_params,
            "training_config": train_paras.get("training", {})
        }
    }

    return params



#--------------------------全局测试数据集表现评价--------------------------------------
def evaluate_activity_model(
        model, threshold, X_test, y_test,
        physchem_test=None,
        encoder_resources=None,
        activity=None,
        attention_weights=None,
        figures_dir=None,
        visualization_params={},
        logger=None):
    """
    评估模型在测试集上的性能并生成可视化
    参数:
        model: 训练好的模型
        threshold: 决策阈值
        X_test: 测试集序列数据
        y_test: 测试集标签 (针对特定活性的一维数组)
        physchem_test: 测试集理化特性数据 (可选)
        encoder_resources: 序列编码资源 (可选)
        activity: 活性名称
        attention_weights: 注意力权重 (可选，用于可视化)
        figures_dir: 图表保存目录
        visualization_params: 可视化参数
        logger: 日志记录器

    返回:
        metrics_dict: 包含测试性能指标的字典
        vis_paths: 生成的可视化文件路径字典 (可选)
    """
    if logger is None:
        logger = type('', (), {'info': print, 'warning': print})

        # 确保输出目录存在
    if figures_dir and not os.path.exists(figures_dir):
        os.makedirs(figures_dir)

        # 准备模型输入
    if encoder_resources and not isinstance(X_test[0], (list, np.ndarray)):
        # 如果X_test是原始序列且提供了编码资源，进行编码
        max_len = encoder_resources.get("max_len", 100)
        token_to_index = encoder_resources.get("token_to_index", {})
        X_test_encoded = encode_sequences(X_test, max_len, token_to_index, encoder_resources)
    else:
        # 已经是编码后的数据
        X_test_encoded = X_test

        # 准备模型输入
    if physchem_test is not None:
        test_inputs = [X_test_encoded, physchem_test]
    else:
        test_inputs = X_test_encoded

        # 获取模型预测
    raw_pred= model.predict(test_inputs)
    test_pred=raw_pred[0]
    test_pred_binary = (test_pred > threshold).astype(int)
    attn_pred = raw_pred[1]
    # 计算性能指标
    accuracy = accuracy_score(y_test, test_pred_binary)
    precision = precision_score(y_test, test_pred_binary, zero_division=0)
    recall = recall_score(y_test, test_pred_binary, zero_division=0)
    f1 = f1_score(y_test, test_pred_binary, zero_division=0)

    # 计算特异性 (Specificity)
    tn, fp, fn, tp = confusion_matrix(y_test, test_pred_binary).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    # 只有当有两个类别时才计算AUC
    if len(np.unique(y_test)) > 1:
        auc = roc_auc_score(y_test, test_pred)
    else:
        auc = 0
        logger.warning("测试集中只有一个类别，无法计算AUC")

        # 计算混淆矩阵
    conf_matrix = confusion_matrix(y_test, test_pred_binary)

    # 创建指标字典
    metrics_dict = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'specificity': specificity,  # 添加特异性指标
        'f1': f1,
        'auc': auc,
        'threshold': threshold,
        'confusion_matrix': conf_matrix.tolist(),
        'dataset': 'test',
        'sample_count': len(y_test),
        'positive_count': int(np.sum(y_test)),
        'positive_rate': float(np.sum(y_test)) / len(y_test) if len(y_test) > 0 else 0,
    }

    # 初始化可视化路径字典
    vis_paths = {}

    # 生成可视化（如果指定了图表目录）
    if figures_dir:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 绘制ROC曲线
        if len(np.unique(y_test)) > 1:  # 只有在有两个类别时才绘制ROC
            fpr, tpr, _ = roc_curve(y_test, test_pred)

            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'AUC = {auc:.4f}')
            plt.plot([0, 1], [0, 1], 'k--')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'ROC Curve - {activity}')
            plt.legend()

            roc_path = os.path.join(figures_dir, f"{activity}_roc_{timestamp}.png")
            plt.savefig(roc_path)
            plt.close()
            TData = {
                'fpr': fpr,
                'tpr': tpr,
                'auc': auc,
                'y_test': y_test,
                'test_pred': test_pred,
                'activity': activity,
                'figures_dir': figures_dir,
                'timestamp': timestamp
            }
            joblib.dump(TData, roc_path + "-.joblib", compress=0)
            vis_paths['roc_curve'] = roc_path

            # 绘制混淆矩阵
        plt.figure(figsize=(6, 6))

        sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Negative', 'Positive'],
                    yticklabels=['Negative', 'Positive'])
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.title(f'Confusion Matrix - {activity}')

        cm_path = os.path.join(figures_dir, f"{activity}_confusion_matrix_{timestamp}.png")
        plt.savefig(cm_path)
        plt.close()
        TData = {
            'conf_matrix': conf_matrix,
            'activity': activity,
            'figures_dir': figures_dir,
            'timestamp': timestamp
        }
        joblib.dump(TData, cm_path + "-.joblib", compress=0)
        vis_paths['confusion_matrix'] = cm_path
        # 如果调用方没提供 attention_weights，就用模型输出
        # 如果提供了注意力权重，尝试生成注意力可视化
        if attention_weights is not None and attention_weights.get("has_attention", False):
            logger.info(f"开始为活性 {activity} 生成注意力可视化...")
            try:
                # 如果没有提供明确的注意力权重，则尝试从模型中提取
                if "weights" not in attention_weights:
                    # 查找模型中的注意力层
                    attention_layer = None
                    for layer in model.layers:
                        if 'attention' in layer.name.lower():
                            attention_layer = layer
                            break

                    if attention_layer:
                        logger.info(f"在模型中找到注意力层: {attention_layer.name}")
                        # 创建提取注意力权重的模型
                        attention_model = tf.keras.Model(
                            inputs=model.inputs,
                            outputs=attention_layer.output
                        )

                        # 选择一些样本进行注意力可视化
                        # 优先选择正例样本，因为它们通常更具解释价值
                        positive_indices = np.where(y_test == 1)[0]
                        if len(positive_indices) >= 3:
                            vis_indices = positive_indices[:3]  # 最多3个正例
                        else:
                            # 如果正例不足，加入一些负例，总共不超过5个样本
                            negative_indices = np.where(y_test == 0)[0]
                            vis_indices = np.concatenate([
                                positive_indices,
                                negative_indices[:min(5 - len(positive_indices), len(negative_indices))]
                            ])

                        if len(vis_indices) > 0:
                            # 准备可视化样本的输入
                            if isinstance(test_inputs, list):
                                vis_inputs = [x[vis_indices] for x in test_inputs]
                            else:
                                vis_inputs = test_inputs[vis_indices]

                                # 获取注意力权重
                            attention_output = attention_model.predict(vis_inputs)

                            # 注意力权重可能有不同的格式，处理不同情况
                            if isinstance(attention_output, list):
                                # 有些模型可能返回多个输出，第二个通常是注意力权重
                                attention_weights_data = attention_output[1] if len(attention_output) > 1 else \
                                attention_output[0]
                            else:
                                attention_weights_data = attention_output

                                # 为每个选定样本生成注意力可视化
                            plt.figure(figsize=(12, len(vis_indices) * 3))

                            for i, idx_in_subset in enumerate(range(len(vis_indices))):
                                idx = vis_indices[idx_in_subset]

                                # 获取原始序列
                                seq = X_test[idx]

                                # 将序列转换为可读形式
                                if isinstance(seq, str):
                                    seq_str = seq
                                else:
                                    # 尝试将数字序列转换为字符序列
                                    if encoder_resources and "token_to_index" in encoder_resources:
                                        index_to_token = {v: k for k, v in encoder_resources["token_to_index"].items()}
                                        seq_str = ''.join([index_to_token.get(int(idx), 'X') for idx in seq if idx > 0])
                                    else:
                                        # 如果没有编码资源，使用数字表示
                                        seq_str = ''.join([str(int(idx)) for idx in seq if idx > 0])

                                        # 处理注意力权重数据以适合可视化
                                # 注意力权重可能有多种形状：[batch, seq_len, seq_len]或[batch, heads, seq_len, seq_len]
                                if len(attention_weights_data.shape) == 3:  # [batch, seq_len, seq_len]
                                    sample_attn = attention_weights_data[idx_in_subset]
                                elif len(attention_weights_data.shape) == 4:  # [batch, heads, seq_len, seq_len]
                                    # 平均所有注意力头的权重
                                    sample_attn = np.mean(attention_weights_data[idx_in_subset], axis=0)
                                elif len(attention_weights_data.shape) == 2:  # [batch, seq_len]
                                    # 可能是权重向量而非矩阵，转为对角矩阵便于可视化
                                    weights = attention_weights_data[idx_in_subset]
                                    seq_len = min(len(seq_str), len(weights))
                                    sample_attn = np.zeros((seq_len, seq_len))
                                    for j in range(seq_len):
                                        sample_attn[j, j] = weights[j]
                                else:
                                    logger.warning(f"无法处理的注意力权重形状: {attention_weights_data.shape}")
                                    continue

                                    # 截取到序列长度
                                seq_len = min(len(seq_str), sample_attn.shape[0])
                                sample_attn = sample_attn[:seq_len, :seq_len]

                                # 子图设置
                                plt.subplot(len(vis_indices), 1, i + 1)

                                # 绘制热图
                                sns.heatmap(sample_attn,
                                            xticklabels=list(seq_str[:seq_len]),
                                            yticklabels=list(seq_str[:seq_len]),
                                            cmap='viridis',
                                            vmin=0, vmax=np.max(sample_attn))

                                plt.title(f"sample {idx} - true-label: {'positive' if y_test[idx] == 1 else 'negative'}, "
                                          f"Predict: {test_pred[idx][0]:.4f} ({'positive' if test_pred_binary[idx][0] == 1 else 'negative'})")

                                # 保存图像
                            plt.tight_layout()
                            attention_path = os.path.join(figures_dir, f"{activity}_attention_{timestamp}.png")
                            plt.savefig(attention_path)
                            plt.close()
                            TData = {
                                'vis_indices': vis_indices,
                                'attention_weights_data_shape': attention_weights_data.shape,
                                'attention_weights_data': attention_weights_data,
                                'X_test': X_test,
                                'y_test': y_test,
                                'test_pred': test_pred,
                                'test_pred_binary': test_pred_binary,
                                'encoder_resources': encoder_resources,
                                'figures_dir': figures_dir,
                                'activity': activity,
                                'timestamp': timestamp
                            }
                            joblib.dump(TData, attention_path + "-.joblib", compress=0)
                            vis_paths['attention_plot'] = attention_path

                            logger.info(f"已生成注意力可视化并保存至: {attention_path}")
                    else:
                        logger.warning(f"在模型中未找到注意力层，无法生成注意力可视化")

                        # 如果已经提供了预计算的注意力权重，直接使用
                else:
                    # 根据具体的attention_weights["weights"]结构实现可视化
                    # 此处代码与上面类似，但使用预先计算的权重
                    pass

            except Exception as e:
                logger.warning(f"生成注意力可视化时出错: {str(e)}")
                logger.warning(traceback.format_exc())
        elif attn_pred is not None:
            # ------- 选可视化样本索引 ---------------------------------
            pos_idx = np.where(y_test == 1)[0]
            if len(pos_idx) >= 3:
                vis_idx = pos_idx[:3]
            else:
                neg_idx = np.where(y_test == 0)[0]
                vis_idx = np.concatenate([pos_idx,
                                          neg_idx[:min(5 - len(pos_idx), len(neg_idx))]])
            if len(vis_idx) == 0:
                logger.warning("找不到可视化样本，跳过注意力可视化")
            else:
                # ------- 直接切片 attn_pred ----------------------------
                attn_subset = attn_pred[vis_idx]

                plt.figure(figsize=(12, len(vis_idx) * 3))
                for plot_i, (glob_i, att_mat) in enumerate(zip(vis_idx, attn_subset)):
                    seq = X_test[glob_i]

                    # 把序列转成字符
                    if isinstance(seq, str):
                        seq_str = seq
                    else:
                        if encoder_resources and "token_to_index" in encoder_resources:
                            idx2tok = {v: k for k, v in encoder_resources["token_to_index"].items()}
                            seq_str = ''.join([idx2tok.get(int(x), 'X') for x in seq if x > 0])
                        else:
                            seq_str = ''.join([str(int(x)) for x in seq if x > 0])

                            # ----- 处理不同形状的注意力张量 ----------------------

                    def to_square_att_matrix(att):
                        """
                        将任意形状的注意力张量压缩成 (L,L) 方阵：
                        – 若 ndim > 2 : 逐步对第 0 维取平均，直到剩 2 维
                        – 若得到 (L,) 向量 : 转成对角矩阵
                        """
                        att = np.asarray(att)

                        # 连续压缩，直到二维
                        while att.ndim > 2:
                            att = att.mean(axis=0)

                            # 1 维 → 对角阵
                        if att.ndim == 1:
                            L = att.shape[0]
                            m = np.zeros((L, L))
                            np.fill_diagonal(m, att)
                            att = m

                        return att
                        # -------- 关键修改 ----------
                    att_mat = to_square_att_matrix(att_mat)
                    # --------------------------------
                    L = min(len(seq_str), att_mat.shape[0])
                    att_mat = att_mat[:L, :L]

                        # ----- 绘图 -----------------------------------------
                    plt.subplot(len(vis_idx), 1, plot_i + 1)
                    sns.heatmap(att_mat,
                                xticklabels=list(seq_str[:L]),
                                yticklabels=list(seq_str[:L]),
                                cmap='viridis',
                                vmin=0,
                                vmax=np.max(att_mat))
                    plt.title(f"sample {glob_i} | true:{y_test[glob_i]} "
                              f"| predict:{test_pred[glob_i][0]:.4f} "
                              f"({'positive' if test_pred_binary[glob_i][0] == 1 else 'negative'})")

                plt.tight_layout()
                attention_path = os.path.join(figures_dir,
                                              f"{activity}_attention_{timestamp}.png")
                plt.savefig(attention_path)
                plt.close()
                TData = {
                    'vis_idx': vis_idx,
                    'attn_subset': attn_subset,
                    'X_test': X_test,
                    'encoder_resources': encoder_resources,
                    'y_test': y_test,
                    'test_pred': test_pred,
                    'test_pred_binary': test_pred_binary,
                    'figures_dir': figures_dir,
                    'activity': activity,
                    'timestamp': timestamp
                }
                joblib.dump(TData, attention_path + "-.joblib", compress=0)
                vis_paths['attention_plot'] = attention_path
                logger.info(f"已保存注意力可视化 → {attention_path}")
    elif visualization_params.get("analyze_peptide_contributions", False):
            try:
                logger.info(f"尝试通过扰动分析生成序列位置重要性图...")
                # 这里可以调用一个序列扰动分析函数来评估位置重要性
                # 该功能将在另一个位置实现
            except Exception as e:
                logger.warning(f"生成序列位置重要性图时出错: {str(e)}")

    return metrics_dict, vis_paths
#--------------------------分析特征重要性--------------------------------------
def analyze_feature_importance(model, X_train, y_train, physchem_train, physchem_features,
                               activity, model_dir, encoder_resources, threshold=0.5,
                               train_paras=None, logger=None):
    """
    分析模型对序列和理化特性的重要性，使用排列重要性和SHAP值

    参数:
        model: 训练好的模型
        X_train: 训练集序列数据
        y_train: 训练集标签
        physchem_train: 训练集理化特性数据
        physchem_features: 理化特性名称列表
        activity: 活性名称
        model_dir: 模型和结果保存路径
        encoder_resources: 序列编码资源
        threshold: 模型决策阈值
        train_paras: 顶层训练参数配置
        logger: 日志记录器

    返回:
        feature_importance_results: 特征重要性分析结果的字典
    """
    # 初始化日志和配置
    logger = _init_logger(logger)
    train_paras, vis_config, physchem_config, font_size = _parse_config(train_paras)

    # 检查是否需要计算特征重要性
    if not physchem_config.get("feature_importance", True):
        logger.info("特征重要性分析已在配置中禁用")
        return None

        # 创建结果目录
    figures_dir, timestamp = _create_output_directories(model_dir, activity)

    logger.info(f"开始{activity}活性模型的特征重要性分析...")

    # 初始化结果字典
    feature_importance_results = {
        "activity": activity,
        "timestamp": timestamp,
        "permutation_importance": {},
        "shap_values": {},
        "feature_lists": {},
        "feature_rankings": {}
    }

    # 准备数据
    X_encoded, X_encoded_sample, y_train_sample, physchem_train_sample, inputs_sample = \
        _prepare_data_for_analysis(X_train, y_train, physchem_train, encoder_resources, logger)

    # 1. 分析理化特性重要性
    if physchem_train is not None and len(physchem_features) > 0:
        physchem_importance_results = _analyze_physchem_importance(
            model, X_encoded_sample, physchem_train_sample, y_train_sample,
            physchem_features, activity, figures_dir, timestamp,
            vis_config, font_size, logger
        )
        if physchem_importance_results:
            feature_importance_results["permutation_importance"]["physchem"] = physchem_importance_results.get(
                "importance")
            feature_importance_results["feature_rankings"]["physchem"] = physchem_importance_results.get("rankings")

            # 2. 分析氨基酸位置重要性
    position_importance_results = _analyze_position_importance(
        model, X_encoded_sample, physchem_train_sample, y_train_sample,
        encoder_resources, activity, figures_dir, timestamp,
        vis_config, font_size, logger
    )
    if position_importance_results:
        feature_importance_results["permutation_importance"]["position"] = position_importance_results.get("importance")
        feature_importance_results["feature_rankings"]["position"] = position_importance_results.get("rankings")

        # 3. 分析氨基酸类型重要性
    aa_importance_results = _analyze_amino_acid_importance(
        model, X_encoded_sample, physchem_train_sample, y_train_sample,
        X_train, encoder_resources, activity, figures_dir, timestamp,
        vis_config, font_size, logger
    )
    if aa_importance_results:
        feature_importance_results["permutation_importance"]["amino_acid"] = aa_importance_results.get("importance")
        feature_importance_results["feature_rankings"]["amino_acid"] = aa_importance_results.get("rankings")

        # 4. 尝试计算SHAP值
    shap_results = _calculate_shap_values(
        model, X_encoded_sample, physchem_train_sample,
        physchem_features, activity, figures_dir, timestamp,
        vis_config, logger
    )
    if shap_results:
        feature_importance_results["shap_values"] = shap_results

        # 5. 保存结果
    _save_importance_results(feature_importance_results, model_dir, activity, timestamp, logger)

    return feature_importance_results


def _init_logger(logger=None):
    """初始化日志记录器"""
    if logger is None:
        logger = logging.getLogger("feature_importance")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
    return logger


def _parse_config(train_paras=None):
    """解析配置参数"""
    if train_paras is None:
        train_paras = {
            "visualization": {
                "save_individual_plots": True,
                "plot_feature_importance": True,
                "interactive_plots": False
            },
            "physicochemical_features": {
                "enabled": True,
                "feature_importance": True
            },
            "FontSize": 12
        }

    vis_config = train_paras.get("visualization", {})
    physchem_config = train_paras.get("physicochemical_features", {})
    font_size = train_paras.get("FontSize", 12)

    return train_paras, vis_config, physchem_config, font_size


def _create_output_directories(model_dir, activity):
    """创建结果输出目录"""

    figures_dir = os.path.join(model_dir, "figures", activity, "feature_importance")
    os.makedirs(figures_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    return figures_dir, timestamp

# def make_physchem_estimator(keras_model, X_encoded_sample):
#     """
#     返回一个已包装好的 sklearn 兼容分类器，
#     专门用于“只打乱理化特性”这一重要性分析
#     """
#
#     def model_predict_proba(X_physchem):
#         # joblib 可能传入的是 pandas DataFrame；转 ndarray
#         X_physchem = np.asarray(X_physchem)
#
#         # 用同一条序列，把长度扩展到与理化特性样本一致
#         seq_part = np.repeat(X_encoded_sample[:1], len(X_physchem), axis=0)
#         inputs = [seq_part, X_physchem]
#
#         # keras_model.predict 返回 [proba, attention]
#         proba = keras_model.predict(inputs, verbose=0)[0]
#         return np.asarray(proba).ravel()   # (n_samples,)
#
#     return PredictorWrapper(model_predict_proba)



def _prepare_data_for_analysis(X_train, y_train, physchem_train, encoder_resources, logger):
    """准备分析所需的数据"""


    # 编码序列数据
    max_len = encoder_resources.get("max_len", 100)
    token_to_index = encoder_resources.get("token_to_index", {})

    def encode_sequences(sequences, max_len, token_to_index, padding='post'):
        """将氨基酸序列编码为整数序列"""
        encoded = np.zeros((len(sequences), max_len), dtype=int)
        for i, seq in enumerate(sequences):
            for j, aa in enumerate(seq[:max_len]):
                encoded[i, j] = token_to_index.get(aa, token_to_index.get('[UNK]', 0))
        return encoded

    X_encoded = encode_sequences(X_train, max_len, token_to_index)

    # 抽样减少数据量以加速分析
    max_samples = 1000
    if len(X_train) > max_samples:
        logger.info(f"样本数量({len(X_train)})超过限制，随机抽样{max_samples}个样本进行分析")
        indices = np.random.choice(len(X_train), max_samples, replace=False)
        X_encoded_sample = X_encoded[indices]
        y_train_sample = y_train[indices]
        physchem_train_sample = physchem_train[indices] if physchem_train is not None else None
    else:
        X_encoded_sample = X_encoded
        y_train_sample = y_train
        physchem_train_sample = physchem_train

        # 准备输入数据
    inputs_sample = [X_encoded_sample]
    if physchem_train_sample is not None:
        inputs_sample.append(physchem_train_sample)

    return X_encoded, X_encoded_sample, y_train_sample, physchem_train_sample, inputs_sample

class PredictorWrapper(BaseEstimator, ClassifierMixin):
    """
    把任意“返回正类概率向量或矩阵”的函数包成 sklearn 分类器
    """
    _estimator_type = "classifier"

    def __init__(self, predict_fn, threshold: float = 0.5):
        self.predict_fn = predict_fn
        self.threshold = threshold
        self.classes_ = np.array([0, 1])  # 在初始化时就设置classes_属性
    # ------------------------------------------------------------------ fit --
    def fit(self, X, y=None):
        # permutation_importance 会调用 fit；这里只是占位
        self.classes_ = np.array([0, 1])
        return self

    # -------------------------------------------------------- predict_proba --
    def predict_proba(self, X):
        """
        返回 (n_samples, 2) 概率矩阵
        """
        proba_pos = self.predict_fn(X)

        # 允许用户直接返回二维矩阵或一维向量
        proba_pos = np.asarray(proba_pos)
        if proba_pos.ndim == 2 and proba_pos.shape[1] == 1:
            proba_pos = proba_pos.ravel()
        elif proba_pos.ndim == 2 and proba_pos.shape[1] == 2:
            return proba_pos
        else:
            proba_pos = proba_pos.ravel()

        proba_pos = np.clip(proba_pos, 0.0, 1.0)
        proba_neg = 1.0 - proba_pos
        return np.column_stack([proba_neg, proba_pos])

    # ---------------------------------------------------------------- predict
    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)

    # ----------------------------------------------------------------- score
    def score(self, X, y):
        return roc_auc_score(y, self.predict_proba(X)[:, 1])


def _analyze_physchem_importance(model, X_encoded_sample, physchem_train_sample, y_train_sample,
                                 physchem_features, activity, figures_dir, timestamp,
                                 vis_config, font_size, logger):
    """分析理化特性重要性"""

    logger.info("开始理化特性重要性分析...")
    results = {"importance": None, "rankings": None}
    # 创建一个包装函数，将TF模型转换为scikit-learn兼容的格式
    def model_predict_proba(X_physchem):
        # 当只改变理化特性时，保持序列部分不变
        if isinstance(X_physchem, np.ndarray):
            # 为每个理化特性样本重复使用相同的序列
            inputs_modified = [np.repeat(X_encoded_sample[:1], len(X_physchem), axis=0), X_physchem]
            preList=model.predict(inputs_modified)
            return preList[0]
        else:
            return np.zeros((1, 1))  # 返回空预测

    estimator=PredictorWrapper(model_predict_proba)
    # 计算理化特性的排列重要性
    logger.info("计算理化特性的排列重要性...")
    result = permutation_importance(
        estimator, physchem_train_sample, y_train_sample,
        n_repeats=10, random_state=42, n_jobs=1,
        scoring='roc_auc'
    )

    # 存储结果
    physchem_importance = {
        "mean_importance": result.importances_mean,
        "std_importance": result.importances_std,
        "feature_names": physchem_features
    }
    results["importance"] = physchem_importance

    # 绘制理化特性排列重要性图
    save_plots = vis_config.get("save_individual_plots", True)
    plot_importance = vis_config.get("plot_feature_importance", True)

    if save_plots and plot_importance:
        logger.info("绘制理化特性重要性图表...")
        plt.figure(figsize=(10, 6))
        plt.rcParams.update({'font.size': font_size})

        # 根据重要性排序特征
        sorted_idx = result.importances_mean.argsort()
        feature_names = [physchem_features[i] for i in sorted_idx]

        # 绘制重要性条形图
        plt.barh(range(len(sorted_idx)), result.importances_mean[sorted_idx], color='#1E88E5')
        plt.yticks(range(len(sorted_idx)), [f"{name}" for name in feature_names])
        plt.xlabel('Arrangement importance(AUC-change)')
        plt.title(f'{activity} -physchem_importance_sort')
        plt.tight_layout()
        plt.grid(axis='x', alpha=0.3)
        plt.savefig(os.path.join(figures_dir, f"{activity}_physchem_importance_{timestamp}.png"), dpi=300)
        plt.close()
        TData = {
            'result': result,
            'physchem_features': physchem_features,
            'font_size': font_size,
            'activity': activity,
            'figures_dir': figures_dir,
            'timestamp': timestamp
        }
        joblib.dump(TData, os.path.join(figures_dir, f"{activity}_physchem_importance_{timestamp}.png") + "-.joblib", compress=0)
        # 构建特征排名
        sorted_features = [physchem_features[i] for i in reversed(sorted_idx)]
        sorted_importance = result.importances_mean[sorted_idx][::-1]
        results["rankings"] = list(zip(sorted_features, sorted_importance))

        logger.info(
            f"理化特性重要性排序: {', '.join([f'{f} ({i:.4f})' for f, i in zip(sorted_features[:3], sorted_importance[:3])])}")

    return results


def _analyze_position_importance(model, X_encoded_sample, physchem_train_sample, y_train_sample,
                                 encoder_resources, activity, figures_dir, timestamp,
                                 vis_config, font_size, logger):
    """分析氨基酸位置重要性"""
    logger.info("开始氨基酸位置重要性分析...")
    results = {"importance": None, "rankings": None}

    max_len = encoder_resources.get("max_len", 100)

    # 创建一个包装函数，将TF模型转换为scikit-learn兼容的格式
    def model_predict_for_pos(X_pos_mask):
        # 将掩码应用于编码的序列
        X_modified = X_encoded_sample.copy()
        batch_size, seq_len = X_modified.shape

        # 应用掩码 (将指定位置设为0，即PAD token)
        pos_mask = X_pos_mask.reshape(-1)
        for i, mask_val in enumerate(pos_mask):
            if mask_val == 0:  # 如果掩码值为0，则屏蔽该位置
                pos = i % seq_len
                batch = i // seq_len
                if batch < batch_size:
                    X_modified[batch, pos] = 0  # 使用PAD token

        # 构建预测输入
        pred_inputs = [X_modified]
        if physchem_train_sample is not None:
            pred_inputs.append(physchem_train_sample)
        pred_outputs=model.predict(pred_inputs)
        return pred_outputs[0]

        # 准备一个与序列长度相同的特征矩阵

    # pos_feature_matrix = np.ones((len(X_encoded_sample), max_len))
    pos_feature_matrix = np.eye(len(X_encoded_sample), max_len)
    pos_feature_matrix = pos_feature_matrix.reshape(
        len(X_encoded_sample), max_len)
    estimator1 = PredictorWrapper(model_predict_for_pos)
    # 计算位置重要性
    logger.info("计算氨基酸位置重要性...")
    pos_result = permutation_importance(
        estimator1, pos_feature_matrix, y_train_sample,
        n_repeats=5, random_state=42, n_jobs=1,
        scoring='roc_auc'
    )


    # 存储结果
    position_importance = {
        "mean_importance": pos_result.importances_mean,
        "std_importance": pos_result.importances_std,
        "positions": list(range(1, max_len + 1))  # 1-based position indexing
    }
    results["importance"] = position_importance

    # 绘制位置重要性图
    save_plots = vis_config.get("save_individual_plots", True)
    plot_importance = vis_config.get("plot_feature_importance", True)

    if save_plots and plot_importance:
        _plot_position_importance(pos_result, max_len, activity, figures_dir, timestamp, font_size, logger)

        # 保存Top-N位置的重要性数据
        non_zero_mask = pos_result.importances_mean > 0.001
        positions = np.array(range(1, max_len + 1))[non_zero_mask]
        importances = pos_result.importances_mean[non_zero_mask]

        if len(positions) > 0:
            top_n = min(5, len(positions))
            top_positions = [(int(positions[i]), float(importances[i]))
                             for i in reversed(np.argsort(importances)[-top_n:])]
            results["rankings"] = top_positions

            logger.info(f"重要氨基酸位置: {', '.join([f'位置{p[0]} ({p[1]:.4f})' for p in top_positions])}")

    return results


def _plot_position_importance(pos_result, max_len, activity, figures_dir, timestamp, font_size, logger):
    """绘制氨基酸位置重要性图"""
    logger.info("绘制氨基酸位置重要性图表...")
    # 过滤掉重要性为零的位置（通常是padding位置）
    non_zero_mask = pos_result.importances_mean > 0.001
    positions = np.array(range(1, max_len + 1))[non_zero_mask]
    importances = pos_result.importances_mean[non_zero_mask]
    std_devs = pos_result.importances_std[non_zero_mask]

    if len(positions) > 0:
        # 1. 线图展示位置重要性
        plt.figure(figsize=(12, 6))
        plt.rcParams.update({'font.size': font_size})

        plt.plot(positions, importances, 'o-', color='#1E88E5', markersize=6, linewidth=2)
        plt.fill_between(positions, importances - std_devs, importances + std_devs,
                         alpha=0.2, color='#1E88E5')

        # 标出Top-N个重要位置
        top_n = min(5, len(positions))
        top_indices = np.argsort(importances)[-top_n:]
        for idx in top_indices:
            plt.annotate(f'position {positions[idx]}',
                         xy=(positions[idx], importances[idx]),
                         xytext=(positions[idx], importances[idx] + 0.01),
                         ha='center', va='bottom',
                         fontsize=font_size - 2,
                         arrowprops=dict(arrowstyle='->', color='black', lw=1))

        plt.xlabel('AA position')
        plt.ylabel('importance score')
        plt.title(f'{activity} - AA-position-importance-score')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, f"{activity}_position_importance_{timestamp}.png"), dpi=300)
        plt.close()
        TData = {
            'positions': positions,
            'importances': importances,
            'std_devs': std_devs,
            'font_size': font_size,
            'activity': activity,
            'figures_dir': figures_dir,
            'timestamp': timestamp
        }
        joblib.dump(TData, os.path.join(figures_dir, f"{activity}_position_importance_{timestamp}.png") + "-.joblib", compress=0)
        # 2. 热图展示位置重要性
        plt.figure(figsize=(max(12, max_len // 5), 3))
        plt.rcParams.update({'font.size': font_size})

        # 创建全长度的热图
        all_importances = pos_result.importances_mean

        # 计算颜色映射的范围
        vmax = max(0.05, np.max(all_importances))

        plt.imshow(all_importances.reshape(1, -1), aspect='auto', cmap='viridis', vmin=0, vmax=vmax)
        plt.colorbar(label='importance score')

        # 设置X轴刻度，每10个位置一个
        tick_positions = np.arange(0, max_len, 10)
        plt.xticks(tick_positions, [str(p + 1) for p in tick_positions])

        plt.yticks([])  # 隐藏Y轴刻度
        plt.xlabel('AA position')
        plt.title(f'{activity} - AA position importance heat-map')
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, f"{activity}_position_heatmap_{timestamp}.png"), dpi=300)
        plt.close()
        TData = {
            'max_len': max_len,
            'font_size': font_size,
            'pos_result': pos_result,
            'activity': activity,
            'figures_dir': figures_dir,
            'timestamp': timestamp
        }
        joblib.dump(TData, os.path.join(figures_dir, f"{activity}_position_heatmap_{timestamp}.png") + "-.joblib", compress=0)

def _analyze_amino_acid_importance(model, X_encoded_sample, physchem_train_sample, y_train_sample,
                                   X_train, encoder_resources, activity, figures_dir, timestamp,
                                   vis_config, font_size, logger):
    """分析氨基酸类型重要性"""
    logger.info("开始氨基酸类型重要性分析...")
    results = {"importance": None, "rankings": None}
        # 获取词汇表
    token_to_index = encoder_resources.get("token_to_index", {})
    index_to_token = {v: k for k, v in token_to_index.items()}

    # 计算每种氨基酸在序列中的出现频率
    aa_counts = {}
    for seq in X_train:
        for aa in seq:
            if aa not in aa_counts:
                aa_counts[aa] = 0
            aa_counts[aa] += 1

            # 跳过低频氨基酸和特殊标记
    min_count = 10
    frequent_aa = [aa for aa, count in aa_counts.items()
                   if count >= min_count and aa not in ['[PAD]', '[CLS]', '[SEP]', '[UNK]']]

    # 定义氨基酸屏蔽函数
    def model_predict_for_aa(X_aa_mask):
        # 为每个氨基酸类型创建一个单独的预测
        predictions = []

        for i, mask_val in enumerate(X_aa_mask.flatten()):
            if i >= len(frequent_aa):
                break

            aa = frequent_aa[i]
            aa_idx = token_to_index.get(aa, 0)

            # 制作一个序列副本
            X_modified = X_encoded_sample.copy()

            # 如果掩码值为0，则替换该氨基酸为PAD token
            if mask_val == 0:
                for seq_idx, seq in enumerate(X_modified):
                    for pos_idx, token_idx in enumerate(seq):
                        if token_idx == aa_idx:
                            X_modified[seq_idx, pos_idx] = 0  # PAD token

            # 构建预测输入
            pred_inputs = [X_modified]
            if physchem_train_sample is not None:
                pred_inputs.append(physchem_train_sample)

                # 获取预测结果
            batch_pred = model.predict(pred_inputs)

            # 对每个样本取平均值
            pred = np.mean(batch_pred[0])
            predictions.append(pred)

        return np.array(predictions).reshape(-1, 1)

        # 准备氨基酸特征矩阵

    aa_feature_matrix = np.ones((len(frequent_aa), 1))
    estimator2 = PredictorWrapper(model_predict_for_aa)
    # 计算氨基酸类型重要性
    logger.info(f"计算{len(frequent_aa)}种氨基酸类型重要性...")
    aa_result = permutation_importance(
        estimator2, aa_feature_matrix, [1] * len(frequent_aa),  # 伪标签
        n_repeats=3, random_state=42, n_jobs=1,
        scoring='neg_mean_squared_error'  # 使用MSE而不是AUC，因为我们是回归问题
    )

    # 存储结果
    aa_importance = {
        "mean_importance": aa_result.importances_mean.flatten(),
        "std_importance": aa_result.importances_std.flatten(),
        "amino_acids": frequent_aa
    }
    results["importance"] = aa_importance

    # 绘制氨基酸类型重要性图
    save_plots = vis_config.get("save_individual_plots", True)
    plot_importance = vis_config.get("plot_feature_importance", True)

    if save_plots and plot_importance and len(frequent_aa) > 0:
        _plot_amino_acid_importance(aa_result, frequent_aa, activity, figures_dir,
                                    timestamp, font_size, logger)

        # 保存排序后的氨基酸重要性
        sorted_idx = aa_result.importances_mean.flatten().argsort()[::-1]  # 降序
        sorted_aa = [frequent_aa[i] for i in sorted_idx]
        sorted_importance = aa_result.importances_mean.flatten()[sorted_idx]

        # 仅保留重要性不为零的氨基酸
        non_zero_mask = sorted_importance > 0.001
        sorted_aa = [sorted_aa[i] for i, flag in enumerate(non_zero_mask) if flag]
        sorted_importance = sorted_importance[non_zero_mask]

        if len(sorted_aa) > 0:
            aa_ranking = list(zip(sorted_aa, sorted_importance))
            results["rankings"] = aa_ranking

            logger.info(f"重要氨基酸: {', '.join([f'{aa} ({imp:.4f})' for aa, imp in aa_ranking[:5]])}")
    return results


def _plot_amino_acid_importance(aa_result, frequent_aa, activity, figures_dir, timestamp, font_size, logger):
    """绘制氨基酸类型重要性图"""
    logger.info("绘制氨基酸类型重要性图表...")

    # 根据重要性排序氨基酸
    sorted_idx = aa_result.importances_mean.flatten().argsort()[::-1]  # 降序
    sorted_aa = [frequent_aa[i] for i in sorted_idx]
    sorted_importance = aa_result.importances_mean.flatten()[sorted_idx]
    sorted_std = aa_result.importances_std.flatten()[sorted_idx]

    # 仅显示重要性不为零的氨基酸
    non_zero_mask = sorted_importance > 0.001
    sorted_aa = [sorted_aa[i] for i, flag in enumerate(non_zero_mask) if flag]
    sorted_importance = sorted_importance[non_zero_mask]
    sorted_std = sorted_std[non_zero_mask]

    if len(sorted_aa) > 0:
        plt.figure(figsize=(10, max(6, len(sorted_aa) * 0.4)))
        plt.rcParams.update({'font.size': font_size})

        # 绘制水平条形图
        y_pos = range(len(sorted_aa))
        plt.barh(y_pos, sorted_importance, xerr=sorted_std,
                 align='center', color='#FFC107', ecolor='black', capsize=5)
        plt.yticks(y_pos, sorted_aa)
        plt.xlabel('importance score')
        plt.title(f'{activity} -AA class importance')
        plt.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, f"{activity}_amino_acid_importance_{timestamp}.png"), dpi=300)
        plt.close()
        TData = {
            'sorted_aa': sorted_aa,
            'sorted_importance': sorted_importance,
            'sorted_std': sorted_std,
            'font_size': font_size,
            'activity': activity,
            'figures_dir': figures_dir,
            'timestamp': timestamp
        }
        joblib.dump(TData, os.path.join(figures_dir, f"{activity}_amino_acid_importance_{timestamp}.png") + "-.joblib", compress=0)

def _calculate_shap_values(model, X_encoded_sample, physchem_train_sample, physchem_features,
                           activity, figures_dir, timestamp, vis_config, logger):
    """计算SHAP值"""
    shap_results = {}
    try:
        logger.info("开始SHAP值计算...")

        # 对于理化特性计算SHAP值
        if physchem_train_sample is not None and len(physchem_features) > 0:
            try:
                # 定义一个简化模型包装器，仅关注理化特性部分
                class PhyschemModelWrapper:
                    def __init__(self, model, X_encoded_sample):
                        self.model = model
                        self.X_encoded_sample = X_encoded_sample

                    def predict(self, X_physchem):
                        # 创建一个批量，重复使用相同的序列数据
                        batch_size = X_physchem.shape[0]
                        seq_input = np.repeat(self.X_encoded_sample[:1], batch_size, axis=0)
                        inputs = [seq_input, X_physchem]
                        outputs= self.model.predict(inputs)
                        return outputs[0]

                        # 创建包装模型

                wrapped_model = PhyschemModelWrapper(model, X_encoded_sample)

                # 选择一个小样本计算SHAP值
                shap_sample_size = min(200, len(physchem_train_sample))
                shap_indices = np.random.choice(len(physchem_train_sample), shap_sample_size, replace=False)
                shap_physchem_sample = physchem_train_sample[shap_indices]

                # 创建SHAP解释器
                explainer = shap.Explainer(wrapped_model.predict, shap_physchem_sample)

                # 计算SHAP值
                shap_values = explainer(shap_physchem_sample)

                # 保存SHAP值结果
                shap_results["physchem"] = {
                    "values": shap_values.values,
                    "feature_names": physchem_features,
                    "sample_indices": shap_indices.tolist()
                }

                # 绘制SHAP摘要图
                save_plots = vis_config.get("save_individual_plots", True)
                if save_plots:
                    _plot_shap_summary(shap_values, shap_physchem_sample, physchem_features,
                                       activity, figures_dir, timestamp, logger)

            except Exception as e:
                logger.warning(f"计算理化特性SHAP值时出错: {str(e)}")

    except ImportError:
        logger.warning("SHAP库未安装，跳过SHAP值计算")

    return shap_results


def _plot_shap_summary(shap_values, shap_sample, feature_names, activity, figures_dir, timestamp, logger):
    """绘制SHAP值摘要图"""
    try:
        logger.info("绘制理化特性SHAP摘要图...")
        plt.figure(figsize=(10, 8))

        # 创建SHAP摘要图
        shap.summary_plot(
            shap_values.values,
            shap_sample,
            feature_names=feature_names,
            plot_type="bar",
            show=False
        )
        plt.title(f'{activity} - physchem_shap_summary')
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, f"{activity}_physchem_shap_summary_{timestamp}.png"), dpi=300)
        plt.close()
        TData = {
            'shap_values': shap_values,
            'shap_sample': shap_sample,
            'feature_names': feature_names,
            'activity': activity,
            'figures_dir': figures_dir,
            'timestamp': timestamp
        }
        joblib.dump(TData, os.path.join(figures_dir, f"{activity}_physchem_shap_summary_{timestamp}.png") + "-.joblib", compress=0)
        # 绘制SHAP蜂群图
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values.values,
            shap_sample,
            feature_names=feature_names,
            show=False
        )
        plt.title(f'{activity} - physchem_shap_distribution')
        plt.tight_layout()
        plt.savefig(os.path.join(figures_dir, f"{activity}_physchem_shap_beeswarm_{timestamp}.png"), dpi=300)
        plt.close()
        TData = {
            'shap_values': shap_values,
            'shap_sample': shap_sample,
            'feature_names': feature_names,
            'activity': activity,
            'figures_dir': figures_dir,
            'timestamp': timestamp
        }
        joblib.dump(TData, os.path.join(figures_dir, f"{activity}_physchem_shap_beeswarm_{timestamp}.png") + "-.joblib", compress=0)
        logger.info("SHAP图表已保存")

    except Exception as e:
        logger.warning(f"绘制SHAP图表时出错: {str(e)}")


def _save_importance_results(feature_importance_results, model_dir, activity, timestamp, logger):
    """保存特征重要性分析结果"""
    try:
        # 保存特征重要性结果
        results_dir = os.path.join(model_dir, "results", activity)
        os.makedirs(results_dir, exist_ok=True)

        results_path = os.path.join(results_dir, f"{activity}_feature_importance_{timestamp}.pkl")
        with open(results_path, 'wb') as f:
            pickle.dump(feature_importance_results, f)

        logger.info(f"特征重要性分析结果已保存到: {results_path}")

    except Exception as e:
        logger.warning(f"保存特征重要性结果时出错: {str(e)}")
    #-------------------------- --------------------------------------
#-- ------------------------系统性可视化评价--------------------------------------
def visualize_models_performance(performance_df, model_path, visualization_params, logger):
    """
    为所有模型的性能生成可视化图表

    参数:
        performance_df: 包含所有活性模型性能指标的DataFrame
        model_path: 模型基础路径，用于保存图表
        visualization_params: 可视化参数字典
        logger: 日志记录器

    返回:
        plots_info: 包含生成的图表路径的字典
    """
    logger.info("开始生成模型性能可视化图表...")

    # 创建可视化目录
    plots_dir = os.path.join(model_path, "PerformancePlots")
    os.makedirs(plots_dir, exist_ok=True)

    # 获取当前时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 配置matplotlib
    plt.rcParams.update({'font.size': visualization_params.get('FontSize', 12)})

    # 存储生成的图表信息
    plots_info = {}

    # 1. 性能指标对比条形图
    try:
        bar_plot_path = create_performance_bar_chart(
            performance_df, plots_dir, timestamp, logger)
        plots_info['bar_plot'] = bar_plot_path
    except Exception as e:
        logger.warning(f"生成条形图时出错: {str(e)}")

        # 2. 性能指标热图
    try:
        heatmap_path = create_performance_heatmap(
            performance_df, plots_dir, timestamp, logger)
        plots_info['heatmap'] = heatmap_path
    except Exception as e:
        logger.warning(f"生成热图时出错: {str(e)}")

        # 3. 样本数量与性能关系散点图
    try:
        scatter_path = create_samples_vs_performance_plot(
            performance_df, plots_dir, timestamp, logger)
        plots_info['scatter_plot'] = scatter_path
    except Exception as e:
        logger.warning(f"生成散点图时出错: {str(e)}")

        # 4. 平行坐标图
    try:
        parallel_path = create_parallel_coordinates_plot(
            performance_df, plots_dir, timestamp, logger)
        plots_info['parallel_plot'] = parallel_path
    except Exception as e:
        logger.warning(f"生成平行坐标图时出错: {str(e)}")

        # 5. 雷达图
    try:
        radar_path = create_radar_chart(
            performance_df, plots_dir, timestamp, logger)
        plots_info['radar_plot'] = radar_path
    except Exception as e:
        logger.warning(f"生成雷达图时出错: {str(e)}")

        # 6. 样本平衡方法性能比较
    try:
        balance_path = create_balance_method_comparison(
            performance_df, plots_dir, timestamp, logger)
        if balance_path:  # 可能返回None如果没有多种平衡方法
            plots_info['balance_plot'] = balance_path
    except Exception as e:
        logger.warning(f"生成平衡方法比较图时出错: {str(e)}")

        # 7. 样本规模与正样本比例散点图
    try:
        ratio_path = create_sample_ratio_plot(
            performance_df, plots_dir, timestamp, logger)
        plots_info['ratio_plot'] = ratio_path
    except Exception as e:
        logger.warning(f"生成样本比例图时出错: {str(e)}")

        # 8. 阈值分布图
    try:
        threshold_path = create_threshold_distribution_plot(
            performance_df, plots_dir, timestamp, logger)
        plots_info['threshold_plot'] = threshold_path
    except Exception as e:
        logger.warning(f"生成阈值分布图时出错: {str(e)}")

        # 生成摘要报告
    create_performance_summary(
        performance_df, plots_dir, timestamp, plots_info, logger)

    logger.info(f"已生成{len(plots_info)}个性能可视化图表")
    return plots_info

def create_performance_bar_chart(performance_df, plots_dir, timestamp, logger):
    """生成性能指标对比条形图"""


    logger.info("生成性能指标对比条形图...")

    # 准备数据
    metrics = ['AUC', 'F1', 'Precision', 'Recall', 'Accuracy']
    activities = performance_df['Activity'].tolist()

    # 根据模型数量调整图表大小
    fig_height = max(6, len(activities) * 0.4)
    plt.figure(figsize=(12, fig_height))

    # 创建数据
    positions = np.arange(len(activities))
    bar_width = 0.15
    offsets = np.linspace(-0.3, 0.3, len(metrics))

    # 定义颜色映射
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    # 绘制每个指标的条形
    for i, metric in enumerate(metrics):
        values = performance_df[metric].values
        plt.barh(positions + offsets[i], values, bar_width,
                 label=metric, color=colors[i % len(colors)], alpha=0.8)

        # 设置图表属性
    plt.yticks(positions, activities)
    plt.xlabel('Performance')
    plt.title('Performance comparison')
    plt.legend(loc='lower right')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.xlim(0, 1.05)

    # 为每个条形添加数值标签
    for i, metric in enumerate(metrics):
        values = performance_df[metric].values
        for j, v in enumerate(values):
            plt.text(v + 0.01, positions[j] + offsets[i], f'{v:.3f}',
                     va='center', fontsize=8)

    plt.tight_layout()

    # 保存图表
    bar_plot_path = os.path.join(plots_dir, f'performance_comparison_bar_{timestamp}.png')
    plt.savefig(bar_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'fig_height': fig_height,
        'activities': activities,
        'metrics': metrics,
        'performance_df': performance_df,
        'plots_dir': plots_dir,
        'timestamp': timestamp
    }
    joblib.dump(TData, os.path.join(plots_dir, f'performance_comparison_bar_{timestamp}.png') + "-.joblib", compress=0)
    logger.info(f"条形图已保存到: {bar_plot_path}")
    return bar_plot_path

def create_performance_heatmap(performance_df, plots_dir, timestamp, logger):
    """生成性能指标热图"""

    logger.info("生成性能指标热图...")

    # 准备数据
    heatmap_metrics = ['AUC', 'F1', 'Precision', 'Recall', 'Specificity', 'Accuracy']
    heatmap_data = performance_df.pivot(index='Activity', columns=None, values=heatmap_metrics)

    # 创建自定义颜色映射
    cmap = LinearSegmentedColormap.from_list('custom_cmap', ['#f7fbff', '#2171b5'])

    # 热图尺寸
    activities = performance_df['Activity'].tolist()
    fig_height = max(6, len(activities) * 0.5)
    plt.figure(figsize=(10, fig_height))

    # 绘制热图
    ax = sns.heatmap(heatmap_data, annot=True, cmap=cmap, fmt='.3f',
                     linewidths=0.5, cbar_kws={'label': 'Performance score'})

    plt.title('performance heat map')
    plt.tight_layout()

    # 保存图表
    heatmap_path = os.path.join(plots_dir, f'performance_heatmap_{timestamp}.png')
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'heatmap_metrics': ['AUC', 'F1', 'Precision', 'Recall', 'Specificity', 'Accuracy'],
        'performance_df': performance_df,
        'activities': performance_df['Activity'].tolist(),
        'fig_height': max(6, len(performance_df['Activity']) * 0.5),
        'plots_dir': plots_dir,
        'timestamp': timestamp
    }
    joblib.dump(TData, heatmap_path + "-.joblib", compress=0)
    logger.info(f"热图已保存到: {heatmap_path}")
    return heatmap_path

def create_samples_vs_performance_plot(performance_df, plots_dir, timestamp, logger):
    """生成样本数量与性能关系散点图"""


    logger.info("生成样本数量与性能关系散点图...")

    plt.figure(figsize=(12, 8))

    # 创建网格布局
    gs = gridspec.GridSpec(2, 2)

    # 性能指标列表
    scatter_metrics = ['AUC', 'F1', 'Precision', 'Recall']

    # 为每个指标绘制散点图
    for i, metric in enumerate(scatter_metrics):
        ax = plt.subplot(gs[i])

        # 散点图 - 正样本数量 vs 性能
        sns.regplot(x='Positive_Samples', y=metric,
                    data=performance_df, scatter_kws={'alpha': 0.7, 's': 60},
                    line_kws={'color': 'red'}, ax=ax)

        # 为每个点添加活性标签
        for j, txt in enumerate(performance_df['Activity']):
            ax.annotate(txt,
                        (performance_df['Positive_Samples'].iloc[j],
                         performance_df[metric].iloc[j]),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8)

        ax.set_title(f'positice sample number vs {metric}')
        ax.grid(True, linestyle='--', alpha=0.6)

        # 添加平均线
        mean_val = performance_df[metric].mean()
        ax.axhline(y=mean_val, color='green', linestyle='--', alpha=0.8)
        ax.text(max(performance_df['Positive_Samples']) * 0.95, mean_val * 1.02,
                f'average: {mean_val:.3f}', ha='right', fontsize=8)

    plt.tight_layout()

    # 保存图表
    scatter_path = os.path.join(plots_dir, f'samples_vs_performance_{timestamp}.png')
    plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'scatter_metrics': ['AUC', 'F1', 'Precision', 'Recall'],
        'performance_df': performance_df,
        'plots_dir': plots_dir,
        'timestamp': timestamp
    }
    joblib.dump(TData, scatter_path + "-.joblib", compress=0)
    logger.info(f"散点图已保存到: {scatter_path}")
    return scatter_path

def create_parallel_coordinates_plot(performance_df, plots_dir, timestamp, logger):
    """生成平行坐标图"""

    logger.info("生成平行坐标图...")

    parallel_metrics = ['AUC', 'F1', 'Precision', 'Recall', 'Specificity', 'Accuracy']

    # 准备数据
    parallel_data = performance_df.copy()

    # 按AUC排序
    parallel_data = parallel_data.sort_values('AUC', ascending=False)

    plt.figure(figsize=(12, 8))

    # 为每个活性创建一组线
    for i, row in parallel_data.iterrows():
        x = np.arange(len(parallel_metrics))
        y = [row[metric] for metric in parallel_metrics]
        plt.plot(x, y, 'o-', linewidth=1.5, alpha=0.7, label=row['Activity'])

        # 在AUC点添加活性标签
        plt.text(0, y[0], row['Activity'], fontsize=8, ha='right', va='center')

        # 设置图表属性
    plt.xticks(np.arange(len(parallel_metrics)), parallel_metrics)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.title('MD parralel performance')
    plt.ylabel('Performance')

    # 添加平均线
    mean_values = [parallel_data[metric].mean() for metric in parallel_metrics]
    plt.plot(x, mean_values, 'r--', linewidth=2, alpha=0.8, label='平均值')

    plt.tight_layout()

    # 保存图表
    parallel_path = os.path.join(plots_dir, f'parallel_coordinates_{timestamp}.png')
    plt.savefig(parallel_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'parallel_metrics': parallel_metrics,
        'parallel_data': parallel_data,
        'plots_dir': plots_dir,
        'timestamp': timestamp
    }
    joblib.dump(TData, parallel_path + "-.joblib", compress=0)
    logger.info(f"平行坐标图已保存到: {parallel_path}")
    return parallel_path

def create_radar_chart(performance_df, plots_dir, timestamp, logger):
    """生成雷达图"""
    logger.info("生成雷达图...")

    # 选择展示的活性 (若太多，选择前N个)
    activities = performance_df['Activity'].tolist()
    max_activities = 8
    if len(activities) > max_activities:
        # 按AUC排序选择前N个
        top_activities = performance_df.nlargest(max_activities, 'AUC')['Activity'].tolist()
        radar_df = performance_df[performance_df['Activity'].isin(top_activities)]
        logger.info(f"雷达图仅显示AUC最高的{max_activities}个活性")
    else:
        radar_df = performance_df
        top_activities = activities

        # 准备数据
    radar_metrics = ['AUC', 'F1', 'Precision', 'Recall', 'Specificity']
    num_metrics = len(radar_metrics)

    # 计算角度
    angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形

    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

    # 为每个活性绘制雷达图
    for i, activity in enumerate(top_activities):
        row = radar_df[radar_df['Activity'] == activity].iloc[0]
        values = [row[metric] for metric in radar_metrics]
        values += values[:1]  # 闭合图形

        color = plt.cm.tab10(i / len(top_activities))
        ax.plot(angles, values, 'o-', linewidth=2, label=activity, color=color)
        ax.fill(angles, values, alpha=0.1, color=color)

        # 添加标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_metrics)

    # 设置y轴范围
    ax.set_ylim(0, 1)

    # 添加网格和标题
    ax.grid(True, linestyle='--', alpha=0.7)
    plt.title('Radar figure', size=15, pad=20)
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))

    plt.tight_layout()

    # 保存图表
    radar_path = os.path.join(plots_dir, f'radar_chart_{timestamp}.png')
    plt.savefig(radar_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'top_activities': top_activities,
        'radar_df': radar_df,
        'radar_metrics': radar_metrics,
        'angles': angles,
        'plots_dir': plots_dir,
        'timestamp': timestamp
    }
    joblib.dump(TData, radar_path + "-.joblib", compress=0)
    logger.info(f"雷达图已保存到: {radar_path}")
    return radar_path

def create_balance_method_comparison(performance_df, plots_dir, timestamp, logger):
    """生成样本平衡方法性能比较图"""


    logger.info("生成样本平衡方法性能比较图...")

    # 检查是否有多种平衡方法
    balance_methods = performance_df['Balance_Method'].unique()

    if len(balance_methods) <= 1:
        logger.info("只有一种平衡方法，跳过平衡方法比较图")
        return None

    plt.figure(figsize=(12, 8))

    # 按平衡方法分组计算平均性能
    balance_comparison = performance_df.groupby('Balance_Method')[
        ['AUC', 'F1', 'Precision', 'Recall', 'Accuracy']].mean().reset_index()

    # 转换数据格式为长格式，便于seaborn绘图
    balance_long = pd.melt(balance_comparison,
                           id_vars=['Balance_Method'],
                           value_vars=['AUC', 'F1', 'Precision', 'Recall', 'Accuracy'],
                           var_name='Metric', value_name='Value')

    # 绘制分组条形图
    ax = sns.barplot(x='Balance_Method', y='Value', hue='Metric',
                     data=balance_long, palette ='colorblind')

    # 添加数值标签
    for container in ax.containers:
        ax.bar_label(container, fmt='%.3f', fontsize=8)

    plt.title('Comparison of the average performance of different balancing methods')
    plt.xlabel('balancing methods')
    plt.ylabel('Values')
    plt.ylim(0, 1.05)
    plt.legend(title='Indicator')
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()

    # 保存图表
    balance_path = os.path.join(plots_dir, f'balance_method_comparison_{timestamp}.png')
    plt.savefig(balance_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'performance_df': performance_df,
        'balance_comparison': balance_comparison,
        'balance_long': balance_long,
        'plots_dir': plots_dir,
        'timestamp': timestamp
    }

    joblib.dump(TData, os.path.join(plots_dir, f'balance_comparison_{timestamp}.joblib'), compress=0)
    logger.info(f"平衡方法比较图已保存到: {balance_path}")
    return balance_path

def create_sample_ratio_plot(performance_df, plots_dir, timestamp, logger):
    """生成样本规模与正样本比例散点图"""

    logger.info("生成样本规模与正样本比例散点图...")

    plt.figure(figsize=(10, 8))

    # 计算样本总数和正样本比例
    performance_df['Total_Samples'] = performance_df['Positive_Samples'] + performance_df['Negative_Samples']
    performance_df['Positive_Ratio'] = performance_df['Positive_Samples'] / performance_df['Total_Samples']

    # 计算泡泡大小（基于AUC，放大差异）
    performance_df['Bubble_Size'] = (performance_df['AUC'] - 0.5) * 1000 + 100

    # 创建泡泡图
    scatter = plt.scatter(performance_df['Total_Samples'],
                          performance_df['Positive_Ratio'],
                          s=performance_df['Bubble_Size'],
                          c=performance_df['AUC'],
                          cmap='viridis',
                          alpha=0.7)

    # 添加颜色条
    cbar = plt.colorbar(scatter)
    cbar.set_label('AUC Value')

    # 为每个点添加活性标签
    for i, txt in enumerate(performance_df['Activity']):
        plt.annotate(txt,
                     (performance_df['Total_Samples'].iloc[i],
                      performance_df['Positive_Ratio'].iloc[i]),
                     xytext=(5, 5),
                     textcoords='offset points',
                     fontsize=8)

        # 添加参考线
    plt.axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='Ballance ratio (50%)')

    # 添加标题和标签
    plt.title('Sample size, P-N-Ratio and performance')
    plt.xlabel('Sample size')
    plt.ylabel('P-N-Ratio')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

    # 调整y轴范围
    plt.ylim(0, 1)

    plt.tight_layout()

    # 保存图表
    ratio_path = os.path.join(plots_dir, f'sample_ratio_plot_{timestamp}.png')
    plt.savefig(ratio_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'performance_df': performance_df,
        'plots_dir': plots_dir,
        'timestamp': timestamp
    }

    joblib.dump(TData, os.path.join(plots_dir, f'sample_ratio_plot_{timestamp}.joblib'), compress=0)
    logger.info(f"样本比例图已保存到: {ratio_path}")
    return ratio_path

def create_threshold_distribution_plot(performance_df, plots_dir, timestamp, logger):
    """生成模型阈值分布图"""

    logger.info("生成模型阈值分布图...")

    plt.figure(figsize=(10, 6))

    # 绘制阈值分布
    sns.histplot(performance_df['Threshold'], bins=10, kde=True, color='steelblue')

    # 添加垂直线表示平均阈值
    mean_threshold = performance_df['Threshold'].mean()
    plt.axvline(x=mean_threshold, color='red', linestyle='--',
                label=f'avarage threshold: {mean_threshold:.3f}')

    # 添加数据点标记
    for i, row in performance_df.iterrows():
        plt.plot(row['Threshold'], 0.1, 'o', markersize=8,
                 color=plt.cm.tab10(i % 10), alpha=0.7)
        plt.text(row['Threshold'], 0.2, row['Activity'],
                 rotation=0, fontsize=8, ha='center')

    plt.title('decission threshold')
    plt.xlabel('threshold')
    plt.ylabel('frequency')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()

    # 保存图表
    threshold_path = os.path.join(plots_dir, f'threshold_distribution_{timestamp}.png')
    plt.savefig(threshold_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'performance_df': performance_df,
        'plots_dir': plots_dir,
        'timestamp': timestamp
    }

    joblib.dump(TData, os.path.join(plots_dir, f'threshold_distribution_{timestamp}.joblib'), compress=0)
    logger.info(f"阈值分布图已保存到: {threshold_path}")
    return threshold_path

def create_performance_summary(performance_df, plots_dir, timestamp, plots_info, logger):
    """生成性能摘要报告"""
    logger.info("生成性能摘要报告...")
    # 创建性能概览表格
    summary = {
        '指标': ['AUC', 'F1', 'Precision', 'Recall', 'Accuracy'],
        '平均值': [
            performance_df['AUC'].mean(),
            performance_df['F1'].mean(),
            performance_df['Precision'].mean(),
            performance_df['Recall'].mean(),
            performance_df['Accuracy'].mean()
        ],
        '最大值': [
            performance_df['AUC'].max(),
            performance_df['F1'].max(),
            performance_df['Precision'].max(),
            performance_df['Recall'].max(),
            performance_df['Accuracy'].max()
        ],
        '最小值': [
            performance_df['AUC'].min(),
            performance_df['F1'].min(),
            performance_df['Precision'].min(),
            performance_df['Recall'].min(),
            performance_df['Accuracy'].min()
        ],
        '标准差': [
            performance_df['AUC'].std(),
            performance_df['F1'].std(),
            performance_df['Precision'].std(),
            performance_df['Recall'].std(),
            performance_df['Accuracy'].std()
        ]
    }

    summary_df = pd.DataFrame(summary)

    # 获取最佳模型信息
    best_model_idx = performance_df['AUC'].idxmax()
    best_model = performance_df.loc[best_model_idx]

    # 创建摘要报告
    with open(os.path.join(plots_dir, f'performance_summary_{timestamp}.md'), 'w', encoding='utf-8') as f:
        f.write(f"# 模型性能摘要报告\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write(f"## 整体性能统计\n\n")
        f.write(summary_df.to_markdown(index=False, floatfmt='.4f'))
        f.write("\n\n")

        f.write(f"## 最佳模型\n\n")
        f.write(f"- **活性**: {best_model['Activity']}\n")
        f.write(f"- **AUC**: {best_model['AUC']:.4f}\n")
        f.write(f"- **F1分数**: {best_model['F1']:.4f}\n")
        f.write(f"- **精确率**: {best_model['Precision']:.4f}\n")
        f.write(f"- **召回率**: {best_model['Recall']:.4f}\n")
        f.write(f"- **特异性**: {best_model['Specificity']:.4f}\n")
        f.write(f"- **准确率**: {best_model['Accuracy']:.4f}\n")
        f.write(f"- **阈值**: {best_model['Threshold']:.4f}\n")
        f.write(f"- **样本数据**: {best_model['Positive_Samples']} 正例, {best_model['Negative_Samples']} 负例\n")
        f.write(f"- **平衡方法**: {best_model['Balance_Method']}\n\n")

        f.write(f"## 模型样本统计\n\n")
        f.write(f"- **活性数量**: {len(performance_df)}\n")
        # f.write(f"- **平均正样本数量**: {performance_df['Positive_Samples'].mean():.1f}\n")
        # f.write(f"- **平均负样本数量**: {performance_df['Negative_Samples'].mean():.1f}\n")
        # f.write(f"- **平均决策阈值**: {performance_df['Threshold'].mean():.4f}\n\n")

        f.write(f"## 性能分布\n\n")
        f.write(f"### AUC分布\n\n")
        f.write("| 性能区间 | 模型数量 | 百分比 |\n")
        f.write("| ------- | ------- | ----- |\n")

        # 计算AUC分布
        auc_bins = [(0.9, 1.0), (0.8, 0.9), (0.7, 0.8), (0.6, 0.7), (0.5, 0.6)]
        for lower, upper in auc_bins:
            count = len(performance_df[(performance_df['AUC'] >= lower) & (performance_df['AUC'] < upper)])
            percent = count / len(performance_df) * 100
            f.write(f"| {lower:.1f}-{upper:.1f} | {count} | {percent:.1f}% |\n")

        f.write("\n## 生成的可视化图表\n\n")
        for plot_type, path in plots_info.items():
            if path:
                plot_name = os.path.basename(path)
                f.write(f"- {plot_type}: [{plot_name}]({plot_name})\n")

    logger.info(f"性能摘要报告已保存到: {os.path.join(plots_dir, f'performance_summary_{timestamp}.md')}")
#--------------------------随机抽取多肽进行权重可视化扰动分析 --------------------------------------
def analyze_peptide_contributions(model, X_test, y_test, physchem_test, encoder_resources,
                                  activity, threshold, figures_dir, num_samples=5, logger=None):
    """
    通过扰动分析和注意力权重（如果可用）来解释多肽活性预测，确定各氨基酸对活性的贡献

    参数:
        model: 训练好的模型
        X_test: 测试集序列
        y_test: 测试集标签
        physchem_test: 测试集理化特性数据
        encoder_resources: 序列编码资源
        activity: 活性名称
        threshold: 决策阈值
        figures_dir: 图像保存路径
        num_samples: 要分析的样本数量
        logger: 日志记录器

    返回:
        peptide_explanations: 包含多肽解释信息的字典列表
    """

    # 初始化日志
    if logger is None:
        logger = logging.getLogger("peptide_analysis")
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)

            # 检查测试集是否为空
    if len(X_test) == 0:
        logger.warning("测试集为空，无法进行多肽活性解释")
        return []

        # 从编码资源中获取必要信息
    max_len = encoder_resources.get("max_length", 100)
    token_to_index = encoder_resources.get("token_to_index", {})
    index_to_token = {v: k for k, v in token_to_index.items()}

    # 只随机选择几个样本进行分析，不处理整个测试集
    total_samples = len(X_test)
    num_samples = min(num_samples, total_samples)

    logger.info(f"为{activity}活性从{total_samples}个测试样本中随机选择{num_samples}个多肽进行解释分析")

    # 优先选择正例样本和模型预测正确的样本
    # 这样的样本通常更有解释价值
    encoded_seqs = []
    for seq in X_test:
        if isinstance(seq, str):
            encoded_seqs.append(encode_single_sequence(seq, max_len, token_to_index))
        else:
            encoded_seqs.append(seq)

    encoded_seqs = np.array(encoded_seqs)

    # 获取模型预测
    inputs_for_pred = [encoded_seqs]
    if physchem_test is not None:
        inputs_for_pred.append(physchem_test)
    # ① 取模型输出
    raw_pred = model.predict(inputs_for_pred, verbose=0)
    if isinstance(raw_pred, (list, tuple)):
        pred_probs = raw_pred[0].ravel()  # (N,) 概率向量
        attn_tensor = raw_pred[1]  # (N, …) 注意力张量
    else:
        pred_probs = raw_pred.ravel()
        attn_tensor = None  # 模型没有显式注意力输出
    pred_labels = (pred_probs >= threshold).astype(int)

    # 找出正例样本和预测正确的样本
    positive_indices = np.where(y_test == 1)[0]
    correct_indices = np.where(y_test == pred_labels)[0]

    # 优先选择同时是正例且预测正确的样本
    priority_indices = np.intersect1d(positive_indices, correct_indices)

    # 如果优先样本不足，添加其他样本
    if len(priority_indices) < num_samples:
        remaining_indices = np.setdiff1d(np.arange(total_samples), priority_indices)
        np.random.shuffle(remaining_indices)
        selected_indices = np.concatenate([
            priority_indices,
            remaining_indices[:num_samples - len(priority_indices)]
        ])
    else:
        # 如果优先样本足够，随机选择
        np.random.shuffle(priority_indices)
        selected_indices = priority_indices[:num_samples]

        # 存储所有多肽解释结果
    peptide_explanations = []

    # 创建保存目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    contributions_dir = os.path.join(figures_dir, "PeptideContributions")
    os.makedirs(contributions_dir, exist_ok=True)

    #───────────────────────────────────────────────
    # 2) 如果模型没有显式注意力输出，再兜底搜层
    # ───────────────────────────────────────────────
    has_attention_output = attn_tensor is not None
    has_attention_layer = False
    attention_model = None

    if not has_attention_output:
        for layer in model.layers:
            if 'attention' in layer.name.lower():
                attention_layer = layer
                has_attention_layer = True
                logger.info(f"在模型中找到注意力层: {layer.name}")
                break

        if has_attention_layer:
            try:
                attention_model = tf.keras.Model(inputs=model.inputs,
                                                 outputs=attention_layer.output)
                logger.info("已创建注意力权重提取模型")
            except Exception as e:
                logger.warning(f"创建注意力提取模型时出错: {str(e)}")
                has_attention_layer = False

    # ───────────────────────────────────────────────
    # 3) 逐样本分析（selected_indices 之前已选好）
    # ───────────────────────────────────────────────
    for i, idx in enumerate(selected_indices):
        try:
            # ---------- 准备序列与标签 ----------
            original_sequence = X_test[idx]
            if isinstance(original_sequence, np.ndarray) and not isinstance(original_sequence, str):
                try:
                    original_sequence = ''.join(
                        [index_to_token.get(int(x), 'X') for x in original_sequence if x > 0])
                except Exception:
                    logger.warning("无法将编码转换回序列，使用编码形式")

            true_label = int(y_test[idx])

            if len(original_sequence) < 5:
                logger.info(f"跳过过短的序列 (长度={len(original_sequence)})")
                continue

            encoded_seq = encoded_seqs[idx]

            # ---------- 构建单样本输入 ----------
            inputs_single = [np.array([encoded_seq])]
            if physchem_test is not None:
                inputs_single.append(np.array([physchem_test[idx]]))

            # ---------- 预测结果 ----------
            pred_prob = float(pred_probs[idx])
            pred_label = 1 if pred_prob >= threshold else 0

            logger.info(
                f"分析样本 {i + 1}/{len(selected_indices)} | "
                f"真实={true_label} 预测={pred_prob:.3f} ({pred_label}) | "
                f"序列长度={len(original_sequence)}"
            )

            # ---------- 扰动分析 ----------
            contributions, key_residues = calculate_residue_contributions(
                model,
                encoded_seq,
                physchem_test[idx] if physchem_test is not None else None,
                pred_prob,
                logger
            )

            # ---------- 注意力权重 ----------
            attention_weights = None
            attention_key_residues = None
                # 优先使用模型显式输出的注意力
            if has_attention_output:
                attention_output = attn_tensor[idx]
            elif has_attention_layer and attention_model:
                attention_output = attention_model.predict(inputs_single, verbose=0)
                if isinstance(attention_output, (list, tuple)):
                    attention_output = attention_output[0]
            else:
                attention_output = None

            if attention_output is not None:
                # 统一成 (L,L) 或 (L,) 后取位置重要度
                if attention_output.ndim == 4:  # [heads, L, L]
                    att_mat = np.mean(attention_output, axis=0)
                elif attention_output.ndim == 3:  # [L, L]  或 [B, L, L] (B=1)，实际返回注意力层应为3维张量
                    att_mat = np.mean(attention_output, axis=0)#这种计算方式导致注意力输出结果完全一致，故修改成下属直接使用attention_output进行对角线计算。
                elif attention_output.ndim == 2:  # [L]
                    L = attention_output.shape[0]
                    att_mat = np.zeros((L, L))
                    np.fill_diagonal(att_mat, attention_output)
                else:
                    att_mat = None

                if att_mat is not None:
                    pos_importance = calculate_attention_weights(attention_output)
                    seq_len = len(original_sequence)
                    if len(pos_importance) > seq_len:
                        attention_weights = pos_importance[:seq_len]
                    elif len(pos_importance) < seq_len:
                        # 如果pos_importance长度小于序列长度，则进行填充(用0或其他合理值)
                        padding_len = seq_len - len(pos_importance)
                        attention_weights = np.concatenate([pos_importance, np.zeros(padding_len)])
                    else:
                        attention_weights = pos_importance
                    # 归一化找 key residues
                    tot = attention_weights.sum()
                    if tot > 0:
                        norm_w = attention_weights / tot * 100
                        mean_w = norm_w.mean()
                        key_pos = np.where(norm_w > mean_w)[0]
                        if len(key_pos):
                            attention_key_residues = [(p, norm_w[p]) for p in key_pos]
                            attention_key_residues.sort(key=lambda x: x[1], reverse=True)
                            logger.info(
                                "注意力 Top 3: " +
                                ", ".join([f"{p + 1}:{original_sequence[p]}({w:.1f}%)"
                                           for p, w in attention_key_residues[:3]])
                            )

            # ---------- 绘图 ----------
            plot_path,_,_ = visualize_contributions_with_attention(
                original_sequence,
                contributions,
                key_residues,
                attention_weights,
                attention_key_residues,
                activity,
                pred_prob,
                threshold,
                true_label,
                contributions_dir,
                timestamp,
                i
            )

            # ---------- 结果记录 ----------
            explanation = {
                "sequence": original_sequence,
                "true_label": true_label,
                "pred_prob": pred_prob,
                "pred_label": pred_label,
                "contributions": contributions.tolist(),
                "key_residues": key_residues,
                "plot_path": plot_path
            }
            if attention_weights is not None:
                explanation["attention_weights"] = attention_weights.tolist()
                explanation["attention_key_residues"] = attention_key_residues

            peptide_explanations.append(explanation)

        except Exception as e:
            logger.error(f"分析样本 {idx} 时出错: {str(e)}", exc_info=True)

    return peptide_explanations

def encode_single_sequence(sequence, max_len, token_to_index):
    """将单个序列编码为整数序列"""
    encoded = np.zeros(max_len, dtype=int)
    for i, aa in enumerate(sequence[:max_len]):
        encoded[i] = token_to_index.get(aa, token_to_index.get('[UNK]', 0))
    return encoded

def calculate_residue_contributions(model, encoded_seq, physchem_features, baseline_pred, logger):
    """
    通过扰动分析计算每个氨基酸对预测的贡献

    参数:
        model: 训练好的模型
        encoded_seq: 编码后的序列
        physchem_features: 理化特性特征
        baseline_pred: 基准预测概率
        logger: 日志记录器

    返回:
        contributions: 每个位置的贡献权重
        key_residues: 关键氨基酸位置和权重
    """
    # 获取序列长度 (非padding部分)
    seq_len = 0
    for i, token_idx in enumerate(encoded_seq):
        if token_idx == 0:  # padding token
            break
        seq_len += 1

    if seq_len == 0:
        logger.warning("序列似乎全是填充值，无法进行贡献分析")
        return np.zeros(len(encoded_seq)), []

        # 初始化贡献权重
    contributions = np.zeros(seq_len)

    # 为每个位置进行扰动分析
    for pos in range(seq_len):
        # 保存原始值
        original_value = encoded_seq[pos]
        if original_value == 0:  # 跳过padding
            continue

            # 替换为padding token (相当于移除该氨基酸)
        encoded_seq[pos] = 0

        # 创建输入
        perturbed_input = [np.array([encoded_seq])]
        if physchem_features is not None:
            perturbed_input.append(np.array([physchem_features]))
        # 预测
        raw_pred = model.predict(perturbed_input, verbose=0)
        # 取分类概率
        if isinstance(raw_pred, (list, tuple)):
            prob = float(np.squeeze(raw_pred[0]))  # 第 0 路输出 → (1,) → 标量
        else:
            prob = float(np.squeeze(raw_pred))

        perturbed_pred = prob

        # 计算贡献 (原始预测 - 扰动预测)
        # 正值表示该位置对正类预测有正贡献
        contribution = baseline_pred - perturbed_pred
        contributions[pos] = contribution

        # 恢复原始值
        encoded_seq[pos] = original_value

        # 归一化贡献，使总和为100%
    abs_sum = np.sum(np.abs(contributions))
    if abs_sum > 0:
        contributions = contributions / abs_sum

        # 找出关键氨基酸 (贡献最大的几个)
    key_residues = []
    for pos in range(seq_len):
        if contributions[pos] > 0:  # 只关注正贡献
            key_residues.append((pos, float(contributions[pos] * 100)))  # 贡献百分比

    # 按贡献从大到小排序
    key_residues.sort(key=lambda x: x[1], reverse=True)

    return contributions, key_residues

def visualize_contributions(sequence, contributions, key_residues, activity,
                            pred_prob, threshold, true_label, save_dir,
                            timestamp, sample_idx):
    """
    可视化氨基酸对多肽活性的贡献

    参数:
        sequence: 原始序列
        contributions: 每个位置的贡献
        key_residues: 关键氨基酸位置和权重
        activity: 活性名称
        pred_prob: 预测概率
        threshold: 决策阈值
        true_label: 真实标签
        save_dir: 保存目录
        timestamp: 时间戳
        sample_idx: 样本索引

    返回:
        save_path: 保存的图像路径
    """
    # 截断太长的序列，只显示有效部分
    valid_length = min(len(sequence), len(contributions))
    sequence = sequence[:valid_length]
    contributions = contributions[:valid_length]

    # 创建颜色映射 - 从蓝色(负贡献)到白色(中性)到红色(正贡献)
    colors = ['#3b4cc0', 'white', '#b40426']  # 蓝-白-红
    cmap = LinearSegmentedColormap.from_list('contribution_cmap', colors, N=256)

    # 计算颜色归一化范围
    vmax = max(0.05, np.max(contributions))
    vmin = min(-0.05, np.min(contributions))
    norm = plt.Normalize(vmin, vmax)

    # 图表大小 - 根据序列长度调整
    plt.figure(figsize=(max(12, valid_length * 0.4), 6))

    # 绘制统一高度的柱状图，用颜色表示贡献
    bar_height = 1.0
    bars = plt.bar(range(valid_length), [bar_height] * valid_length,
                   color=[cmap(norm(c)) for c in contributions],
                   edgecolor='black', linewidth=0.5)

    # 添加氨基酸标签 - 放在bar中间
    for i, aa in enumerate(sequence):
        plt.text(i, bar_height / 2, aa, ha='center', va='center',
                 fontsize=12, fontweight='normal', color='black')

        # 添加贡献百分比标签 - 放在氨基酸字母下方
        contribution_pct = contributions[i] * 100
        if abs(contribution_pct) >= 2.0:  # 只显示贡献≥2%的标签
            color = 'black'
            plt.text(i, bar_height / 5, f"{contribution_pct:.1f}%",
                     ha='center', va='center', fontsize=9, color=color)

            # 标记关键氨基酸 - 在bar顶部标注
    position_text_heights = {pos: bar_height * 1.05 for pos in range(valid_length)}

    # 标注关键氨基酸位置
    for pos, weight in key_residues[:5]:  # 只标记前5个最重要的
        if pos >= valid_length:
            continue

            # 计算标签位置，避免重叠
        if pos > 0 and pos - 1 in position_text_heights and \
                abs(position_text_heights[pos] - position_text_heights[pos - 1]) < 0.1:
            position_text_heights[pos] = position_text_heights[pos - 1] + 0.1

        text_height = position_text_heights[pos]
        plt.text(pos, text_height, f"{sequence[pos]}{pos + 1}",
                 ha='center', va='bottom', fontsize=10, fontweight='normal', color='black')

        # 更新高度，为下一个标签做准备
        position_text_heights[pos] += 0.1

        # 创建标题
    pred_class = "positive" if pred_prob >= threshold else "negative"
    true_class = "positive" if true_label == 1 else "negative"

    title = f"peptide {sequence[:20]}{'...' if len(sequence) > 20 else ''}\n"
    title += f"activity: {activity} -AA contribution\n"
    title += f"predict: {pred_class} ({pred_prob:.4f}), threshold: {threshold:.4f}, true: {true_class}"

    plt.title(title, fontsize=12)

    # 添加颜色条
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm)
    cbar.set_label("Contribution-degree (red=positive，blue=negative)")

    # 设置坐标轴
    plt.xlabel('AA position', fontsize=11)
    plt.ylabel('Contribution strength', fontsize=11)

    # 移除纵坐标刻度
    plt.yticks([])

    # 保留空间但不显示y轴刻度
    plt.gca().spines['left'].set_visible(True)
    plt.gca().spines['right'].set_visible(False)
    plt.gca().spines['top'].set_visible(False)

    # 根据序列长度调整x轴刻度
    if valid_length <= 30:
        plt.xticks(range(valid_length), [f"{i + 1}" for i in range(valid_length)])
    else:
        step = max(1, valid_length // 20)
        plt.xticks(range(0, valid_length, step), [f"{i + 1}" for i in range(0, valid_length, step)])

        # 添加浅色网格仅用于参考
    plt.grid(axis='y', linestyle='--', alpha=0.3)

    # 确保图表范围适当
    plt.ylim(0, bar_height * 1.5)  # 为标签留出空间

    plt.tight_layout()

    # 生成文件名 - 使用序列前10个字符、样本索引和时间戳
    seq_prefix = ''.join(sequence[:10])
    save_path = os.path.join(save_dir, f'{activity}_{seq_prefix}_sample{sample_idx}_{timestamp}.png')

    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'sequence': sequence,
        'contributions': contributions,
        'valid_length': valid_length,
        'key_residues': key_residues,
        'activity': activity,
        'pred_prob': pred_prob,
        'threshold': threshold,
        'true_label': true_label,
        'sample_idx': sample_idx,
        'timestamp': timestamp
    }

    joblib.dump(TData, os.path.join(save_dir, f'{activity}_sequence_contributions_{sample_idx}_{timestamp}.joblib'),
                compress=0)
    return save_path


def visualize_contributions_with_attention(sequence, contributions, key_residues,
                                           attention_weights, attention_key_residues,
                                           activity, pred_prob, threshold, true_label,
                                           output_dir, timestamp, sample_index):
    """
    可视化氨基酸贡献和注意力权重的比较

    参数:
        sequence: 原始序列
        contributions: 扰动分析得到的贡献值数组
        key_residues: 扰动分析得到的关键残基列表 [(位置, 权重%), ...]
        attention_weights: 注意力权重数组（可能为None）
        attention_key_residues: 注意力分析得到的关键残基列表（可能为None）
        activity: 活性名称
        pred_prob: 预测概率
        threshold: 决策阈值
        true_label: 真实标签
        output_dir: 输出目录
        timestamp: 时间戳
        sample_index: 样本索引

    返回:
        plot_path: 生成图表的路径
    """
    KeyRaoDong=''
    KeyAttention=''
    # 创建一个更大的图
    fig, axes = plt.subplots(1 if attention_weights is None else 2, 1,
                             figsize=(12, 5 if attention_weights is None else 12),
                             gridspec_kw={'height_ratios': [1] if attention_weights is None else [1, 1]})

    # 如果没有注意力权重，就只用一个轴
    if attention_weights is None:
        ax = axes
    else:
        ax = axes[0]

        # 1. 绘制扰动分析结果
    # 设置颜色渐变，红色表示正贡献，蓝色表示负贡献
    cmap = plt.cm.RdBu_r
    norm = plt.Normalize(min(min(contributions), -max(contributions)),
                         max(max(contributions), -min(contributions)))

    # 截断序列显示（如果太长）
    max_display_len = 50
    if len(sequence) > max_display_len:
        # 当序列太长时，显示前20和后20个氨基酸
        display_seq = list(sequence[:20]) + ['...'] + list(sequence[-20:])
        display_contrib = np.concatenate([contributions[:20], [0], contributions[-20:]])
    else:
        display_seq = list(sequence)
        display_contrib = contributions

        # 绘制贡献柱状图
    bars = ax.bar(range(len(display_contrib)), display_contrib, color=[cmap(norm(c)) for c in display_contrib])

    # 添加贡献值百分比标签
    max_display_labels = 10  # 最多显示10个标签以避免拥挤
    if len(key_residues) > 0:
        # 只标记重要氨基酸
        for pos, weight in key_residues[:max_display_labels]:
            if pos < 20 or (len(sequence) - pos) <= 20:  # 如果在显示范围内
                # 确定在display_seq中的索引
                idx = pos if pos < 20 else (pos - len(sequence) + len(display_seq))
                ax.text(idx, display_contrib[idx] * (1.01 if display_contrib[idx] >= 0 else 0.9),
                        f"{weight:.1f}%", ha='center', va='bottom' if display_contrib[idx] >= 0 else 'top',
                        fontsize=8, rotation=0)

                # 添加序列标签
    ax.set_xticks(range(len(display_seq)))
    ax.set_xticklabels(display_seq, rotation=0)

    # 添加标题和标签
    pred_text = "positive" if pred_prob >= threshold else "negative"
    if isinstance(true_label, str):
        ax.set_title(f"{activity} activity prediction - perturbation analysis\n"
                     f"predict: {pred_prob:.4f} ({pred_text})",
                      fontsize=10, pad=10)
    else:
        true_text = "positive" if true_label == 1 else "negative"
        correct = pred_text == true_text

        ax.set_title(f"{activity} activity predict - perturbation analysis\n"
                     f"predict: {pred_prob:.4f} ({pred_text}) | true: {true_text} | "
                    , fontsize=10,pad=10)
    ax.set_ylabel("Contribution score")
    ax.set_xlabel("AA position")

    # 添加水平参考线
    ax.axhline(y=0, color='k', linestyle='-', alpha=0.3)

    # 标记关键残基
    if key_residues:
        # 在图表下方标注关键氨基酸
        key_text = "key AA: " + ", ".join([f"{pos + 1}:{sequence[pos]}({weight:.1f}%)"
                                               for pos, weight in key_residues[:5]])
        ax.text(0.5, -0.15, key_text, transform=ax.transAxes, ha='center', fontsize=9)
        KeyRaoDong = copy.deepcopy(key_text)
        # 2. 如果有注意力权重，绘制注意力分析结果
    if attention_weights is not None:
        ax2 = axes[1]

        # 准备数据
        if len(sequence) > max_display_len:
            display_attn = np.concatenate([attention_weights[:20], [0], attention_weights[-20:]])
        else:
            display_attn = attention_weights

            # 绘制注意力权重条形图
        attn_bars = ax2.bar(range(len(display_attn)), display_attn, color='purple', alpha=0.7)

        # 添加权重百分比标签
        if attention_key_residues:
            total_weight = np.sum(attention_weights)
            for pos, weight in attention_key_residues[:max_display_labels]:
                if pos < 20 or (len(sequence) - pos) <= 20:  # 如果在显示范围内
                    # 确定在display_seq中的索引
                    idx = pos if pos < 20 else (pos - len(sequence) + len(display_seq))
                    ax2.text(idx, display_attn[idx] * 1.01,
                             f"{weight:.1f}%", ha='center', va='bottom',
                             fontsize=8, rotation=0)

                    # 设置X轴标签
        ax2.set_xticks(range(len(display_seq)))
        ax2.set_xticklabels(display_seq, rotation=0)

        # 设置标题和标签
        ax2.set_title(f"{activity} predict - attention analysis", fontsize=10)
        ax2.set_ylabel("attention weight")
        ax2.set_xlabel("AA position")

        # 如果有关键残基，在图表下方标注
        if attention_key_residues:
            key_text = "Key attention AA: " + ", ".join([f"{pos + 1}:{sequence[pos]}({weight:.1f}%)"
                                                         for pos, weight in attention_key_residues[:5]])
            ax2.text(0.5, -0.15, key_text, transform=ax2.transAxes, ha='center', fontsize=9)
            KeyAttention = copy.deepcopy(key_text)
            # 调整布局
    plt.subplots_adjust(hspace=0.3)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.tight_layout()

    # 保存图像
    plot_path = os.path.join(output_dir, f"{activity}_peptide_contrib_{sample_index}_{timestamp}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    TData = {
        'sequence': sequence,
        'contributions': contributions,
        'attention_weights': attention_weights,
        'key_residues': key_residues,
        'attention_key_residues': attention_key_residues,
        'activity': activity,
        'pred_prob': pred_prob,
        'threshold': threshold,
        'true_label': true_label,
        'sample_index': sample_index,
        'timestamp': timestamp
    }

    joblib.dump(TData, os.path.join(output_dir, f"{activity}_peptide_contrib_data_{sample_index}_{timestamp}.joblib"),
                compress=0)
    return plot_path,KeyRaoDong,KeyAttention



#--------------------------集成模型性能评价与相关性分析 --------------------------------------
def evaluate_model_ensemble(X_test, y_test, models_dict, thresholds_dict, activities,
                            figures_dir, visualization_params, logger):
    """
    评估多活性模型集成系统，分析模型间性能对比和预测相关性

    参数:
        X_test: 测试集序列
        y_test: 测试集标签 (shape为 [样本数, 活性数])
        models_dict: 活性名称到模型的映射字典
        thresholds_dict: 活性名称到决策阈值的映射字典
        activities: 活性名称列表
        figures_dir: 图表保存路径
        visualization_params: 可视化参数
        logger: 日志记录器

    返回:
        ensemble_results: 包含评估结果的字典
    """
    logger.info("开始评估模型集成系统...")
    os.makedirs(figures_dir, exist_ok=True)

    # 初始化结果容器
    ensemble_results = {
        "model_metrics": {},
        "correlation_analysis": {},
        "prediction_overlap": {},
        "activity_distribution": {}
    }

    # 1. 为所有活性获取预测结果
    predictions = {}
    binary_predictions = {}
    all_probs = []
    all_preds = []

    logger.info("获取所有活性模型的预测结果...")

    for activity_idx, activity in enumerate(activities):
        model = models_dict[activity]
        threshold = thresholds_dict[activity]

        # 获取当前活性的真实标签
        y_true = y_test[:, activity_idx]

        # 获取模型预测
        X_encoded = encode_sequences_for_prediction(X_test, model, logger)
        y_pred_prob = model.predict(X_encoded, verbose=0)

        # 提取概率值（确保处理多输出模型的情况）
        if isinstance(y_pred_prob, list):
            y_pred_prob = y_pred_prob[0]

        if len(y_pred_prob.shape) > 1 and y_pred_prob.shape[1] > 1:
            # 多分类情况，取第一个类别的概率
            probs = y_pred_prob[:, 0]
        else:
            # 二分类情况，直接使用输出
            probs = y_pred_prob.flatten()

            # 根据阈值获取二分类预测
        preds = (probs >= threshold).astype(int)

        # 保存预测结果
        predictions[activity] = probs
        binary_predictions[activity] = preds

        all_probs.append(probs)
        all_preds.append(preds)

        # 计算性能指标
        try:
            tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

            metrics = {
                "auc": roc_auc_score(y_true, probs),
                "accuracy": accuracy_score(y_true, preds),
                "precision": precision_score(y_true, preds, zero_division=0),
                "recall": recall_score(y_true, preds, zero_division=0),
                "f1": f1_score(y_true, preds, zero_division=0),
                "specificity": specificity,
                "true_positives": int(tp),
                "false_positives": int(fp),
                "true_negatives": int(tn),
                "false_negatives": int(fn)
            }

            ensemble_results["model_metrics"][activity] = metrics

            logger.info(f"活性 {activity}: AUC={metrics['auc']:.4f}, F1={metrics['f1']:.4f}, "
                        f"准确率={metrics['accuracy']:.4f}")

        except Exception as e:
            logger.warning(f"计算{activity}的性能指标时出错: {str(e)}")

            # 2. 分析模型间预测相关性
    activities_corr = {}
    logger.info("分析模型间预测相关性...")

    n_activities = len(activities)
    correlation_matrix = np.zeros((n_activities, n_activities))

    for i, act1 in enumerate(activities):
        for j, act2 in enumerate(activities):
            if i == j:
                correlation_matrix[i, j] = 1.0
                continue

                # 计算预测概率的相关性
            try:
                corr, p_value = pearsonr(predictions[act1], predictions[act2])
                correlation_matrix[i, j] = corr

                activities_corr[f"{act1}_{act2}"] = {
                    "correlation": float(corr),
                    "p_value": float(p_value)
                }
            except Exception as e:
                logger.warning(f"计算{act1}和{act2}相关性时出错: {str(e)}")
                correlation_matrix[i, j] = 0

    ensemble_results["correlation_analysis"]["correlation_matrix"] = correlation_matrix.tolist()
    ensemble_results["correlation_analysis"]["activities_correlation"] = activities_corr

    # 3. 分析预测重叠
    logger.info("分析活性预测重叠...")

    # 统计样本被预测为每种活性组合的数量
    all_preds_array = np.column_stack(all_preds)

    # 获取独特的预测组合
    unique_combinations, counts = np.unique(all_preds_array, axis=0, return_counts=True)

    # 转换为更易读的格式
    pred_overlap = []
    for i, combo in enumerate(unique_combinations):
        # 将布尔数组转换为活性名称列表
        predicted_activities = [activities[j] for j in range(len(combo)) if combo[j] == 1]

        if not predicted_activities:
            activity_str = "无活性"
        else:
            activity_str = ", ".join(predicted_activities)

        pred_overlap.append({
            "活性组合": activity_str,
            "样本数量": int(counts[i]),
            "百分比": float(counts[i] / len(all_preds_array) * 100)
        })

        # 按样本数量降序排序
    pred_overlap.sort(key=lambda x: x["样本数量"], reverse=True)
    ensemble_results["prediction_overlap"]["combinations"] = pred_overlap

    # 计算每个样本被预测为的活性数量分布
    activity_counts = np.sum(all_preds_array, axis=1)
    unique_counts, count_freq = np.unique(activity_counts, return_counts=True)

    activity_dist = []
    for i, count in enumerate(unique_counts):
        activity_dist.append({
            "活性数量": int(count),
            "样本数": int(count_freq[i]),
            "百分比": float(count_freq[i] / len(activity_counts) * 100)
        })

    ensemble_results["activity_distribution"]["counts"] = activity_dist

    # 4. 生成可视化
    if visualization_params.get("save_ensemble_plots", True):
        try:
            # 4.1 绘制性能对比条形图
            logger.info("生成模型性能对比图...")
            plot_model_performance_comparison(activities, ensemble_results["model_metrics"],
                                              os.path.join(figures_dir, "ensemble_performance_comparison.png"))

            # 4.2 绘制相关性热图
            logger.info("生成模型预测相关性热图...")
            plot_correlation_heatmap(activities, correlation_matrix,
                                     os.path.join(figures_dir, "prediction_correlation_heatmap.png"))

            # 4.3 绘制预测重叠条形图
            logger.info("生成预测活性重叠分布图...")
            plot_prediction_overlap(pred_overlap,
                                    os.path.join(figures_dir, "prediction_overlap_barplot.png"))

            # 4.4 绘制每个样本预测活性数量分布
            logger.info("生成活性数量分布图...")
            plot_activity_count_distribution(activity_dist,
                                             os.path.join(figures_dir, "activity_count_distribution.png"))

        except Exception as e:
            logger.warning(f"生成集成模型可视化时出错: {str(e)}")

            # 计算总体性能平均值
    avg_metrics = {}
    for metric in ["auc", "accuracy", "precision", "recall", "f1", "specificity"]:
        values = [metrics[metric] for metrics in ensemble_results["model_metrics"].values()]
        avg_metrics[metric] = float(np.mean(values))

    ensemble_results["average_metrics"] = avg_metrics

    logger.info(f"模型集成评估完成。平均AUC: {avg_metrics['auc']:.4f}, 平均F1: {avg_metrics['f1']:.4f}")

    return ensemble_results

def encode_sequences_for_prediction(sequences, model, logger):
    """为预测准备序列编码输入"""
    # 这里假设模型接受一个列表作为输入
    # 实际实现需要根据您的模型接口进行调整
    try:
        return [sequences]
    except Exception as e:
        logger.error(f"编码序列时出错: {str(e)}")
        return [sequences]

def plot_model_performance_comparison(activities, metrics_dict, save_path):
    """绘制模型性能对比条形图"""
    # 准备数据
    metric_names = ['AUC', 'F1', 'Precision', 'Recall', 'Accuracy', 'Specificity']
    data = []

    for activity in activities:
        model_metrics = metrics_dict[activity]
        data.append([
            model_metrics['auc'],
            model_metrics['f1'],
            model_metrics['precision'],
            model_metrics['recall'],
            model_metrics['accuracy'],
            model_metrics['specificity']
        ])

        # 创建DataFrame
    df = pd.DataFrame(data, index=activities, columns=metric_names)

    # 根据活性数量调整图表大小
    fig_height = max(8, len(activities) * 0.5)
    plt.figure(figsize=(12, fig_height))

    # 排序活性，按AUC降序
    df = df.sort_values('AUC', ascending=False)

    # 绘制条形图
    ax = df.plot(kind='barh', figsize=(12, fig_height), width=0.7)

    # 添加网格
    plt.grid(axis='x', linestyle='--', alpha=0.7)

    # 设置标题和标签
    plt.title('Comparison among models', fontsize=14)
    plt.xlabel('Performance', fontsize=12)
    plt.ylabel('Activity', fontsize=12)

    # 添加图例
    plt.legend(title='Indicator', bbox_to_anchor=(1.05, 1), loc='upper left')

    # 设置x轴范围
    plt.xlim(0, 1.05)

    # 为每个条形添加数值标签
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', padding=3)

        # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'activities': activities,
        'metrics_dict': metrics_dict,
        'metric_names': metric_names,
        'data': data,
        'df': df,
        'save_path': save_path,
    }

    joblib.dump(TData, save_path+".joblib", compress=0)

def plot_correlation_heatmap(activities, correlation_matrix, save_path):
    """绘制模型预测相关性热图"""

    plt.figure(figsize=(10, 8))

    # 绘制热图
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)

    sns.heatmap(correlation_matrix, mask=mask, cmap=cmap, vmax=1, vmin=-1, center=0,
                square=True, linewidths=.5, annot=True, fmt=".2f",
                xticklabels=activities, yticklabels=activities)

    # 设置标题
    plt.title('Correlation matrix with prediction', fontsize=14)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'activities': activities,
        'correlation_matrix': correlation_matrix,
        'save_path': save_path
    }
    joblib.dump(TData, save_path+".joblib", compress=0)


def plot_prediction_overlap(pred_overlap, save_path):
    """绘制预测活性重叠条形图"""
    # 转换为DataFrame
    df = pd.DataFrame(pred_overlap)

    # 限制显示最多前15个组合
    if len(df) > 15:
        df = df.iloc[:15]

        # 根据组合数量调整图表大小
    fig_height = max(6, len(df) * 0.4)
    plt.figure(figsize=(12, fig_height))

    # 绘制条形图
    bars = plt.barh(df['Activity combination'], df['Sample counts'], color='skyblue')

    # 添加百分比标签
    for i, bar in enumerate(bars):
        width = bar.get_width()
        label_x_pos = width * 1.01
        plt.text(label_x_pos, bar.get_y() + bar.get_height() / 2,
                 f"{df['百分比'].iloc[i]:.1f}%",
                 va='center', fontsize=9)

        # 设置标题和标签
    plt.title('Activity combination distribution with prediction', fontsize=14)
    plt.xlabel('Sample counts', fontsize=12)
    plt.ylabel('Activity combination', fontsize=12)

    # 添加网格
    plt.grid(axis='x', linestyle='--', alpha=0.7)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'pred_overlap': pred_overlap,
        'df': df,
        'save_path': save_path
    }
    joblib.dump(TData, save_path+".joblib", compress=0)

def plot_activity_count_distribution(activity_dist, save_path):
    """绘制每个样本预测活性数量分布"""
    # 转换为DataFrame
    df = pd.DataFrame(activity_dist)

    plt.figure(figsize=(10, 6))

    # 绘制条形图
    bars = plt.bar(df['Activity counts'], df['Sample counts'], color='lightgreen')

    # 添加百分比标签
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height * 1.01,
                 f"{height}", ha='center', va='bottom')

        # 添加拟合曲线(如果数据点足够)
    if len(df) >= 3:
        try:
            # 生成平滑曲线
            x = df['Activity counts']
            y = df['Percentage']

            # 使用多项式拟合
            z = np.polyfit(x, y, 2)
            p = np.poly1d(z)

            # 生成更多点以使曲线平滑
            x_smooth = np.linspace(x.min(), x.max(), 100)
            y_smooth = p(x_smooth)

            # 绘制曲线
            plt.plot(x_smooth, y_smooth, 'r--', linewidth=2)
        except:
            pass  # 如果拟合失败则忽略

    # 设置标题和标签
    plt.title('Predicted sample activity distribution', fontsize=14)
    plt.xlabel('Activity counts', fontsize=12)
    plt.ylabel('Sample counts', fontsize=12)

    # 使x轴只显示整数
    plt.xticks(df['Activty counts'])

    # 添加网格
    plt.grid(axis='y', linestyle='--', alpha=0.7)

    # 调整布局
    plt.tight_layout()

    # 保存图表
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    TData = {
        'activity_dist': activity_dist,
        'df': df,
        'save_path': save_path
    }

    joblib.dump(TData, save_path+'.joblib', compress=0)
#-------------------------独立模型的保存----------------------------------------------
def save_meta(activity,meta_path,meta,metrics,pos_count_balanced,neg_count_balanced,logger):
    meta["metrics"]=metrics
    meta["Create_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    meta["pos_count_balanced"] = pos_count_balanced,
    meta["neg_count_balanced"] = neg_count_balanced
    np.save(meta_path, meta)  # 将元数据保存至npy文件
    logger.info(f"[{activity}] 模型与元数据已保存 → {meta_path}")

def save_activity_model(model         : Model,
                        threshold     : float,
                        metrics       : Dict[str, float],
                        best_params   : Dict[str, Any],
                        activity      : str,
                        base_dir      : str,
                        model_path     : str,
                        meta_path     : str,
                        logger,encoder_resources,physchem_config,pos_count_balanced, neg_count_balanced,
                        force_overwrite: bool = False,

    ):
    """
    将单个活性的完整模型+元数据保存到统一目录。

    保存文件：
      base_dir/activity.keras         —— Keras 原生格式
      base_dir/activity_meta.json     —— 元数据（阈值/指标/参数哈希等）
    """
    # 1) 保存模型（包含两个输出: 预测+注意力）
    model.save(model_path, save_format="tf", include_optimizer=True)

    # 2) 保存元数据
    meta = {
        "version": DirDic['Version'],
        "activity": activity,
        "threshold"   : float(threshold),
        "metrics"     : metrics,
        "best_params" : best_params,
        "max_len": encoder_resources.get("max_len"),
        "feature_names": physchem_config.get("features", []) if physchem_config else [],
        "Create_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "pos_count_balanced":pos_count_balanced,
        "neg_count_balanced":neg_count_balanced
    }
    np.save(meta_path, meta)  # 将元数据保存至npy文件

    # with open(meta_path, "w", encoding="utf-8") as f:
    #     json.dump(meta, f, indent=2, ensure_ascii=False)

    logger.info(f"[{activity}] 模型与元数据已保存 → {model_path}")

#-------------------------模型的加载与应用示例----------------------------------------------

def load_models(integrated_dir,target_activities,logger):
    models_dict = dict()
    thresholds_dict = dict()
    metrics_dict = dict()
    best_params_dict = dict()
    for activity in target_activities:
        Sonmodel_Dir = os.path.join(integrated_dir, activity)
        model_path = os.path.join(Sonmodel_Dir, f"{activity}.tf")
        meta_path = os.path.join(Sonmodel_Dir, f"{activity}_meta.npy")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"找不到模型文件: {model_path}")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"找不到模型元文件: {meta_path}")
        model, meta = loadmodel_meta(model_path, meta_path, TrainParas)
        logger.info(f"[{activity}] 模型与元数据加载完成")
        models_dict[activity] = model
        thresholds_dict[activity] = meta["threshold"]
        metrics_dict[activity] = meta["metrics"]
        best_params_dict[activity] = meta["best_params"]
    return models_dict,thresholds_dict,metrics_dict,best_params_dict

def load_ShareInfos(integrated_dir,logger):
    share_dir = os.path.join(integrated_dir, "shared_resources")
    with open(os.path.join(share_dir, "encoder_resources.pkl"), "rb") as f:
        encoder_resources: Dict[str, Any] = pickle.load(f)
    physchem_config = None
    phy_path = os.path.join(share_dir, "physchem_config.json")
    if os.path.exists(phy_path):
        physchem_config = json.load(open(phy_path, "r", encoding="utf-8"))
        logger.info("已加载理化特性配置")
    return  encoder_resources,physchem_config

def loadphyschemdata(peptides_list,encoder_resources,physchem_config):
    # 预处理筛选有效序列
    valid_sequences = []
    valid_indices = []
    invalid_indices = []
    invalid_reasons = {}
    max_len = encoder_resources.get("max_len", 100)
    # 标准氨基酸
    AA_LETTERS = "ACDEFGHIKLMNPQRSTVWY"
    for i, seq in enumerate(peptides_list):
        try:
            # 检查序列有效性
            if not isinstance(seq, str) or not seq:
                raise ValueError("序列为空或非字符串")

                # 检查是否含有非标准氨基酸
            if any(aa not in AA_LETTERS for aa in seq):
                non_std_aas = set(aa for aa in seq if aa not in AA_LETTERS)
                raise ValueError(f"含有非标准氨基酸: {', '.join(non_std_aas)}")

                # 序列过长或过短可能导致预测问题
            if len(seq) > max_len:
                raise ValueError(f"序列长度({len(seq)})超过模型最大支持长度({max_len})")

                # 序列有效，加入有效列表
            valid_sequences.append(seq)
            valid_indices.append(i)

        except ValueError as e:
            # 记录无效序列和原因
            invalid_indices.append(i)
            invalid_reasons[i] = str(e)

            # 如果没有有效序列，直接返回全部无效
    if not valid_sequences:
        results = [None] * len(peptides_list)
        for i, seq in enumerate(peptides_list):
            results[i]={
            "sequence": peptides_list[i],
            "prediction": "Invalid Sequence",
            "probability": None,
            "label": None,
            "reason": invalid_reasons.get(i, "未知原因")
        }

        return False,results#第一个变量表示是否存在有效多肽

        # 步骤2: 计算理化特性(如果启用)
    physchem_data = None
    physchem_valid_indices = list(range(len(valid_sequences)))  # 默认所有序列都有效
    # 定义所有可用的特性及其计算函数
    ALL_FEATURES = {
        "molecular_weight": lambda pa: pa.molecular_weight(),
        "aromaticity": lambda pa: pa.aromaticity(),
        "instability_index": lambda pa: pa.instability_index(),
        "isoelectric_point": lambda pa: pa.isoelectric_point(),
        "gravy": lambda pa: pa.gravy(),  # Grand average of hydropathy
        "hydrophobicity": lambda pa: pa.gravy(),  # 同义词，为了与配置参数匹配
        "secondary_alpha": lambda pa: pa.secondary_structure_fraction()[0],  # Alpha helix fraction
        "secondary_beta": lambda pa: pa.secondary_structure_fraction()[1],  # Beta sheet fraction
        "secondary_turn": lambda pa: pa.secondary_structure_fraction()[2],  # Turn fraction
        "molar_extinction_280": lambda pa: pa.molar_extinction_coefficient()[0],  # Assuming Cys reduced
        "molar_extinction_280_oxidized": lambda pa: pa.molar_extinction_coefficient()[1],  # Assuming Cys oxidized
        "charge_at_pH7": lambda pa: pa.charge_at_pH(7.0),  # Net charge at physiological pH
    }
    if physchem_config:
        features0 = physchem_config.get("features", "all")
        if features0 == "all":
            features = list(ALL_FEATURES.keys())
            # 否则，确保所有选定的特性都是可用的
        else:
            features = [f for f in features0 if f in ALL_FEATURES]

        physchem_data = np.zeros((len(valid_sequences), len(features)), dtype=np.float32)
        physchem_valid_indices = []
        physchem_invalid_indices = []

        for i, seq in enumerate(valid_sequences):
            try:
                pa = ProteinAnalysis(seq)
                for j, feature in enumerate(features):
                    physchem_data[i, j] = ALL_FEATURES[feature](pa)
                physchem_valid_indices.append(i)
            except Exception as e:
                # 记录理化计算失败的序列
                physchem_invalid_indices.append(i)
                orig_idx = valid_indices[i]
                invalid_indices.append(orig_idx)
                invalid_reasons[orig_idx] = f"理化特性计算失败: {str(e)}"
        # 更新理化特性数据，只保留计算成功的序列
        if physchem_invalid_indices:
            physchem_data = physchem_data[physchem_valid_indices]
        # 应用归一化/标准化
        if len(physchem_valid_indices) > 0 and physchem_config.get("normalization") != "none":
            normalization_method = physchem_config.get("normalization", "standard")
            scaler = None
            if normalization_method == "standard":
                scaler = StandardScaler()
            elif normalization_method == "minmax":
                scaler = MinMaxScaler()
            elif normalization_method == "robust":
                scaler = RobustScaler()
            else:
                scaler = StandardScaler()
            physchem_data = scaler.fit_transform(physchem_data)
    # 步骤3: 更新有效序列列表，排除理化特性计算失败的序列
    final_valid_sequences = []
    final_valid_indices = []

    for i in physchem_valid_indices:
        final_valid_sequences.append(valid_sequences[i])
        final_valid_indices.append(valid_indices[i])

        # 如果没有最终有效序列，直接返回全部无效
    if not final_valid_sequences:
        results = [None] * len(peptides_list)
        for i, seq in enumerate(peptides_list):
            results[i]={
            "sequence": peptides_list[i],
            "prediction": "Invalid Sequence",
            "probability": None,
            "label": None,
            "reason": invalid_reasons.get(i, "未知原因")
        }

        return False,results#第一个变量表示是否存在有效多肽
    Seq_Indices=(final_valid_sequences,final_valid_indices,valid_sequences,valid_indices,invalid_indices,invalid_reasons,physchem_data)
    return True,Seq_Indices


def preprocess_inputs(inputs_for_pred):
    """
    预处理输入数据，确保数据类型正确
    """
    processed_inputs = []
    for input_data in inputs_for_pred:
        # 确保数据是数值类型
        if isinstance(input_data, np.ndarray):
            # 转换为浮点数类型
            processed_input = input_data.astype(np.float32)
        elif isinstance(input_data, list):
            processed_input = np.array(input_data, dtype=np.float32)
        else:
            raise ValueError(f"无法处理的输入类型: {type(input_data)}")

        processed_inputs.append(processed_input)

    return processed_inputs

# 考虑对注意力矩阵进行更复杂的处理
def calculate_attention_weights(attention_output):
    # 1. 沿着最后一个维度求和，捕获跨头的交互
    att_mat = np.sum(attention_output, axis=0)

    # 2. 自注意力矩阵对角线可能更有意义
    diag_weights = np.diagonal(att_mat, axis1=0, axis2=1)

    # 3. 归一化处理
    weights = (diag_weights - diag_weights.min()) / (diag_weights.max() - diag_weights.min())

    return weights

def apply_contribution_analysis(model,single_attn_tensor,idx, activity,fseq,single_encoded_seq,single_physchem_data,single_pred_prob,single_pred_label,threshold,logger,figureDir):
    # 步骤5 更新计算各多肽活性扰动分析与注意力可视化结果
    logger.info(
        f"分析样本 {fseq} | "
        f"预测={single_pred_prob:.3f} ({single_pred_label}) | "
        f"序列长度={len(fseq)}"
    )
    # ---------- 扰动分析 ----------
    contributions, key_residues = calculate_residue_contributions(
        model,
        single_encoded_seq,
        single_physchem_data,
        single_pred_prob,
        logger
    )
    # ---------- 注意力权重 ----------
    attention_weights = None
    attention_key_residues = None
    # 优先使用模型显式输出的注意力
    attention_output =single_attn_tensor
    pos_importance = calculate_attention_weights(attention_output)
    seq_len = len(fseq)
    if len(pos_importance) > seq_len:
        attention_weights = pos_importance[:seq_len]
    elif len(pos_importance) < seq_len:
        # 如果pos_importance长度小于序列长度，则进行填充(用0或其他合理值)
        padding_len = seq_len - len(pos_importance)
        attention_weights = np.concatenate([pos_importance, np.zeros(padding_len)])
    else:
        attention_weights = pos_importance

    # 归一化找 key residues
    tot = attention_weights.sum()
    if tot > 0:
        norm_w = attention_weights / tot * 100
        mean_w = norm_w.mean()
        key_pos = np.where(norm_w > mean_w)[0]
        if len(key_pos):
            attention_key_residues = [(p, norm_w[p]) for p in key_pos]
            attention_key_residues.sort(key=lambda x: x[1], reverse=True)
            logger.info(
                "注意力 Top 3: " +
                ", ".join([f"{p + 1}:{fseq[p]}({w:.1f}%)"
                           for p, w in attention_key_residues[:3]])
            )
    # ---------- 绘图 ----------
    plot_path,KeyRaoDong,KeyAttention = visualize_contributions_with_attention(
        fseq,
        contributions,
        key_residues,
        attention_weights,
        attention_key_residues,
        activity,
        single_pred_prob,
        threshold,
        'Unknown sample',
        figureDir,
        datetime.now().strftime("%Y%m%d_%H%M%S"),
        idx
    )
    # ---------- 结果记录 ----------
    explanation = {
        "sequence": fseq,
        "true_label": 'Unknown sample',
        "pred_prob": single_pred_prob,
        "pred_label": single_pred_label,
        "contributions": contributions,
        "key_residues": key_residues,
        "plot_path": plot_path,
        'KeyRaoDong': KeyRaoDong,
        'KeyAttention': KeyAttention
    }
    if attention_weights is not None:
        explanation["attention_weights"] = attention_weights
        explanation["attention_key_residues"] = attention_key_residues
    return explanation

def load_and_apply_models(integrated_dir     : str,
                          target_activities  : List[str],
                          PeptidesList       : List[str],
                          figureDir          : str,
                          logger             : logging.Logger
                          ):
    """
    integrated_dir   …/IntegratedModels/Models
    Peptide      原始多肽序
    返回:
        pred_df        行=多肽, 列=activity_prob / activity_pred
        attention_dict {'activity': {'peptide_idx': [w1,w2,...]}}
    """
    # 步骤5: 初始化构建结果列表 (保持原序列顺序)
    results = [{} for _ in range(len(PeptidesList))]

    # ──共享资源──────────────────────────────────
    encoder_resources,physchem_config = load_ShareInfos(integrated_dir,logger)

    # 加载各个子模型组成混合模型──────────────────────────────────
    models_dict, thresholds_dict, metrics_dict, best_params_dict = load_models(integrated_dir,target_activities,logger)
    # 预处理多肽及其理化特性数据──────────────────────────────────
    isValid, Seq_Indices_results= loadphyschemdata(PeptidesList,encoder_resources,physchem_config)
    if not isValid:
        for a0, activity in enumerate(target_activities):
            for i,tseq in enumerate(PeptidesList):
                if a0==0:
                    results[i]["sequence"]=PeptidesList[i]
                    results[i]["prediction"] = ["Invalid"]
                    results[i]["probability"]=[None]
                    results[i]["prediction_Lablel"] = [None]
                    results[i]["attention_score"] = [None]
                    results[i]["reason"] = Seq_Indices_results[i]["reason"]
                else:
                    results[i]["prediction"].append("Invalid")
                    results[i]["probability"] .append(None)
                    results[i]["prediction_Lablel"].append(None)
                    results[i]["attention_score"] .append(None)
                    results[i]["reason"] .append(Seq_Indices_results[i]["reason"])
        return Seq_Indices_results
    final_valid_sequences,final_valid_indices,valid_sequences,valid_indices,invalid_indices,invalid_reasons,physchem_data= Seq_Indices_results
    # ──编码序列──────────────────────────────────
    # max_len = encoder_resources["max_length"]
    max_len = encoder_resources["max_length"]
    token_to_index = encoder_resources.get("token_to_index", {})
    encoded_seqs = []
    for seq in final_valid_sequences:
        if isinstance(seq, str):
            SeqCode=encode_single_sequence(seq, max_len, token_to_index)
            encoded_seqs.append(SeqCode)
        else:
            encoded_seqs.append(seq)
    encoded_seqs = np.array(encoded_seqs)
    # 填充无效序列结果
    for i,Pep in enumerate(PeptidesList):
        results[i] ={}
    # 准备输入数据集
    inputs_for_pred = [encoded_seqs]
    if physchem_data is not None:
        inputs_for_pred.append(physchem_data)
    # 步骤5: 批量预测：处理预测结果
    # 修改预测代码
    # inputs_for_pred = preprocess_inputs(inputs_for_pred)

    for a0, activity in enumerate(target_activities):
        raw_pred = models_dict[activity].predict(inputs_for_pred, verbose=0)
        if isinstance(raw_pred, (list, tuple)):
            pred_probs = raw_pred[0].ravel()  # (N,) 概率向量
            attn_tensor = raw_pred[1]  # (N, …) 注意力张量
        else:
            pred_probs = raw_pred.ravel()
            attn_tensor = None  # 模型没有显式注意力输出
        pred_labels = (pred_probs >= thresholds_dict[activity]).astype(int)

        #步骤5 计算每个多肽对应的扰动分析和注意力分析结果
        # 存储所有多肽解释结果
        peptide_explanations = []
        total = len(final_valid_sequences)
        for idx, fseq in enumerate(final_valid_sequences):
            # 计算并显示进度百分比
            progress = (idx + 1) / total * 100
            sys.stdout.write(f"\r预测进度: {progress:.2f}% ({idx + 1}/{total})")
            sys.stdout.flush()
            single_encoded_seq = encoded_seqs[idx]
            single_pred_prob = float(pred_probs[idx])
            single_pred_label = pred_labels[idx]
            single_physchem_data=physchem_data[idx]
            threshold = thresholds_dict[activity]
            single_attn_tensor=attn_tensor[idx]
            model = models_dict[activity]
            # 存储所有多肽解释结果
            single_peptide_explanation=apply_contribution_analysis(model, single_attn_tensor, idx, activity, fseq, single_encoded_seq,
                                        single_physchem_data, single_pred_prob, single_pred_label, threshold,logger,figureDir)
            # single_peptide_explanation=None
            peptide_explanations.append(single_peptide_explanation)
        print()
        # 步骤6: 更新结果列表 (保持原序列顺序)
        #填充无效序列结果
        for i in invalid_indices:
            if a0==0:
                results[i][ "sequence"]=PeptidesList[i]
                results[i]["prediction"] = ["Invalid"]
                results[i]["probability"]=[None]
                results[i]["prediction_Lablel"] = [None]
                results[i]["attention_score"] = [None]
                results[i]["reason"] = [invalid_reasons.get(i, "未知原因")]
            else:
                results[i]["prediction"].append("Invalid")
                results[i]["probability"] .append(None)
                results[i]["prediction_Lablel"].append(None)
                results[i]["attention_score"] .append(None)
                results[i]["reason"] .append(invalid_reasons.get(i, "未知原因"))
        #填充有效结果序列
        for i, orig_idx in enumerate(final_valid_indices):
            # 获取概率
            prob = float(pred_probs[i])
            label = pred_labels[i]
            attscore = attn_tensor [i]
            explanation = peptide_explanations[i]
            if a0==0:
                results[orig_idx]["sequence"] = PeptidesList[orig_idx]
                results[orig_idx]["prediction"] = ["Valid"]
                results[orig_idx]["probability"] = [prob]
                results[orig_idx]["prediction_Lablel"] = [label]
                results[orig_idx]["attention_score"] = [attscore]
                results[orig_idx]["reason"] = ['']
                results[orig_idx]['explanations'] = [explanation]
            else:
                results[orig_idx]["prediction"] .append ("Valid")
                results[orig_idx]["probability"] .append (prob)
                results[orig_idx]["prediction_Lablel"] .append (label)
                results[orig_idx]["attention_score"] .append (attscore)
                results[orig_idx]["reason"] .append ('')
                results[orig_idx]['explanations'].append(explanation)
    logger.info("预测完成")
    return results

#------------------------主函数工具函数-------------------------------------------
def build_save_paths(integrated_dir, activity):
    """返回模型、元数据、日志等统一路径"""
    Sonmodel_Dir= os.path.join(integrated_dir,activity)
    os.makedirs(Sonmodel_Dir, exist_ok=True)
    mdl_path  = os.path.join(Sonmodel_Dir, f"{activity}.tf")
    meta_path = os.path.join(Sonmodel_Dir, f"{activity}_meta.npy")
    return mdl_path, meta_path, Sonmodel_Dir

# ---------- 共享资源保存 ----------
def save_shared_resources(shared_dir: str,
                          encoder_resources: Dict[str, Any],
                          physchem_config : Dict[str, Any] or None,
                          logger):
    """
    只保存一次的公共资源：
      · 序列编码器 (pickle)
      · 理化特性配置 (json，可选)
    如果文件已经存在则不重复保存。
    """
    os.makedirs(shared_dir, exist_ok=True)

    encoder_path = os.path.join(shared_dir, "encoder_resources.pkl")
    if not os.path.exists(encoder_path):
        with open(encoder_path, "wb") as f:
            pickle.dump(encoder_resources, f)
        logger.info(f"已写入编码器资源 → {encoder_path}")
    else:
        logger.info("编码器资源已存在，跳过保存")

    if physchem_config:
        phys_path = os.path.join(shared_dir, "physchem_config.json")
        if not os.path.exists(phys_path):
            with open(phys_path, "w", encoding="utf-8") as f:
                json.dump(physchem_config, f, indent=2, ensure_ascii=False)
            logger.info(f"已写入理化特性配置 → {phys_path}")
        else:
            logger.info("理化特性配置已存在，跳过保存")
# ---------- 共享资源保存 ----------
def loadmodel_meta_h5(mdl_path,meta_path,TrainParas):
    model = tf.keras.models.load_model(
        mdl_path,
        custom_objects={
            'AddPositionEncoding': AddPositionEncoding,
            'SinusoidalPositionEncoding': SinusoidalPositionEncoding,
            'padding_mask': padding_mask,
            'identity_layer': identity_layer,
            'Adam': tf.keras.optimizers.Adam  # 显式指定优化器版本
        },
        safe_mode=False,
        compile=False
    )
    metrics_config = TrainParas.get("metrics", {})
    all_metrics = metrics_config.get("all_metrics", ["accuracy", "precision", "recall", "f1", "auc"])
    keras_metrics=['accuracy']
    if 'auc' in all_metrics:  # all_metrics 由外层决定
        keras_metrics.append(tf.keras.metrics.AUC(name='auc'))
    if 'recall' in all_metrics:
        keras_metrics.append(tf.keras.metrics.Recall(name='recall'))
    if 'precision' in all_metrics:
        keras_metrics.append(tf.keras.metrics.Precision(name='precision'))

    DataArray = np.load(meta_path, allow_pickle=True)
    meta = DataArray.item()
    learning_rate = meta["best_params"]['training']['learning_rate']
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=['binary_crossentropy', None],
        loss_weights=[1.0, 0.0],
        metrics=[keras_metrics,None]
    )
    return model,meta

def loadmodel_meta(mdl_path,meta_path,TrainParas):
    # 对于TF格式，不需要为标准优化器指定custom_objects
    model = tf.keras.models.load_model(
        mdl_path,
        custom_objects={
            'AddPositionEncoding': AddPositionEncoding,
            'SinusoidalPositionEncoding': SinusoidalPositionEncoding,
            'padding_mask': padding_mask,
            'identity_layer': identity_layer
            # 移除了标准优化器的显式指定
        },
        safe_mode=False,
        compile=True  # 设置为True以保留优化器状态
    )
    print("模型加载成功（已保留优化器状态）")

    # 加载元数据
    DataArray = np.load(meta_path, allow_pickle=True)
    meta = DataArray.item()
    # 设置为评估模式
    tf.keras.backend.set_learning_phase(0)

    return model,meta


def print_dict_memory(dict_name, obj, logger):
    """
    支持多种对象类型的内存分析
    """
    import sys
    logger.info(f"{dict_name} 内存分析:")

    # 针对 Keras 模型
    if hasattr(obj, 'count_params'):
        # 总参数量
        total_params = obj.count_params()
        logger.info(f"总参数量: {total_params:,}")
        # 层级参数
        logger.info("\n层级参数:")
        for layer in obj.layers:
            layer_params = layer.count_params()
            logger.info(f"{layer.name}: {layer_params:,} 参数")
            # 内存估算
        # model_size_bytes = sum(p.size * p.itemsize for p in obj.weights)
        model_size_bytes = sum(tf.size(w).numpy() * w.dtype.size for w in obj.weights)
        model_size_mb = model_size_bytes / 1024 / 1024
        logger.info(f"\n估算内存占用: {model_size_mb:.2f} MB")
        # 针对字典
    elif hasattr(obj, 'items'):
        total_size = 0
        for key, value in obj.items():
            item_size = sys.getsizeof(value) / (1024 * 1024)
            total_size += item_size
            logger.info(f"  {key}: {item_size:.4f} MB")
        logger.info(f"总计: {total_size:.4f} MB")

        # 其他类型对象
    else:
        logger.info(f"对象类型: {type(obj)}")
        logger.info(f"对象大小: {sys.getsizeof(obj) / (1024 * 1024):.4f} MB")

#------------------------模型训练与构建主函数-------------------------------------------
def train_parent_indualactivity_models(TrainParas):
    """
    多肽生物活性预测模型训练主函数 - 为每个活性单独训练二分类模型
    主要流程:
    1. 初始化与环境设置
    2. 数据加载与全局预处理
    3. 活性选择与全局测试集划分
    4. 为每个活性执行超参数搜索与模型训练
    5. 模型集成评估
    6. 模型保存与应用演示
    参数:
        TrainParas: 训练参数字典，包含所有配置选项
    返回:
        result_dict: 包含训练结果的字典
    """
    # =====================================================================
    # 1. 初始化与环境设置 (创建基础目录和主日志)
    # =====================================================================
    start_time = time.time()
    ModelPath, logger = setup_training_environment(TrainParas)
    # 获取集成模型保存路径
    integrated_models_dir = os.path.join(ModelPath, "IntegratedModels")
    integrated_figures_dir = os.path.join(integrated_models_dir, "Figures")
    os.makedirs(integrated_figures_dir, exist_ok=True)
    # 创建集成模型评估目录
    integrated_models_Dir= os.path.join(ModelPath, "IntegratedModels", "Models")
    os.makedirs(integrated_models_Dir, exist_ok=True)

    logger.info("=" * 80)
    logger.info(f"开始独立活性预测模型训练 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 80)

    # =====================================================================
    # 2. 数据加载与全局预处理
    # =====================================================================
    logger.info("\n\n" + "=" * 50)
    logger.info("阶段1: 数据加载与全局预处理")
    logger.info("=" * 50)

    # 加载数据并进行探索性分析
    data, all_activities, activity_counts,token_to_index = load_and_analyze_data(
        TrainParas["file_path"], ModelPath, logger,
        visualize=TrainParas.get("visualization", {}).get("save_individual_plots", True)
    )
    # 2. 处理无法计算理化特性的序列
    # 这一步在数据集划分前完成
    clean_data = preprocess_sequences(data, TrainParas, logger)
    # 3. 全局预计算理化特性
    clean_data, physchem_data, seq_to_features_map, physchem_config  = process_physicochemical_features(clean_data, TrainParas, ModelPath, logger)
    # 准备序列编码相关资源
    encoder_resources = prepare_sequence_encoders( clean_data['Sequence'].values, TrainParas, ModelPath, token_to_index,logger)
    #存储阵列模型共享资源
    shared_dir = os.path.join(integrated_models_Dir, "shared_resources")
    save_shared_resources(shared_dir, encoder_resources, physchem_config, logger)

    # =====================================================================
    # 4. 活性选择与全局测试集划分
    # =====================================================================
    logger.info("\n\n" + "=" * 50)
    logger.info("阶段2: 活性选择与全局测试集划分")
    logger.info("=" * 50)
    # 选择要训练的活性
    selected_activities, activity_info = select_activities_for_training(clean_data,all_activities, activity_counts, TrainParas, logger)

    logger.info(f"选定的活性列表 ({len(selected_activities)}): {', '.join(selected_activities)}")
    # 划分全局测试集
    train_data, test_result, split_info = split_global_test_set(clean_data, physchem_data, seq_to_features_map, TrainParas, selected_activities, logger)

    # =====================================================================
    # 4. 为每个活性执行超参数搜索与模型训练
    # =====================================================================
    logger.info("\n\n" + "=" * 50)
    logger.info("阶段3: 超参数搜索与模型训练循环")
    logger.info("=" * 50)

    # 初始化结果存储容器
    models_dict = {}  # 存储训练好的模型
    thresholds_dict = {}  # 存储最佳决策阈值
    best_params_dict = {}  # 存储最佳超参数
    metrics_dict = {}  # 存储性能指标
    feature_importance = {}  # 存储特征重要性(如果有)
    attention_layers = {}  # 存储注意力层(如果有)
    hyperparameter_importance = {}  # 存储超参数重要性分析

    # 初始化性能记录DataFrame的行列表
    performance_rows = []

    # 训练所有选定活性的模型
    for idx, activity in enumerate(selected_activities):
        logger.info("\n" + "-" * 70)
        logger.info(f"处理活性 [{idx + 1}/{len(selected_activities)}]: {activity}")
        logger.info(time.time())
        logger.info("-" * 70)
        mdl_path, meta_path, Base_dir= build_save_paths(integrated_models_Dir, activity)
        #初始化当前活性子模型存储目录并检查是否已进行过训练（如需强制训练）：
        if TrainParas["CoverExisted"]:
            pass
        else:
            #检查是否模型文件均已存在
            if (os.path.exists(mdl_path) and os.path.exists(meta_path)):
                # 加载模型
                model, meta= loadmodel_meta (mdl_path,meta_path,TrainParas)
                # with open(meta_path, "r", encoding="utf-8") as f:
                #     meta = json.load(f)
                threshold = meta["threshold"]
                test_metrics = meta["metrics"]
                best_params=meta["best_params"]
                models_dict[activity] = model
                thresholds_dict[activity] = threshold
                metrics_dict[activity] = test_metrics
                #重新评价模型准确性，使用全局测试集中的阳性例划定评价数据集
                # 为当前活性创建目录
                activity_dir,FigureDir = create_activity_directory_update(activity, ModelPath, logger)
                # 1. 获取当前活性的数据
                activity_data = prepare_activity_dataset(test_result["data"], physchem_data, seq_to_features_map, activity,TrainParas, FigureDir,logger)

                balanced_data, pos_count_balanced, neg_count_balanced = prepare_balanced_data_with_params_test(
                    activity_data, best_params.get("data_preparation", {}), logger)

                # 5. 评估模型在全局测试集上的性能
                test_metrics, test_vis_paths = evaluate_activity_model(
                    model=model,
                    threshold=threshold,
                    X_test=balanced_data["X_test"],  # 正确使用test_result字典
                    y_test=balanced_data["y_test"],  # 从测试标签数组中获取当前活性的列
                    physchem_test=balanced_data["physchem_test"] , # 使用测试集理化特性
                    encoder_resources=encoder_resources,
                    activity=activity,
                    attention_weights=None,
                    figures_dir=FigureDir,
                    visualization_params=TrainParas.get("visualization", {}),
                    logger=logger
                )
                # 记录测试结果
                logger.info(
                    f"测试集性能: 准确率={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}, AUC={test_metrics['auc']:.4f}")

                #更新模型元文件
                save_meta(activity, meta_path, meta, test_metrics, pos_count_balanced, neg_count_balanced, logger)

                # 8. 记录性能
                performance_row = {
                    "Activity": activity,
                    "Positive_Samples": meta['pos_count_balanced'],
                    "Negative_Samples": meta['neg_count_balanced'],
                    "AUC": test_metrics["auc"],
                    "F1": test_metrics["f1"],
                    "Precision": test_metrics["precision"],
                    "Recall": test_metrics["recall"],
                    "Specificity": test_metrics["specificity"],
                    "Accuracy": test_metrics["accuracy"],
                    "Threshold": threshold,
                    "Balance_Method": best_params.get("data_preparation", {}).get("balance_method", "default")
                }
                performance_rows.append(performance_row)
                logger.info(time.time())
                logger.info(f"活性'{activity}'模型已存在，加载已有模型，并进入下一个模型的训练")
                continue
            else:
                pass
        # 为当前活性创建目录
        activity_dir = create_activity_directory(activity, ModelPath, logger)

        # 1. 获取当前活性的数据
        activity_data = prepare_activity_dataset(train_data, physchem_data, seq_to_features_map, activity, TrainParas, activity_dir,
                                 logger)
        # 2. 超参数优化或加载已有参数
        if TrainParas.get("hyperparameter_optimization", {}).get("enabled", False):
            # 创建超参数优化结果路径
            hyper_tuning_dir = os.path.join(activity_dir, "Hyper_tuning")
            # 检查是否存在之前优化的参数文件
            best_params_path = os.path.join(hyper_tuning_dir, "best_params.json")
            reuse_previous = TrainParas.get("hyperparameter_optimization", {}).get("reuse_previous_results", True)

            if os.path.exists(best_params_path) and reuse_previous:
                try:
                    # 尝试加载已有的最佳参数
                    with open(best_params_path, 'r') as f:
                        best_params = json.load(f)

                        # 检查参数完整性
                    required_keys = ["data_preparation", "model_architecture", "training"]
                    if all(key in best_params for key in required_keys):
                        logger.info(f"加载已有的超参数优化结果: {best_params_path}")

                        # 尝试加载超参数重要性
                        hp_importance_path = os.path.join(hyper_tuning_dir, "hyperparameter_importance.json")
                        if os.path.exists(hp_importance_path):
                            try:
                                with open(hp_importance_path, 'r') as f:
                                    hp_importance = json.load(f)
                            except Exception as e:
                                logger.warning(f"加载超参数重要性数据失败: {str(e)}")
                                hp_importance = {}
                        else:
                            hp_importance = {}

                            # 添加一个标记，表示这是复用的参数
                        best_params['_reused'] = True
                    else:
                        logger.warning(f"已有参数文件格式不完整，将重新进行优化")
                        # 执行超参数搜索
                        best_params, hp_importance = optimize_hyperparameters_for_activity(
                            activity, activity_data, encoder_resources, TrainParas, hyper_tuning_dir,
                            logger)
                except Exception as e:
                    logger.warning(f"加载已有参数失败: {str(e)}，将重新进行优化")
                    # 执行超参数搜索
                    best_params, hp_importance = optimize_hyperparameters_for_activity(
                        activity, activity_data, encoder_resources, TrainParas, hyper_tuning_dir,
                        logger)
            else:
                # 不存在已有参数或不复用，执行新的超参数搜索
                if not reuse_previous:
                    logger.info("已禁用复用之前的超参数优化结果")
                else:
                    logger.info("未找到之前的超参数优化结果")

                logger.info(f"开始为活性'{activity}'执行超参数优化...")
                best_params, hp_importance = optimize_hyperparameters_for_activity(
                    activity, activity_data, encoder_resources, TrainParas, hyper_tuning_dir,
                    logger)

                # 存储超参数重要性
            best_params_dict[activity] = best_params
            # hyperparameter_importance[activity] = hp_importance

            # 显示信息，标明参数来源
            if best_params.get('_reused', False):
                logger.info(f"使用之前优化的最佳参数: {best_params}")
                # 移除临时标记
                if '_reused' in best_params:
                    del best_params['_reused']
            else:
                logger.info(f"超参数优化完成，最佳参数: {best_params}")
        else:
            # 使用默认参数
            best_params = {
                "data_preparation": {},
                "model_architecture": TrainParas.get("model_architecture", {}),
                "training": TrainParas.get("training", {})
            }
            best_params_dict[activity] = best_params
            logger.info("超参数优化已禁用，使用默认参数")

        # balanced_data,pos_count_balanced,neg_count_balanced= prepare_balanced_data_with_params(
        #     activity_data, best_params.get("data_preparation", {}), logger
        # )

        # 4. 训练最终模型（单一模型或交叉验证）
        final_model_config = TrainParas.get("final_model_training", {})

        # 获取模型和图像保存路径
        models_dir = os.path.join(activity_dir, "Models")
        figures_dir = os.path.join(activity_dir, "Figures")

        if final_model_config.get("cross_validation", {}).get("enabled", False):
            logger.info(f"使用交叉验证训练活性'{activity}'的最终模型...")
            # 执行交叉验证训练,新增返回第一折的平衡数据
            model, threshold, metrics, attention_weights = train_with_cross_validation(
                activity_data=activity_data,
                activity=activity,
                encoder_resources=encoder_resources,
                best_params=best_params,
                final_model_config=TrainParas["final_model_training"],
                models_dir=models_dir,
                logger=logger,
                train_paras=TrainParas  # 传入顶层配置
            )
        else:
            logger.info(f"训练活性'{activity}'的单一最终模型...")
            raise ValueError(f"单一模型训练错误，方法仅针对交叉验证训练进行，如需要进行单一模型训练，请将折数填写为1个")
            # # 训练单一模型
            # model, threshold, metrics, attention_weights = train_final_model(
            # balanced_data, activity, encoder_resources,
            # best_params, final_model_config, models_dir, logger, TrainParas
            # )

        # if attention_weights is not None:
            # attention_layers[activity] = attention_weights

        # 5. 评估模型在全局测试集上的性能
        # 1. 获取当前活性的数据
        activity_data_test = prepare_activity_dataset(test_result["data"], physchem_data, seq_to_features_map, activity,
                                                 TrainParas, activity_dir, logger)

        balanced_data_test, pos_count_balanced_test, neg_count_balanced_test = prepare_balanced_data_with_params_test(
            activity_data_test, best_params.get("data_preparation", {}), logger)

        test_metrics, test_vis_paths = evaluate_activity_model(
            model=model,
            threshold=threshold,
            X_test=balanced_data_test["X_test"],  # 正确使用test_result字典
            y_test=balanced_data_test["y_test"],  # 从测试标签数组中获取当前活性的列
            physchem_test=balanced_data_test["physchem_test"],  # 使用测试集理化特性
            encoder_resources=encoder_resources,
            activity=activity,
            attention_weights=None,
            figures_dir=figures_dir,
            visualization_params=TrainParas.get("visualization", {}),
            logger=logger
        )
        # 记录测试结果
        logger.info(
            f"测试集性能: 准确率={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}, AUC={test_metrics['auc']:.4f}")

        # 6. 如果启用，分析特征重要性
        if physchem_data is not None and TrainParas.get("physicochemical_features", {}).get("feature_importance", True):
            importance = analyze_feature_importance(
                model=model,  # 训练好的模型
                X_train=activity_data["X_sequence"],  # 训练数据
                y_train=activity_data["y"],  # 训练标签
                physchem_train=activity_data.get("physchem"),  # 理化特性训练数据
                physchem_features=physchem_config.get("features", []),  # 理化特性名称列表
                activity=activity,  # 活性名称
                model_dir=activity_dir,  # 模型目录（使用活性目录作为基础目录）
                encoder_resources=encoder_resources,  # 编码资源
                threshold=threshold,  # 模型决策阈值
                train_paras=TrainParas,  # 训练参数
                logger=logger  # 日志记录器
            )
            # feature_importance[activity] = importance

        # 6-2 通过扰动分析，随机输出测试集多肽中各氨基酸对多肽活性的重要性，并作图展示各位置氨基酸对该活性的权重贡献（以柱状图的颜色标识贡献强弱，同时标记权重百分数标签）
        if TrainParas.get("visualization", {}).get("analyze_peptide_contributions", True):
            logger.info(f"开始分析{activity}活性的氨基酸贡献...")
            # 从测试集中随机抽取样本进行分析
            peptide_explanations = analyze_peptide_contributions(
                model=model,
                X_test=test_result["X_test"],
                y_test=test_result["y_test"][:, selected_activities.index(activity)],
                physchem_test=test_result["physchem_test"] if "physchem_test" in test_result else None,
                encoder_resources=encoder_resources,
                activity=activity,
                threshold=threshold,
                figures_dir=figures_dir,
                num_samples=5,  # 分析5个样本
                logger=logger
            )

            # 存储肽段解释结果
            if peptide_explanations:
                contributions_dir = os.path.join(activity_dir, "PeptideContributions")
                os.makedirs(contributions_dir, exist_ok=True)

                # 保存结果
                contrib_path = os.path.join(contributions_dir, f"{activity}_peptide_explanations.pkl")
                with open(contrib_path, 'wb') as f:
                    pickle.dump(peptide_explanations, f)

                logger.info(f"已保存{len(peptide_explanations)}个多肽的活性贡献分析结果到: {contrib_path}")


        logger.info(time.time())
        logger.info(f"活性'{activity}'的单一模型训练结束...")
        # 7. 存储每种活性肽的预测模型
        # 活性循环内 —— 训练完成后统一调用
        save_activity_model(model=model,
                            threshold=threshold,
                            metrics=test_metrics,
                            best_params=best_params_dict[activity],
                            activity=activity,
                            base_dir=Base_dir,
                            model_path=mdl_path,
                            meta_path=meta_path,
                            logger=logger,
                            encoder_resources=encoder_resources,
                            physchem_config=physchem_config,
                            pos_count_balanced=pos_count_balanced_test,
                            neg_count_balanced=neg_count_balanced_test)


        # models_dict[activity] = model
        # thresholds_dict[activity] = threshold
        # metrics_dict[activity] = test_metrics

        # 8. 记录性能
        performance_row = {
            "Activity": activity,
            "Positive_Samples": pos_count_balanced_test,
            "Negative_Samples": neg_count_balanced_test,
            "AUC": test_metrics["auc"],
            "F1": test_metrics["f1"],
            "Precision": test_metrics["precision"],
            "Recall": test_metrics["recall"],
            "Specificity": test_metrics["specificity"],
            "Accuracy": test_metrics["accuracy"],
            "Threshold": threshold,
            "Balance_Method": best_params.get("data_preparation", {}).get("balance_method", "default")
        }
        performance_rows.append(performance_row)

        # logger.info(f"'{activity}'模型占用内存情况检查")
        # print_dict_memory(f'{activity}模型变量',models_dict[activity] , logger)
        # print_dict_memory(f'{activity}阈值变量', thresholds_dict[activity], logger)
        # print_dict_memory(f'{activity}最佳超参数', best_params_dict[activity], logger)
        # print_dict_memory(f'{activity}评价结果矩阵', metrics_dict[activity], logger)
        # # if TrainParas.get("physicochemical_features", {}).get("feature_importance", True):
        # #     print_dict_memory(f'{activity}特征重要性', feature_importance[activity], logger)
        # # print_dict_memory(f'{activity}注意力层', attention_layers[activity], logger)
        # if TrainParas.get("hyperparameter_optimization", {}).get("enabled", False):
        #     print_dict_memory(f'{activity}参数重要性', hyperparameter_importance[activity], logger)

        logger.info(f"活性'{activity}'模型训练完成")
        logger.info(f"测试集性能: AUC={test_metrics['auc']:.4f}, F1={test_metrics['f1']:.4f}, "
                    f"精确率={test_metrics['precision']:.4f}, 召回率={test_metrics['recall']:.4f}")

        gc.collect()  # 强制垃圾回收

        # 创建性能DataFrame
    performance_df = pd.DataFrame(performance_rows)

    # 保存性能报告
    performance_path = os.path.join(ModelPath, "models_performance.csv")
    performance_df.to_csv(performance_path, index=False)
    logger.info(f"\n模型性能报告已保存至: {performance_path}")

    # 如果启用，生成性能可视化
    if TrainParas.get("visualization", {}).get("save_individual_plots", True):
        visualize_models_performance(
            performance_df, ModelPath,
            TrainParas.get("visualization", {}), logger
        )
    # =====================================================================
    # 5. 模型集成评估
    # =====================================================================
    # logger.info("\n\n" + "=" * 50)
    # logger.info("阶段4: 模型集成评估")
    # logger.info("=" * 50)

    # 对未编码的原始序列进行编码
    # 如果您的模型需要预先编码的序列，这一步会在evaluate_model_ensemble内部处理

    logger.info("模型训练结束，请查看相应存储文件...")
    # ensemble_results = evaluate_model_ensemble(
    #     X_test=test_result["X_test"],  # 测试集序列
    #     y_test=test_result["y_test"],  # 测试集标签
    #     models_dict=models_dict,  # 训练好的模型字典
    #     thresholds_dict=thresholds_dict,  # 决策阈值字典
    #     activities=selected_activities,  # 活性名称列表
    #     figures_dir=integrated_figures_dir,  # 图表保存路径
    #     visualization_params=TrainParas.get("visualization", {}),  # 可视化参数
    #     logger=logger  # 日志记录器
    # )
    #
    # # 保存集成评估结果
    # integrated_eval_dir = os.path.join(integrated_models_dir, "Evaluation")
    # os.makedirs(integrated_eval_dir, exist_ok=True)
    #
    # ensemble_results_path = os.path.join(integrated_eval_dir, "ensemble_metrics.json")
    # with open(ensemble_results_path, 'w', encoding='utf-8') as f:
    #     json.dump(ensemble_results, f, indent=2, ensure_ascii=False)
    # logger.info(f"集成模型评估结果已保存至: {ensemble_results_path}")
    #
    # # 打印集成模型的平均性能
    # avg_metrics = ensemble_results["average_metrics"]
    # logger.info(f"集成模型平均性能: AUC={avg_metrics['auc']:.4f}, F1={avg_metrics['f1']:.4f}, "
    #             f"准确率={avg_metrics['accuracy']:.4f}, 召回率={avg_metrics['recall']:.4f}")
    #
    # # 找出性能最好/最差的活性模型
    # model_metrics = ensemble_results["model_metrics"]
    # best_activity = max(model_metrics.items(), key=lambda x: x[1]['auc'])[0]
    # worst_activity = min(model_metrics.items(), key=lambda x: x[1]['auc'])[0]
    #
    # logger.info(f"性能最好的活性模型: {best_activity} (AUC={model_metrics[best_activity]['auc']:.4f})")
    # logger.info(f"性能最差的活性模型: {worst_activity} (AUC={model_metrics[worst_activity]['auc']:.4f})")
    #
    # # 分析高相关性的活性对
    # high_corr_pairs = []
    # for pair, corr_data in ensemble_results["correlation_analysis"]["activities_correlation"].items():
    #     if abs(corr_data["correlation"]) > 0.7 and corr_data["p_value"] < 0.05:
    #         high_corr_pairs.append((pair, corr_data["correlation"]))
    #
    # if high_corr_pairs:
    #     logger.info("发现高相关性的活性对:")
    #     for pair, corr in sorted(high_corr_pairs, key=lambda x: abs(x[1]), reverse=True)[:5]:
    #         logger.info(f"  {pair}: 相关系数 = {corr:.4f}")
    #
    #         # =====================================================================
    # # 6. 模型保存
    # # =====================================================================
    # logger.info("\n\n" + "=" * 50)
    # logger.info("阶段5: 模型系统保存:已迁移至独立保存，不再集中保存")
    # logger.info("=" * 50)
    #
    #
    # # =====================================================================
    # # 7. 模型加载与应用演示
    # # =====================================================================
    # logger.info("\n\n" + "=" * 50)
    # logger.info("阶段6: 模型加载与应用演示")
    # logger.info("=" * 50)
    #
    # # # 加载保存的各个子模型并演示应用
    # # load_and_apply_models(integrated_dir=integrated_models_Dir,
    # #                       target_activities=[],
    # #                       PeptidesList=['ACGHKLP'],
    # #                       logger=logger)
    #
    # # =====================================================================
    # # 8. 训练总结
    # # =====================================================================
    # end_time = time.time()
    # training_time = end_time - start_time
    #
    # # 计算平均性能指标
    # avg_metrics = {
    #     "auc": performance_df['AUC'].mean(),
    #     "f1": performance_df['F1'].mean(),
    #     "precision": performance_df['Precision'].mean(),
    #     "recall": performance_df['Recall'].mean(),
    #     "accuracy": performance_df['Accuracy'].mean()
    # }
    #
    # logger.info("\n\n" + "=" * 80)
    # logger.info(f"训练完成! 总用时: {training_time / 60:.2f}分钟")
    # logger.info(f"成功训练了 {len(models_dict)} 个活性模型")
    # logger.info(f"平均性能: AUC={avg_metrics['auc']:.4f}, F1={avg_metrics['f1']:.4f}, "
    #             f"精确率={avg_metrics['precision']:.4f}, 召回率={avg_metrics['recall']:.4f}")
    # logger.info(f"模型和结果保存在: {ModelPath}")
    # logger.info("=" * 80)
    #
    # # 返回完整结果
    # result_dict = {
    #     "models_dict": models_dict,
    #     "thresholds_dict": thresholds_dict,
    #     "best_params_dict": best_params_dict,
    #     "performance_df": performance_df,
    #     "ensemble_results": ensemble_results,
    #     "feature_importance": feature_importance,
    #     "hyperparameter_importance": hyperparameter_importance,
    #     "attention_layers": attention_layers,
    #     "model_path": ModelPath,
    #     "selected_activities": selected_activities,
    #     "training_time": training_time,
    #     "avg_metrics": avg_metrics
    # }
    #
    # return result_dict

#-----------------------模型调用预测的独立子函数-------------------------------------------
def analyze_model_attention(model, X_data, physchem_data, encoder_resources,
                            output_dir, activity_name, logger, max_samples=5):
    """
    分析模型的注意力权重，提供独立的接口用于单独对模型进行注意力分析

    参数:
        model: 训练好的模型
        X_data: 样本序列数据
        physchem_data: 理化特性数据(可选)
        encoder_resources: 编码器资源
        output_dir: 输出目录
        activity_name: 活性名称
        logger: 日志记录器
        max_samples: 最大样本数量

    返回:
        attention_data: 注意力数据字典
    """

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 随机选择样本或使用所有样本
    if len(X_data) > max_samples:
        logger.info(f"从{len(X_data)}个数据中随机选择{max_samples}个样本进行注意力分析")
        indices = np.random.choice(len(X_data), max_samples, replace=False)
        X_sample = [X_data[i] for i in indices]
        if physchem_data is not None:
            if isinstance(physchem_data, np.ndarray):
                physchem_sample = physchem_data[indices]
            else:
                physchem_sample = [physchem_data[i] for i in indices]
        else:
            physchem_sample = None
    else:
        logger.info(f"使用全部{len(X_data)}个样本进行注意力分析")
        X_sample = X_data
        physchem_sample = physchem_data

        # 提取注意力权重
    logger.info(f"正在分析模型 {activity_name} 的注意力权重...")
    attention_data = extract_attention_weights(
        model, X_sample, physchem_sample, encoder_resources, logger, max_samples
    )

    # 生成基础可视化
    visualize_attention_weights(
        attention_data, encoder_resources, output_dir,
        activity_name, timestamp, logger, max_samples
    )

    # 进行额外分析
    try:
        # 1. 位置重要性聚类分析
        if "position_importance" in attention_data and len(attention_data["position_importance"]) > 1:
            logger.info("执行位置重要性聚类分析...")
            analyze_position_importance_clustering(
                attention_data, output_dir, activity_name, timestamp, logger
            )

            # 2. 注意力与序列特征相关性分析
        logger.info("分析注意力与序列特征相关性...")
        analyze_attention_sequence_correlation(
            attention_data, X_sample, output_dir, activity_name, timestamp, logger
        )

        # 3. 自注意力与交叉注意力比较
        if "full_matrices" in attention_data:
            logger.info("分析自注意力与交叉注意力模式...")
            analyze_self_vs_cross_attention(
                attention_data, output_dir, activity_name, timestamp, logger
            )
    except Exception as e:
        logger.warning(f"执行高级注意力分析时出错: {str(e)}")
        logger.debug(traceback.format_exc())

    logger.info(f"模型 {activity_name} 的注意力分析完成，可视化结果保存在 {output_dir}")

    return attention_data

def analyze_position_importance_clustering(attention_data, output_dir, activity_name, timestamp, logger):
    """
    分析多个序列的位置重要性模式，寻找可能的聚类

    参数:
        attention_data: 注意力数据字典
        output_dir: 输出目录
        activity_name: 活性名称
        timestamp: 时间戳
        logger: 日志记录器

    返回:
        cluster_data: 聚类分析结果
    """
    try:
        position_importance = attention_data.get("position_importance", [])

        # 确保有足够的数据进行聚类
        if len(position_importance) < 2:
            logger.warning("样本数量不足以进行位置重要性聚类分析")
            return None

            # 转换为numpy数组进行处理
        importance_matrix = np.array(position_importance)

        # 应用标准化，使不同序列长度的数据可比
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        # 只对非零值进行标准化（因为零值通常代表填充）
        non_zero_mask = importance_matrix > 0
        if np.any(non_zero_mask):
            importance_matrix_normalized = np.zeros_like(importance_matrix, dtype=float)
            importance_matrix_normalized[non_zero_mask] = scaler.fit_transform(
                importance_matrix[non_zero_mask].reshape(-1, 1)
            ).reshape(-1)
        else:
            importance_matrix_normalized = importance_matrix

            # 尝试确定最佳聚类数
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        max_clusters = min(5, len(position_importance))  # 最多尝试5个聚类
        silhouette_scores = []

        # 如果只有两个样本，跳过silhouette分析
        if len(position_importance) == 2:
            optimal_clusters = 2
        else:
            # 计算不同聚类数的silhouette分数
            for n_clusters in range(2, max_clusters + 1):
                try:
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                    cluster_labels = kmeans.fit_predict(importance_matrix_normalized)

                    # 如果所有样本都分到同一个类，则无法计算轮廓系数
                    if len(np.unique(cluster_labels)) < 2:
                        silhouette_scores.append(-1)
                    else:
                        score = silhouette_score(importance_matrix_normalized, cluster_labels)
                        silhouette_scores.append(score)
                except Exception as e:
                    logger.warning(f"计算{n_clusters}个聚类的轮廓系数时出错: {str(e)}")
                    silhouette_scores.append(-1)

                    # 找到最佳聚类数
            if silhouette_scores:
                optimal_clusters = np.argmax(silhouette_scores) + 2  # +2因为我们从2开始
            else:
                optimal_clusters = 2  # 默认值

        # 用最佳聚类数进行聚类
        kmeans = KMeans(n_clusters=optimal_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(importance_matrix_normalized)

        # 计算每个聚类的中心模式
        cluster_centers = kmeans.cluster_centers_

        # 保存聚类结果
        cluster_data = {
            "optimal_clusters": optimal_clusters,
            "cluster_labels": cluster_labels.tolist(),
            "cluster_centers": cluster_centers.tolist() if isinstance(cluster_centers, np.ndarray) else cluster_centers,
            "silhouette_scores": silhouette_scores
        }

        # 生成聚类可视化
        plt.figure(figsize=(12, 8))

        # 为每个聚类使用不同颜色
        colors = plt.cm.tab10(np.linspace(0, 1, optimal_clusters))

        # 绘制每个样本的位置重要性，按聚类着色
        for i, (imp, label) in enumerate(zip(importance_matrix, cluster_labels)):
            plt.plot(imp, color=colors[label], alpha=0.5, linewidth=1)

            # 绘制聚类中心
        for i, center in enumerate(cluster_centers):
            plt.plot(center, color=colors[i], linewidth=3, label=f'聚类 {i + 1} 中心')

        plt.title(f'{activity_name} Location importance cluster analysis (k={optimal_clusters})')
        plt.xlabel('Position')
        plt.ylabel('Attention importance')
        plt.legend()
        plt.tight_layout()

        # 保存图像
        output_path = os.path.join(output_dir, f'{activity_name}_position_clusters_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        TData = {
            'activity_name': activity_name,
            'importance_matrix': importance_matrix,
            'cluster_labels': cluster_labels,
            'cluster_centers': cluster_centers,
            'optimal_clusters': optimal_clusters,
            'output_dir': output_dir
        }

        joblib.dump(TData, os.path.join(output_dir, f'{activity_name}_position_clusters_data.joblib'), compress=0)
        logger.info(f"位置重要性聚类分析完成，最佳聚类数: {optimal_clusters}，图像已保存至 {output_path}")

        return cluster_data

    except Exception as e:
        logger.error(f"进行位置重要性聚类分析时出错: {str(e)}")
        logger.debug(traceback.format_exc())
        return None


def analyze_attention_sequence_correlation(attention_data, sequences, output_dir, activity_name, timestamp, logger):
    """
    分析注意力权重与序列特征之间的相关性

    参数:
        attention_data: 注意力数据字典
        sequences: 原始序列列表
        output_dir: 输出目录
        activity_name: 活性名称
        timestamp: 时间戳
        logger: 日志记录器

    返回:
        correlation_data: 相关性分析结果
    """
    try:
        position_importance = attention_data.get("position_importance", [])

        if not position_importance or not sequences:
            logger.warning("没有足够的数据进行注意力序列相关性分析")
            return None

            # 将氨基酸序列转换为物理化学特性矩阵
        # 这里使用简化的氨基酸属性映射
        aa_properties = {
            'A': {'hydrophobicity': 1.8, 'charge': 0, 'size': -0.6},
            'C': {'hydrophobicity': 2.5, 'charge': 0, 'size': 0.2},
            'D': {'hydrophobicity': -3.5, 'charge': -1, 'size': -0.2},
            'E': {'hydrophobicity': -3.5, 'charge': -1, 'size': 0.3},
            'F': {'hydrophobicity': 2.8, 'charge': 0, 'size': 0.7},
            'G': {'hydrophobicity': -0.4, 'charge': 0, 'size': -1.0},
            'H': {'hydrophobicity': -3.2, 'charge': 0.1, 'size': 0.1},
            'I': {'hydrophobicity': 4.5, 'charge': 0, 'size': 0.2},
            'K': {'hydrophobicity': -3.9, 'charge': 1, 'size': 0.1},
            'L': {'hydrophobicity': 3.8, 'charge': 0, 'size': 0.2},
            'M': {'hydrophobicity': 1.9, 'charge': 0, 'size': 0.4},
            'N': {'hydrophobicity': -3.5, 'charge': 0, 'size': -0.2},
            'P': {'hydrophobicity': -1.6, 'charge': 0, 'size': -0.4},
            'Q': {'hydrophobicity': -3.5, 'charge': 0, 'size': 0.0},
            'R': {'hydrophobicity': -4.5, 'charge': 1, 'size': 0.3},
            'S': {'hydrophobicity': -0.8, 'charge': 0, 'size': -0.4},
            'T': {'hydrophobicity': -0.7, 'charge': 0, 'size': -0.2},
            'V': {'hydrophobicity': 4.2, 'charge': 0, 'size': -0.1},
            'W': {'hydrophobicity': -0.9, 'charge': 0, 'size': 0.8},
            'Y': {'hydrophobicity': -1.3, 'charge': 0, 'size': 0.7}
        }

        # 提取序列特性和注意力之间的相关性数据
        property_names = ['hydrophobicity', 'charge', 'size']
        correlation_data = {prop: [] for prop in property_names}

        # 对每个序列计算特性与注意力的相关性
        for i, (seq, importance) in enumerate(zip(sequences[:len(position_importance)], position_importance)):
            seq_length = min(len(seq), len(importance))

            # 提取该序列的氨基酸特性
            seq_properties = {prop: [] for prop in property_names}

            for j in range(seq_length):
                aa = seq[j].upper()
                if aa in aa_properties:
                    for prop in property_names:
                        seq_properties[prop].append(aa_properties[aa][prop])
                else:
                    # 处理未知氨基酸
                    for prop in property_names:
                        seq_properties[prop].append(0)

                        # 计算每个特性与注意力的相关性
            importance_trimmed = importance[:seq_length]

            for prop in property_names:
                prop_values = seq_properties[prop]

                if len(prop_values) > 1 and len(importance_trimmed) > 1:
                    # 使用Spearman相关系数，对分布不确定的数据更稳健
                    from scipy.stats import spearmanr
                    correlation, p_value = spearmanr(prop_values, importance_trimmed)

                    correlation_data[prop].append({
                        'sequence_index': i,
                        'correlation': correlation if not np.isnan(correlation) else 0,
                        'p_value': p_value if not np.isnan(p_value) else 1.0
                    })

                    # 计算每个特性的平均相关性
        avg_correlations = {}
        for prop in property_names:
            if correlation_data[prop]:
                correlations = [item['correlation'] for item in correlation_data[prop]]
                avg_correlations[prop] = sum(correlations) / len(correlations)
            else:
                avg_correlations[prop] = 0

                # 生成相关性可视化
        plt.figure(figsize=(10, 6))

        # 准备数据
        props = list(avg_correlations.keys())
        corr_values = list(avg_correlations.values())

        # 创建条形图
        bars = plt.bar(props, corr_values, color=['skyblue', 'lightgreen', 'salmon'])

        # 添加标签和标题
        plt.xlabel('Amino acid characteristics')
        plt.ylabel('Avarahe Spearman correlation factor')
        plt.title(f'{activity_name}correlation between attention and AAs')

        # 为每个条形添加值标签
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height,
                     f'{height:.2f}',
                     ha='center', va='bottom')

        plt.tight_layout()

        # 保存图像
        output_path = os.path.join(output_dir, f'{activity_name}_property_correlation_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        TData = {
            'activity_name': activity_name,
            'avg_correlations': avg_correlations,
            'output_dir': output_dir
        }

        joblib.dump(TData, os.path.join(output_dir, f'{activity_name}_property_correlation_data.joblib'), compress=0)
        logger.info(f"注意力与序列特性相关性分析完成，图像已保存至 {output_path}")

        # 补充: 如果发现显著相关性，生成热图
        significant_correlations = {}
        for prop in property_names:
            sig_items = [item for item in correlation_data[prop] if item['p_value'] < 0.05]
            if sig_items:
                significant_correlations[prop] = sig_items

        if significant_correlations:
            plt.figure(figsize=(12, len(significant_correlations) * 3))
            subplot_idx = 1

            for prop, items in significant_correlations.items():
                if items:
                    plt.subplot(len(significant_correlations), 1, subplot_idx)

                    # 按相关系数绝对值排序
                    sorted_items = sorted(items, key=lambda x: abs(x['correlation']), reverse=True)
                    seq_indices = [item['sequence_index'] for item in sorted_items]
                    corr_values = [item['correlation'] for item in sorted_items]

                    # 使用发散色图（红色为负相关，蓝色为正相关）
                    plt.barh(range(len(corr_values)), corr_values,
                             color=['red' if c < 0 else 'blue' for c in corr_values])
                    plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)

                    plt.yticks(range(len(seq_indices)), [f'Sequence {idx + 1}' for idx in seq_indices])
                    plt.xlabel('Correlation factor')
                    plt.title(f'{prop}-correlation with attention')

                    subplot_idx += 1

            plt.tight_layout()

            # 保存详细相关性图像
            detail_output_path = os.path.join(output_dir, f'{activity_name}_significant_correlations_{timestamp}.png')
            plt.savefig(detail_output_path, dpi=300)
            plt.close()
            TData = {
                'activity_name': activity_name,
                'significant_correlations': significant_correlations,
                'output_dir': output_dir
            }

            joblib.dump(TData, os.path.join(output_dir, f'{activity_name}_significant_correlations_data.joblib'),
                        compress=0)
            logger.info(f"显著相关性详细分析图像已保存至 {detail_output_path}")

        return {
            'average_correlations': avg_correlations,
            'detailed_correlations': correlation_data,
            'significant_correlations': significant_correlations if significant_correlations else None
        }

    except Exception as e:
        logger.error(f"进行注意力与序列特性相关性分析时出错: {str(e)}")
        logger.debug(traceback.format_exc())
        return None


def analyze_self_vs_cross_attention(attention_data, output_dir, activity_name, timestamp, logger):
    """
    分析自注意力与交叉注意力的模式差异

    参数:
        attention_data: 注意力数据字典
        output_dir: 输出目录
        activity_name: 活性名称
        timestamp: 时间戳
        logger: 日志记录器

    返回:
        comparison_data: 比较分析结果
    """
    try:
        full_matrices = attention_data.get("full_matrices", [])

        if not full_matrices:
            logger.warning("没有完整的注意力矩阵数据进行自注意力/交叉注意力分析")
            return None

            # 分析每个样本的注意力矩阵
        comparison_data = []

        for i, matrix in enumerate(full_matrices):
            # 确保矩阵是二维的
            if not isinstance(matrix, np.ndarray):
                matrix = np.array(matrix)

            if len(matrix.shape) != 2:
                logger.warning(f"样本 {i} 的注意力矩阵不是二维的，形状为 {matrix.shape}")
                continue

                # 矩阵维度应该是序列长度 x 序列长度
            seq_len = matrix.shape[0]

            # 提取自注意力（对角线及其周围）和交叉注意力（远离对角线的区域）
            # 定义对角线周围的区域大小
            diagonal_width = max(1, int(seq_len * 0.1))  # 对角线宽度，至少为1，或序列长度的10%

            # 创建对角线掩码
            diagonal_mask = np.zeros_like(matrix, dtype=bool)
            for j in range(seq_len):
                start = max(0, j - diagonal_width)
                end = min(seq_len, j + diagonal_width + 1)
                diagonal_mask[j, start:end] = True

                # 提取自注意力和交叉注意力
            self_attention = matrix[diagonal_mask]
            cross_attention = matrix[~diagonal_mask]

            # 计算统计数据
            sample_data = {
                'sample_index': i,
                'self_attention_mean': float(np.mean(self_attention)),
                'self_attention_std': float(np.std(self_attention)),
                'cross_attention_mean': float(np.mean(cross_attention)),
                'cross_attention_std': float(np.std(cross_attention)),
                'attention_ratio': float(np.mean(self_attention) / (np.mean(cross_attention) + 1e-10)),
                'matrix_shape': matrix.shape
            }

            comparison_data.append(sample_data)

        if not comparison_data:
            logger.warning("无法提取有效的自注意力/交叉注意力比较数据")
            return None

            # 计算整体平均值
        self_means = [d['self_attention_mean'] for d in comparison_data]
        cross_means = [d['cross_attention_mean'] for d in comparison_data]
        ratios = [d['attention_ratio'] for d in comparison_data]

        overall_stats = {
            'avg_self_attention': float(np.mean(self_means)),
            'avg_cross_attention': float(np.mean(cross_means)),
            'avg_ratio': float(np.mean(ratios)),
            'self_attention_range': [float(min(self_means)), float(max(self_means))],
            'cross_attention_range': [float(min(cross_means)), float(max(cross_means))],
            'ratio_range': [float(min(ratios)), float(max(ratios))]
        }

        # 生成可视化
        plt.figure(figsize=(15, 10))

        # 1. 对角线与非对角线注意力的平均值比较
        plt.subplot(2, 2, 1)
        labels = ['Self-attention', 'cross-attention']
        values = [overall_stats['avg_self_attention'], overall_stats['avg_cross_attention']]
        plt.bar(labels, values, color=['darkblue', 'darkred'])
        plt.ylabel('avg_self_attention')
        plt.title('Self-attention-vs-cross-attention')

        # 为条形添加数值标签
        for i, v in enumerate(values):
            plt.text(i, v + 0.01, f'{v:.3f}', ha='center')

            # 2. 样本间的自注意力/交叉注意力比率变化
        plt.subplot(2, 2, 2)
        sample_indices = list(range(len(comparison_data)))
        ratios = [d['attention_ratio'] for d in comparison_data]
        plt.bar(sample_indices, ratios, color='darkgreen')
        plt.xlabel('Sample index')
        plt.ylabel('Self-attention/cross-attention')
        plt.title('Attention allocation patterns among samples')

        # 添加水平虚线表示均值
        plt.axhline(y=overall_stats['avg_ratio'], color='r', linestyle='--', alpha=0.7)
        plt.text(len(sample_indices) - 1, overall_stats['avg_ratio'],
                 f'avarage percentage: {overall_stats["avg_ratio"]:.2f}',
                 ha='right', va='bottom', color='r')

        # 3. 散点图：自注意力与交叉注意力的关系
        plt.subplot(2, 2, 3)
        plt.scatter(
            [d['self_attention_mean'] for d in comparison_data],
            [d['cross_attention_mean'] for d in comparison_data],
            alpha=0.7, c='purple'
        )

        # 添加对角线参考线
        max_val = max(max(self_means), max(cross_means))
        plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.5)

        plt.xlabel('Avarage self-attention')
        plt.ylabel('Avarage cross-attention')
        plt.title('Correlation between self and corss attention')

        # 添加文本注释解释象限含义
        plt.text(max_val * 0.8, max_val * 0.2, 'Corss attention', fontsize=9, ha='center')
        plt.text(max_val * 0.2, max_val * 0.8, 'Self attention', fontsize=9, ha='center')
        plt.text(max_val * 0.8, max_val * 0.8, 'Strong both', fontsize=9, ha='center')
        plt.text(max_val * 0.2, max_val * 0.2, 'Weak both', fontsize=9, ha='center')

        # 4. 典型注意力矩阵的热图
        if full_matrices:
            # 选择一个典型矩阵展示
            # 可以选择比率最接近平均值的矩阵作为典型样本
            typical_idx = np.argmin(np.abs(np.array(ratios) - overall_stats['avg_ratio']))
            typical_matrix = full_matrices[typical_idx]

            plt.subplot(2, 2, 4)
            cax = plt.imshow(typical_matrix, cmap='viridis', aspect='equal')
            plt.colorbar(cax, label='Attention weight')
            plt.title(f'Sample {typical_idx} attention matrix heat map')
            plt.xlabel('Target position')
            plt.ylabel('Original position')

            # 添加对角线标记
            seq_len = typical_matrix.shape[0]
            diagonal_width = max(1, int(seq_len * 0.1))
            rect = plt.Rectangle((0 - 0.5, 0 - 0.5), seq_len, seq_len,
                                 fill=False, edgecolor='white', linewidth=1)
            plt.gca().add_patch(rect)

            # 用白色虚线标记对角线区域
            for offset in [-diagonal_width, diagonal_width]:
                if offset < 0:
                    x_start, y_start = 0, abs(offset)
                    length = seq_len + offset
                else:
                    x_start, y_start = offset, 0
                    length = seq_len - offset

                plt.plot([x_start - 0.5, x_start + length - 0.5], [y_start - 0.5, y_start + length - 0.5],
                         'w--', alpha=0.5, linewidth=1)

        plt.tight_layout()

        # 保存图像
        output_path = os.path.join(output_dir, f'{activity_name}_attention_comparison_{timestamp}.png')
        plt.savefig(output_path, dpi=300)
        plt.close()
        TData = {
            'activity_name': activity_name,
            'overall_stats': overall_stats,
            'comparison_data': comparison_data,
            'self_means': self_means,
            'cross_means': cross_means,
            'full_matrices': full_matrices,
            'output_dir': output_dir
        }

        joblib.dump(TData, os.path.join(output_dir, f'{activity_name}_attention_comparison_data.joblib'), compress=0)
        logger.info(f"自注意力与交叉注意力比较分析完成，图像已保存至 {output_path}")

        # 如果有足够的样本，进行进一步分析以识别注意力模式
        if len(comparison_data) >= 3:
            try:
                # 规范化注意力矩阵用于聚类
                normalized_matrices = []
                for matrix in full_matrices:
                    if isinstance(matrix, np.ndarray) and len(matrix.shape) == 2:
                        # Min-max规范化到[0,1]范围
                        matrix_min = np.min(matrix)
                        matrix_max = np.max(matrix)
                        if matrix_max > matrix_min:  # 避免除以零
                            norm_matrix = (matrix - matrix_min) / (matrix_max - matrix_min)
                            # 将矩阵展平为向量
                            normalized_matrices.append(norm_matrix.flatten())

                if len(normalized_matrices) >= 3:  # 需要至少3个样本进行有意义的聚类
                    from sklearn.decomposition import PCA
                    from sklearn.cluster import KMeans

                    # 使用PCA降维
                    pca = PCA(n_components=2)
                    reduced_data = pca.fit_transform(normalized_matrices)

                    # 使用K-means聚类
                    n_clusters = min(3, len(normalized_matrices))
                    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                    clusters = kmeans.fit_predict(reduced_data)

                    # 创建聚类可视化
                    plt.figure(figsize=(10, 8))

                    # 散点图，按聚类着色
                    scatter = plt.scatter(reduced_data[:, 0], reduced_data[:, 1],
                                          c=clusters, cmap='viridis', s=100, alpha=0.8)

                    # 添加聚类中心
                    centers = kmeans.cluster_centers_
                    plt.scatter(centers[:, 0], centers[:, 1], c='red', marker='X', s=200, alpha=0.7)

                    # 为每个点添加样本索引标签
                    for i, (x, y) in enumerate(reduced_data):
                        plt.text(x, y, str(i), fontsize=9, ha='center', va='center')

                    plt.title(f'{activity_name} attention clustering analysis')
                    plt.xlabel(f'PCA-comp1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
                    plt.ylabel(f'PCA-comp2 ({pca.explained_variance_ratio_[1]:.2%} variance)')

                    # 添加图例
                    legend1 = plt.legend(*scatter.legend_elements(),
                                         title="Cluster")
                    plt.gca().add_artist(legend1)

                    plt.tight_layout()

                    # 保存聚类分析图像
                    cluster_output_path = os.path.join(output_dir,
                                                       f'{activity_name}_attention_clusters_{timestamp}.png')
                    plt.savefig(cluster_output_path, dpi=300)
                    plt.close()
                    TData = {
                        'activity_name': activity_name,
                        'normalized_matrices': normalized_matrices,
                        'reduced_data': reduced_data,
                        'clusters': clusters,
                        'pca_explained_variance': pca.explained_variance_ratio_,
                        'kmeans_centers': kmeans.cluster_centers_,
                        'output_dir': output_dir
                    }

                    joblib.dump(TData, os.path.join(output_dir, f'{activity_name}_attention_clusters_data.joblib'),
                                compress=0)
                    logger.info(f"注意力模式聚类分析完成，图像已保存至 {cluster_output_path}")

                    # 将聚类信息添加到结果中
                    for i, cluster_id in enumerate(clusters):
                        if i < len(comparison_data):
                            comparison_data[i]['cluster_id'] = int(cluster_id)

            except Exception as e:
                logger.warning(f"注意力模式聚类分析时出错: {str(e)}")
                logger.debug(traceback.format_exc())

                # 返回完整分析结果
        return {
            'sample_data': comparison_data,
            'overall_stats': overall_stats
        }

    except Exception as e:
        logger.error(f"进行自注意力与交叉注意力比较分析时出错: {str(e)}")
        logger.debug(traceback.format_exc())
        return None

def process_prediction_results(df, results, target_activities):
    """
    将预测结果添加到DataFrame中

    参数:
    - df: 原始DataFrame
    - results: 预测结果列表
    - target_activities: 生物活性列表

    返回:
    - 更新后的DataFrame
    """
    # 1. 验证序列一致性
    df_sequences = df['Sequence'].tolist()

    # 检查序列长度是否一致
    if len(df_sequences) != len(results):
        raise ValueError(f"序列数量不匹配：DataFrame有{len(df_sequences)}个序列，结果有{len(results)}个")

    # 可选：逐个比较序列（如果需要更严格的验证）
    for i, (df_seq, result_seq) in enumerate(zip(df_sequences,
                                                 [result.get('sequence', '') for result in results])):
        if df_seq.strip() != result_seq.strip():
            raise ValueError(f"第{i + 1}行序列不匹配：DataFrame为{df_seq}，结果为{result_seq}")

    # 2. 为每个生物活性创建概率和标签列
    for idx, activity in enumerate(target_activities):
        # 概率列
        prob_col_name = f'{activity}_Probability'
        label_col_name = f'{activity}_Label'

        # 从结果中提取概率和标签
        probabilities = []
        labels = []

        for result in results:
            # 处理无效序列和有效序列
            if result.get('prediction') == ['Invalid'] or result.get('prediction') == 'Invalid':
                probabilities.append(None)
                labels.append(None)
            else:
                # 从多活性结果中提取特定活性的概率和标签
                prob = result['probability'][idx] if idx < len(result['probability']) else None
                label = result['prediction_Lablel'][idx] if idx < len(result['prediction_Lablel']) else None

                probabilities.append(prob)
                labels.append(label)

        # 添加列到DataFrame
        df[prob_col_name] = probabilities
        df[label_col_name] = labels

    # 3. 创建混合列
    # 概率混合列
    prob_mix_col = '-'.join(f'{act}_Probability' for act in target_activities)
    df[prob_mix_col] = df[[f'{act}_Probability' for act in target_activities]].apply(
        lambda row: '-'.join(map(str, row)), axis=1
    )

    # 标签混合列
    label_mix_col = '-'.join(f'{act}_Label' for act in target_activities)
    df[label_mix_col] = df[[f'{act}_Label' for act in target_activities]].apply(
        lambda row: '-'.join(map(str, row)), axis=1
    )

    # 4. 可选：添加其他信息列
    df['Prediction'] = [result.get('prediction', ['Invalid'])[0] for result in results]
    df['Note'] = [result.get('reason', [''])[0] for result in results]

    return df

#-----------------------模型训练和预测主代码-------------------------------------------
if __name__ == "__main__":
    """  
    多肽生物活性预测模型训练主程序 - 独立活性模型方法  

    特点:  
    1. 为每种生物活性训练专门的二分类模型，组合成预测系统  
    2. 结合Transformer和CNN提取序列特征  
    3. 融合多肽物理化学特性(等电点、芳香系数、疏水性等)作为辅助特征  
    4. 专门处理严重不平衡的多肽活性数据  
    5. 自动为每个活性搜索最佳超参数组合  
    """

    # 训练参数配置
    # TrainParas_complete = {
    #     # ===== 数据源配置 =====
    #     "file_path": "Biopeptides_merged4.xlsx",  # 多肽数据文件路径(.xlsx或.csv)
    #     # ===== 重复/覆盖训练配置 =====
    #     "CoverExisted": False,#,设置是否就已训练模型进行覆盖训练
    #     # ===== 活性筛选参数 =====
    #     "activity_selection": {
    #         "method": "selected",  # 活性选择方法: 'all', 'top_n', 'selected', 'threshold'
    #         "min_samples": 190,  # 最少正样本数(用于'threshold'方法)
    #         "max_samples": 4000,  # 活性类别最大样本总数限制(用于所有方法)
    #         "top_n": 10,  # 'top_n'方法: 样本数最多的前N个活性
    #         "selected": [  # 'selected'方法: 手动指定活性列表
    #             "Anti-Gram-",
    #         ],
    #         "max_models": 50,  # 最多训练的模型数量限制
    #     },

    #     # ===== 文件和路径 =====
    #     "ModelPath": DirDic[Sys]['Dir'],  # 模型保存基础路径
    #     "FontSize": 12,  # 图表字体大小

    #     # ===== 序列数据处理参数 =====
    #     "sequence_processing": {
    #         "zoomfact": 1.0,  # 序列长度放缩因子
    #         "pad_truncate": "post",  # 填充/截断方式: 'pre'或'post'
    #         "add_special_tokens": True,  # 是否添加特殊标记(如[CLS],[SEP])
    #         "vocab_type": "standard",  # 词汇表类型: 'standard'(20种氨基酸)或'extended'(包括修饰氨基酸)
    #         "max_length": 100,
    #         "method":"one_hot",  # "binary”,"integer”,"embedding”,"blosum”,"esm"
    #     },
    #     # ===== 物理化学特性参数 =====
    #     "physicochemical_features": {
    #         "enabled": True,  # 是否使用物理化学特性
    #         "features": [  # 要使用的特性列表
    #             "isoelectric_point",  # 等电点
    #             "aromaticity",  # 芳香系数
    #             "hydrophobicity",  # 疏水性
    #             "molecular_weight",  # 分子量
    #         ],
    #         "normalization": "standard",  # 特性归一化方法: 'minmax', 'standard', 'robust'
    #         "feature_importance": False,  # 是否计算特性重要性
    #     },

    #     # ===== 数据分割参数 =====
    #     "data_split": {
    #         "test_size": 0.2,  # 测试集比例
    #         "validation_split": 0.1,  # 验证集比例(从训练集中划分)
    #         "stratify": False,  # 是否进行分层采样
    #         "random_seed": 42,  # 随机种子(保证结果可复现)
    #     },

    #     # ===== 模型架构默认参数 =====
    #     "model_architecture": {
    #         #默认模型连接方式：串联
    #         'ModelJoin':'tandem',#可选并列、仅CNN或仅TRansformer，'tandem','parallel','CNNOnly','TransformerOnly'

    #         # Embedding层参数
    #         "embed_dim": 64,  # 嵌入维度

    #         # CNN层参数
    #         "cnn_enabled": True,  # 是否使用CNN层#
    #         "cnn_filters": 128,  # CNN滤波器数量
    #         "cnn_kernel_size": [3, 5, 7],  # 多尺度卷积核，可以同时捕获不同长度的模式
    #         "cnn_pool_size": 3,  # 池化层大小
    #         "cnn_layers": 1,  # CNN层数

    #         # Transformer层参数
    #         "transformer_enabled": True,  # 是否使用Transformer层
    #         "position_encoding": "learned",  # 'sinusoidal'或'learned'
    #         "num_heads": 4,  # 注意力头数
    #         "ff_dim": 128,  # 前馈网络维度
    #         "num_transformer_blocks": 2,  # Transformer块数量
    #         "use_residual": True,  # 在主要层之间添加残差连接
    #         'include_visualization_attention':True,  # 添加可视化注意力层


    #         # 融合层参数
    #         "fusion_method": "concat",  # 序列特征和物化特性融合方法: 'concat', 'attention', 'gated'
    #         "fusion_dense_units": 64,  # 融合后的全连接层单元数

    #         # 正则化参数
    #         "dropout_rate": 0.1,  # Dropout率
    #         "l2_reg": 0.01,  # L2正则化强度
    #         "batch_norm": True,  # 是否使用批归一化
    #     },

    #     # ===== 超参数搜索空间 =====
    #     # 每个活性模型会在此空间中搜索最佳参数组合
    #     "hyperparameter_search_space": {
    #         # 样本平衡参数搜索空间
    #         "data_preparation": {
    #             "balance_method": ["auto","undersample", "oversample", "mixed", "smote"],  # 平衡方法选项
    #             "balance_ratio": [1.0, 2.0, 3.0],  # 平衡比例选项
    #         },

    #         # 模型架构参数搜索空间
    #         "model_architecture": {
    #             # 'ModelJoin':['tandem','parallel','CNNOnly','TransformerOnly'],
    #             "embed_dim": [32, 64, 128],  # 嵌入维度选项
    #             "cnn_filters": [64, 128, 256],  # CNN滤波器数量选项
    #             "num_heads": [2, 4, 8],  # 注意力头数选项
    #             "ff_dim": [64, 128, 256],  # 前馈网络维度选项
    #             "num_transformer_blocks": [1, 2, 3],  # Transformer块数量选项
    #             "dropout_rate": [0.1, 0.2, 0.3, 0.5],  # Dropout率选项
    #             "l2_reg": [0.001, 0.01, 0.1],  # L2正则化强度选项
    #         },

    #         # 训练参数搜索空间
    #         "training": {
    #             "batch_size": [16, 32, 64, 128],  # 批大小选项
    #             "learning_rate": [1e-5, 5e-5, 1e-4, 5e-4, 1e-3],  # 学习率选项
    #             "optimizer": ["adam", "radam"],  # 优化器选项
    #         }
    #     },

    #     # ===== 超参数优化设置 =====
    #     "hyperparameter_optimization": {
    #         "enabled": True,  # 是否启用超参数优化
    #         "reuse_previous_results": True, # 是否复用之前的超参数优化结果
    #         "search_algorithm": "bayesian",  # 搜索算法: 'random', 'grid', 'bayesian'
    #         "trials_per_activity": 40,  # 每个活性的最大试验次数，默认20
    #         "max_time_per_activity": 3600,  # 每个活性的最大优化时间(秒)
    #         "early_stopping": True,  # 是否允许提前停止优化
    #         "optimization_metrics": ["val_auc", "val_f1", "val_recall"],  # 多种优化指标
    #         "primary_metric": "val_auc",  # 主要优化指标，当多个指标冲突时使用
    #         "feature_driven_adjustment": True,  # 是否根据活性特征调整搜索空间
    #         "intelligent_space_sampling": True,  # 是否使用智能采样
    #     },

    #     # ===== 最终模型训练设置 =====
    #     "final_model_training": {
    #         "cross_validation": {
    #             "enabled": True,  # 是否使用交叉验证训练最终模型
    #             "n_splits": 5,  # 交叉验证折数
    #             "stratified": True,  # 是否使用分层交叉验证
    #             "save_all_folds": False,  # 是否保存所有折的模型
    #             "ensemble_method": "vote"  # 集成方法: 'average', 'vote', 'stacking'
    #         },
    #         "epochs": 150,  # 最终模型训练轮数(通常大于优化阶段)，默认50
    #         "patience": 20,  # 最终模型早停耐心值(通常大于优化阶段)
    #         "repeat_runs": 3,  # 使用不同随机种子重复训练次数
    #     },

    #     # ===== 训练默认参数 =====
    #     "training": {
    #         "batch_size": 64,  # 批处理大小
    #         "epochs": 150,  # 最大训练轮数默认50
    #         "learning_rate": 1e-5,  # 基础学习率
    #         "optimizer": "adamw",  # 优化器: 'adam', 'adamw', 'radam'
    #         "clip_gradient_norm": 1.0,  # 梯度裁剪范数
    #         "lr_warmup_steps": 1000,  # 学习率预热步数
    #         "early_stopping": {  # 早停设置
    #             "monitor": "val_auc",  # 监控指标
    #             "mode": "max",  # 监控模式('min'或'max')
    #             "patience": 30,  # 早停耐心值
    #             "restore_best": True  # 是否恢复最佳权重
    #         },
    #         "lr_scheduler": {  # 学习率调度器
    #             "type": "reduceonplateau",  # 调度器类型: 'reduceonplateau', 'cosine', 'warmup'
    #             "factor": 0.2,  # 学习率衰减因子
    #             "patience": 5,  # 学习率调度耐心值
    #             "min_lr": 1e-6  # 最小学习率
    #         },
    #         "mixed_precision": True,  # 是否使用混合精度训练(加速训练)
    #     },

    #     # ===== 优化指标参数 =====
    #     "metrics": {
    #         "primary": "auc",  # 主要优化指标('auc', 'f1', 'accuracy', 'recall')
    #         "threshold_metric": "f1",  # 最佳阈值选择指标('f1', 'accuracy', 'balanced_accuracy')
    #         "all_metrics": [  # 要计算的所有指标列表
    #             "accuracy", "precision", "recall", "f1",
    #             "auc", "specificity", "balanced_accuracy"
    #         ]
    #     },

    #     # ===== 并行处理参数 =====
    #     "parallel": {
    #         "enabled": False,  # 是否启用并行训练
    #         "max_workers": 4,  # 并行训练工作进程数
    #         "strategy": "process",  # 并行策略: 'process'或'thread'
    #         "gpu_distribution": "none",  # GPU分配策略: 'none', 'per_model', 'shared'
    #     },

    #     # ===== 可视化和日志参数 =====
    #     "visualization": {
    #         "save_individual_plots": True,  # 是否保存每个模型的单独评估图
    #         "plot_roc_curves": True,  # 是否绘制ROC曲线
    #         "plot_precision_recall": True,  # 是否绘制精确率-召回率曲线
    #         "plot_confusion_matrix": True,  # 是否绘制混淆矩阵
    #         "plot_training_history": True,  # 是否绘制训练历史
    #         "plot_feature_importance": True,  # 是否绘制特征重要性图表
    #         "plot_hyperparameter_importance": True,  # 是否绘制超参数重要性图表
    #         "interactive_plots": False,  # 是否生成交互式图表(需要plotly)
    #         "analyze_peptide_contributions": True#是否可视化多肽氨基酸权重贡献
    #     }
    # }
    TrainParas_Simple = {
        # ===== 数据源配置 =====
        "file_path": "Biopeptides_merged4.xlsx",  # 多肽数据文件路径(.xlsx或.csv)
        # ===== 重复/覆盖训练配置 =====
        "CoverExisted": False,#,设置是否就已训练模型进行覆盖训练
        # ===== 活性筛选参数 =====
        "activity_selection": {
            "method": "selected",  # 活性选择方法: 'all', 'top_n', 'selected', 'threshold'
            "min_samples": 190,  # 最少正样本数(用于'threshold'方法)
            "max_samples": 4000,  # 活性类别最大样本总数限制(用于所有方法)
            "top_n": 10,  # 'top_n'方法: 样本数最多的前N个活性
            "selected": [  # 'selected'方法: 手动指定活性列表
            "Anti-bacterial",
            ],
            "max_models": 50,  # 最多训练的模型数量限制
        },

        # ===== 文件和路径 =====
        "ModelPath": DirDic[Sys]['Dir'],  # 模型保存基础路径
        "FontSize": 12,  # 图表字体大小

        # ===== 序列数据处理参数 =====
        "sequence_processing": {
            "zoomfact": 1.0,  # 序列长度放缩因子
            "pad_truncate": "post",  # 填充/截断方式: 'pre'或'post'
            "add_special_tokens": True,  # 是否添加特殊标记(如[CLS],[SEP])
            "vocab_type": "standard",  # 词汇表类型: 'standard'(20种氨基酸)或'extended'(包括修饰氨基酸)
            "max_length": 100,
            "method":"one_hot",  # "binary”,"integer”,"embedding”,"blosum”,"esm"
        },
        # ===== 物理化学特性参数 =====
        "physicochemical_features": {
            "enabled": True,  # 是否使用物理化学特性
            "features": [  # 要使用的特性列表
                "isoelectric_point",  # 等电点
                "instability_index",  # 芳香系数
                "hydrophobicity",  # 疏水性
                "molecular_weight",  # 分子量
                "charge_at_pH7",  # 分子量
                "secondary_alpha",  # 分子量
            ],
            "normalization": "standard",  # 特性归一化方法: 'minmax', 'standard', 'robust'
            "feature_importance": False,  # 是否计算特性重要性
        },

        # ===== 数据分割参数 =====
        "data_split": {
            "test_size": 0.1,  # 测试集比例
            "validation_split": 0.3,  # 验证集比例(从训练集中划分)
            "stratify": False,  # 是否进行分层采样
            "random_seed": 42,  # 随机种子(保证结果可复现)
        },

        # ===== 模型架构默认参数 =====
        "model_architecture": {
            'ModelJoin': 'parallel',  # 可选并列、仅CNN或仅TRansformer，'tandem','parallel','CNNOnly','TransformerOnly'
            # Embedding层参数
            "embed_dim": 16,  # 嵌入维度

            # CNN层参数
            "cnn_enabled": True,  # 是否使用CNN层
            "cnn_filters": 64,  # CNN滤波器数量
            "cnn_kernel_size": [3, 5, 7],  # 多尺度卷积核，可以同时捕获不同长度的模式
            "cnn_pool_size": 3,  # 池化层大小
            "cnn_layers": 1,  # CNN层数

            # Transformer层参数
            "transformer_enabled": True,  # 是否使用Transformer层
            "position_encoding": "learned",  # 'sinusoidal'或'learned'
            "num_heads": 4,  # 注意力头数
            "ff_dim": 128,  # 前馈网络维度
            "num_transformer_blocks": 4,  # Transformer块数量
            "use_residual": True,  # 在主要层之间添加残差连接
            'include_visualization_attention':True,  # 添加可视化注意力层


            # 融合层参数
            "fusion_method": "gated",  # 序列特征和物化特性融合方法: 'concat', 'attention', 'gated'
            "fusion_dense_units": 64,  # 融合后的全连接层单元数

            # 正则化参数
            "dropout_rate": 0.1,  # Dropout率
            "l2_reg": 0.001,  # L2正则化强度
            "batch_norm": True,  # 是否使用批归一化
        },

        # ===== 超参数搜索空间 =====
        # 每个活性模型会在此空间中搜索最佳参数组合----------------------------非研究变量搜索专用,请注意把search_algorithm改为bayesian搜索
        "hyperparameter_search_space": {
            # 样本平衡参数搜索空间
            "data_preparation": {
                "balance_method": ["oversample"],  # 平衡方法选项,
                "balance_ratio": [1.0],  # 平衡比例选项
            },

            # 模型架构参数搜索空间
            "model_architecture": {
                # 'ModelJoin': ['tandem', 'parallel', 'CNNOnly', 'TransformerOnly'],
                "embed_dim": [16],  # 嵌入维度选项
                "cnn_filters": [64],  # CNN滤波器数量选项
                "num_heads": [4],  # 注意力头数选项
                "ff_dim": [128],  # 前馈网络维度选项
                "num_transformer_blocks": [4],  # Transformer块数量选项
                "dropout_rate": [0.1],  # Dropout率选项
                "l2_reg": [0.001],  # L2正则化强度选项
            },

            # 训练参数搜索空间
            "training": {
                "batch_size": [32],  # 批大小选项
                "learning_rate": [5e-4],  # 学习率选项
                "optimizer": ["adam"],  # 优化器选项
            }
        },
        
        #需要使用下述参数时,请注释上面的参数(选中相应行,用CTRL+/符号可批量注释),反之亦然
        # "hyperparameter_search_space": {#----------------------------论文探讨变量搜索专用,请注意把search_algorithm改为grid搜索
        #     # 样本平衡参数搜索空间
        #     "data_preparation": {
        #         "balance_method": ["auto","undersample", "oversample", "mixed","smote"],  # 平衡方法选项,
        #         "balance_ratio": [0.3, 0.5, 1.0],  # 平衡比例选项
        #     },

        #     # 模型架构参数搜索空间
        #     "model_architecture": {
        #         # 'ModelJoin': ['tandem', 'parallel', 'CNNOnly', 'TransformerOnly'],
        #         "embed_dim": [16, 32, 64],  # 嵌入维度选项
        #         "cnn_filters": [32, 64, 128],  # CNN滤波器数量选项
        #         "num_heads": [2, 4, 8],  # 注意力头数选项
        #         "ff_dim": [32, 64, 128],  # 前馈网络维度选项
        #         "num_transformer_blocks": [2, 4, 6],  # Transformer块数量选项
        #         "dropout_rate": [0.1, 0.2, 0.3],  # Dropout率选项
        #         "l2_reg": [0.001, 0.01, 0.1],  # L2正则化强度选项
        #     },

        #     # 训练参数搜索空间
        #     "training": {
        #         "batch_size": [16, 32, 64, 128],  # 批大小选项
        #         "learning_rate": [1e-5, 5e-5, 1e-4, 5e-4, 1e-3],  # 学习率选项
        #         "optimizer": ["adam", "radam", "adamw"],  # 优化器选项
        #     }
        # },
        
        # ===== 超参数优化设置 =====
        "hyperparameter_optimization": {
            "enabled": True,  # 是否启用超参数优化
            "reuse_previous_results": True, # 是否复用之前的超参数优化结果
            "search_algorithm": "bayesian",  # 搜索算法: 'random', 'grid', 'bayesian'
            "trials_per_activity": 80,  # 每个活性的最大试验次数，默认20
            "max_time_per_activity": 36000,  # 每个活性的最大优化时间(秒)
            "early_stopping": True,  # 是否允许提前停止优化
            "optimization_metrics": ["val_auc", "val_f1", "val_recall"],  # 多种优化指标
            "primary_metric": "val_auc",  # 主要优化指标，当多个指标冲突时使用
            "feature_driven_adjustment": True,  # 是否根据活性特征调整搜索空间
            "intelligent_space_sampling": True,  # 是否使用智能采样
        },

        # ===== 最终模型训练设置 =====
        "final_model_training": {
            "cross_validation": {
                "enabled": True,  # 是否使用交叉验证训练最终模型
                "n_splits": 3,  # 交叉验证折数
                "stratified": True,  # 是否使用分层交叉验证
                "save_all_folds": False,  # 是否保存所有折的模型
                "ensemble_method": "vote"  # 集成方法: 'average', 'vote', 'stacking'
            },
            "epochs": 100,  # 最终模型训练轮数(通常大于优化阶段)，默认50
            "patience": 20,  # 最终模型早停耐心值(通常大于优化阶段)
            "repeat_runs": 3,  # 使用不同随机种子重复训练次数
        },

        # ===== 训练默认参数 =====
        "training": {
            "batch_size": 64,  # 批处理大小
            "epochs": 10,  # 最大训练轮数默认50
            "learning_rate": 1e-5,  # 基础学习率
            "optimizer": "adamw",  # 优化器: 'adam', 'adamw', 'radam'
            "clip_gradient_norm": 1.0,  # 梯度裁剪范数
            "lr_warmup_steps": 1000,  # 学习率预热步数
            "early_stopping": {  # 早停设置
                "monitor": "val_auc",  # 监控指标
                "mode": "max",  # 监控模式('min'或'max')
                "patience": 30,  # 早停耐心值
                "restore_best": True  # 是否恢复最佳权重
            },
            "lr_scheduler": {  # 学习率调度器
                "type": "reduceonplateau",  # 调度器类型: 'reduceonplateau', 'cosine', 'warmup'
                "factor": 0.2,  # 学习率衰减因子
                "patience": 5,  # 学习率调度耐心值
                "min_lr": 1e-6  # 最小学习率
            },
            "mixed_precision": True,  # 是否使用混合精度训练(加速训练)
        },

        # ===== 优化指标参数 =====
        "metrics": {
            "primary": "auc",  # 主要优化指标('auc', 'f1', 'accuracy', 'recall')
            "threshold_metric": "f1",  # 最佳阈值选择指标('f1', 'accuracy', 'balanced_accuracy')
            "all_metrics": [  # 要计算的所有指标列表
                "accuracy", "precision", "recall", "f1",
                "auc", "specificity", "balanced_accuracy"
            ]
        },

        # ===== 并行处理参数 =====
        "parallel": {
            "enabled": False,  # 是否启用并行训练
            "max_workers": 4,  # 并行训练工作进程数
            "strategy": "process",  # 并行策略: 'process'或'thread'
            "gpu_distribution": "none",  # GPU分配策略: 'none', 'per_model', 'shared'
        },

        # ===== 可视化和日志参数 =====
        "visualization": {
            "save_individual_plots": True,  # 是否保存每个模型的单独评估图
            "plot_roc_curves": True,  # 是否绘制ROC曲线
            "plot_precision_recall": True,  # 是否绘制精确率-召回率曲线
            "plot_confusion_matrix": True,  # 是否绘制混淆矩阵
            "plot_training_history": True,  # 是否绘制训练历史
            "plot_feature_importance": True,  # 是否绘制特征重要性图表
            "plot_hyperparameter_importance": True,  # 是否绘制超参数重要性图表
            "interactive_plots": False,  # 是否生成交互式图表(需要plotly)
            "analyze_peptide_contributions": True#是否可视化多肽氨基酸权重贡献
        }
    }
    # 调用主函数构建独立活性预测模型
    TrainParas=TrainParas_Simple
    result_dict = train_parent_indualactivity_models(TrainParas)
    #
    #
    #调用已存储模型进行应用
    # ModelPath, logger = setup_training_environment(TrainParas)
    # # 创建集成模型评估目录
    # integrated_models_Dir = os.path.join(ModelPath, "IntegratedModels", "Models")
    # os.makedirs(integrated_models_Dir, exist_ok=True)
    # target_activities=['Anti-Gram+']
    # -----------------------------
    # PeptidesList=['IPI','VPL','GPAG','VPYPQ','YPVEP','APFPEV']
    # figureDir = os.path.join('.', "Test")
    # MainDir=figureDir
    # os.makedirs(figureDir, exist_ok=True)
    # df=pd.DataFrame()
    # df['Sequence']=PeptidesList
    #-------------------------------------自定义加载多肽序列，并将结果输出回EXcel，再把图片存储到figureDir
    # logger.setLevel(logging.CRITICAL)  # 只显示严重错误# 批量预测只显示严重错误，以加快输出
    # excel_path = "OmicsResults-2-3.xlsx"#待处理EXcel文件
    # MainDir = os.path.join('.', "JinMei")#创建主文件夹
    # os.makedirs(MainDir, exist_ok=True)
    # filename_without_ext = os.path.splitext(os.path.basename(excel_path))[0]
    # figureDir = os.path.join(MainDir, filename_without_ext)#创建主文件夹
    # # 创建文件夹（如果不存在）
    # os.makedirs(figureDir, exist_ok=True)
    # df = pd.read_excel(excel_path, sheet_name=0)  # 0 表示第一个工作表
    # # 确保'Sequence'列存在
    # if 'Sequence' not in df.columns:
    #     raise ValueError("Excel文件中必须包含'Sequence'列")
    #     # 提取多肽序列列表
    # PeptidesList = df['Sequence'].tolist()
    # # -------------------------------------
    #
    # results=load_and_apply_models(integrated_models_Dir,target_activities,PeptidesList,figureDir,logger)
    # # ------------------------------------获取预测结果输出回EXcel文件，并输出到figureDir中
    # defnew = process_prediction_results(df, results, target_activities)
    # if 'filename_without_ext' in locals():
    #     ExcelFileName='AIPredicted-'+filename_without_ext+'.xlsx'
    #     output_excel_path=os.path.join(figureDir, ExcelFileName)
    # else:
    #     output_excel_path = os.path.join(figureDir, 'AIPredicted2.xlsx')
    # defnew.to_excel(output_excel_path, index=False)
    # logger.info(f"预测结果已保存到 {output_excel_path}")


