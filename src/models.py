"""
NSL-KDD 二分类入侵检测实验的模型构建函数。

每个函数返回一个兼容 sklearn 接口的分类器。`get_models` 会将所有模型
组织为字典，便于 train.py 循环训练并进行对比实验。
"""

from __future__ import annotations

from typing import Dict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from config import RANDOM_STATE


def get_logistic_regression(class_weight: str | dict | None = "balanced") -> LogisticRegression:
    """创建用于二分类任务的逻辑回归模型。"""
    return LogisticRegression(
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def get_svm(class_weight: str | dict | None = None) -> LinearSVC:
    """创建线性 SVM 分类器，适合高维稀疏特征和完整 NSL-KDD 数据集。"""
    return LinearSVC(
        C=1.0,
        class_weight=class_weight,
        dual="auto",
        max_iter=5000,
        random_state=RANDOM_STATE,
    )


def get_random_forest(
    class_weight: str | dict | None = "balanced",
) -> RandomForestClassifier:
    """创建支持类别权重的随机森林分类器。"""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def get_xgboost(scale_pos_weight: float = 1.0) -> XGBClassifier:
    """
    创建用于二分类任务的 XGBoost 分类器。

    `scale_pos_weight` 通常设置为：
        负类样本数量 / 正类样本数量
    """
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def get_mlp() -> MLPClassifier:
    """
    创建用于二分类任务的多层感知机分类器。

    MLPClassifier 不提供 `class_weight` 参数。对于类别不平衡数据，
    可在训练前使用 SMOTE 等重采样方法，或在 sklearn 版本支持时
    于训练阶段传入 sample_weight。
    """
    return MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate="adaptive",
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    )


def get_models(
    scale_pos_weight: float = 1.0,
    use_class_weight: bool = True,
) -> Dict[str, object]:
    """返回对比实验中使用的所有模型。"""
    class_weight = "balanced" if use_class_weight else None
    xgb_scale_pos_weight = scale_pos_weight if use_class_weight else 1.0

    return {
        "logistic_regression": get_logistic_regression(class_weight=class_weight),
        "svm": get_svm(class_weight=class_weight),
        "random_forest": get_random_forest(class_weight=class_weight),
        "xgboost": get_xgboost(scale_pos_weight=xgb_scale_pos_weight),
        "mlp": get_mlp(),
    }


def get_baseline_models(use_class_weight: bool = True) -> Dict[str, object]:
    """兼容旧版训练脚本的基线模型获取函数。"""
    class_weight = "balanced" if use_class_weight else None

    return {
        "logistic_regression": get_logistic_regression(class_weight=class_weight),
        "svm": get_svm(class_weight=class_weight),
        "random_forest": get_random_forest(class_weight=class_weight),
        "mlp": get_mlp(),
    }


def get_xgboost_model(scale_pos_weight: float = 1.0) -> XGBClassifier:
    """兼容旧版训练脚本的 XGBoost 模型别名。"""
    return get_xgboost(scale_pos_weight=scale_pos_weight)
