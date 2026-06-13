"""
基于树模型特征重要性的 NSL-KDD 特征选择模块。

本模块会训练树模型，根据 `feature_importances_` 对特征排序，
并保留 Top-K 个特征。输入可以是 numpy 数组或 scipy 稀疏矩阵，
这对 OneHotEncoder 产生的稀疏特征矩阵非常重要。
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

RANDOM_STATE = 42


def build_importance_model(model_type: str = "random_forest", scale_pos_weight: float = 1.0):
    """创建训练后能够提供 `feature_importances_` 的树模型。"""
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    if model_type == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=5,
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

    raise ValueError("model_type 必须是 'random_forest' 或 'xgboost'。")


def calculate_scale_pos_weight(y_train) -> float:
    """计算负类与正类样本比例，用于 XGBoost 类别不平衡处理。"""
    y_series = pd.Series(y_train)
    negative_count = int((y_series == 0).sum())
    positive_count = int((y_series == 1).sum())
    if positive_count == 0:
        return 1.0
    return negative_count / positive_count


def _validate_inputs(X_train, X_test, feature_names: list[str]) -> None:
    """检查特征矩阵列数是否与特征名称数量一致。"""
    if X_train.shape[1] != len(feature_names):
        raise ValueError(
            f"X_train 有 {X_train.shape[1]} 列，"
            f"但 feature_names 中有 {len(feature_names)} 个名称。"
        )
    if X_test.shape[1] != len(feature_names):
        raise ValueError(
            f"X_test 有 {X_test.shape[1]} 列，"
            f"但 feature_names 中有 {len(feature_names)} 个名称。"
        )


def save_feature_importance(
    importance_df: pd.DataFrame,
    file_path: Path = METRICS_DIR / "feature_importance.csv",
) -> Path:
    """将完整特征重要性排序结果保存为 CSV 文件。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(file_path, index=False)
    return file_path


def plot_top_feature_importance(
    importance_df: pd.DataFrame,
    top_n: int = 20,
    file_path: Path = FIGURES_DIR / "feature_importance.png",
) -> Path:
    """绘制并保存 Top-N 重要特征的水平柱状图。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)

    top_df = importance_df.head(top_n).sort_values("importance", ascending=True)

    plt.figure(figsize=(10, 7))
    plt.barh(top_df["feature"], top_df["importance"], color="#3B82F6")
    plt.xlabel("Feature Importance")
    plt.ylabel("Feature")
    plt.title(f"Top {min(top_n, len(importance_df))} Feature Importances")
    plt.tight_layout()
    plt.savefig(file_path, dpi=300)
    plt.close()
    return file_path


def select_features_by_importance(
    X_train,
    X_test,
    y_train,
    feature_names: list[str],
    top_k: int = 20,
    model_type: str = "random_forest",
) -> Tuple[object, object, list[str]]:
    """
    使用树模型特征重要性选择 Top-K 特征。

    参数：
        X_train: 预处理后的训练特征矩阵，可以是稠密矩阵或 scipy 稀疏矩阵
        X_test: 预处理后的测试特征矩阵，可以是稠密矩阵或 scipy 稀疏矩阵
        y_train: 二分类训练标签
        feature_names: 预处理后生成的特征名称
        top_k: 需要保留的特征数量
        model_type: 'random_forest' 或 'xgboost'

    返回：
        X_train_selected
        X_test_selected
        selected_feature_names
    """
    _validate_inputs(X_train, X_test, feature_names)
    top_k = min(top_k, len(feature_names))

    scale_pos_weight = calculate_scale_pos_weight(y_train)
    model = build_importance_model(
        model_type=model_type,
        scale_pos_weight=scale_pos_weight,
    )
    model.fit(X_train, y_train)

    importance_df = pd.DataFrame(
        {
            "feature_index": range(len(feature_names)),
            "feature": feature_names,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)
    importance_df["rank"] = range(1, len(importance_df) + 1)

    save_feature_importance(importance_df)
    plot_top_feature_importance(importance_df, top_n=20)

    selected_df = importance_df.head(top_k)
    selected_indices = selected_df["feature_index"].to_numpy()
    selected_feature_names = selected_df["feature"].tolist()

    # pandas 需要使用 `.iloc` 按列切片，numpy/scipy 使用 `[:, indices]`。
    if isinstance(X_train, pd.DataFrame):
        X_train_selected = X_train.iloc[:, selected_indices]
    else:
        X_train_selected = X_train[:, selected_indices]

    if isinstance(X_test, pd.DataFrame):
        X_test_selected = X_test.iloc[:, selected_indices]
    else:
        X_test_selected = X_test[:, selected_indices]

    if sparse.issparse(X_train_selected):
        X_train_selected = X_train_selected.tocsr()
    if sparse.issparse(X_test_selected):
        X_test_selected = X_test_selected.tocsr()

    return X_train_selected, X_test_selected, selected_feature_names


def select_features(
    X_train,
    y_train,
    X_test,
    feature_names: list[str],
    method: str = "random_forest",
    k: int = 20,
) -> Tuple[object, object, None, list[str]]:
    """
    兼容旧版 train.py 的特征选择包装函数。

    旧接口返回四个元素，其中第三个元素原本是 sklearn 特征选择器。
    基于树模型重要性的选择过程不需要额外转换器，因此该位置返回 None。
    """
    X_train_selected, X_test_selected, selected_feature_names = select_features_by_importance(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        feature_names=feature_names,
        top_k=k,
        model_type=method if method in {"random_forest", "xgboost"} else "random_forest",
    )
    return X_train_selected, X_test_selected, None, selected_feature_names


def main() -> None:
    """使用 preprocessing.py 生成的文件进行独立测试。"""
    x_train_path = PROCESSED_DATA_DIR / "X_train_processed.npz"
    x_test_path = PROCESSED_DATA_DIR / "X_test_processed.npz"
    y_train_path = PROCESSED_DATA_DIR / "y_train.csv"
    feature_names_path = PROCESSED_DATA_DIR / "feature_names.csv"

    required_files = [x_train_path, x_test_path, y_train_path, feature_names_path]
    missing_files = [str(path) for path in required_files if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            "未找到预处理文件。请先运行 `python3 src/preprocessing.py`。\n"
            + "\n".join(missing_files)
        )

    X_train = sparse.load_npz(x_train_path)
    X_test = sparse.load_npz(x_test_path)
    y_train = pd.read_csv(y_train_path).iloc[:, 0]
    feature_names = pd.read_csv(feature_names_path)["feature_name"].tolist()

    X_train_selected, X_test_selected, selected_feature_names = select_features_by_importance(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        feature_names=feature_names,
        top_k=20,
        model_type="random_forest",
    )

    print("特征选择完成。")
    print(f"筛选后训练集形状: {X_train_selected.shape}")
    print(f"筛选后测试集形状: {X_test_selected.shape}")
    print("选中的特征:")
    for feature in selected_feature_names:
        print(f"- {feature}")
    print(f"特征重要性排序已保存到: {METRICS_DIR / 'feature_importance.csv'}")
    print(f"特征重要性图已保存到: {FIGURES_DIR / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
