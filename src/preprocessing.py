"""
NSL-KDD 二分类入侵检测实验的数据预处理流程。

预处理的关键原则是避免数据泄漏：
    - 只在训练集上拟合预处理步骤
    - 测试集只能使用训练集拟合好的预处理器进行转换
"""

from __future__ import annotations

from pathlib import Path
from inspect import signature
from typing import Tuple

import joblib
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_loader import (
    ATTACK_TYPE_COLUMN,
    BINARY_LABEL_COLUMN,
    FEATURE_COLUMNS,
    load_data,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [
    feature for feature in FEATURE_COLUMNS if feature not in CATEGORICAL_FEATURES
]


def build_onehot_encoder() -> OneHotEncoder:
    """
    创建兼容不同 sklearn 版本的 OneHotEncoder。

    sklearn 1.2 及以后使用 sparse_output 参数；更早版本使用 sparse 参数。
    """
    encoder_params = {"handle_unknown": "ignore"}
    if "sparse_output" in signature(OneHotEncoder).parameters:
        encoder_params["sparse_output"] = True
    else:
        encoder_params["sparse"] = True
    return OneHotEncoder(**encoder_params)


def build_preprocessor() -> ColumnTransformer:
    """
    构建统一的数据预处理流程。

    数值特征使用 StandardScaler 标准化。
    类别特征使用 OneHotEncoder 独热编码。
    """
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            (
                "categorical",
                build_onehot_encoder(),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_features_and_target(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """从训练集和测试集中拆分原始特征与二分类标签。"""
    required_columns = set(FEATURE_COLUMNS + [BINARY_LABEL_COLUMN])
    for name, df in {"train_df": train_df, "test_df": test_df}.items():
        missing_columns = required_columns - set(df.columns)
        if missing_columns:
            raise ValueError(f"{name} 缺少以下列：{sorted(missing_columns)}")

    x_train = train_df[FEATURE_COLUMNS].copy()
    x_test = test_df[FEATURE_COLUMNS].copy()
    y_train = train_df[BINARY_LABEL_COLUMN].copy()
    y_test = test_df[BINARY_LABEL_COLUMN].copy()
    return x_train, x_test, y_train, y_test


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """返回标准化和独热编码后的特征名称。"""
    return list(preprocessor.get_feature_names_out())


def save_processed_data(
    x_train_processed,
    x_test_processed,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_names: list[str],
    preprocessor: ColumnTransformer,
    output_dir: Path = PROCESSED_DATA_DIR,
) -> None:
    """保存预处理后的特征矩阵、标签、特征名和已拟合的预处理器。"""
    output_dir.mkdir(parents=True, exist_ok=True)

    sparse.save_npz(output_dir / "X_train_processed.npz", sparse.csr_matrix(x_train_processed))
    sparse.save_npz(output_dir / "X_test_processed.npz", sparse.csr_matrix(x_test_processed))

    y_train.to_csv(output_dir / "y_train.csv", index=False, header=[BINARY_LABEL_COLUMN])
    y_test.to_csv(output_dir / "y_test.csv", index=False, header=[BINARY_LABEL_COLUMN])

    pd.Series(feature_names, name="feature_name").to_csv(
        output_dir / "feature_names.csv",
        index=False,
    )
    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")


def preprocess_data(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    save_to_disk: bool = True,
) -> Tuple[object, object, pd.Series, pd.Series, list[str]]:
    """
    对原始 NSL-KDD 训练集和测试集进行预处理。

    返回：
        X_train_processed
        X_test_processed
        y_train
        y_test
        feature_names
    """
    x_train, x_test, y_train, y_test = split_features_and_target(train_df, test_df)

    preprocessor = build_preprocessor()
    x_train_processed = preprocessor.fit_transform(x_train)
    x_test_processed = preprocessor.transform(x_test)
    feature_names = get_feature_names(preprocessor)

    if save_to_disk:
        save_processed_data(
            x_train_processed=x_train_processed,
            x_test_processed=x_test_processed,
            y_train=y_train,
            y_test=y_test,
            feature_names=feature_names,
            preprocessor=preprocessor,
        )

    return x_train_processed, x_test_processed, y_train, y_test, feature_names


def print_preprocessing_summary(
    x_train_processed,
    x_test_processed,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_names: list[str],
) -> None:
    """打印预处理后的基础信息。"""
    print("\n========== 预处理结果摘要 ==========")
    print(f"训练集特征矩阵形状: {x_train_processed.shape}")
    print(f"测试集特征矩阵形状: {x_test_processed.shape}")
    print(f"训练集标签形状: {y_train.shape}")
    print(f"测试集标签形状: {y_test.shape}")
    print(f"预处理后特征数量: {len(feature_names)}")
    print(f"预处理数据保存目录: {PROCESSED_DATA_DIR}")


def main() -> None:
    """以独立脚本方式运行预处理流程。"""
    train_df, test_df = load_data(show_info=True)

    # 原始攻击类型仅用于分析，不能作为模型训练特征。
    if ATTACK_TYPE_COLUMN not in train_df.columns or ATTACK_TYPE_COLUMN not in test_df.columns:
        raise ValueError(f"缺少必要列：{ATTACK_TYPE_COLUMN}")

    results = preprocess_data(train_df, test_df, save_to_disk=True)
    print_preprocessing_summary(*results)


if __name__ == "__main__":
    main()
