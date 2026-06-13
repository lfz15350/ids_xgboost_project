"""
NSL-KDD 二分类入侵检测实验的数据读取模块。

该模块既可以被训练脚本导入，也可以直接运行：

    python3 src/data_loader.py

读取的数据文件包括：
    data/raw/KDDTrain+.txt
    data/raw/KDDTest+.txt

模块会添加 41 个官方特征列名，将原始攻击类型保存到 `attack_type`，
并生成二分类标签列：
    normal -> 0
    attack -> 1
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
TRAIN_FILE = RAW_DATA_DIR / "KDDTrain+.txt"
TEST_FILE = RAW_DATA_DIR / "KDDTest+.txt"

ATTACK_TYPE_COLUMN = "attack_type"
BINARY_LABEL_COLUMN = "label"

FEATURE_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]


def _resolve_columns(column_count: int) -> list[str]:
    """
    根据 NSL-KDD 文件的实际列数返回对应列名。

    官方 NSL-KDD 文件通常包含 43 列：41 个特征、攻击类型和难度等级。
    部分简化版本会去掉难度等级，仅包含 42 列。本函数同时兼容两种格式。
    """
    if column_count == len(FEATURE_COLUMNS) + 1:
        return FEATURE_COLUMNS + [ATTACK_TYPE_COLUMN]
    if column_count == len(FEATURE_COLUMNS) + 2:
        return FEATURE_COLUMNS + [ATTACK_TYPE_COLUMN, "difficulty"]

    raise ValueError(
        f"NSL-KDD 列数异常：{column_count}。"
        "期望无难度列时为 42 列，有难度列时为 43 列。"
    )


def load_nsl_kdd_file(file_path: Path) -> pd.DataFrame:
    """读取单个 NSL-KDD 文件并添加二分类标签。"""
    if not file_path.exists():
        raise FileNotFoundError(
            f"文件不存在：{file_path}\n"
            "请将 KDDTrain+.txt 和 KDDTest+.txt 放入 data/raw/ 目录。"
        )

    raw_df = pd.read_csv(file_path, header=None)
    raw_df.columns = _resolve_columns(raw_df.shape[1])

    df = raw_df.copy()
    df[ATTACK_TYPE_COLUMN] = df[ATTACK_TYPE_COLUMN].astype(str).str.strip()
    df[BINARY_LABEL_COLUMN] = df[ATTACK_TYPE_COLUMN].apply(
        lambda attack_type: 0 if attack_type.lower() == "normal" else 1
    )
    return df


def print_data_check(df: pd.DataFrame, dataset_name: str) -> None:
    """打印数据形状、标签分布和缺失值等基础检查信息。"""
    print(f"\n========== {dataset_name} ==========")
    print(f"数据形状: {df.shape}")

    print("\n二分类标签分布:")
    print(df[BINARY_LABEL_COLUMN].value_counts().sort_index())

    print("\n攻击类型分布:")
    print(df[ATTACK_TYPE_COLUMN].value_counts().head(20))

    missing_count = int(df.isnull().sum().sum())
    print(f"\n缺失值数量: {missing_count}")
    if missing_count > 0:
        print(df.isnull().sum()[df.isnull().sum() > 0])


def load_data(
    train_path: Path = TRAIN_FILE,
    test_path: Path = TEST_FILE,
    show_info: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """读取训练集和测试集，并可选择打印基础检查信息。"""
    train_df = load_nsl_kdd_file(train_path)
    test_df = load_nsl_kdd_file(test_path)

    if show_info:
        print_data_check(train_df, "训练集")
        print_data_check(test_df, "测试集")

    return train_df, test_df


def load_train_test_data(
    train_path: Path = TRAIN_FILE,
    test_path: Path = TEST_FILE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """供其他项目模块调用的兼容包装函数。"""
    return load_data(train_path=train_path, test_path=test_path, show_info=True)


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """将数据集拆分为 41 个 NSL-KDD 特征和二分类目标标签。"""
    x = df[FEATURE_COLUMNS].copy()
    y = df[BINARY_LABEL_COLUMN].copy()
    return x, y


def main() -> None:
    """单独运行数据读取测试。"""
    train_df, test_df = load_data()
    print("\n数据读取完成。")
    print(f"训练集列数: {len(train_df.columns)}")
    print(f"测试集列数: {len(test_df.columns)}")


if __name__ == "__main__":
    main()
