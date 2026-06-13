"""
NSL-KDD 入侵检测实验的项目配置文件。

本文件集中管理路径、随机种子、模型参数和实验开关，便于训练、
评估和论文结果生成脚本复用同一套配置。
"""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"

TRAIN_FILE = RAW_DATA_DIR / "KDDTrain+.txt"
TEST_FILE = RAW_DATA_DIR / "KDDTest+.txt"

RANDOM_STATE = 42
TEST_SIZE = 0.2

USE_SMOTE = True
USE_CLASS_WEIGHT = True
TOP_K_FEATURES = 20

TARGET_COLUMN = "attack_type"
BINARY_TARGET_COLUMN = "label"

CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]

NSL_KDD_COLUMNS = [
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
    "attack_type",
    "difficulty",
]

BASELINE_MODELS = {
    "logistic_regression": {"max_iter": 1000},
    "decision_tree": {"max_depth": None},
    "random_forest": {"n_estimators": 200, "n_jobs": -1},
    "svm": {"kernel": "rbf", "C": 1.0},
    "knn": {"n_neighbors": 5},
}

XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

FEATURE_SELECTION_METHOD = "tree_importance"
N_SELECTED_FEATURES = TOP_K_FEATURES
