"""
实验脚本中复用的通用辅助函数。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np


def ensure_dir(path: Path) -> Path:
    """如果目录不存在，则自动创建目录。"""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_joblib(obj: Any, path: Path) -> Path:
    """保存预处理器、特征选择器和模型等 Python 对象。"""
    ensure_dir(path.parent)
    joblib.dump(obj, path)
    return path


def load_joblib(path: Path) -> Any:
    """从磁盘加载 joblib 对象。"""
    return joblib.load(path)


def save_json(data: dict, path: Path) -> Path:
    """将字典保存为格式化后的 JSON 文件。"""
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def calculate_scale_pos_weight(y) -> float:
    """为二分类不平衡数据计算 XGBoost 的 scale_pos_weight。"""
    y_array = np.asarray(y)
    negative_count = np.sum(y_array == 0)
    positive_count = np.sum(y_array == 1)
    if positive_count == 0:
        return 1.0
    return float(negative_count / positive_count)
