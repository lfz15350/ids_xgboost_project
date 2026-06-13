"""
NSL-KDD 二分类入侵检测实验的评估工具函数。

本模块用于计算常见分类指标，并保存论文或实验报告中需要的结果：
    - 分类报告
    - 模型对比表
    - 混淆矩阵图
    - 模型性能对比柱状图
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"


def evaluate_model(model, X_test, y_test) -> Dict[str, float]:
    """计算单个模型的 Accuracy、Precision、Recall 和 F1-score。"""
    y_pred = model.predict(X_test)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
    }


def get_confusion_matrix(model, X_test, y_test):
    """返回已训练模型在测试集上的混淆矩阵。"""
    y_pred = model.predict(X_test)
    return confusion_matrix(y_test, y_pred)


def save_classification_report(
    model,
    X_test,
    y_test,
    file_path: Path = METRICS_DIR / "classification_report.txt",
) -> Path:
    """保存最终模型的详细分类报告。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    y_pred = model.predict(X_test)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Normal", "Attack"],
        digits=4,
        zero_division=0,
    )
    file_path.write_text(report, encoding="utf-8")
    return file_path


def save_model_comparison(
    metrics: Dict[str, Dict[str, float]],
    file_path: Path = METRICS_DIR / "model_comparison.csv",
) -> Path:
    """将所有模型的评价指标保存为 CSV 文件。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(metrics).T
    metrics_df.index.name = "model"
    metrics_df.to_csv(file_path)
    return file_path


def plot_confusion_matrix(
    model,
    X_test,
    y_test,
    file_path: Path = FIGURES_DIR / "confusion_matrix.png",
) -> Path:
    """绘制并保存最终模型的混淆矩阵图。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    matrix = get_confusion_matrix(model, X_test, y_test)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Normal", "Attack"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(file_path, dpi=300)
    plt.close()
    return file_path


def plot_model_comparison(
    metrics: Dict[str, Dict[str, float]],
    file_path: Path = FIGURES_DIR / "model_comparison.png",
) -> Path:
    """绘制不同模型性能对比的分组柱状图。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)

    metrics_df = pd.DataFrame(metrics).T
    plot_columns = ["accuracy", "precision", "recall", "f1_score"]
    metrics_df = metrics_df[plot_columns]

    ax = metrics_df.plot(kind="bar", figsize=(12, 6), width=0.8)
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Model Performance Comparison")
    ax.legend(title="Metric", loc="lower right")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(file_path, dpi=300)
    plt.close()
    return file_path


def save_all_evaluation_results(
    metrics: Dict[str, Dict[str, float]],
    final_model,
    X_test_final,
    y_test,
) -> None:
    """保存所有必需的指标表格和图表。"""
    save_model_comparison(metrics)
    save_classification_report(final_model, X_test_final, y_test)
    plot_confusion_matrix(final_model, X_test_final, y_test)
    plot_model_comparison(metrics)


# 兼容早期项目代码使用的别名。
evaluate_binary_classifier = evaluate_model


def save_metrics(metrics: Dict[str, Dict[str, float]], file_name: str) -> Path:
    """兼容旧版 train.py 的指标保存包装函数。"""
    return save_model_comparison(metrics, METRICS_DIR / file_name)
