"""
根据模型对比指标生成适合论文使用的 Markdown 和 LaTeX 表格。

输入文件：
    results/metrics/model_comparison.csv

输出文件：
    results/metrics/paper_table.md
    results/metrics/paper_table.tex
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
MODEL_COMPARISON_FILE = METRICS_DIR / "model_comparison.csv"
MARKDOWN_OUTPUT_FILE = METRICS_DIR / "paper_table.md"
LATEX_OUTPUT_FILE = METRICS_DIR / "paper_table.tex"
TABLE_TITLE = "不同模型在 NSL-KDD 数据集上的入侵检测性能对比"


def load_model_comparison(file_path: Path = MODEL_COMPARISON_FILE) -> pd.DataFrame:
    """读取 train.py 生成的模型对比指标文件。"""
    if not file_path.exists():
        raise FileNotFoundError(
            f"未找到指标文件：{file_path}\n"
            "请先运行 `python3 src/train.py`。"
        )

    df = pd.read_csv(file_path)
    if "model" not in df.columns:
        df = df.rename(columns={df.columns[0]: "model"})
    return df


def normalize_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """将指标列名规范为适合论文表格展示的名称。"""
    column_map = {
        "model": "Model",
        "accuracy": "Accuracy",
        "precision": "Precision",
        "recall": "Recall",
        "f1_score": "F1-score",
        "f1": "F1-score",
    }
    normalized_df = df.rename(columns=column_map)

    required_columns = ["Model", "Accuracy", "Precision", "Recall", "F1-score"]
    missing_columns = [
        column for column in required_columns if column not in normalized_df.columns
    ]
    if missing_columns:
        raise ValueError(f"缺少必要的指标列：{missing_columns}")

    return normalized_df[required_columns]


def format_paper_table(df: pd.DataFrame) -> pd.DataFrame:
    """按 F1-score 降序排序，并将数值指标格式化为四位小数。"""
    table_df = df.sort_values("F1-score", ascending=False).reset_index(drop=True)
    metric_columns = ["Accuracy", "Precision", "Recall", "F1-score"]

    for column in metric_columns:
        table_df[column] = pd.to_numeric(table_df[column], errors="coerce")

    table_df = table_df.fillna(0.0)
    for column in metric_columns:
        table_df[column] = table_df[column].map(lambda value: f"{value:.4f}")

    return table_df


def save_markdown_table(
    table_df: pd.DataFrame,
    file_path: Path = MARKDOWN_OUTPUT_FILE,
) -> Path:
    """保存带中文标题的 Markdown 表格。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_text = f"表：{TABLE_TITLE}\n\n"
    markdown_text += table_df.to_markdown(index=False)
    markdown_text += "\n"
    file_path.write_text(markdown_text, encoding="utf-8")
    return file_path


def save_latex_table(
    table_df: pd.DataFrame,
    file_path: Path = LATEX_OUTPUT_FILE,
) -> Path:
    """保存带标题的 LaTeX 表格。"""
    file_path.parent.mkdir(parents=True, exist_ok=True)

    def escape_latex(value: object) -> str:
        """转义 LaTeX 表格中常见的特殊字符。"""
        text = str(value)
        replacements = {
            "\\": r"\textbackslash{}",
            "_": r"\_",
            "%": r"\%",
            "&": r"\&",
            "#": r"\#",
            "$": r"\$",
            "{": r"\{",
            "}": r"\}",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        return text

    columns = list(table_df.columns)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{TABLE_TITLE}}}",
        r"\label{tab:nsl_kdd_model_comparison}",
        r"\begin{tabular}{lrrrr}",
        r"\hline",
        " & ".join(columns) + r" \\",
        r"\hline",
    ]
    for _, row in table_df.iterrows():
        values = [escape_latex(row[column]) for column in columns]
        lines.append(" & ".join(values) + r" \\")
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )
    latex_text = "\n".join(lines)
    file_path.write_text(latex_text, encoding="utf-8")
    return file_path


def generate_report_tables() -> tuple[Path, Path]:
    """同时生成 Markdown 和 LaTeX 论文表格。"""
    raw_df = load_model_comparison()
    normalized_df = normalize_metric_columns(raw_df)
    table_df = format_paper_table(normalized_df)

    markdown_path = save_markdown_table(table_df)
    latex_path = save_latex_table(table_df)
    return markdown_path, latex_path


def main() -> None:
    """命令行入口函数。"""
    markdown_path, latex_path = generate_report_tables()
    print(f"Markdown 表格已保存到: {markdown_path}")
    print(f"LaTeX 表格已保存到: {latex_path}")


if __name__ == "__main__":
    main()
