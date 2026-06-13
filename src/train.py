"""
NSL-KDD 二分类入侵检测实验的主训练脚本。

实验由 config.py 中的以下参数控制：
    USE_SMOTE
    USE_CLASS_WEIGHT
    TOP_K_FEATURES

流程：
1. 读取 NSL-KDD 训练集和测试集。
2. 对特征进行预处理。
3. 训练带可选 SMOTE 和类别权重处理的基线模型。
4. 选择 Top-K 重要特征。
5. 使用筛选后的特征重新训练 XGBoost。
6. 保存当前实验结果以及 SMOTE 开启/关闭对比结果。
"""

from __future__ import annotations

from typing import Dict, Tuple

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE

from config import (
    METRICS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TOP_K_FEATURES,
    USE_CLASS_WEIGHT,
    USE_SMOTE,
)
from data_loader import load_data
from evaluate import (
    evaluate_model,
    plot_confusion_matrix,
    plot_model_comparison,
    save_classification_report,
    save_model_comparison,
)
from feature_selection import select_features_by_importance
from models import get_models, get_xgboost
from preprocessing import preprocess_data


def calculate_scale_pos_weight(y_train) -> float:
    """计算负类与正类样本比例，用于 XGBoost 类别不平衡处理。"""
    y_series = pd.Series(y_train)
    negative_count = int((y_series == 0).sum())
    positive_count = int((y_series == 1).sum())
    if positive_count == 0:
        return 1.0
    return negative_count / positive_count


def apply_smote(X_train, y_train, use_smote: bool):
    """
    仅对训练集应用 SMOTE。

    测试集绝不能进行重采样，否则会把合成样本信息引入测试分布，
    导致评估结果不可靠。
    """
    if not use_smote:
        return X_train, y_train

    print("仅对训练集应用 SMOTE...")
    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"SMOTE 前标签分布:\n{pd.Series(y_train).value_counts().sort_index()}")
    print(
        "SMOTE 后标签分布:\n"
        f"{pd.Series(y_train_resampled).value_counts().sort_index()}"
    )
    return X_train_resampled, y_train_resampled


def train_and_evaluate_models(
    X_train,
    X_test,
    y_train,
    y_test,
    use_smote: bool,
    use_class_weight: bool,
) -> Tuple[Dict[str, object], Dict[str, Dict[str, float]], object, object]:
    """在一种类别不平衡处理设置下训练并评估所有基线模型。"""
    X_train_fit, y_train_fit = apply_smote(X_train, y_train, use_smote=use_smote)
    scale_pos_weight = calculate_scale_pos_weight(y_train_fit)
    models = get_models(
        scale_pos_weight=scale_pos_weight,
        use_class_weight=use_class_weight,
    )

    trained_models = {}
    metrics = {}

    for model_name, model in models.items():
        print(f"\n正在训练模型: {model_name}")
        model.fit(X_train_fit, y_train_fit)
        trained_models[model_name] = model
        metrics[model_name] = evaluate_model(model, X_test, y_test)
        print(f"{model_name} 指标: {metrics[model_name]}")

    return trained_models, metrics, X_train_fit, y_train_fit


def train_final_xgboost_with_selected_features(
    X_train,
    X_test,
    y_train,
    y_test,
    feature_names: list[str],
    top_k: int,
    use_smote: bool,
    use_class_weight: bool,
) -> Tuple[object, object, list[str], Dict[str, float]]:
    """选择 Top-K 特征并重新训练最终 XGBoost 模型。"""
    print(f"\n正在使用随机森林重要性选择 Top-{top_k} 特征...")
    X_train_selected, X_test_selected, selected_feature_names = select_features_by_importance(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        feature_names=feature_names,
        top_k=top_k,
        model_type="random_forest",
    )

    X_train_fit, y_train_fit = apply_smote(
        X_train_selected,
        y_train,
        use_smote=use_smote,
    )

    scale_pos_weight = (
        calculate_scale_pos_weight(y_train_fit) if use_class_weight else 1.0
    )
    final_model = get_xgboost(scale_pos_weight=scale_pos_weight)

    print("\n正在使用筛选后的特征训练最终 XGBoost 模型...")
    final_model.fit(X_train_fit, y_train_fit)
    final_metrics = evaluate_model(final_model, X_test_selected, y_test)
    print(f"final_xgboost_top_{top_k} 指标: {final_metrics}")

    return final_model, X_test_selected, selected_feature_names, final_metrics


def run_experiment(
    X_train,
    X_test,
    y_train,
    y_test,
    feature_names: list[str],
    use_smote: bool,
    use_class_weight: bool,
    top_k: int,
) -> Tuple[Dict[str, object], object, object, list[str], Dict[str, Dict[str, float]]]:
    """运行一组完整实验设置，并返回训练对象与评价指标。"""
    scenario_name = "smote_on" if use_smote else "smote_off"
    print(f"\n========== 正在运行实验: {scenario_name} ==========")
    print(f"USE_SMOTE={use_smote}, USE_CLASS_WEIGHT={use_class_weight}, TOP_K={top_k}")

    trained_models, metrics, _X_train_fit, _y_train_fit = train_and_evaluate_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        use_smote=use_smote,
        use_class_weight=use_class_weight,
    )

    final_model, X_test_selected, selected_feature_names, final_metrics = (
        train_final_xgboost_with_selected_features(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            feature_names=feature_names,
            top_k=top_k,
            use_smote=use_smote,
            use_class_weight=use_class_weight,
        )
    )

    metrics[f"xgboost_top_{top_k}_feature_selection"] = final_metrics
    return trained_models, final_model, X_test_selected, selected_feature_names, metrics


def save_artifacts(
    trained_models: Dict[str, object],
    final_model,
    selected_feature_names: list[str],
    scenario_name: str,
) -> None:
    """保存当前配置实验下的已训练模型和选中特征名称。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    for model_name, model in trained_models.items():
        joblib.dump(model, RESULTS_DIR / f"{scenario_name}_{model_name}.joblib")

    joblib.dump(final_model, RESULTS_DIR / f"{scenario_name}_xgboost_final.joblib")
    pd.Series(selected_feature_names, name="selected_feature").to_csv(
        METRICS_DIR / f"{scenario_name}_selected_features.csv",
        index=False,
    )


def save_smote_comparison(
    all_scenario_metrics: Dict[str, Dict[str, Dict[str, float]]],
) -> None:
    """将 SMOTE 开启/关闭的对比结果保存为一个 CSV 表格。"""
    rows = []
    for scenario_name, model_metrics in all_scenario_metrics.items():
        for model_name, metrics in model_metrics.items():
            row = {"scenario": scenario_name, "model": model_name}
            row.update(metrics)
            rows.append(row)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(METRICS_DIR / "smote_comparison.csv", index=False)


def main() -> None:
    """运行配置指定的实验，并保存 SMOTE 开启/关闭对比结果。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    print("正在读取 NSL-KDD 数据...")
    train_df, test_df = load_data(show_info=True)

    print("\n正在进行数据预处理...")
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(
        train_df=train_df,
        test_df=test_df,
        save_to_disk=True,
    )
    print(f"预处理后训练集形状: {X_train.shape}")
    print(f"预处理后测试集形状: {X_test.shape}")

    all_scenario_metrics = {}
    configured_outputs = None

    # 始终运行 SMOTE 开启和关闭两种设置，便于论文中进行对比分析。
    for scenario_smote in (False, True):
        outputs = run_experiment(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            feature_names=feature_names,
            use_smote=scenario_smote,
            use_class_weight=USE_CLASS_WEIGHT,
            top_k=TOP_K_FEATURES,
        )
        trained_models, final_model, X_test_selected, selected_feature_names, metrics = outputs

        scenario_name = "smote_on" if scenario_smote else "smote_off"
        all_scenario_metrics[scenario_name] = metrics

        if scenario_smote == USE_SMOTE:
            configured_outputs = (
                scenario_name,
                trained_models,
                final_model,
                X_test_selected,
                selected_feature_names,
                metrics,
            )

    save_smote_comparison(all_scenario_metrics)

    (
        scenario_name,
        trained_models,
        final_model,
        X_test_selected,
        selected_feature_names,
        configured_metrics,
    ) = configured_outputs

    save_model_comparison(configured_metrics, METRICS_DIR / "model_comparison.csv")
    save_classification_report(
        final_model,
        X_test_selected,
        y_test,
        METRICS_DIR / "classification_report.txt",
    )
    plot_confusion_matrix(
        final_model,
        X_test_selected,
        y_test,
        RESULTS_DIR / "figures" / "confusion_matrix.png",
    )
    plot_model_comparison(
        configured_metrics,
        RESULTS_DIR / "figures" / "model_comparison.png",
    )
    save_artifacts(
        trained_models=trained_models,
        final_model=final_model,
        selected_feature_names=selected_feature_names,
        scenario_name=scenario_name,
    )

    print("\n实验完成。")
    print(f"当前配置对应场景: {scenario_name}")
    print(f"模型对比结果已保存到: {METRICS_DIR / 'model_comparison.csv'}")
    print(f"SMOTE 对比结果已保存到: {METRICS_DIR / 'smote_comparison.csv'}")
    print(f"分类报告已保存到: {METRICS_DIR / 'classification_report.txt'}")


if __name__ == "__main__":
    main()
