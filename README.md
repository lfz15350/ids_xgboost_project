# 基于特征选择与 XGBoost 的网络入侵检测研究

## 1. 项目简介

本项目面向“基于特征选择与 XGBoost 的网络入侵检测研究”实验任务，使用 NSL-KDD 数据集完成网络入侵检测二分类实验。

实验目标是判断一条网络连接记录属于正常流量还是攻击流量：

- `Normal`：正常流量，标签为 `0`
- `Attack`：攻击流量，标签为 `1`

项目包含数据读取、数据预处理、类别不平衡处理、特征选择、传统机器学习模型对比、XGBoost 最终模型训练、评估指标输出和论文表格生成等模块，适合用于课程论文、毕业论文或实验报告中的实验部分。

## 2. 项目结构

```text
ids_xgboost_project/
├── data/
│   ├── raw/                    # 存放原始 NSL-KDD 数据集文件
│   └── processed/              # 存放预处理后的特征矩阵、标签和特征名
├── src/
│   ├── config.py               # 全局配置文件，包括路径、随机种子、SMOTE 和 Top-K 参数
│   ├── data_loader.py          # 数据读取、字段命名、二分类标签转换和基础数据检查
│   ├── preprocessing.py        # 数值特征标准化、类别特征独热编码和预处理结果保存
│   ├── feature_selection.py    # 基于树模型特征重要性的 Top-K 特征选择
│   ├── models.py               # Logistic Regression、SVM、Random Forest、XGBoost、MLP 模型定义
│   ├── train.py                # 主训练脚本，完成完整实验流程
│   ├── evaluate.py             # 模型评估、指标保存和图表绘制
│   ├── generate_report_tables.py # 生成论文使用的 Markdown 和 LaTeX 表格
│   └── utils.py                # 通用辅助函数
├── results/
│   ├── figures/                # 存放混淆矩阵、模型对比图、特征重要性图
│   └── metrics/                # 存放指标 CSV、分类报告、论文表格和特征选择结果
├── requirements.txt            # Python 依赖包列表
└── README.md                   # 项目说明文档
```

## 3. 数据集说明：NSL-KDD

NSL-KDD 是网络入侵检测领域常用的公开数据集，是对 KDD Cup 99 数据集的改进版本。该数据集减少了原始数据中的大量重复样本，更适合用于机器学习模型的入侵检测实验。

本项目使用以下两个文件：

```text
data/raw/KDDTrain+.txt
data/raw/KDDTest+.txt
```

每条样本包含 41 个网络连接特征，主要包括：

- 基本连接特征，例如连接持续时间、协议类型、服务类型等
- 内容特征，例如登录状态、失败登录次数等
- 流量统计特征，例如相同主机连接数、错误率等

项目会将原始攻击类型字段 `attack_type` 转换为二分类标签 `label`：

```text
normal -> 0
其他攻击类型 -> 1
```

## 4. 方法流程

本项目的整体实验流程如下：

```text
数据加载 -> 预处理 -> 特征选择 -> 模型训练 -> 评估
```

具体步骤如下：

1. 数据加载
   - 读取 `KDDTrain+.txt` 和 `KDDTest+.txt`
   - 添加 NSL-KDD 的 41 个特征列名
   - 将攻击类型转换为二分类标签
   - 输出数据形状、标签分布和缺失值检查结果

2. 数据预处理
   - 数值特征使用 `StandardScaler` 标准化
   - 类别特征 `protocol_type`、`service`、`flag` 使用 `OneHotEncoder` 编码
   - 使用 `ColumnTransformer` 统一构建预处理流程
   - 只在训练集上 `fit`，测试集只执行 `transform`，避免数据泄漏

3. 类别不平衡处理
   - 可通过 `src/config.py` 中的 `USE_SMOTE` 控制是否启用 SMOTE
   - SMOTE 只作用于训练集，不作用于测试集
   - 可通过 `USE_CLASS_WEIGHT` 控制是否启用类别权重
   - XGBoost 会根据训练集自动计算 `scale_pos_weight`

4. 特征选择
   - 使用 Random Forest 或 XGBoost 的 `feature_importances_` 计算特征重要性
   - 选择 Top-K 个重要特征，默认 `TOP_K_FEATURES = 20`
   - 保存特征重要性排序结果和 Top-20 特征重要性图

5. 模型训练
   - 先训练所有基线模型
   - 再使用筛选后的 Top-K 特征重新训练最终 XGBoost 模型
   - 同时保存 SMOTE 开启和关闭后的对比结果

6. 模型评估
   - 计算 Accuracy、Precision、Recall、F1-score
   - 输出 Classification Report
   - 绘制 Confusion Matrix
   - 绘制不同模型的性能对比柱状图

## 5. 模型列表

项目包含以下模型：

- Logistic Regression
- SVM
- Random Forest
- XGBoost
- MLP
- XGBoost + Feature Selection

其中，`XGBoost + Feature Selection` 是最终重点模型，用于体现特征选择和类别不平衡处理对入侵检测效果的影响。

## 6. 评价指标

本项目使用以下评价指标：

- Accuracy：准确率
- Precision：精确率
- Recall：召回率
- F1-score：F1 值
- Confusion Matrix：混淆矩阵

对于入侵检测任务，Recall 和 F1-score 尤其重要，因为漏检攻击流量会带来较高安全风险。

## 7. 环境安装

建议在虚拟环境中安装依赖：

```bash
cd /home/lfz/ids_xgboost_project
pip install -r requirements.txt
```

如果系统默认没有 `python` 命令，可以使用 `python3` 运行脚本。

## 8. 运行方式

运行完整训练与评估流程：

```bash
cd /home/lfz/ids_xgboost_project
python3 src/train.py
```

生成论文使用的 Markdown 和 LaTeX 表格：

```bash
cd /home/lfz/ids_xgboost_project
python3 src/generate_report_tables.py
```

## 9. 重要配置说明

主要实验参数位于 `src/config.py`：

```python
USE_SMOTE = True          # 是否启用 SMOTE 过采样
USE_CLASS_WEIGHT = True   # 是否启用类别权重或 scale_pos_weight
TOP_K_FEATURES = 20       # 特征选择保留的特征数量
RANDOM_STATE = 42         # 随机种子，保证实验可复现
```

修改这些参数后重新运行 `python3 src/train.py` 即可得到新的实验结果。

## 10. 输出文件说明

### results/metrics/

该目录保存模型指标、分类报告和论文表格：

```text
results/metrics/model_comparison.csv       # 当前配置下所有模型的指标对比
results/metrics/smote_comparison.csv       # SMOTE 开启和关闭后的实验结果对比
results/metrics/classification_report.txt  # 最终模型的分类报告
results/metrics/feature_importance.csv     # 特征重要性排序结果
results/metrics/smote_on_selected_features.csv   # 开启 SMOTE 时选择的特征
results/metrics/smote_off_selected_features.csv  # 关闭 SMOTE 时选择的特征
results/metrics/paper_table.md             # 适合论文粘贴的 Markdown 表格
results/metrics/paper_table.tex            # 适合论文使用的 LaTeX 表格
```

### results/figures/

该目录保存实验图表：

```text
results/figures/confusion_matrix.png        # 最终模型混淆矩阵图
results/figures/model_comparison.png        # 不同模型性能对比柱状图
results/figures/feature_importance.png      # Top-20 特征重要性柱状图
```

## 11. 论文实验部分可写内容

在论文或实验报告中，可以围绕以下内容展开：

- NSL-KDD 数据集说明与二分类任务定义
- 类别特征编码和数值特征标准化方法
- 类别不平衡问题及 SMOTE、类别权重处理方法
- 基于树模型特征重要性的 Top-K 特征选择方法
- 传统机器学习模型与 XGBoost 模型的性能对比
- 特征选择前后模型性能变化分析
- 混淆矩阵中误报和漏报情况分析
