# 信用风控双模型框架：评分卡 × XGBoost × 因果推断 × 决策流（附 PyTorch 对照）

> 同一份 15 万条信贷数据上，回答四个问题：谁会违约、模型在看什么、提额有没有用、上线会不会变差。
> 结论不是“用了什么模型”，而是**每个数字都能对账、每个结论都标了强度**。
>
> 另外训练了一个 PyTorch 神经网络做**第三模型对照**：它显著低于 XGBoost、显著高于评分卡，
> 结论是“不上线”——把“复杂模型值不值”从 XGBoost 那一侧补上了上界（第十部分）。

## 结果一览

| 环节 | 结果 |
|---|---|
| 评分卡（7 变量 / 26 条规则） | 测试集 AUC **0.8517**、KS **0.5495**、Gini 0.7033，分数 PSI **0.00025** |
| XGBoost（13 特征 / 293 棵树） | AUC **0.8655**、KS **0.5760** |
| 提升是否显著 | 配对 bootstrap 1000 次：ΔAUC **+0.0138**（95%CI +0.011~+0.017，不跨 0） |
| PyTorch 对照（13 特征 / 7,229 参数） | 测试集 AUC **0.8592**、KS 0.5630、Brier 0.0501；ΔAUC(DL−XGB) **−0.0063**（95%CI −0.0083~−0.0042）；收入缺失 +20pp 后 AUC 降幅为树模型的 **1.58 倍** → 结论：不上线 |
| 缺失套利 | 隐藏收入对 48.2% 申请人有利；模拟理性隐藏后 **1,276 人**仅靠留空越线，真实违约率是原通过组 **3.73 倍**，而 AUC/KS/PSI 全不报警 |
| 缺失政策代价 | 改 worst-case 后越线人数 **1,276 → 0**，代价仅 AUC **−0.00046** |
| 因果（提额策略效应） | IPW ATT **+8.508pp**（95%CI 6.749~10.076），E-value 2.81；因 ESS 仅 8.8%，结论定“中” |
| 决策流（AND 否决） | 通过 73.88% / 拒绝 26.12% / 降额 0.09% / 提额 0.74%；组合 EL **3,737 万**，较评分卡低 579 万 |

## 数据

Kaggle **Give Me Some Credit**（150,000 行 × 11 变量，违约率 6.684%）。
数据**不随仓库分发**：

```bash
pip install kaggle
kaggle competitions download -c GiveMeSomeCredit
unzip GiveMeSomeCredit.zip -d data/raw
```

把 `cs-training.csv`、`cs-test.csv` 放到仓库根目录（脚本按相对路径读取；也可放 `1/`，脚本会依次查找）。

> `cs-test.csv` 的标签列全为空，**不能用来评估**。本项目在带标签的 15 万条内部按 7:3 分层切分，
> 所有阈值、分箱、校准器只在 70% 训练集上估计——这是全项目最重要的一条纪律。

## 快速开始

```bash
pip install -r requirements.txt
pip install -r requirements-dl.txt     # 仅第 8 步需要（torch / tensorboard）

python "exploratory analysis.py"      # 1. 清洗、缺失诊断、7:3 划分
python "econometric baseline.py"      # 2. OLS + WOE/IV + 评分卡
python "machine learning.py"          # 3. XGBoost + 调参 + KS/AUC/PSI
python "Interpretability.py"          # 4. SHAP + ALE + 分歧归因
python "causal inference.py"          # 5. 倾向得分加权 + 可识别性
python "model validation experiment.py"  # 6. 非劣实验设计
python "strategy fusion.py"           # 7. 决策流 + 理由码 + 监控
python "deep learning experiment.py"  # 8. PyTorch 对照 + 三模型 bootstrap（CPU 约 14 分钟）
```

每个脚本都是**交互菜单**（`0` 概览、`a` 一键全跑），也可以直接跑全流程。
中间对象落在 `output/<脚本名>/data/*.pkl`，后续脚本**只读复用、不重新拟合**——这是跨部分数字能对上的前提。

第 8 步的训练曲线写在 `output/deep learning/runs/latest`（TensorBoard 事件，一次实验一个 run）。
查看方式（两个 Run Configuration 的填法）见 [`运行说明.md`](运行说明.md)；只想冒烟可加 `--skip-sweep`（约 1.5 分钟，结果写入 `smoke/`，不覆盖正式结果）。

## 目录

```
exploratory analysis.py            数据准备与探索（第二、三章的地基）
econometric baseline.py            OLS / WOE-IV / 逻辑回归评分卡
machine learning.py                XGBoost、成本敏感阈值、双模型对比
Interpretability.py                SHAP、ALE 仲裁、双模型分歧
causal inference.py                IPW/AIPW/PSM、RD 否证、E-value
model validation experiment.py     容量匹配非劣设计、OBF 序贯
strategy fusion.py                 四分支决策流、理由码、监控基线
deep learning experiment.py        PyTorch Embedding-MLP、早停选型、三模型对照
deep learning experiment_annotated.py  同上的逐行注释版（8 站，含练手清单）
deep learning walkthrough.ipynb    逐站走读 notebook（含 shape 演示与事件回放）
运行说明.md                        PyCharm 运行配置（实验 + TensorBoard）
output/                            图（figs）、表（tables）、对象（data）
```

## 方法要点（也是这个项目真正的贡献）

1. **一次划分、一次评估**：45,000 条内部测试集只评一次；阈值从训练集取，不从测试集挑。
2. **复杂模型值不值，用统计检验回答**：不是“AUC 高一点”，而是配对 bootstrap 的置信区间 + 固定容量下的成本对比。
3. **缺失不是风险规律**：收入缺失组违约率反而更低，但控制协变量后 OR=0.977（p=0.47）、PSM 后 −0.13pp（区间跨 0）——是构成效应，不是风险信号。
4. **阈值比模型更重要**：c=10 时阈值偏离成本最优的机会成本是模型差距的 **75 倍**，所以“先定阈值，再谈换模型”。
5. **融合发生在决策层**：分数加权被纯 XGB 支配；AND 否决制的价值在可解释、可回滚，不在省钱。
6. **复杂度有上界**：XGBoost 之后再叠一个神经网络，测试集 AUC 反而低 **0.0063**（95%CI 不跨 0），
   同容量下多漏放 18 人，c=10 时每千人成本高 7.0 元；把收入缺失率人为抬高 20pp 后，它的 AUC 降幅是树模型的 **1.58 倍**。
   所以“先定阈值，再谈换模型”这条对“换架构”同样成立——这是负结果，但它是可复现、带区间的那种负结果。

## 边界（必须和结论一起读）

- 横截面数据，没有时间维度，也没有“是否提额”字段：**提额的历史因果效应不可识别**，只报“规则 D 下的策略效应”。
- 被拒绝者没有贷后标签，EL 只对已批准组合有意义，不能外推成“拒绝避免了多少钱”。
- 成本比 c、支用比例 τ、EAD/LGD 均为假设；换业务口径需重新校准。
- 因果结论强度为“中”（ESS 8.8%），其余均为离线评估，不是线上已验证。
- 深度学习部分同样是单数据集、单次划分的离线对照；FT-Transformer 只跑了一个未调优配置，“缺失鲁棒性”是人为置缺失的模拟而非真实博弈行为——因此只能说“在这份数据上深度模型不划算”，不能说“深度学习不适合风控”。

## 许可

代码 MIT（见 `LICENSE`）；数据遵循 Kaggle 竞赛数据集条款，不在本仓库内。
