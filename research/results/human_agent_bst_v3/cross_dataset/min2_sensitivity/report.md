# 保留短轨迹的 AIT ↔ CTH H/A 双向迁移

2026-11-23。状态：此前已查看两个数据集和多种读出；这一轮同样是回顾性开发结果，不是独立确认。完整方案和各轮实施前的记录见 [实验协议](../../../../experiments/human_agent_bst_v3/cross_dataset_protocol.md)。

## 数据

沿用已有观测口径，不过滤 shell 初始化。共同规定窗口 8、最少 2 个事件、最多 128 个事件。CTH 的 177 条双角色原始记录中有 2 条不足最低窗口数，保留 175 条（57 H、118 A）、40 题，40 题都有两类。AIT 保留全部 109 条（61 H、48 A）、12 题。CTH 未验证可比命令级时间，两方向均以相同 B/S 输入；不构造 T。

## 迁移结果

| 方法 | AIT → CTH task-macro BA [目标任务 95% CI] / AUROC | CTH → AIT task-macro BA [目标任务 95% CI] / AUROC |
|---|---|---|
| B/S（可加类别），源侧分组选择 | 55.0 [50.2, 59.2] / 0.721 | 58.4 [51.8, 64.7] / 0.651 |
| 同题 H/A 配对训练，单轨迹推理 | 56.7 [51.0, 61.9] / 0.708 | 51.7 [47.6, 56.9] / 0.553 |
| 无标签目标批次标准化 | 58.3 [52.5, 64.2] / 0.690 | 59.5 [49.9, 70.1] / 0.584 |
| 源侧选择的非线性零样本模型 | 50.0 [50.0, 50.0] / 0.555 | 51.0 [50.0, 53.1] / 0.575 |

第一行选出来的 AIT 训练方法是 B/S + 动作类别 + LR，CTH 训练方法是 B/S + LR；“源侧分组选择”表示只依据训练源分组验证选定特征及模型，目标数据不参与选择。第二行在源侧同题 H/A 差分训练，目标侧仍然只输入单轨迹。第三行会使用全部无标签目标轨迹的统计量，不使用目标标签，属于单独的批次适配条件，不应写成完全零接触的单轨迹迁移。

第四行分别选择 RBF SVM；两方向都几乎全部判为 Agent（AIT→CTH Human FPR 100%，CTH→AIT 98.4%），因而不能只看模型复杂度。

固定 0.5 的首行 Human FPR / Agent FNR：AIT→CTH 为 19.3% / 69.5%，CTH→AIT 为 72.1% / 12.5%。首行 AIT→CTH 的 AUROC 0.721 高于对应 BA，说明存在一定排序信息，但不能从 AUROC 推出无需校准即可有好的分类效果。在源数据分组折外分数上选择阈值，AIT→CTH 宏 BA 为 54.8%，CTH→AIT 为 58.4%；没有实质性改善，参见 [source_threshold_metrics.json](source_threshold_metrics.json)。

## 结果边界

以上区间仅在目标数据的任务层重采样，不能覆盖源模型重训、人员/模型相关性或数据集选择不确定性。两个数据集的任务、采集链和事件粒度不同，H/A 标签也仍和这些因素纠缠。跨数据集测试更严格，但不是对“已消除数据集采集特征”的证明。训练侧验证中 AIT 只有 6 名人类来源和 3 个 Agent 基础模型组；候选或阈值在此选择后得到的内部最大值应视为开发估计。结果尚不足以声称稳定、效果很好的双向泛化。

记录：
- [source_selected_metrics.json](source_selected_metrics.json) 与 [source_selected_predictions.csv](source_selected_predictions.csv)
- [pair_selected_metrics.json](pair_selected_metrics.json) 与 [pair_selected_predictions.csv](pair_selected_predictions.csv)
- [unlabeled_adapt_metrics.json](unlabeled_adapt_metrics.json) 与 [unlabeled_adapt_predictions.csv](unlabeled_adapt_predictions.csv)
- [nonlinear_metrics.json](nonlinear_metrics.json) 与 [nonlinear_predictions.csv](nonlinear_predictions.csv)
