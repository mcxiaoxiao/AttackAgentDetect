<h1 align="center">
  <img src="site/assets/attackagent-detect-logo.png" width="500" alt="AttackAgent Detect" />
</h1>

<p align="center">简体中文 · <a href="README.md">English</a></p>

**面向安全轨迹分析的 Agent 行为画像。** AttackAgent Detect 是一个开源工具库与研究工作区，用于规范化执行日志、比较候选轨迹，并研究 Human 与 Agent 执行方式在留存数据中的表现。当前研究使用公开安全任务轨迹，并明确报告标签定义与采集路径带来的限制。

## 工具功能

- 将 Linux auditd 的 SYSCALL 与 EXECVE 记录整理为标准 JSONL 轨迹。
- 根据命令和动作证据为候选轨迹排序。
- 在训练数据与待分析日志使用相同采集格式时，运行实验性的 Human／Agent 标签识别器。

这些工具只分析日志，不会执行日志中的命令。Human／Agent 分数表示模型在当前训练条件下对记录标签的估计，不能据此确认操作者身份，也不能证明两条轨迹来自同一活动。

## 安装与使用

需要 Python 3.10 或更高版本。软件包尚未发布到 PyPI，可从仓库源码安装：

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
~~~

规范化示例 auditd 日志：

~~~bash
.venv/bin/python -m attackagent.jsonl_cli normalize --input examples/auditd/minimal.audit --output /tmp/normalized.jsonl
~~~

为候选轨迹排序：

~~~bash
.venv/bin/python -m attackagent.jsonl_cli rank --query examples/jsonl/queries.jsonl --candidates examples/jsonl/candidates.jsonl --method command_cosine
~~~

运行 `.venv/bin/python -m attackagent.jsonl_cli methods` 可查看可用方法；更多输入样例见 [examples/](examples/)。

### 提取 B/S/T 窗口维度

~~~python
from attackagent import BST_DIMENSIONS, extract_bst

commands = ["ls", "cat", "pwd", "ls"]
profile = extract_bst(commands)
full_profile = extract_bst(commands, extra_dimensions="all")
~~~

`bst-3` 默认使用 B1–B4、S1–S6、T1–T4。可用 extra_dimensions=["B5", "S7", "T5"] 额外开启指定维度。
`BST_DIMENSIONS` 提供当前公开 ID 与原实验维度的映射，`profile.columns` 给出矩阵各列的 ID。
时间戳或所需持续时长缺失时，对应时间特征保留为缺测值。

`bst-3` 的 14 个默认维度映射到原实验维度 B2/B7/B4/B5、S1/S6/S7/S8/S9/S11 和 T3/T9/T1/T10。
其中 S6 是命令三元组 TF–IDF 签名，其余 13 个默认维度是窗口标量。
需要复现既有配置时，可设置 `schema_version="bst-2"` 或 `schema_version="bst-1"`。

其他维度仍可通过 `extra_dimensions` 开启。S10–S14 以签名 token 返回，配对分析器负责计算签名相似度。S13 的残差投影由配对分析器仅在训练任务对上拟合，
`extract_bst` 不执行该投影。

## 研究范围

研究工作区在 97 条公开 CTF 轨迹、40 个任务组上评估基于行为的轨迹关联。一种方法结合命令相似度与特征产物名称的重合度。同题标签仅用于检索评估，不能证明共享操作者、战役或现实攻击活动。另有实验评估日志中的 Human／Agent 标签识别。方法、数据和结论范围见[研究索引](research/README.md)。

项目网站提供[主要发现与数据来源说明](https://mcxiaoxiao.github.io/AttackAgentDetect/)。

## 仓库结构

- **attackagent/** — Python 工具库。
- **examples/** — 输入与输出样例。
- **tests/** — 工具库检查。
- **research/** — 研究计划、实验、数据清单、结果与论文。
- **site/** — 项目网站源码。
- **vendor/procgrep/** — 第三方依赖及其许可文件。

## 许可

项目代码采用 MIT 许可证。数据集许可与第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## B/S/T 开源接口

默认 `bst-3` 包含 14 项测量，共开放 33 项测量。`extract_bst(...).to_dict()` 将缺失值编码成 JSON `null`，`.summary()` 输出均值、标准差和趋势。

`BSTPairScorer(configuration="two" | "six" | "full")` 使用调用方提供的训练轨迹和样本对拟合 LR。六维和完整模型保留一致的六项基础输入和缺失回退。训练接口与论文中的实验协议分别记录在 [API 文档](docs/api.md) 和研究目录。

```bash
attackagent dimensions
attackagent extract --input examples/bst/traces.jsonl --extra all --output /tmp/bst.jsonl
python examples/bst/train_pairs.py
```
