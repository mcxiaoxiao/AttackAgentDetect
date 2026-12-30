<p align="center">
  <img src="site/assets/attackagent-detect-logo.png" width="300" alt="AttackAgent Detect" />
</p>
<p align="center">
  简体中文 · <a href="README.md">English</a>
</p>
<p align="center">
  <a href="https://pypi.org/project/attackagent-detect/"><img src="https://img.shields.io/pypi/v/attackagent-detect" alt="PyPI 版本" /></a>
  <a href="https://pypi.org/project/attackagent-detect/"><img src="https://img.shields.io/pypi/pyversions/attackagent-detect" alt="Python 版本" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT 许可证" /></a>
  <a href="https://github.com/mcxiaoxiao/AttackAgentDetect/actions/workflows/python-package.yml"><img src="https://github.com/mcxiaoxiao/AttackAgentDetect/actions/workflows/python-package.yml/badge.svg" alt="Python 测试" /></a>
</p>

**面向安全执行轨迹的 Python 工具库。** 标准化 Linux auditd 日志，提取带版本的行为画像，并比较候选轨迹。仓库也提供方法对应的研究材料与数据说明。

[项目网站](https://mcxiaoxiao.github.io/AttackAgentDetect/) · [API 参考](docs/api.md) · [示例](examples/) · [研究](research/README.md)

## 快速开始

需要 Python 3.10 或更高版本。

```bash
python -m pip install attackagent-detect
```

从按顺序记录的可执行文件名提取行为画像。

```python
from attackagent import extract_bst

profile = extract_bst(["ls", "cat", "pwd", "ls"])
print(profile.columns)
print(profile.summary())
```

默认的 `bst-3` 包含 14 项测量值。时间特征需要与命令对齐的时间戳或时长。全部 33 项带版本的测量值、缺失值处理和配对评分见 [API 参考](docs/api.md)。

## 命令行

```bash
attackagent --version
attackagent dimensions
attackagent methods
```

克隆源码后，可以用仓库里的样例处理 auditd 日志和轨迹。

```bash
attackagent normalize --input examples/auditd/minimal.audit --output normalized.jsonl
attackagent rank --query examples/jsonl/queries.jsonl --candidates examples/jsonl/candidates.jsonl
attackagent extract --input examples/bst/traces.jsonl --extra all
```

[合成数据训练示例](examples/bst/train_pairs.py) 展示二维、六维和完整特征评分器的用法。训练需要标注配对。日志中的命令仅作为数据分析，不会被执行。相似度用于排列调用方定义的候选，不能单凭分数确认操作者身份或同一次攻击。

## 开发

```bash
git clone https://github.com/mcxiaoxiao/AttackAgentDetect.git
cd AttackAgentDetect
python -m pip install -e .
python tests/run_library.py
python examples/bst/train_pairs.py
```

## 仓库结构

- [`attackagent/`](attackagent/) — Python 包与命令行
- [`examples/`](examples/) 和 [`tests/`](tests/) — 示例与库测试
- [`research/`](research/README.md) — 实验、论文和数据来源
- [`site/`](site/) — 网站源码

## 许可证

代码采用 [MIT 许可证](LICENSE)。数据集条款与第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
