<p align="center">
  <img src="site/assets/attackagent-detect-logo.png" width="300" alt="AttackAgent Detect" />
</p>
<p align="center">
  <a href="README.zh-CN.md">简体中文</a> · English
</p>
<p align="center">
  <a href="https://pypi.org/project/attackagent-detect/"><img src="https://img.shields.io/pypi/v/attackagent-detect" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/attackagent-detect/"><img src="https://img.shields.io/pypi/pyversions/attackagent-detect" alt="Python versions" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license" /></a>
  <a href="https://github.com/mcxiaoxiao/AttackAgentDetect/actions/workflows/python-package.yml"><img src="https://github.com/mcxiaoxiao/AttackAgentDetect/actions/workflows/python-package.yml/badge.svg" alt="Python tests" /></a>
</p>

**A Python toolkit for security execution traces.** Normalize Linux auditd logs, extract versioned behavioral profiles, and compare candidate traces. The repository also contains the research and data documentation behind the methods.

[Website](https://mcxiaoxiao.github.io/AttackAgentDetect/) · [API reference](docs/api.md) · [Examples](examples/) · [Research](research/README.md)

## Quick start

Python 3.10 or later is required.

```bash
python -m pip install attackagent-detect
```

Extract a profile from an ordered sequence of executable names.

```python
from attackagent import extract_bst

profile = extract_bst(["ls", "cat", "pwd", "ls"])
print(profile.columns)
print(profile.summary())
```

The default `bst-3` schema includes 14 measurements. Timing values require aligned timestamps or durations. See the [API reference](docs/api.md) for all 33 versioned measurements, missing values, and pair scoring.

## Command line

```bash
attackagent --version
attackagent dimensions
attackagent methods
```

With a source checkout, try the included auditd and trace fixtures.

```bash
attackagent normalize --input examples/auditd/minimal.audit --output normalized.jsonl
attackagent rank --query examples/jsonl/queries.jsonl --candidates examples/jsonl/candidates.jsonl
attackagent extract --input examples/bst/traces.jsonl --extra all
```

For trainable two-, six-, and full-feature scorers, run [the synthetic training example](examples/bst/train_pairs.py). Models require labeled training pairs. Logs are treated as data and their commands are never executed. Similarity scores rank caller-defined candidates; they do not establish actor identity or a shared attack.

## Develop

```bash
git clone https://github.com/mcxiaoxiao/AttackAgentDetect.git
cd AttackAgentDetect
python -m pip install -e .
python tests/run_library.py
python examples/bst/train_pairs.py
```

## Repository

- [`attackagent/`](attackagent/) — Python package and CLI
- [`examples/`](examples/) and [`tests/`](tests/) — fixtures and library checks
- [`research/`](research/README.md) — experiments, manuscripts, and data provenance
- [`site/`](site/) — website source

## License

Code is released under the [MIT license](LICENSE). Dataset terms and third-party notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
