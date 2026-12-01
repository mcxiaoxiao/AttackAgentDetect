<h1 align="center">
  <img src="site/assets/attackagent-detect-logo.png" width="500" alt="AttackAgent Detect" />
</h1>

<p align="center"><a href="README.zh-CN.md">简体中文</a> · English</p>

**Agent behavior profiles for security trace analysis.** AttackAgent Detect is an open-source toolkit and research workspace for normalizing execution logs, comparing candidate traces, and studying how Human and Agent execution appears in collected data. The current studies use public security-task traces and report the limits of their labels and collection paths.

## Use the toolkit

The library can:

- Normalize Linux auditd SYSCALL and EXECVE records into trace JSONL.
- Rank candidate traces using command and action evidence.
- Run an experimental Human / Agent detector when labeled training traces use the same source format.

The tools analyze records and do not execute logged commands. A Human / Agent score estimates a recorded label under the training data's collection conditions. It does not identify an operator or establish that two traces belong to the same activity.

### Install from this repository

Python 3.10 or later is required. The package is not published on PyPI yet.

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
~~~

Normalize the included auditd example:

~~~bash
.venv/bin/python -m attackagent.jsonl_cli normalize --input examples/auditd/minimal.audit --output /tmp/normalized.jsonl
~~~

Rank candidate traces:

~~~bash
.venv/bin/python -m attackagent.jsonl_cli rank --query examples/jsonl/queries.jsonl --candidates examples/jsonl/candidates.jsonl --method command_cosine
~~~

Run .venv/bin/python -m attackagent.jsonl_cli methods to see the available ranking methods. More input examples are in [examples/](examples/).

### Extract B/S/T window measurements

~~~python
from attackagent import BST_DIMENSIONS, extract_bst

commands = ["ls", "cat", "pwd", "ls"]
profile = extract_bst(commands)
full_profile = extract_bst(commands, extra_dimensions="all")
~~~

The `bst-3` default uses B1–B4, S1–S6, and T1–T4. Pass public IDs such as
`extra_dimensions=["B5", "S7", "T5"]` to add specific measurements.
`BST_DIMENSIONS` maps those IDs to the current selected measurements, and
`profile.columns` gives the scalar IDs in each output matrix. Timing fields are
missing when timestamps or required durations are unavailable.

The selected 14-measurement `bst-3` profile maps to legacy measurements
B2/B7/B4/B5, S1/S6/S7/S8/S9/S11, and T3/T9/T1/T10. S6 is a pairwise
command-trigram TF–IDF signature; the other 13 defaults are scalar window
measurements.
The `bst-2` and `bst-1` profiles remain available by setting
`schema_version="bst-2"` or `schema_version="bst-1"` for reproducibility.

Optional dimensions cover additional command/action diversity, revisits, order,
and timing measurements. S10–S14 are returned as signature tokens; the
pairwise scorer computes their similarities. The residual projection for S13
is fit by a pair scorer on training-task pairs, not by `extract_bst`.

## Research, kept separate

The research workspace evaluates behavior-based trace association on 97 public CTF traces from 40 task groups. One current method combines command similarity with distinctive artifact-name overlap. A shared task is a retrieval proxy; it does not establish a shared operator, campaign, or real-world attack. Separate experiments study Human / Agent labels in collected traces. The [research index](research/README.md) documents the methods, data, and scope.

The [project website](https://mcxiaoxiao.github.io/AttackAgentDetect/) presents the main findings and dataset provenance.

## Repository layout

- **attackagent/** — Python toolkit.
- **examples/** — small input and output examples.
- **tests/** — toolkit checks.
- **research/** — research plans, experiments, data manifests, results, notebooks, and papers.
- **site/** — project website source.
- **vendor/procgrep/** — vendored dependency and its license.

## License

The project code is MIT licensed. Upstream dataset terms and third-party notices are documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
