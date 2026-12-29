<h1 align="center">
  <img src="https://raw.githubusercontent.com/mcxiaoxiao/AttackAgentDetect/main/site/assets/attackagent-detect-logo.png" width="500" alt="AttackAgent Detect" />
</h1>

<p align="center"><a href="README.zh-CN.md">简体中文</a> · English</p>

**Agent behavior profiles for security trace analysis.** AttackAgent Detect is an open-source toolkit and research workspace for normalizing execution logs, comparing candidate traces, and studying how Human and Agent execution appears in collected data. The current studies use public security-task traces and report the limits of their labels and collection paths.

## Use the toolkit

The library can:

- Normalize Linux auditd SYSCALL and EXECVE records into trace JSONL.
- Rank candidate traces using command and action evidence.
- Run an experimental Human / Agent detector when labeled training traces use the same source format.

The tools analyze records as data. Mode scores estimate the recorded Human/Agent label under the training collection conditions. Retrieval models compare caller-defined matches between traces.

### Install from this repository

Python 3.10 or later is required. Release 0.2.1 provides the versioned B/S/T extractor, a command-line interface, and trainable pair scorers. See the [release guide](docs/releasing.md) for distribution and publishing details.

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
summary = profile.summary()
json_object = profile.to_dict()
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
pairwise scorer computes their similarities. The S13 tokens are the input to a training-pair residual projection in the research evaluator. The library extractor returns tokens. Its compact pair scorer implements the default S6 signature.

```bash
attackagent dimensions
attackagent extract --input examples/bst/traces.jsonl --extra all --output /tmp/bst.jsonl
```

[API and schema reference](docs/api.md) covers all 33 measurements, missing values, windows, and the three trainable scoring configurations. [Runnable Python example](examples/bst/train_pairs.py) fits six-feature and full LR using synthetic training traces. Their shared six inputs and availability flags are checked in the release tests.

## Research, kept separate

The current manuscript evaluates same-task, same-mode retrieval on 85 CTH traces from 17 tasks and 109 AIT runs from 12 tasks. Two LR controls separate learned weighting and conventional length/overlap/order features from the window statistics. The research archive retains historical task-only analyses and separate Human/Agent classification experiments. The [research index](research/README.md) documents the methods, data, and scope.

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
