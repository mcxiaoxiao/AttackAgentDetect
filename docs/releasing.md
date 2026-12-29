# Release guide

The distribution name is `attackagent-detect`. The import package is `attackagent` and the executable is `attackagent`. Python 3.10 or later is required.

## Build and verify

```bash
python -m pip install -e '.[dev]'
python tests/run_library.py
python -m build
python -m twine check --strict dist/*
```

Builds include the Python library, the MIT-licensed ProcGrep adapter, examples, documentation and library tests. Source logs, model predictions and the manuscript are kept out of wheel and source distributions. GitHub contains the research workspace separately.

## Publish

`.github/workflows/publish-pypi.yml` builds from an explicit v-prefixed release tag, checks metadata, installs the wheel in a clean environment and publishes the same artifacts. Configure a PyPI Trusted Publisher with these values before running it.

| Field | Value |
| --- | --- |
| PyPI project | attackagent-detect |
| GitHub owner | mcxiaoxiao |
| GitHub repository | AttackAgentDetect |
| Workflow file | publish-pypi.yml |
| Environment | pypi |

For a first release, add a pending publisher at https://pypi.org/manage/account/publishing/. For an existing project use its Publishing settings. Account access is required to configure that trust. The workflow uses short-lived OpenID Connect credentials once configured. It also accepts a repository secret named `PYPI_API_TOKEN` as a publishing alternative.

For a local token-based upload, use the normal Twine credential configuration and run `python -m twine upload dist/*`. Keep tokens out of the repository, shell history and reports.

The GitHub release serves wheel and source archives independently of PyPI. Check the live PyPI project and install its exact version in a clean environment before announcing PyPI availability.
