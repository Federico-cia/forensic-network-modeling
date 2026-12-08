# Reconstructing recorded co-attendance in Operation Infinito

A Python study comparing additive and multiplicative effects models (AME), stochastic block models (SBM), and exponential random graph models (ERGM) on a published 84-person co-attendance graph. Each validation and test dyad is hidden from every fit in a split. The study compares reconstruction, graph replication, partition agreement, and numerical diagnostics. [Hoff (2021)](https://doi.org/10.1214/19-STS757) · [Data paper](https://doi.org/10.1214/21-AOAS1595)

[Research paper](paper/paper.pdf) · [Technical report](docs/technical-report.md) · [Data provenance](data/README.md) · [Exploratory notebook](notebooks/exploration.ipynb) · [Results and diagnostics](results/README.md)

![Recorded co-attendance graph and degree distribution](results/figures/eda.png)

## Test results

<!-- study-results:start -->
Mean test log loss across 4 shared masks. Lower is better.

| Family | Topology only | Recorded leadership |
| --- | ---: | ---: |
| AME | 0.120 | 0.117 |
| SBM | 0.226 | 0.241 |
| ERGM | 0.446 | 0.453 |

AME achieved the lowest mean test log loss in both information regimes.
<!-- study-results:end -->

## Reproduce the study

Use Python 3.12. Run the following in PowerShell from the project folder. The first run fetches the pinned data release and verifies its SHA-256 digest. The upstream file uses the RData format, which the Python parser reads directly.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_all.py --profile demo
.\.venv\Scripts\python.exe run_all.py --profile study --jobs 4
```

On macOS or Linux, use `python3.12 -m venv .venv` and replace the executable path with `.venv/bin/python`. The demo runs one split with a small compute budget. The study profile reproduces the reported four real-data splits, eight synthetic graphs, and two longer-chain checks. The full profile extends the budget and number of scenarios. A `--data PATH` argument accepts a locally supplied copy of the same upstream release.

To refresh the rendered report and README summary after the study, run `python build_docs.py` with the project environment. To rebuild the PDF, install Tectonic and run `python build_paper.py`, or supply its executable with `--tectonic PATH`. The editable paper includes the generated table and figure assets.

## Repository map

| Path | Contents |
| --- | --- |
| `src/` | Data acquisition, masks, Python estimators, evaluation, and figures |
| `config/` | Demo, study, and extended run budgets |
| `notebooks/` | Exploratory Jupyter notebook using the Python 3 kernel |
| `tests/` | Tests for masking, scoring, posterior updates, and exact small-graph ERGM calculations |
| `results/` | Scores, diagnostic traces, and PDF and PNG figures |
| `paper/` | Editable LaTeX, BibTeX, and the compiled research paper |
| `docs/` | Teaching report and oral-exam questions |

The MIT license covers the project code. The upstream material retains its own terms. See the data guide for acquisition and rights. The model outputs describe a selected surveillance record. Establishing transaction flows, future behavior, or individual culpability requires independent evidence.

