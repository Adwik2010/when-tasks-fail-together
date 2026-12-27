# Reproducing the analysis

[Overview](../README.md) · [Methods and data](methods.md)

## Start with the frozen results

Run `python reproduce.py --check` from the project root. The script checks 272 pinned files against [SHA256SUMS](../SHA256SUMS), reconstructs the weighted estimates from [cells.csv](../reference/tables/cells.csv) and checks the covariance identity. It uses the Python standard library. The expected output is

```text
AOS-Bench    34 cells, 102 sessions
Variance     0.023766 observed, 0.010191 matched, 0.013575 excess
Ratio        2.332x
Below half   20.00% observed, 14.54% matched
```

## Build a fresh environment

The reference environment used CPython 3.12.15 on Windows x86-64. Keep Python assertions enabled. The default pipeline uses one numerical thread.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduce.py
```

**Linux or macOS**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

The runner checks the inputs, executes six stages, performs the separate pairing calculation, runs the tests and rechecks the primary estimates on the new output. It writes generated files to the working tree. Git ignores these files to keep the frozen reference separate. Run from a fresh clone if you have edited any previous generated outputs you want to keep.

## Run individual steps

After installing the dependencies, these are the underlying commands.

```sh
python -m study reproduce --config config/locked.json
python pairing.py
python -m unittest discover -s study -t . -p "test_*.py"
```

To run one stage, replace `reproduce` in the first command with `fetch`, `audit`, `fixtures`, `lock`, `score` or `report`. Run in that order. The default fetch checks the included extract offline. Avoid optimized Python modes that disable assertions.

| Output | Purpose |
| --- | --- |
| `tables/primary.json` | Pooled estimates and descriptive uncertainty |
| `tables/cells.csv` | Task and repeat counts, variance components and shortfalls |
| `tables/clinic_summary.csv` | External bounds and miss rates |
| `tables/recovery_floors.csv` | Decisions at different service targets |
| `figures/` | PNG and PDF plots, with source data in `figures/source/` |
| `audit/` and `draws/` | Validation records, bootstrap and randomization draws |
| `pairing/pairing.csv` | Common misses with and without epoch alignment |
| `RESULTS.md` and `CLAIMS.csv` | Generated study notes and claim ledger |

The original retrieval retry log and host record in `reference/audit/` are historical. Offline reproduction does not recreate them. Plotting and numerical libraries may produce small platform-specific differences.
