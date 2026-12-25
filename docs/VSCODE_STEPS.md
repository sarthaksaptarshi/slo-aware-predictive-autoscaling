# Running the experiments in VS Code — step by step

This guide reproduces every number and figure in the paper from scratch, and
then rebuilds the PDF. Follow the steps in order.

---

## 0. What you received

```
code/
  slo_autoscaler/      the Python package (workload, forecaster, autoscalers, metrics)
  run_experiment.py    runs the multi-seed sweep
  make_figures.py      renders the figures
  README.md
paper/
  main.tex             the LaTeX source (IEEE conference format)
  refs.bib             the (validated) bibliography
  IEEEtran.cls, IEEEtran.bst
  fig_*.pdf            the figures used by the paper
results/, results_bursty/   the exact CSV/JSON outputs behind the paper
```

---

## 1. Prerequisites

1. Install **VS Code**, then its **Python** extension (Microsoft).
2. Install **Python 3.10+** (check with `python --version`).
3. (Only to rebuild the PDF) install a LaTeX distribution: **TeX Live**
   (Linux/macOS) or **MiKTeX** (Windows), plus the **LaTeX Workshop** VS Code
   extension.

## 2. Open the project

`File ▸ Open Folder…` and select the delivered folder. Open a terminal in VS
Code with `` Ctrl+` `` (Terminal ▸ New Terminal).

## 3. Create and select a virtual environment

```bash
# in the VS Code terminal, at the project root
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install --upgrade pip
pip install numpy pandas scikit-learn matplotlib statsmodels
```

Then press `Ctrl+Shift+P` ▸ **Python: Select Interpreter** and pick the
`.venv` you just made.

## 4. Run the experiments

```bash
cd code

# (A) Main result — "Moderate" workload (few, small unforecastable bursts)
python run_experiment.py --source synth --seeds 6 --days 14 --jobs 2 \
    --spike-rate 0.6 --spike-gain 1.2 --out ../results

# (B) Robustness — "Bursty" workload (frequent, large bursts)
python run_experiment.py --source synth --seeds 6 --days 14 --jobs 2 \
    --spike-rate 1.8 --spike-gain 1.6 --out ../results_bursty
```

Each run prints per-seed forecast accuracy and finishes with the forecast
accuracy, frontier hypervolume, and matched-SLO reductions. It writes:

- `results/summary.json`  — config, forecast accuracy, matched-SLO reductions, hypervolume
- `results/aggregate.csv` — per-policy, per-knob frontier (mean/std over seeds)
- `results/raw_runs.csv`  — every seed × knob row
- `results/fig_bundle.npz` — arrays for the figures

> Runtime: a few minutes on 2 cores. Lower `--seeds` to go faster while
> exploring; use `--jobs 1` if you want deterministic single-core timing.

## 5. Generate the figures

```bash
python make_figures.py --results ../results --bursty ../results_bursty --figs ../paper
```

This writes `fig_pareto`, `fig_forecast`, `fig_timeseries`, and
`fig_pareto_bursty` as both `.pdf` (for LaTeX) and `.png` directly into the
`paper/` folder.

## 6. Inspect the headline numbers

Open `results/summary.json` in VS Code, or run:

```bash
python - <<'PY'
import json
d = json.load(open("../results/summary.json"))
print("forecast:", d["forecast_accuracy"])
print("hypervolume:", d["hypervolume"])
for t, per in d["matched_slo"].items():
    print(t, {k: per[k].get("over_reduction_pct") for k in ("predictive","hybrid")})
PY
```

## 7. Rebuild the paper (PDF)

With LaTeX Workshop installed, open `paper/main.tex` and press the ▶ build
button, **or** from the terminal:

```bash
cd ../paper
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

`main.pdf` is the camera-ready paper.

## 8. (Optional) Run on the REAL public traces

The synthetic generator is calibrated to published trace statistics so the
pipeline runs with no download. To use raw data, download one trace and point
the loader at it — everything else is identical.

| Trace | Download | File to pass | Command |
|-------|----------|--------------|---------|
| Alibaba cluster-trace-v2018 | https://github.com/alibaba/clusterdata | `machine_usage.csv` | `python run_experiment.py --source alibaba --trace /path/machine_usage.csv --out ../results_ali` |
| Google 2019 Borg | https://github.com/google/cluster-data (export `instance_usage` from BigQuery to CSV) | `instance_usage.csv` | `python run_experiment.py --source google --trace /path/instance_usage.csv --out ../results_g` |
| Azure VM | https://github.com/Azure/AzurePublicDataset | `vm_cpu_readings_file_*.csv` | `python run_experiment.py --source azure --trace /path/vm_cpu_readings.csv --out ../results_az` |

The loaders in `slo_autoscaler/workload.py` aggregate each raw trace into the
same 1-D demand series the simulator consumes, then the forecaster, the three
autoscalers, and the metrics run exactly as above.

## 9. Where to tweak things

- Boot latency / forecast lead, stabilization window, target utilization:
  `CFG` in `run_experiment.py`.
- Quantile sweep `TAUS` and HPA target sweep `HPA_TARGETS`: top of
  `run_experiment.py`.
- Forecaster features / model size: `slo_autoscaler/forecaster.py`.
- Hybrid feedback window: `hybrid(..., err_win=...)` in
  `slo_autoscaler/autoscalers.py`.
