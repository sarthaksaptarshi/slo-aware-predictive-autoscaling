# SLO-Aware Predictive Autoscaling via Cluster-Trace Replay

A reproducible study and simulator comparing **reactive (HPA-style)** autoscaling
against a **quantile-driven predictive** autoscaler and a **feed-forward +
feedback hybrid**, on the SLO-violation vs. over-provisioning Pareto frontier,
via cluster-trace replay.

This repository accompanies the paper *"SLO-Aware Predictive Autoscaling via
Cluster-Trace Replay: A Quantile-Driven Pareto Analysis Against Reactive
Scaling."* It contains the full experiment harness, the exact results and
figures behind the paper, the LaTeX source, and ready-to-run notebooks/scripts.

## Key idea

- Reactive autoscalers act only *after* load changes, so replica start-up
  latency makes them lag sharp ramps; the usual fix is costly static headroom.
- We provision for a tunable **service quantile `tau`** of a load *forecast's
  predictive distribution*, so a single policy sweeps the entire SLO/cost
  trade-off and sizes headroom from local forecast uncertainty.
- A bounded reactive correction (the **hybrid**) recovers a low SLO floor under
  unforecastable bursts.

## Headline results (6 seeds)

| Metric | Result |
|---|---|
| Forecast MASE / 90% coverage | 0.58 / 0.89 |
| Over-provisioning cut at matched SLO (Moderate) | 9–23% vs. reactive HPA |
| Frontier dominance (hypervolume) | predictive & hybrid > reactive |
| Bursty workload | hybrid keeps dominance where pure prediction stalls |

## Repository layout

```
slo_autoscaler/        core package: workload, forecaster(s), autoscalers, metrics
run_experiment.py      run the multi-seed sweep -> results/*.csv + summary.json
make_figures.py        render the paper figures from results/
notebooks/             self-contained Google Colab notebook
scripts/               self-contained RunPod runners (CPU and GPU/XGBoost)
paper/                 LaTeX source, figures, compiled PDF, bibliography
results/, results_bursty/   exact CSV/JSON/npz behind the paper
figs/                  rendered figures (PNG)
docs/VSCODE_STEPS.md   step-by-step VS Code guide
```

## Quick start

```bash
pip install -r requirements.txt

# Moderate workload (main result) and Bursty workload (robustness)
python run_experiment.py --source synth --seeds 6 --days 14 --jobs 2 \
    --spike-rate 0.6 --spike-gain 1.2 --out results
python run_experiment.py --source synth --seeds 6 --days 14 --jobs 2 \
    --spike-rate 1.8 --spike-gain 1.6 --out results_bursty

python make_figures.py --results results --bursty results_bursty --figs figs
```

Runs on CPU in a few minutes (no GPU required). A faster XGBoost backend is
available with `--forecaster xgb` (add `--device cuda` for GPU; see below).

### Other ways to run

- **Google Colab:** open `notebooks/SLO_autoscaling_colab.ipynb`, then
  *Runtime ▸ Run all*. Section 7 can run on the real Alibaba trace; Section 8 on
  the Google 2019 Borg trace via BigQuery.
- **RunPod (or any pod):** `bash scripts/run_on_runpod.sh` (CPU, sklearn,
  reproduces the paper) or `bash scripts/run_on_runpod_gpu.sh` (XGBoost backend,
  ~10x faster on CPU, auto-uses a GPU if present).
- **VS Code:** see `docs/VSCODE_STEPS.md`.

## Run on the real public traces

The synthetic generator is calibrated to published cluster-trace statistics, so
the pipeline runs with no download. Loaders are provided for the raw traces:

```bash
python run_experiment.py --source alibaba --trace machine_usage.csv   --max-rows 8000000 --out results_ali
python run_experiment.py --source google  --trace instance_usage.csv  --max-rows 8000000 --out results_g
python run_experiment.py --source azure   --trace vm_cpu_readings.csv  --max-rows 8000000 --out results_az
```

Trace sources: Alibaba cluster-trace-v2018 (`github.com/alibaba/clusterdata`),
Google 2019 Borg (`github.com/google/cluster-data`, BigQuery), Azure
(`github.com/Azure/AzurePublicDataset`).

## Rebuild the paper

```bash
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Backends

- `--forecaster sklearn` (default): gradient-boosted quantile regression, one
  model per quantile. Matches the paper tables bit-for-bit.
- `--forecaster xgb [--device cuda]`: a single multi-quantile XGBoost model;
  ~10x faster on CPU and GPU-capable. Accuracy within ~0.01 MASE of the paper
  (not bit-identical).

## Citing

If you use this repository, please cite it via `CITATION.cff` (GitHub's "Cite
this repository" button) and the archived Zenodo DOI once minted.

## License

Code is released under the MIT License (see `LICENSE`). The paper PDF and figures
are included for reference and remain © the authors.
