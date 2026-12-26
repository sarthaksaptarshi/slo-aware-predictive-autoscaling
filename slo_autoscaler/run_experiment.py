#!/usr/bin/env python3
"""Run the SLO-aware predictive autoscaling experiment.

Replays a cluster workload trace, fits a quantile load forecaster, drives three
autoscalers (reactive HPA, feed-forward predictive, feed-forward+feedback
hybrid), and measures the SLO-violation / over-provisioning Pareto frontier for
each.  Results (per-seed and aggregated) are written to ``--out`` as JSON, plus
CSVs and a NumPy bundle used to render the figures.

Examples
--------
# trace-calibrated synthetic workload (default, no download):
python run_experiment.py --source synth --seeds 8 --out ../results

# real Alibaba cluster-trace-v2018 machine_usage.csv:
python run_experiment.py --source alibaba \
    --trace /data/alibaba/machine_usage.csv --out ../results
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from slo_autoscaler import workload, autoscalers, metrics
from slo_autoscaler.forecaster import (QuantileForecaster, pinball_loss, mase)


# knob sweeps that trace each controller's frontier
TAUS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99]
HPA_TARGETS = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45]
# point (P50) forecast + fixed fractional margin (static-margin baseline, M2)
MARGINS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.55, 0.70, 0.90, 1.10]
SLO_TARGETS = [0.005, 0.01, 0.02]      # matched-SLO operating points
POLICIES = ["reactive", "static", "predictive", "hybrid"]

CFG = dict(
    cap_per_replica=1.0,   # capacity units served per replica at 100% util
    headroom=0.90,         # predictive target utilisation
    startup=10,            # replica start-up latency (intervals) == forecast lead
    scaledown_stab=5,      # scale-down stabilisation window (intervals)
    sync_delay=1,          # metrics-pipeline / decision lag (intervals)
)


def load_series(args):
    if args.source == "synth":
        return workload.synth_trace(days=args.days, seed=args.seed_base)
    nrows = args.max_rows if args.max_rows and args.max_rows > 0 else None
    if args.source == "agg":
        return workload.load_agg_series(args.trace)
    if args.source == "alibaba":
        return workload.load_alibaba(args.trace, nrows=nrows)
    if args.source == "google":
        return workload.load_google_borg(args.trace, nrows=nrows)
    if args.source == "azure":
        return workload.load_azure_vm(args.trace, nrows=nrows)
    raise ValueError(args.source)


def run_seed(seed, args):
    cap = CFG["cap_per_replica"]
    hr = getattr(args, "eta", None) or CFG["headroom"]
    up = CFG["startup"]
    stab = CFG["scaledown_stab"]
    sync = CFG["sync_delay"]

    if args.source == "synth":
        demand, dt_s = workload.synth_trace(
            days=args.days, seed=seed,
            spike_rate_per_day=args.spike_rate, spike_gain=args.spike_gain)
    else:
        demand, dt_s = load_series(args)

    step_day = int(round(1440 / (dt_s / 60)))
    n = len(demand)
    train_end = int(n * args.train_frac)
    warm = up + 15                                  # eval warm-up

    # fit quantile forecaster on the training window only
    if getattr(args, "forecaster", "sklearn") == "xgb":
        from slo_autoscaler.forecaster_xgb import QuantileForecasterXGB
        fc = QuantileForecasterXGB(lead=up, quantiles=TAUS, seed=seed,
                                   n_estimators=300, max_depth=4,
                                   learning_rate=0.05,
                                   device=getattr(args, "device", "cpu"))
    else:
        fc = QuantileForecaster(lead=up, quantiles=TAUS, seed=seed,
                                n_estimators=160, learning_rate=0.07)
    fc.fit(demand[:train_end], dt_s)
    qpred = fc.predict_quantiles(demand, dt_s)      # causal over full series

    eval_sl = slice(train_end, n)
    d_eval = demand[eval_sl]

    # forecast accuracy on eval window (forecast at t targets demand[t+lead])
    idx = np.arange(train_end, n - up)
    y_true = demand[idx + up]
    y_p50 = qpred[0.50][idx]
    y_p90 = qpred[0.90][idx]
    naive = np.mean(np.abs(y_true - demand[idx + up - step_day])) + 1e-9
    acc = {
        "mase": float(np.mean(np.abs(y_true - y_p50)) / naive),
        "smape": float(np.mean(2 * np.abs(y_true - y_p50) /
                               (np.abs(y_true) + np.abs(y_p50) + 1e-9))),
        "pinball_p50": pinball_loss(y_true, y_p50, 0.50),
        "pinball_p90": pinball_loss(y_true, y_p90, 0.90),
        # normalized by mean demand so the loss is scale-free (minor review item)
        "npinball_p50": pinball_loss(y_true, y_p50, 0.50) / (np.mean(y_true) + 1e-9),
        "npinball_p90": pinball_loss(y_true, y_p90, 0.90) / (np.mean(y_true) + 1e-9),
        "cov90": float(np.mean(y_true <= y_p90)),
        "mean_demand": float(np.mean(y_true)),
    }

    rows = []
    traj = {}
    # reactive HPA frontier
    for tgt in HPA_TARGETS:
        ready = autoscalers.reactive_hpa(demand, cap, tgt, up, stab, sync)
        m = metrics.evaluate(d_eval, ready[eval_sl], cap, warmup=warm)
        rows.append(dict(policy="reactive", knob=tgt, **m))
        traj[("reactive", tgt)] = ready[eval_sl]
    # predictive & hybrid frontiers
    p50 = qpred[0.50]
    for tau in TAUS:
        fq = qpred[tau]
        ready_p = autoscalers.predictive(fq, cap, hr, up, stab)
        mp = metrics.evaluate(d_eval, ready_p[eval_sl], cap, warmup=warm)
        rows.append(dict(policy="predictive", knob=tau, **mp))
        traj[("predictive", tau)] = ready_p[eval_sl]

        ready_h = autoscalers.hybrid(fq, p50, demand, cap, hr, up, stab,
                                     err_win=10, sync_delay=sync, e_max_frac=0.5)
        mh = metrics.evaluate(d_eval, ready_h[eval_sl], cap, warmup=warm)
        rows.append(dict(policy="hybrid", knob=tau, **mh))
        traj[("hybrid", tau)] = ready_h[eval_sl]

    # static-margin baseline: point (P50) forecast + swept fixed margin (M2)
    for mgn in MARGINS:
        ready_s = autoscalers.predictive(p50 * (1.0 + mgn), cap, hr, up, stab)
        ms = metrics.evaluate(d_eval, ready_s[eval_sl], cap, warmup=warm)
        rows.append(dict(policy="static", knob=mgn, **ms))

    return rows, acc, demand, qpred, eval_sl, traj, warm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="synth",
                    choices=["synth", "agg", "alibaba", "google", "azure"])
    ap.add_argument("--trace", default=None, help="path to raw trace file")
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=100)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--train-frac", type=float, default=0.64)  # ~9 of 14 days
    ap.add_argument("--out", default="../results")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--spike-rate", type=float, default=0.6,
                    help="unscheduled spike events per day (synth)")
    ap.add_argument("--spike-gain", type=float, default=1.2,
                    help="unscheduled spike magnitude (synth)")
    ap.add_argument("--max-rows", type=int, default=0,
                    help="cap rows read from a real trace file (0 = all)")
    ap.add_argument("--forecaster", default="sklearn",
                    choices=["sklearn", "xgb"],
                    help="quantile forecaster backend")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                    help="xgb device (cuda = GPU)")
    ap.add_argument("--eta", type=float, default=None,
                    help="override predictive target utilisation (default 0.9)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    seeds = ([args.seed_base + i for i in range(args.seeds)]
             if args.source == "synth" else [args.seed_base])

    all_rows, accs = [], []
    fig_bundle = None

    if len(seeds) > 1 and args.jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            outputs = list(ex.map(run_seed, seeds, [args] * len(seeds)))
    else:
        outputs = [run_seed(s, args) for s in seeds]

    for k, (s, out) in enumerate(zip(seeds, outputs)):
        rows, acc, demand, qpred, eval_sl, traj, warm = out
        for r in rows:
            r["seed"] = s
        all_rows.extend(rows)
        accs.append(acc)
        print(f"[seed {s}] forecast MASE={acc['mase']:.3f} "
              f"p50-pinball={acc['pinball_p50']:.3f} cov90={acc['cov90']:.3f}")
        if k == 0:                                  # keep first seed for figures
            up = CFG["startup"]
            n = len(demand)
            te = eval_sl.start
            # forecasts aligned to the timestamp they target (issued up steps earlier)
            fig_bundle = dict(
                demand=demand[eval_sl],
                q50=qpred[0.50][te - up:n - up],
                q90=qpred[0.90][te - up:n - up],
                q99=qpred[0.99][te - up:n - up],
                traj_reactive=traj[("reactive", 0.70)],
                traj_predictive=traj[("predictive", 0.90)],
                traj_hybrid=traj[("hybrid", 0.90)],
                cap_per_replica=np.array([CFG["cap_per_replica"]]),
            )

    df = pd.DataFrame(all_rows)
    df.to_csv(os.path.join(args.out, "raw_runs.csv"), index=False)

    # aggregate across seeds
    agg = (df.groupby(["policy", "knob"])
             .agg(slo_mean=("slo_violation_rate", "mean"),
                  slo_std=("slo_violation_rate", "std"),
                  over_mean=("overprov_frac", "mean"),
                  over_std=("overprov_frac", "std"),
                  unmet_mean=("unmet_frac", "mean"),
                  cost_mean=("mean_replicas", "mean"))
             .reset_index())
    agg = agg.fillna(0.0)
    agg.to_csv(os.path.join(args.out, "aggregate.csv"), index=False)

    # frontier hypervolume per policy, restricted to the operationally
    # relevant SLO-sensitive region (violation rate <= SLO_CAP).
    SLO_CAP = 0.05
    region = agg[agg.slo_mean <= SLO_CAP]
    o_ref = max(region["over_mean"].max(), 0.05) * 1.02
    ref = (SLO_CAP, o_ref)
    hv = {}
    for pol in POLICIES:
        sub = region[region.policy == pol]
        pts = list(zip(sub.slo_mean, sub.over_mean))
        hv[pol] = metrics.hypervolume(pts, ref) if len(pts) else 0.0

    # ---- per-seed hypervolume + paired significance tests (M5) ----
    from scipy import stats as _st
    hv_by_seed = {p: [] for p in POLICIES}
    for s in seeds:
        sub_s = df[df.seed == s]
        for pol in POLICIES:
            d = (sub_s[(sub_s.policy == pol) & (sub_s.slo_violation_rate <= SLO_CAP)]
                 .sort_values("overprov_frac"))
            pts = list(zip(d.slo_violation_rate, d.overprov_frac))
            hv_by_seed[pol].append(metrics.hypervolume(pts, ref) if len(pts) else 0.0)
    hv_seed_stats = {p: dict(mean=float(np.mean(v)), std=float(np.std(v)))
                     for p, v in hv_by_seed.items()}
    sig = {}
    for a_pol, b_pol in [("predictive", "reactive"), ("hybrid", "reactive"),
                         ("hybrid", "predictive"), ("predictive", "static")]:
        a, b = np.array(hv_by_seed[a_pol]), np.array(hv_by_seed[b_pol])
        if len(a) >= 2 and np.any(a - b != 0):
            t_p = float(_st.ttest_rel(a, b).pvalue)
            try:
                w_p = float(_st.wilcoxon(a, b).pvalue)
            except Exception:
                w_p = float("nan")
        else:
            t_p = w_p = float("nan")
        sig[f"{a_pol}_vs_{b_pol}"] = dict(mean_diff=float(np.mean(a - b)),
                                          ttest_p=t_p, wilcoxon_p=w_p)

    # ---- matched-SLO analysis: interpolate over-provisioning & cost at a
    # ---- fixed SLO target on each policy's frontier, per seed, then aggregate.
    def interp_at(sub, target, col):
        sub = sub.sort_values("slo_violation_rate")
        xs = sub["slo_violation_rate"].to_numpy()
        ys = sub[col].to_numpy()
        if target < xs.min() or target > xs.max():
            return np.nan
        return float(np.interp(target, xs, ys))

    matched = {}
    for target in SLO_TARGETS:
        per = {}
        for pol in POLICIES:
            overs, costs = [], []
            for s in seeds:
                sub = df[(df.policy == pol) & (df.seed == s)]
                overs.append(interp_at(sub, target, "overprov_frac"))
                costs.append(interp_at(sub, target, "mean_replicas"))
            per[pol] = dict(
                over_mean=float(np.nanmean(overs)),
                over_std=float(np.nanstd(overs)),
                cost_mean=float(np.nanmean(costs)),
                cost_std=float(np.nanstd(costs)))
        base_over = per["reactive"]["over_mean"]
        base_cost = per["reactive"]["cost_mean"]
        for pol in ["static", "predictive", "hybrid"]:
            per[pol]["over_reduction_pct"] = float(
                100 * (base_over - per[pol]["over_mean"]) / base_over)
            per[pol]["cost_reduction_pct"] = float(
                100 * (base_cost - per[pol]["cost_mean"]) / base_cost)
        # quantile headroom vs a fixed margin at matched SLO (M2)
        s_over = per["static"]["over_mean"]
        if s_over == s_over and s_over > 0:
            per["predictive"]["over_reduction_vs_static_pct"] = float(
                100 * (s_over - per["predictive"]["over_mean"]) / s_over)
        matched[f"{target:.3f}"] = per

    acc_mean = {k: float(np.nanmean([a[k] for a in accs])) for k in accs[0]}

    summary = dict(config=CFG, source=args.source, seeds=seeds,
                   taus=TAUS, hpa_targets=HPA_TARGETS, margins=MARGINS,
                   slo_targets=SLO_TARGETS, matched_slo=matched,
                   forecast_accuracy=acc_mean, hypervolume=hv,
                   hypervolume_by_seed=hv_seed_stats, significance=sig,
                   ref_point=ref)
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    np.savez(os.path.join(args.out, "fig_bundle.npz"), **fig_bundle)

    print("\n=== forecast accuracy (mean over seeds) ===")
    print(json.dumps(acc_mean, indent=2))
    print("=== frontier hypervolume (higher=better) ===")
    print(json.dumps(hv, indent=2))
    print(f"\nWrote results to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
