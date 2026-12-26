#!/usr/bin/env python3
"""Start-up-latency (delta) sensitivity sweep for the revision (reviewer M3).

For each start-up latency delta in {2,5,10,20} intervals, fit the quantile
forecaster with lead=delta and measure the over-provisioning reduction of the
predictive policy vs. reactive HPA at matched SLO targets (1% and 2%). Uses the
fast XGBoost backend; the trend (not bit-exact values) is what matters here.

Output: ../results_sens/sensitivity.json  and a printed table.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

from slo_autoscaler import workload, autoscalers, metrics
from slo_autoscaler.forecaster_xgb import QuantileForecasterXGB

TAUS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.98, 0.99]
HPA = [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50, 0.45]
DELTAS = [2, 5, 10, 20]
SLO_T = [0.01, 0.02]
CAP, HR, STAB, SYNC = 1.0, 0.90, 5, 1


def interp(xs, ys, t):
    o = np.argsort(xs); xs, ys = np.array(xs)[o], np.array(ys)[o]
    return float(np.interp(t, xs, ys)) if xs.min() <= t <= xs.max() else np.nan


def one(delta, seed, days, spike_rate, spike_gain):
    demand, dt_s = workload.synth_trace(days=days, seed=seed,
                                        spike_rate_per_day=spike_rate,
                                        spike_gain=spike_gain)
    n = len(demand); te = int(n * 0.64); warm = delta + 15
    fc = QuantileForecasterXGB(lead=delta, quantiles=TAUS, device="cpu",
                               n_estimators=300, max_depth=4).fit(demand[:te], dt_s)
    q = fc.predict_quantiles(demand, dt_s)
    ev = slice(te, n); d_ev = demand[ev]

    react = []
    for tgt in HPA:
        r = autoscalers.reactive_hpa(demand, CAP, tgt, delta, STAB, SYNC)
        m = metrics.evaluate(d_ev, r[ev], CAP, warmup=warm)
        react.append((m["slo_violation_rate"], m["overprov_frac"]))
    pred = []
    for tau in TAUS:
        r = autoscalers.predictive(q[tau], CAP, HR, delta, STAB)
        m = metrics.evaluate(d_ev, r[ev], CAP, warmup=warm)
        pred.append((m["slo_violation_rate"], m["overprov_frac"]))

    out = {}
    for t in SLO_T:
        ro = interp([a for a, _ in react], [b for _, b in react], t)
        po = interp([a for a, _ in pred], [b for _, b in pred], t)
        out[t] = (100 * (ro - po) / ro) if (ro == ro and po == po) else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--spike-rate", type=float, default=0.6)
    ap.add_argument("--spike-gain", type=float, default=1.2)
    ap.add_argument("--out", default="../results_sens")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    res = {}
    for d in DELTAS:
        per = {t: [] for t in SLO_T}
        for s in range(args.seeds):
            o = one(d, 100 + s, args.days, args.spike_rate, args.spike_gain)
            for t in SLO_T:
                per[t].append(o[t])
        res[d] = {f"{t}": dict(mean=float(np.nanmean(per[t])),
                               std=float(np.nanstd(per[t]))) for t in SLO_T}
        print(f"delta={d:2d}: " + "  ".join(
            f"SLO{int(t*100)}%={res[d][str(t)]['mean']:+.1f}%" for t in SLO_T))

    json.dump(dict(deltas=DELTAS, slo_targets=SLO_T, results=res),
              open(os.path.join(args.out, "sensitivity.json"), "w"), indent=2)
    print("wrote", os.path.join(args.out, "sensitivity.json"))


if __name__ == "__main__":
    main()
