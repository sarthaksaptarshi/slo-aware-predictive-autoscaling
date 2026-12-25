"""Evaluation metrics for an autoscaling run."""
from __future__ import annotations

import numpy as np


def evaluate(demand: np.ndarray, ready: np.ndarray, cap_per_replica: float,
             warmup: int = 0):
    """Compute SLO and cost metrics from demand and ready-capacity series.

    * ``slo_violation_rate`` -- fraction of intervals in which the served
      capacity (ready replicas x cap_per_replica) is below demand.  This is the
      SLO-breach proxy: whenever capacity < demand the service is saturated and
      the latency SLO is assumed violated.
    * ``unmet_frac`` -- demand-weighted severity of those breaches.
    * ``overprov_frac`` -- mean surplus capacity as a fraction of mean demand
      (the "wasted capacity" axis of the Pareto frontier).
    * ``cost_replica_intervals`` -- total ready replica-intervals (cloud bill).
    """
    d = demand[warmup:]
    cap = ready[warmup:] * cap_per_replica
    deficit = np.maximum(0.0, d - cap)
    surplus = np.maximum(0.0, cap - d)
    return {
        "slo_violation_rate": float(np.mean(cap < d - 1e-9)),
        "unmet_frac": float(np.sum(deficit) / (np.sum(d) + 1e-9)),
        "overprov_frac": float(np.mean(surplus) / (np.mean(d) + 1e-9)),
        "mean_replicas": float(np.mean(ready[warmup:])),
        "cost_replica_intervals": float(np.sum(ready[warmup:])),
        "p95_deficit": float(np.percentile(deficit, 95)),
    }


def pareto_front(points):
    """Return the indices of the Pareto-efficient points.

    Each point is ``(slo_violation_rate, overprov_frac)``; lower is better on
    both axes.  Used only for plotting/annotation.
    """
    pts = np.asarray(points, dtype=float)
    keep = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        for j in range(len(pts)):
            if i == j:
                continue
            if (pts[j, 0] <= pts[i, 0] and pts[j, 1] <= pts[i, 1]
                    and np.any(pts[j] < pts[i])):
                keep[i] = False
                break
    return np.where(keep)[0]


def hypervolume(points, ref):
    """2-D dominated hypervolume w.r.t. a reference (max) point.

    Larger == a frontier that pushes closer to the origin (better).  Used as a
    single scalar summary of how good a whole frontier is.
    """
    pts = np.asarray(points, dtype=float)
    idx = pareto_front(pts)
    front = pts[idx]
    front = front[np.argsort(front[:, 0])]
    hv = 0.0
    prev_x = 0.0
    # integrate area between the frontier and the reference point
    for x, y in front:
        if x > ref[0] or y > ref[1]:
            continue
        hv += (x - prev_x) * (ref[1] - y)
        prev_x = x
    hv += (ref[0] - prev_x) * (ref[1] - front[:, 1].min()) if len(front) else 0
    return float(max(hv, 0.0))
