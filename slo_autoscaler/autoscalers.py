"""Discrete-event autoscaling simulators.

A single replica serves ``cap_per_replica`` capacity units at 100% utilisation.
Newly requested replicas become *ready* only after ``startup`` intervals
(cold-start / pod boot latency) -- this delay is the structural reason a purely
reactive controller pays an SLO penalty on fast ramps, and the reason a
forecast-driven controller can pre-provision.

Every controller returns, for each interval t, the number of *ready* replicas
serving traffic.  ``simulate_capacity`` converts a per-interval *desired*
replica decision into the realised ready-replica trajectory given start-up
latency and an optional scale-down stabilisation window.
"""
from __future__ import annotations

import numpy as np


def simulate_capacity(desired: np.ndarray, startup: int,
                      scaledown_stab: int, r0: int = 1):
    """Turn a desired-replica sequence into realised ready replicas.

    Scale-up is delayed by ``startup`` intervals.  Scale-down is held for
    ``scaledown_stab`` intervals (HPA-style stabilisation) to avoid flapping.
    """
    n = len(desired)
    ready = np.empty(n, dtype=float)
    # pipeline of in-flight (requested but not yet ready) counts
    pending = []            # list of (ready_at, count)
    cur = r0
    recent_desired = []
    for t in range(n):
        recent_desired.append(desired[t])
        if len(recent_desired) > scaledown_stab + 1:
            recent_desired.pop(0)
        # activate anything whose start-up completed
        still = []
        for ready_at, target in pending:
            if t >= ready_at:
                cur = max(cur, target)
            else:
                still.append((ready_at, target))
        pending = still
        d = int(desired[t])
        if d > cur:                              # scale up: schedule start-up
            pending.append((t + startup, d))
        elif d < cur:                            # scale down: stabilise
            window_max = max(recent_desired)
            if window_max < cur:
                cur = max(window_max, 1)
        ready[t] = max(cur, 1)
    return ready


def reactive_hpa(demand_obs: np.ndarray, cap_per_replica: float,
                 target_util: float, startup: int, scaledown_stab: int,
                 sync_delay: int = 1):
    """HPA-style reactive controller.

    desiredReplicas = ceil(load_observed / (target_util * cap_per_replica)),
    computed from the load observed ``sync_delay`` intervals ago (metrics lag).
    """
    n = len(demand_obs)
    obs = np.empty(n)
    obs[:sync_delay] = demand_obs[0]
    obs[sync_delay:] = demand_obs[:-sync_delay]
    desired = np.ceil(obs / (target_util * cap_per_replica))
    desired = np.clip(desired, 1, None)
    return simulate_capacity(desired, startup, scaledown_stab)


def predictive(forecast_q: np.ndarray, cap_per_replica: float,
               headroom: float, startup: int, scaledown_stab: int):
    """Feed-forward predictive controller.

    ``forecast_q`` is the tau-quantile forecast of the load that will arrive
    once newly-launched replicas are ready.  We provision enough replicas to
    serve it at ``headroom`` target utilisation.  Because the forecast already
    looks ``lead`` steps ahead, scaling is issued ``startup`` intervals early.
    """
    desired = np.ceil(forecast_q / (headroom * cap_per_replica))
    desired = np.clip(desired, 1, None)
    return simulate_capacity(desired, startup, scaledown_stab)


def hybrid(forecast_q: np.ndarray, forecast_p50: np.ndarray,
           demand_obs: np.ndarray, cap_per_replica: float, headroom: float,
           startup: int, scaledown_stab: int, err_win: int = 10,
           sync_delay: int = 1, e_max_frac: float = 0.5):
    """Feed-forward + feedback hybrid controller (this paper).

    Starts from the feed-forward tau-quantile decision ``forecast_q`` and adds a
    *bounded* feedback correction driven by the recent positive residual of the
    **median (P50)** forecast (sustained under-prediction of the median), so
    that unmodelled bursts are absorbed without giving up the pre-scaling benefit
    on the predictable component.

    The correction is the mean positive residual ``max(0, d_s - d50_s)`` over the
    window ``[t-sync_delay-err_win, t-sync_delay]`` (only outcomes already
    observed), clipped to ``e_max = e_max_frac * d50_t`` so a prolonged regime
    shift cannot drive runaway over-provisioning.
    """
    n = len(forecast_q)
    err = np.zeros(n)
    resid = demand_obs - forecast_p50               # residual of the P50 forecast
    for t in range(n):
        lo = max(0, t - sync_delay - err_win)
        hi = max(0, t - sync_delay)
        if hi > lo:
            e = max(0.0, np.mean(resid[lo:hi]))
            err[t] = min(e, e_max_frac * forecast_p50[t])   # clip to e_max
    corrected = forecast_q + err
    desired = np.ceil(corrected / (headroom * cap_per_replica))
    desired = np.clip(desired, 1, None)
    return simulate_capacity(desired, startup, scaledown_stab)
