"""Workload sources for the SLO-aware predictive autoscaling study.

This module provides two things:

1. ``synth_trace`` -- a reproducible, trace-calibrated workload generator whose
   statistical shape (strong diurnal cycle, weekly modulation, auto-correlated
   micro-noise and sparse heavy-tailed spike/"peak" events) matches the
   published characteristics of large production cluster traces such as the
   Alibaba cluster-trace-v2018 ``machine_usage`` series.  It lets the full
   pipeline run end-to-end with no multi-gigabyte download.

2. ``load_real_trace`` -- loaders that aggregate the *raw* public traces into
   the same 1-D demand series consumed by the simulator, so every reported
   result can be reproduced on real data once the trace is downloaded locally
   (see README for download links).

All series are returned as a 1-D ``numpy`` array of per-interval aggregate
demand expressed in "capacity units" (one unit == the steady-state load one
replica can serve at 100% utilisation), together with the sampling period in
seconds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Trace-calibrated synthetic workload
# ---------------------------------------------------------------------------
def synth_trace(days: int = 14, period_min: int = 1, seed: int = 0,
                base: float = 55.0, diurnal_amp: float = 0.40,
                weekly_amp: float = 0.12, ar_rho: float = 0.92,
                noise_cv: float = 0.06, spike_rate_per_day: float = 0.6,
                spike_gain: float = 1.2,
                peak_events=((0.52, 62.0), (0.80, 38.0))):
    """Generate a trace-calibrated aggregate-demand series.

    Parameters are calibrated so that the resulting series reproduces the
    salient statistics reported for cluster-trace-v2018 and similar production
    traces: a dominant 24 h seasonality with a peak-to-trough ratio of ~2.5-3x,
    a mild weekday/weekend modulation, short-range auto-correlated fluctuation,
    recurring *scheduled* demand surges (``peak_events`` -- e.g. a daily batch
    window or business-hours onset, sharply rising and therefore the stress
    case for boot-latency-bound reactive scaling), and sparse heavy-tailed
    *unscheduled* spikes that the forecaster cannot anticipate.

    ``peak_events`` is a tuple of ``(time_of_day_fraction, magnitude)`` daily
    surges with a steep (~12 min) ramp and a ~90 min plateau+decay.

    Returns ``(demand, dt_seconds)``.
    """
    rng = np.random.default_rng(seed)
    n = int(days * 24 * 60 / period_min)
    t = np.arange(n)
    minutes = t * period_min
    tod = (minutes % 1440) / 1440.0                 # time of day in [0,1)
    dow = ((minutes // 1440) % 7)                   # day of week

    # Diurnal shape: a smooth double-bump day (mid-morning + evening peaks).
    diurnal = (0.6 * np.sin(2 * np.pi * (tod - 0.30))
               + 0.4 * np.sin(4 * np.pi * (tod - 0.10)))
    diurnal = diurnal / np.max(np.abs(diurnal))

    # Weekly modulation: weekends ~15% lighter.
    weekend = np.where(dow >= 5, -1.0, 0.3)

    level = base * (1.0 + diurnal_amp * diurnal + weekly_amp * weekend)

    # AR(1) multiplicative micro-noise (auto-correlated fluctuation).
    eps = rng.normal(0.0, noise_cv, size=n)
    ar = np.empty(n)
    ar[0] = eps[0]
    for i in range(1, n):
        ar[i] = ar_rho * ar[i - 1] + eps[i]
    micro = np.exp(ar - 0.5 * np.var(ar))           # lognormal, ~unit mean

    demand = level * micro

    # Recurring *scheduled* peak events: steep ramp, plateau, decay. These are
    # predictable (same time each weekday) but boot latency makes them the hard
    # case for reactive autoscaling.
    rise = max(1, int(8 / period_min))
    plateau = max(1, int(50 / period_min))
    decay = max(1, int(40 / period_min))
    for frac, mag in peak_events:
        for day in range(days):
            if ((day % 7) >= 5):                    # weekday-only surges
                continue
            c = int((day + frac) * 1440 / period_min)
            jitter = int(rng.integers(-6, 7) / period_min)  # small timing noise
            c += jitter
            k = np.arange(-rise, plateau + decay)
            idx = c + k
            shape = np.where(
                k < 0, np.clip(1 + k / rise, 0, 1),
                np.where(k < plateau, 1.0, np.exp(-(k - plateau) / decay)))
            m = (idx >= 0) & (idx < n)
            demand[idx[m]] += mag * (0.9 + 0.2 * rng.random()) * shape[m]

    # Sparse heavy-tailed *unscheduled* spikes with fast rise / exp decay.
    n_spikes = rng.poisson(spike_rate_per_day * days)
    for _ in range(n_spikes):
        start = rng.integers(0, n)
        mag = spike_gain * (0.5 + rng.pareto(2.5))
        rs = max(1, int(rng.integers(2, 8) / period_min))
        dc = max(3, int(rng.integers(15, 45) / period_min))
        end = min(n, start + rs + dc)
        k = np.arange(end - start)
        shape = np.where(k < rs, k / max(rs, 1), np.exp(-(k - rs) / dc))
        demand[start:end] += level[start:end] * mag * shape

    demand = np.clip(demand, 1.0, None)
    return demand.astype(float), period_min * 60


# ---------------------------------------------------------------------------
# Real public-trace loaders (aggregate raw files -> demand series)
# ---------------------------------------------------------------------------
def load_alibaba(machine_usage_csv: str, resample_min: int = 1,
                 metric: str = "cpu_util", nrows: int = None):
    """Aggregate Alibaba cluster-trace-v2018 ``machine_usage.csv``.

    Raw columns (headerless): machine_id, time_stamp(s), cpu_util_percent,
    mem_util_percent, mem_gps, mkpi, net_in, net_out, disk_io_percent.
    We average fleet CPU demand into a per-interval series.  ``nrows`` caps how
    many rows are read (handy for a quick run on a large raw file).
    """
    cols = ["machine_id", "ts", "cpu_util", "mem_util", "mem_gps",
            "mkpi", "net_in", "net_out", "disk_io"]
    df = pd.read_csv(machine_usage_csv, header=None, names=cols,
                     usecols=["ts", metric], nrows=nrows)
    df = df.dropna()
    df["ts"] = pd.to_datetime(df["ts"], unit="s")
    s = (df.set_index("ts")[metric]
            .resample(f"{resample_min}min").mean().interpolate())
    demand = s.to_numpy() / 100.0 * 100.0           # keep in util-scaled units
    return demand.astype(float), resample_min * 60


def load_google_borg(instance_usage_csv: str, resample_min: int = 5,
                     nrows: int = None):
    """Aggregate Google 2019 Borg ``instance_usage`` export.

    Expects columns ``start_time`` (microseconds) and
    ``average_usage.cpus``; sums fleet CPU demand per interval.
    """
    df = pd.read_csv(instance_usage_csv,
                     usecols=["start_time", "average_usage.cpus"], nrows=nrows)
    df = df.dropna()
    df["ts"] = pd.to_datetime(df["start_time"], unit="us")
    s = (df.set_index("ts")["average_usage.cpus"]
            .resample(f"{resample_min}min").sum().interpolate())
    return s.to_numpy().astype(float), resample_min * 60


def load_azure_vm(vm_cpu_readings_csv: str, resample_min: int = 5,
                  nrows: int = None):
    """Aggregate Azure Public Dataset V2 ``vm_cpu_readings`` file.

    Columns: timestamp(s), vm_id, min_cpu, max_cpu, avg_cpu. Sums fleet
    average CPU demand per interval.
    """
    df = pd.read_csv(vm_cpu_readings_csv, header=None,
                     names=["ts", "vm_id", "min_cpu", "max_cpu", "avg_cpu"],
                     usecols=["ts", "avg_cpu"], nrows=nrows)
    df = df.dropna()
    df["ts"] = pd.to_datetime(df["ts"], unit="s")
    s = (df.set_index("ts")["avg_cpu"]
            .resample(f"{resample_min}min").sum().interpolate())
    return s.to_numpy().astype(float), resample_min * 60


def load_agg_series(csv_path: str, dt_s: int = 300, metric: str = "cpu"):
    """Load a pre-aggregated datacenter-wide utilization series.

    Handles the small, ML-ready, pre-aggregated real traces published on Zenodo
    (record 14564935, "DataCenter-Traces-Datasets"), which provide the
    datacenter-average utilization sampled every 300 s for:

    * Alibaba cluster-trace-v2018 -- ``machine_usage_days_1_to_8_grouped_300_seconds.csv``
      (column ``cpu_util_percent``),
    * Google 2019 Borg -- ``instance_usage_grouped_300_seconds_month.csv``,
    * Azure VMs -- ``vm_cpu_readings_month_aggregated_cpu_mem.csv``.

    Each row is one 300 s interval in time order (no explicit timestamp). We take
    the first CPU-related numeric column as the aggregate demand series, so the
    *same* simulator/forecaster pipeline runs on the raw public data.
    """
    df = pd.read_csv(csv_path)
    cpu_cols = [c for c in df.columns if "cpu" in str(c).lower()]
    if cpu_cols:
        col = cpu_cols[0]
    else:
        num = df.select_dtypes("number").columns
        if len(num) == 0:
            raise ValueError("no numeric column found in %s" % csv_path)
        col = num[0]
    s = pd.to_numeric(df[col], errors="coerce").to_numpy()
    s = s[np.isfinite(s)]
    s = np.clip(s, 1e-6, None)                       # drop sentinel/negative gaps
    return s.astype(float), dt_s


def trace_stats(demand: np.ndarray, dt_s: int) -> dict:
    """Summary statistics used to report calibration fidelity."""
    step = int(round(1440 / (dt_s / 60)))
    daily = demand[:len(demand) // step * step].reshape(-1, step)
    p2t = np.nanmean(np.nanmax(daily, axis=1) / np.nanmin(daily, axis=1))
    return {
        "n": int(len(demand)),
        "mean": float(np.mean(demand)),
        "cv": float(np.std(demand) / np.mean(demand)),
        "p99_over_p50": float(np.percentile(demand, 99) /
                              np.percentile(demand, 50)),
        "peak_to_trough": float(p2t),
    }
