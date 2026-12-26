#!/usr/bin/env python3
"""Render the paper figures from the experiment outputs in ``--results``.

Figures are written as vector PDF (for LaTeX) and PNG (for the DOCX build).
Colours use the colour-blind-safe Okabe-Ito palette and every series also
differs in marker and line style so the figures remain legible in grayscale
print.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito colour-blind-safe palette
C = {"reactive": "#D55E00", "static": "#CC79A7",
     "predictive": "#0072B2", "hybrid": "#009E73"}
MK = {"reactive": "o", "static": "D", "predictive": "s", "hybrid": "^"}
LS = {"reactive": "--", "static": ":", "predictive": "-", "hybrid": "-."}
LABEL = {"reactive": "Reactive HPA", "static": "P50 + fixed margin",
         "predictive": "Predictive (ours)", "hybrid": "Hybrid (ours)"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, path):
    fig.savefig(path + ".pdf")
    fig.savefig(path + ".png", dpi=200)
    plt.close(fig)
    print("wrote", path + ".pdf")


def fig_pareto(results, figs, name="fig_pareto", xmax=12.0):
    agg = pd.read_csv(os.path.join(results, "aggregate.csv"))
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    ax.axvspan(0, 0.02, color="#000000", alpha=0.04, zorder=0)
    for pol in ["reactive", "static", "predictive", "hybrid"]:
        sub = agg[agg.policy == pol].sort_values("over_mean")
        if len(sub) == 0:
            continue
        x = sub["slo_mean"].to_numpy() * 100
        y = sub["over_mean"].to_numpy() * 100
        xe = sub["slo_std"].to_numpy() * 100
        ax.plot(x, y, LS[pol], color=C[pol], marker=MK[pol], ms=4, lw=1.4,
                label=LABEL[pol], zorder=3, markerfacecolor="white",
                markeredgecolor=C[pol], markeredgewidth=1.1)
        ax.errorbar(x, y, xerr=xe, fmt="none", ecolor=C[pol], elinewidth=0.6,
                    alpha=0.5, capsize=1.5, zorder=2)
    ax.set_xlabel("SLO-violation rate (%)")
    ax.set_ylabel("Over-provisioning (% of mean load)")
    ax.set_xlim(-0.3, xmax)
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.annotate("SLO-sensitive\nregion", xy=(0.9, 5), fontsize=7,
                color="#444444", ha="center")
    ax.legend(frameon=False, loc="upper right")
    save(fig, os.path.join(figs, name))


def fig_forecast(results, figs):
    b = np.load(os.path.join(results, "fig_bundle.npz"))
    demand, q50, q90 = b["demand"], b["q50"], b["q90"]
    # show up to ~30 h, clamped to the available evaluation window
    n_eval = len(demand)
    start = min(60 * 6, max(0, n_eval // 5))
    w = min(int(60 * 30), n_eval - start)
    sl = slice(start, start + w)
    t = np.arange(w) / 60.0
    fig, ax = plt.subplots(figsize=(7.0, 2.3))
    ax.fill_between(t, q50[sl], q90[sl], color=C["predictive"], alpha=0.18,
                    lw=0, label="forecast P50--P90 band")
    ax.plot(t, demand[sl], color="#222222", lw=1.0, label="actual load")
    ax.plot(t, q50[sl], color=C["predictive"], lw=1.1, ls="-",
            label="forecast P50")
    ax.set_xlabel("time (hours into evaluation window)")
    ax.set_ylabel("aggregate load\n(capacity units)")
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.legend(frameon=False, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, 1.22))
    save(fig, os.path.join(figs, "fig_forecast"))


def fig_timeseries(results, figs):
    b = np.load(os.path.join(results, "fig_bundle.npz"))
    demand = b["demand"]
    cap = float(b["cap_per_replica"][0])
    react = b["traj_reactive"] * cap
    hyb = b["traj_hybrid"] * cap
    # find a sharp ramp (scheduled peak) to zoom into
    grad = np.convolve(np.diff(demand, prepend=demand[0]),
                       np.ones(10) / 10, mode="same")
    c = int(np.argmax(grad[300:]) + 300)
    sl = slice(max(0, c - 60), min(len(demand), c + 150))
    t = np.arange(sl.stop - sl.start)
    fig, ax = plt.subplots(figsize=(3.45, 2.7))
    d = demand[sl]
    ax.plot(t, d, color="#222222", lw=1.2, label="load (demand)", zorder=4)
    ax.plot(t, react[sl], LS["reactive"], color=C["reactive"], lw=1.3,
            label="Reactive capacity", zorder=3)
    ax.plot(t, hyb[sl], LS["hybrid"], color=C["hybrid"], lw=1.3,
            label="Hybrid capacity", zorder=3)
    deficit = np.maximum(0, d - react[sl])
    ax.fill_between(t, react[sl], d, where=(d > react[sl]),
                    color=C["reactive"], alpha=0.18, lw=0,
                    label="reactive SLO deficit")
    ax.set_xlabel("time (minutes, around a scheduled peak)")
    ax.set_ylabel("load / capacity (units)")
    ax.grid(True, lw=0.3, alpha=0.5)
    ax.legend(frameon=False, loc="upper center", fontsize=6.6, ncol=2,
              bbox_to_anchor=(0.5, 1.30), handlelength=1.6, columnspacing=1.1)
    save(fig, os.path.join(figs, "fig_timeseries"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--bursty", default="../results_bursty")
    ap.add_argument("--figs", default="../figs")
    args = ap.parse_args()
    os.makedirs(args.figs, exist_ok=True)
    fig_pareto(args.results, args.figs)
    fig_forecast(args.results, args.figs)
    fig_timeseries(args.results, args.figs)
    if os.path.exists(os.path.join(args.bursty, "aggregate.csv")):
        fig_pareto(args.bursty, args.figs, name="fig_pareto_bursty", xmax=12.0)
    print("done")


if __name__ == "__main__":
    main()
