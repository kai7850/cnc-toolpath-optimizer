"""
CNC 刀路优化 benchmark
======================

对三个标准算例分别跑「最近邻 / 2-opt / 遗传算法 / 模拟退火」，
并额外做一组「确定性 vs 随机算法」的多次运行稳定性对比。

四种算法都从各自的起点独立搜索，不做结果注入，这样对比才有意义。
输出对比表、收敛曲线、路径图、稳定性图与 metrics.json。

用法
----
    python benchmark.py                # 完整跑一遍
    python benchmark.py --quick        # 缩小迭代次数，快速自检
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from optimizer import (
    Problem, build_problems, route_length, is_valid_route,
    nearest_neighbour, two_opt, genetic_algorithm, simulated_annealing,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SEED = 20261201


def solve_all(p: Problem, quick: bool = False) -> Dict:
    """单个算例：四种算法独立求解 + 计时 + 合法性校验。"""
    D = p.D
    n = p.size
    ga_gen, sa_steps = (60, 4000) if quick else (300, 20000)

    out: Dict = {"name": p.name, "note": p.note, "n_holes": n - 1, "algorithms": {}}

    def record(key: str, label: str, order: List[int], t: float, hist=None) -> None:
        assert is_valid_route(order, n), f"{key} 返回了非法路径"
        item = {
            "label": label,
            "length": round(route_length(order, D), 4),
            "seconds": round(t, 4),
            "route": order,
        }
        if hist is not None:
            item["history_len"] = len(hist)
        out["algorithms"][key] = item

    t = time.perf_counter()
    nn = nearest_neighbour(D)
    record("nearest_neighbour", "Nearest neighbour (baseline)", nn,
           time.perf_counter() - t)
    base = out["algorithms"]["nearest_neighbour"]["length"]

    t = time.perf_counter()
    opt = two_opt(D, nn)
    record("two_opt", "2-opt local search", opt, time.perf_counter() - t)

    t = time.perf_counter()
    ga, ga_hist = genetic_algorithm(D, np.random.default_rng(SEED),
                                    generations=ga_gen)
    record("genetic_algorithm", "Genetic algorithm (OX)", ga,
           time.perf_counter() - t, ga_hist)

    t = time.perf_counter()
    sa, sa_hist = simulated_annealing(D, np.random.default_rng(SEED + 1),
                                      steps=sa_steps)
    record("simulated_annealing", "Simulated annealing", sa,
           time.perf_counter() - t, sa_hist)

    for item in out["algorithms"].values():
        item["improvement_pct_vs_nn"] = round(
            100.0 * (base - item["length"]) / base, 3) if base else 0.0

    winner = min(out["algorithms"].values(), key=lambda a: a["length"])
    out["_best_route"] = winner["route"]
    out["_best_label"] = winner["label"]
    out["_ga_hist"] = ga_hist
    out["_sa_hist"] = sa_hist
    return out


def stability_experiment(p: Problem, quick: bool = False) -> Dict:
    """
    同一算例重复运行：2-opt 多随机起点 vs 模拟退火多随机种子。
    用来说明「确定性算法零波动、随机算法需要多次取最好」。
    """
    D = p.D
    n = p.size
    repeats = 3 if quick else 6
    steps = 3000 if quick else 12000
    rng = np.random.default_rng(SEED + 99)

    two_opt_lengths, sa_lengths = [], []
    for r in range(repeats):
        start = [0] + rng.permutation(np.arange(1, n)).tolist()
        two_opt_lengths.append(route_length(two_opt(D, start), D))
        sa, _ = simulated_annealing(D, np.random.default_rng(SEED + 200 + r),
                                    steps=steps)
        sa_lengths.append(route_length(sa, D))

    def stat(x):
        a = np.asarray(x, dtype=float)
        return {"runs": len(a), "best": round(float(a.min()), 4),
                "worst": round(float(a.max()), 4),
                "mean": round(float(a.mean()), 4),
                "std": round(float(a.std(ddof=0)), 4)}

    return {
        "problem": p.name,
        "repeats": repeats,
        "two_opt_multistart": stat(two_opt_lengths),
        "simulated_annealing": stat(sa_lengths),
        "_two_opt_values": [round(v, 4) for v in two_opt_lengths],
        "_sa_values": [round(v, 4) for v in sa_lengths],
    }


def plot_routes(results: List[Dict], problems: List[Problem], path: str) -> None:
    """每个算例一张子图：画出四种算法里最短的那条访问顺序。"""
    fig, axes = plt.subplots(1, len(results), figsize=(5.2 * len(results), 4.6))
    if len(results) == 1:
        axes = [axes]
    for ax, res, p in zip(axes, results, problems):
        pts = p.points
        order = res["_best_route"] + [res["_best_route"][0]]
        xy = pts[order]
        ax.plot(xy[:, 0], xy[:, 1], "-", color="#c0392b", lw=1.5, alpha=0.85)
        ax.scatter(pts[1:, 0], pts[1:, 1], s=28, c="#2c3e50", zorder=3, label="holes")
        ax.scatter([pts[0, 0]], [pts[0, 1]], s=110, marker="s", c="#e67e22",
                   zorder=4, label="home")
        best = min(v["length"] for v in res["algorithms"].values())
        ax.set_title("%s  (%d holes)\nbest = %.2f mm" % (res["name"], res["n_holes"], best),
                     fontsize=10)
        ax.set_xlabel("X / mm")
        ax.set_ylabel("Y / mm")
        ax.grid(alpha=0.25)
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=8, loc="upper right")
    fig.suptitle("CNC rapid-move route after optimisation", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_convergence(results: List[Dict], path: str) -> None:
    """取规模最大的算例，画 GA 与 SA 从随机起点出发的收敛过程。"""
    target = max(results, key=lambda r: r["n_holes"])
    ga = target["_ga_hist"]
    sa = target["_sa_hist"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(range(len(ga)), ga, lw=1.8, color="#2980b9", label="Genetic algorithm (per generation)")
    ax.plot(np.linspace(0, len(ga) - 1, len(sa)), sa, lw=1.8, color="#8e44ad",
            label="Simulated annealing (sampled)")
    ax.axhline(target["algorithms"]["two_opt"]["length"], ls="--",
               color="#27ae60", lw=1.3, label="2-opt (deterministic)")
    ax.axhline(target["algorithms"]["nearest_neighbour"]["length"], ls=":",
               color="#7f8c8d", lw=1.2, label="Nearest neighbour baseline")
    ax.set_title("Convergence on %s (%d holes)" % (target["name"], target["n_holes"]))
    ax.set_xlabel("progress (normalised)")
    ax.set_ylabel("route length / mm")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_stability(stab: Dict, path: str) -> None:
    """多次运行的结果分布：均值柱 + 极值误差棒 + 散点。"""
    groups = ["2-opt\n(multi-start)", "Simulated\nannealing"]
    keys = ["two_opt_multistart", "simulated_annealing"]
    vals = ["_two_opt_values", "_sa_values"]
    means = [stab[k]["mean"] for k in keys]
    lo = [means[i] - stab[keys[i]]["best"] for i in range(2)]
    hi = [stab[keys[i]]["worst"] - means[i] for i in range(2)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    x = np.arange(2)
    bars = ax.bar(x, means, width=0.5, color=["#27ae60", "#8e44ad"], alpha=0.75)
    ax.errorbar(x, means, yerr=[lo, hi], fmt="none", ecolor="#2c3e50",
                capsize=6, elinewidth=1.3)
    for i, v in enumerate(vals):
        ax.scatter(np.full(len(stab[v]), i + np.random.default_rng(i).uniform(-0.12, 0.12, len(stab[v]))),
                   stab[v], s=26, c="#2c3e50", zorder=4, alpha=0.8)
    for i, b in enumerate(bars):
        ax.text(b.get_x() + b.get_width() / 2, stab[keys[i]]["worst"] + 3,
                "std=%.2f" % stab[keys[i]]["std"], ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9)
    ax.set_ylabel("route length / mm")
    ax.set_title("Repeatability: %d runs on %s" % (stab["repeats"], stab["problem"]))
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(min(m - l - 12 for m, l in zip(means, lo)),
                max(m + h + 16 for m, h in zip(means, hi)))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="CNC 刀路优化 benchmark")
    ap.add_argument("--quick", action="store_true", help="缩小迭代次数快速自检")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    problems = build_problems()
    results = [solve_all(p, quick=args.quick) for p in problems]

    print("=" * 82)
    print("CNC 刀路空行程优化对比（闭合回路，含回到换刀点；四种算法各自独立起点）")
    print("=" * 82)
    for res in results:
        print("\n算例 %s —— %s，%d 个孔位" % (res["name"], res["note"], res["n_holes"]))
        print("  %-30s %12s %10s %12s" % ("算法", "路径长 / mm", "耗时 / s", "较 NN 改进"))
        for key in ("nearest_neighbour", "two_opt", "genetic_algorithm", "simulated_annealing"):
            a = res["algorithms"][key]
            print("  %-30s %12.2f %10.3f %11.2f%%" %
                  (a["label"], a["length"], a["seconds"], a["improvement_pct_vs_nn"]))
        print("  本例最短：%s" % res["_best_label"])

    stab = stability_experiment(problems[-1], quick=args.quick)
    print("\n多次运行稳定性（%s，%d 次）：" % (stab["problem"], stab["repeats"]))
    for label, key in (("2-opt 多起点", "two_opt_multistart"), ("模拟退火", "simulated_annealing")):
        s = stab[key]
        print("  %-14s 最好 %.2f / 最差 %.2f / 均值 %.2f / 标准差 %.2f" %
              (label, s["best"], s["worst"], s["mean"], s["std"]))
    print()

    clean = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
    stab_clean = {k: v for k, v in stab.items() if not k.startswith("_")}
    payload = {
        "description": "CNC 刀路空行程优化：四种算法在三个可复现算例上的对比与稳定性实验",
        "seed": SEED,
        "quick_mode": bool(args.quick),
        "route_model": "closed tour: home -> all holes -> home, euclidean rapid distance",
        "note": "各算法独立起点，未向 GA / SA 注入 2-opt 解",
        "problems": clean,
        "stability": stab_clean,
    }
    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    plot_routes(results, problems, os.path.join(RESULTS, "fig_routes.png"))
    plot_convergence(results, os.path.join(RESULTS, "fig_convergence.png"))
    plot_stability(stab, os.path.join(RESULTS, "fig_stability.png"))
    print("结果已写入 results/ : metrics.json, fig_routes.png, "
          "fig_convergence.png, fig_stability.png")


if __name__ == "__main__":
    main()
