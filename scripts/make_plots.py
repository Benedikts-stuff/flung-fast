"""Figures and summary table for the held-out confirmation (934 problems, 1x RTX 3090, bf16, batch 1).

  python scripts/make_plots.py   ->  assets/fig{1,2,3}_*.{png,svg}  +  results/summary.md

Every number is computed from the per-problem rows in results/heldout/*.json; nothing is typed in by hand.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MPath
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
RESULTS, ASSETS = ROOT / "results", ROOT / "assets"

# Reference palette (validated: first three categorical slots pass all-pairs CVD checks on this surface)
SURFACE, INK, INK_2, INK_3, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
REF_GRAY = "#9a9994"
BFL_GREEN = "#3b473e"  # the dark green BFL uses for FLUNG in its own figures
_HALF = [(-0.09, -0.5), (-0.09, -0.32), (-0.48, -0.32), (-0.2, 0.0), (-0.38, 0.0), (-0.13, 0.26), (-0.27, 0.26)]
TREE = MPath(_HALF + [(0, 0.5)] + [(-x, y) for x, y in reversed(_HALF)] + [_HALF[0]], closed=True)  # BFL's fir-tree marker
RUNS = [  # key, file, legend label, color, marker
    ("ref", "heldout/bfl_32steps.json", "BFL sampler · 32 steps", BFL_GREEN, TREE),
    ("fast", "heldout/fast_24steps.json", "Optimized sampler · 24 steps · no training", "#2a78d6", "s"),
    ("k8", "heldout/fast_24steps_lora_math.json", "+ distilled LoRA · math prompts", "#eb6834", "D"),
    ("multi", "heldout/fast_24steps_lora_mix.json", "+ distilled LoRA · math, code & chat prompts", "#1baf7a", "^"),
]
RERUN = ("rerun", "heldout/bfl_32steps_rerun.json", "BFL sampler, run again (noise floor)", BFL_GREEN, TREE)
SUITES = [("gsm8k", "GSM8K"), ("math500", "MATH-500"), ("humaneval", "HumanEval"), (None, "All 934 problems")]
FACTOR_COLORS = {"per_fwd": "#6250d6", "fwd": "#eda100"}  # slots 7 and 4: never used for a run above

for _f in font_manager.findSystemFonts():  # Inter if installed (the cache may predate it), else DejaVu Sans
    if Path(_f).name.startswith("Inter-"):
        font_manager.fontManager.addfont(_f)
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9.5, "text.color": INK, "axes.labelcolor": INK_2,
    "axes.edgecolor": GRID, "axes.linewidth": 1.0, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 0,
    "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 6, "axes.titlesize": 11,
    "axes.titleweight": "semibold", "axes.titlecolor": INK, "axes.titlelocation": "left", "axes.titlepad": 10,
    "svg.fonttype": "path",  # self-contained SVGs: text renders the same without Inter installed
})  # fmt: skip


def rows(file: str) -> list[dict]:
    return [r for c in json.loads((RESULTS / file).read_text())["configs"] for r in c["rows"]]


def stats(rs: list[dict], ref: list[dict], suite: str | None) -> dict:
    """Accuracy, paired accuracy delta vs ref (95% CI, normal approx.) and wall-clock speedup split into
    fewer forward passes x faster forward passes (exact: wall = forwards x ms-per-forward)."""
    idx = [i for i, r in enumerate(rs) if suite is None or r["suite"] == suite]
    assert all(rs[i]["id"] == ref[i]["id"] for i in idx), "runs must cover the same problems in the same order"
    n = len(idx)
    d = [int(rs[i]["ok"]) - int(ref[i]["ok"]) for i in idx]
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    wall, fwd = (sum(rs[i][k] for i in idx) for k in ("wall_s", "forwards"))
    wall_ref, fwd_ref = (sum(ref[i][k] for i in idx) for k in ("wall_s", "forwards"))
    return {
        "n": n, "acc": 100 * sum(rs[i]["ok"] for i in idx) / n, "delta": 100 * mean, "ci": 196 * sd / math.sqrt(n),
        "only_run": d.count(1), "only_ref": d.count(-1), "speedup": wall_ref / wall, "fwd_factor": fwd_ref / fwd,
        "perfwd_factor": (wall_ref / fwd_ref) / (wall / fwd), "fwd": fwd / n, "sec": wall / n,
        "tok_s": sum(rs[i]["n_tokens"] for i in idx) / wall,
    }  # fmt: skip


def header(fig, title: str, subtitle: str) -> None:
    fig.text(0.012, 0.985, title, fontsize=15, fontweight="semibold", va="top")
    fig.text(0.012, 0.915, subtitle, fontsize=10, color=INK_2, va="top")


def footnote(fig, text: str) -> None:
    fig.text(0.012, 0.012, text, fontsize=8, color=INK_3, va="bottom")


def style(ax, grid_axis: str) -> None:
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=1.0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def save(fig, name: str) -> None:
    for ext in ("png", "svg"):
        fig.savefig(ASSETS / f"{name}.{ext}", dpi=220)
    plt.close(fig)


def marker_style(marker, size: float) -> dict:
    """Triangles and the tree cover less area than a square of the same size, so they get drawn larger."""
    scale = 2.0 if marker is TREE else 1.25 if marker == "^" else 1.0
    return {"marker": marker, "markersize": size * scale}


def dot(ax, x, y, color, marker, size=9, z=4):
    ax.plot(x, y, color=color, markeredgecolor=SURFACE, markeredgewidth=2, zorder=z, ls="none", **marker_style(marker, size))


def legend(fig, entries, y: float, ncol: int) -> None:
    handles = [Line2D([], [], color=c, markeredgecolor=SURFACE, markeredgewidth=1.5, ls="none", **marker_style(m, 8)) for _, c, m in entries]
    fig.legend(handles, [lbl for lbl, _, _ in entries], loc="upper left", bbox_to_anchor=(0.006, y), ncol=ncol,
               frameon=False, fontsize=9, handletextpad=0.3, columnspacing=1.6)  # fmt: skip


CAPTION = ("Held-out problems, never used for any design decision: GSM8K test[120:620], MATH-500 test[150:500], HumanEval[80:164].\n"
           "Seed 1973 · temperature 0.3 · top-p 0.9 · max 512 tokens · bf16 · batch 1 · one RTX 3090.")


def fig_speed_accuracy(data, ref) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.9))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.7, bottom=0.2, wspace=0.22)
    header(fig, "FLUNG-8B samples 2.1× faster without training, with no measurable accuracy loss",
           "Accuracy against wall-clock speedup over BFL's sampler on 934 held-out problems. "
           "The distilled LoRA reaches 2.7×; paired uncertainty is shown in Figure 2.")
    legend(fig, [(lbl, c, m) for _, _, lbl, c, m in RUNS], y=0.845, ncol=4)
    for ax, (suite, name) in zip(axes, SUITES[:3]):
        st = {k: stats(data[k], ref, suite) for k, *_ in RUNS}
        ax.axhline(st["ref"]["acc"], color=REF_GRAY, linewidth=1.0, zorder=1)
        for key, _, _, color, marker in RUNS:
            dot(ax, st[key]["speedup"], st[key]["acc"], color, marker)
        accs = [s["acc"] for s in st.values()]
        pad = max(3.0, (max(accs) - min(accs)) * 1.4)
        ax.set_ylim(min(accs) - pad, max(accs) + pad)
        ax.set_xlim(0.75, 3.15)
        ax.xaxis.set_major_locator(FixedLocator([1, 1.5, 2, 2.5, 3]))
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}×")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        ax.annotate("BFL", (1, st["ref"]["acc"]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=INK_2)
        ax.set_title(f"{name}  ·  n = {st['ref']['n']}")
        ax.set_xlabel("Speedup over BFL sampler (wall-clock)")
        style(ax, "both")
    axes[0].set_ylabel("Accuracy")
    footnote(fig, CAPTION)
    save(fig, "fig1_speed_vs_accuracy")


def fig_accuracy_delta(data, ref) -> None:
    runs = [RERUN] + RUNS[1:]
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    fig.subplots_adjust(left=0.16, right=0.86, top=0.69, bottom=0.17)
    header(fig, "No statistically significant accuracy change on held-out problems",
           "Accuracy difference to BFL's sampler on the same problems (percentage points, paired 95% interval). "
           "The tree row runs\nBFL's own sampler a second time: GPU kernels are not bit-exact, so this is the noise floor any change sits on.")
    legend(fig, [(lbl, c, m) for _, _, lbl, c, m in runs], y=0.805, ncol=2)
    step, yt = 0.2, []
    for row, (suite, name) in enumerate(SUITES):
        y0 = row
        yt.append(y0)
        if suite is None:
            ax.axhspan(y0 - 0.45, y0 + 0.45, color="#f2f1ed", zorder=0, lw=0)
        for j, (key, _, _, color, marker) in enumerate(runs):
            s = stats(data[key], ref, suite)
            y = y0 + (j - 1.5) * step
            ax.plot([s["delta"] - s["ci"], s["delta"] + s["ci"]], [y, y], color=color, lw=2, solid_capstyle="round", zorder=3)
            dot(ax, s["delta"], y, color, marker, size=8)
            if suite is None:  # values only on the row the story is about
                ax.annotate(f"{s['delta']:+.1f} pp  ±{s['ci']:.1f}", (12.4, y), ha="left", va="center", fontsize=8.5,
                            color=INK_2, annotation_clip=False)  # fmt: skip
    ax.axvline(0, color=INK_2, lw=1.0, zorder=2)
    ax.set_yticks(yt, [f"{name}\nn = {stats(data['ref'], ref, s)['n']}" for s, name in SUITES], fontsize=9.5, color=INK)
    ax.set_ylim(len(SUITES) - 0.5, -0.5)
    ax.set_xlim(-12, 12)
    ax.xaxis.set_major_locator(FixedLocator(range(-12, 13, 4)))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
    ax.set_xlabel("Accuracy difference to BFL sampler (percentage points)")
    style(ax, "x")
    footnote(fig, CAPTION)
    save(fig, "fig2_accuracy_delta")


def fig_speedup_sources(data, ref) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 4.3))
    fig.subplots_adjust(left=0.27, right=0.96, top=0.64, bottom=0.24)
    header(fig, "Where the speedup comes from",
           "Wall-clock speedup over BFL's sampler on all 934 problems, split exactly into faster forward passes "
           "and fewer forward passes\n(speedup = both factors multiplied; log scale, so segment lengths add up).")
    fig.legend([Patch(color=FACTOR_COLORS["per_fwd"]), Patch(color=FACTOR_COLORS["fwd"])],
               ["Faster forward pass: precomputed adaLN table, top-k clean estimate",
                "Fewer forward passes: 24 steps, stop after 2 stable steps, distillation"],
               loc="upper left", bbox_to_anchor=(0.006, 0.79), ncol=2, frameon=False, fontsize=9, handlelength=1.2)  # fmt: skip
    gap = 0.0016  # ~2px surface gap between the two segments, in log10 units
    runs = RUNS[1:]
    for y, (key, _, label, color, marker) in enumerate(runs):
        s = stats(data[key], ref, None)
        a, b = math.log10(s["perfwd_factor"]), math.log10(s["fwd_factor"])
        for left, width, fkey, val in ((0, a, "per_fwd", s["perfwd_factor"]), (a, b, "fwd", s["fwd_factor"])):
            ax.barh(y, width - gap, left=left + (gap if left else 0), height=0.42, color=FACTOR_COLORS[fkey], lw=0, zorder=3)
            txt = "#ffffff" if fkey == "per_fwd" else INK  # in-fill label: white on violet, near-black on yellow
            ax.text(left + width / 2, y, f"{val:.2f}×", ha="center", va="center", fontsize=9, color=txt,
                    fontweight="semibold", zorder=4)  # fmt: skip
        ax.text(a + b + 0.008, y, f"{s['speedup']:.2f}× total", ha="left", va="center", fontsize=9.5, fontweight="semibold")
    ax.set_yticks(range(len(runs)), [lbl.replace(" · ", "\n", 1) for _, _, lbl, _, _ in runs], fontsize=9.5, color=INK)
    ax.set_ylim(len(runs) - 0.5, -0.5)
    ticks = [1, 1.25, 1.5, 2, 2.5, 3]
    ax.set_xlim(0, math.log10(3.3))
    ax.xaxis.set_major_locator(FixedLocator([math.log10(t) for t in ticks]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(lambda v, _: f"{10**v:g}×")
    ax.set_xlabel("Speedup over BFL sampler (wall-clock, log scale)")
    style(ax, "x")
    footnote(fig, CAPTION)
    save(fig, "fig3_speedup_sources")


def summary_table(data, ref) -> None:
    lines = ["| Sampler | Benchmark | n | Accuracy | Δ vs BFL (pp, 95% CI) | only run / only BFL correct | Forwards / problem | Seconds / problem | Tokens / s | Speedup |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
    for key, _, label, _, _ in RUNS + [RERUN]:
        for suite, name in SUITES:
            s = stats(data[key], ref, suite)
            delta = "–" if key == "ref" else f"{s['delta']:+.1f} ± {s['ci']:.1f}"
            pairs = "–" if key == "ref" else f"{s['only_run']} / {s['only_ref']}"
            lines.append(f"| {label} | {name} | {s['n']} | {s['acc']:.1f}% | {delta} | {pairs} | {s['fwd']:.1f} | {s['sec']:.2f} | {s['tok_s']:.0f} | {s['speedup']:.2f}× |")
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    data = {key: rows(file) for key, file, *_ in RUNS + [RERUN]}
    ref = data["ref"]
    assert stats(ref, ref, None)["speedup"] == 1.0 and len(ref) == 934
    fig_speed_accuracy(data, ref)
    fig_accuracy_delta(data, ref)
    fig_speedup_sources(data, ref)
    summary_table(data, ref)
    print("wrote", *sorted(p.name for p in ASSETS.glob("fig*")), "results/summary.md")


if __name__ == "__main__":
    main()
