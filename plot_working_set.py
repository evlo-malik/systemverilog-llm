"""Plot the measured RTL cache working set. Requires Matplotlib; never loads MLX."""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
STYLES = {
    "dense": ("Dense", "#375E83", "o"),
    "rotated3": ("Rotated 3-bit", "#B64C2F", "D"),
}


def observations(report):
    order = [r["case"] for r in report["trace"]["requests"]]
    totals = {}
    for item in report["conditions"]:
        key = (item["codec"], item["budget_mib"])
        samples = item["samples"]
        if key in totals or [s["case"] for s in samples] != order:
            raise ValueError("Need one complete sweep of the same request trace per condition")
        times = [s["ttft_s"] for s in samples]
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("Every request must have a positive measured first-token time")
        total, hits = sum(times), sum(s["reused_tokens"] > 0 for s in samples)
        if hits != item["summary"]["hits"] or not math.isclose(total, item["summary"]["total_ttft_s"]):
            raise ValueError("Timing or hit-count summary does not match its samples")
        totals[key] = (total, hits)
    cold, cold_hits = totals.pop(("dense", 0))
    budgets = sorted({budget for _, budget in totals})
    if cold_hits or not budgets or set(totals) != {(name, b) for b in budgets for name in STYLES}:
        raise ValueError("Need one cold control and matching positive budgets for both codecs")
    return budgets, totals, cold


def plot(sweep, prefix, destination):
    if sweep["model_weights_sha256"] != prefix["model_sha256"]:
        raise ValueError("The two reports must refer to the same base weights")
    budgets, totals, cold = observations(sweep)
    requests = len(sweep["trace"]["requests"])
    sessions = len(sweep["trace"]["sessions"])
    max_hits = requests - sessions

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10})
    fig, (times, hits) = plt.subplots(1, 2, figsize=(9.5, 5.25))
    fig.subplots_adjust(left=0.085, right=0.975, top=0.71, bottom=0.27, wspace=0.32)
    fig.text(0.085, 0.945, "Prefix caching across RTL design sessions", fontsize=18, fontweight="bold")
    fig.text(0.085, 0.885, f"{sweep['device']}   ·   {requests} interleaved requests   ·   {sessions} sessions"
             f"   ·   {sweep['max_new_tokens']}-token output limit", color="#46515C")

    for ax in (times, hits):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#88949D")
        ax.tick_params(axis="both", length=3, color="#88949D")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E4E8EB", linewidth=0.8)
        ax.set_xticks(range(len(budgets)), [str(b) for b in budgets])
        ax.set_xlim(-0.34, len(budgets) - 0.66)
        ax.set_xlabel("Retained KV budget (MiB)")
    handles = []
    for index, (name, (label, color, marker)) in enumerate(STYLES.items()):
        # Offset markers slightly so coincident integer hit counts stay visible.
        xp = [i + (index - 0.5) * 0.085 for i in range(len(budgets))]
        style = dict(color=color, marker=marker, linewidth=2, markersize=6, label=label)
        line, = times.plot(xp, [totals[(name, b)][0] for b in budgets], **style)
        hits.plot(xp, [totals[(name, b)][1] for b in budgets], **style)
        handles.append(line)
    ref = "#535D65"
    times.axhline(cold, color=ref, linestyle="--", linewidth=1.25, zorder=1)
    handles.append(Line2D([], [], color=ref, linestyle="--", label=f"Uncached trace ({cold:.1f} s)"))
    fig.legend(handles=handles, ncols=3, frameon=False, loc="center left",
               bbox_to_anchor=(0.075, 0.805), handlelength=2.8, columnspacing=2)
    times.set_title("First-token time summed over requests", loc="left", fontsize=11, fontweight="bold", pad=11)
    times.set_ylabel("Seconds")
    times.set_ylim(0, max([cold] + [pair[0] for pair in totals.values()]) * 1.14)
    hits.set_title("Requests served from a retained prefix", loc="left", fontsize=11, fontweight="bold", pad=11)
    hits.set_ylabel("Cache hits")
    hits.set_ylim(-0.4, requests)
    hits.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    hits.axhline(max_hits, color="#98A1A7", linestyle=":", linewidth=1, zorder=1)
    hits.text(0.04, max_hits + 0.4, f"{max_hits} repeat visits", transform=hits.get_yaxis_transform(),
              fontsize=9, color="#58636C")

    def storage_mib(name):
        row = prefix["summary"][name]
        return (row["packed_prefix_bytes"] + row["codec_table_bytes"]) / 2**20

    fig.text(0.085, 0.138,
             "One replay per configuration, starting empty. Timings include tokenization, admission, eviction and prefix restoration.",
             fontsize=9, color="#46515C")
    fig.text(0.085, 0.080,
             f"Separate {prefix['prefix_tokens']}-token prefix test · retained storage was {storage_mib('dense'):.1f} MiB"
             f" dense and {storage_mib('rotated3'):.1f} MiB rotated 3-bit.", fontsize=9, color="#46515C")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=200, bbox_inches="tight", pad_inches=0.18, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=ROOT / "results/working-set.json")
    parser.add_argument("--prefix", type=Path, default=ROOT / "results/prefix.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results/working-set.png")
    args = parser.parse_args()
    plot(json.loads(args.sweep.read_text()), json.loads(args.prefix.read_text()), args.out)
