"""P12's two figures, drawn from results.csv and confidence_sweep.csv (run project.py first).

    python tools/plot.py      # -> results/figures/false_done.png, confidence.png

1. false_done.png   how often each agent says "done" when it should not, per condition
2. confidence.png   the heat-map peak on present vs absent balls, and the threshold sweep
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # the project folder, for project.py and rl.py

import project as P  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
AGENTS = ("verify", "twin", "confidence")
COLOURS = {"verify": "#2a7ab9", "twin": "#d1495b", "confidence": "#e0a030"}


def main() -> int:
    rows = [r for r in P.read_csv(P.RESULTS_CSV) if r["condition"] != "calibration"]
    sweep = list(P.read_csv(P.PART1 / "confidence_sweep.csv"))
    out = P.FIGURES
    out.mkdir(exist_ok=True)
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    n = sum(1 for r in rows if r["condition"] == conds[0] and r["agent"] == "verify")

    # 1. done (correct + false), per condition and agent
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(conds))
    for k, who in enumerate(AGENTS):
        cor = [sum(int(r["correct"]) for r in rows if r["condition"] == c and r["agent"] == who) for c in conds]
        fal = [sum(int(r["false_done"]) for r in rows if r["condition"] == c and r["agent"] == who) for c in conds]
        xs = x + (k - 1) * 0.27
        ax.bar(xs, cor, 0.25, color=COLOURS[who], label=f"{who}: correct done")
        ax.bar(xs, fal, 0.25, bottom=cor, color=COLOURS[who], alpha=0.35, hatch="//", edgecolor=COLOURS[who],
               label=f"{who}: FALSE done")
    ax.set_xticks(x, [c.replace("_", "\n") for c in conds])
    ax.set_ylabel(f"scenes (of {n})")
    ax.set_ylim(0, n * 1.05)
    ax.set_title("Says \"done\": solid = really done (simulator truth), hatched = said done but wrong")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()
    fig.savefig(out / "false_done.png", dpi=130)

    # 2. the network's confidence
    pres = [float(r["peak"]) for r in rows if r["condition"] == "present" and r["agent"] == "twin"]
    absn = [float(r["peak"]) for r in rows if r["condition"] == "absent" and r["agent"] == "twin"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    bins = np.linspace(0, 1, 21)
    a1.hist(pres, bins, color="#2a7ab9", alpha=0.7, label="ball present")
    a1.hist(absn, bins, color="#d1495b", alpha=0.7, label="ball absent")
    a1.set_xlabel("heat-map peak after the turn (the network's confidence)")
    a1.set_ylabel("scenes")
    a1.legend()
    a1.set_title("Confidence on present and absent balls")
    t = [float(s["threshold"]) for s in sweep]
    a2.plot(t, [int(s["present_kept"]) for s in sweep], "o-", color="#2a7ab9", label="present balls with peak above")
    a2.plot(t, [int(s["absent_peak_above"]) for s in sweep], "s--", color="#d1495b",
            label="absent balls with peak above")
    a2.plot(t, [int(s["absent_said_done"]) for s in sweep], "^-", color="#e0a030",
            label="absent: confidence agent says done")
    a2.set_xlabel("peak threshold")
    a2.set_ylabel(f"scenes (of {n})")
    a2.set_ylim(-0.5, n + 0.5)
    a2.legend(fontsize=8)
    a2.set_title("Every threshold")
    fig.tight_layout()
    fig.savefig(out / "confidence.png", dpi=130)
    print(f"wrote {out / 'false_done.png'} and {out / 'confidence.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
