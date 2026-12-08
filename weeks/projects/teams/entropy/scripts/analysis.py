"""P12's statistics: how sure are the counts, is the network's confidence a probability, and what does theory say.

    python scripts/analysis.py  # no simulation, about 5 s -> results/statistics/, results/figures/calibration.png,
                                #                                figures/risk_coverage.png

1. EXACT 95 % INTERVALS (Clopper-Pearson) on the headline counts of the fresh scenes, and Fisher's exact test
   for the differences that matter: "0 of 100" is not "never", it is "at most 3.6 %, with 95 % confidence".
2. CALIBRATION. Is HeatNet's peak a probability of being right? A reliability table and the expected
   calibration error (ECE), against a logistic model fitted on the TRAINING scenes from what the robot senses.
3. CHOW'S RULE (Chow, 1970, the optimal reject rule). With a calibrated p = P(correct | what it sees), the
   best policy says DONE exactly when p > lambda / (1 + lambda): the refusal rule of report section 7, which
   PPO had to discover. We apply it with the logistic model and compare it with PPO on the fresh scenes.
4. RISK-COVERAGE (selective prediction, Geifman & El-Yaniv 2017). Accept scenes from the most to the least
   trusted: how many wrong "done"s at each coverage? One curve per trust score; the area under it (AURC,
   lower is better) is a threshold-free measure of how good a score is for refusing.

Data: Part 2's cache (data/rl_cache.csv, the observation after the 2 s turn), results/part1/fresh/results.csv,
results/part2/rl_results.csv and, if present, results/part3/stop_results.csv. Fitted on split "train" (seeds 201-400) only.
"""

from __future__ import annotations

import csv
import math
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in scripts/)
sys.path.insert(0, str(ROOT))
import project as P  # noqa: E402
import rl  # noqa: E402
from tools.rl_plot import INK, MUTED, STYLE, style_axes  # noqa: E402

OUT = P.FIGURES


# =============================================================================
# 1. Exact intervals and tests (no scipy: the binomial and hypergeometric sums directly)
# =============================================================================
def binom_cdf(k, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k, n, alpha=0.05):
    """The exact two-sided (1 - alpha) interval for a proportion k / n."""
    def solve(f, lo=0.0, hi=1.0):
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p) < alpha / 2)
    upper = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) > alpha / 2)
    return lower, upper


def fisher_exact(a, n1, b, n2):
    """Two-sided Fisher exact test for a / n1 against b / n2."""
    total, k = n1 + n2, a + b
    prob = lambda x: math.comb(n1, x) * math.comb(n2, k - x) / math.comb(total, k)  # noqa: E731
    p_obs = prob(a)
    return min(1.0, sum(prob(x) for x in range(max(0, k - n2), min(k, n1) + 1) if prob(x) <= p_obs * (1 + 1e-9)))


def counts_part1(rows, agent, cond, key):
    rs = [r for r in rows if r["agent"] == agent and r["condition"] == cond]
    if key == "hand":
        return sum(1 for r in rs if r["hand"]), len(rs)
    return sum(int(r[key]) for r in rs), len(rs)


def counts_split(rows, agent, cond, key, lam="", ts="", split="fresh", dim=1.0):
    rs = [r for r in rows if r["agent"] == agent and r["condition"] == cond and r["split"] == split
          and float(r["dim"]) == dim and str(r["lam"]) == str(lam) and str(r["train_seed"]) == str(ts)]
    return sum(int(r[key]) for r in rs), len(rs)


def intervals():
    fresh1 = P.read_csv(P.PART1 / "fresh" / "results.csv")
    rl_rows = P.read_csv(P.PART2 / "rl_results.csv")
    table = [
        ("Part 1", "verifier: false done, ball absent", counts_part1(fresh1, "verify", "absent", "false_done")),
        ("Part 1", "twin: false done, ball absent", counts_part1(fresh1, "twin", "absent", "false_done")),
        ("Part 1", "confidence agent: false done, ball absent", counts_part1(fresh1, "confidence", "absent", "false_done")),
        ("Part 1", "verifier: hand raised for a missing ball", counts_part1(fresh1, "verify", "two_step_absent", "hand")),
        ("Part 1", "twin: hand raised for a missing ball", counts_part1(fresh1, "twin", "two_step_absent", "hand")),
        ("Part 1", "verifier: correct, ball in view", counts_part1(fresh1, "verify", "present", "correct")),
        ("Part 1", "verifier: false done, dim light", counts_part1(fresh1, "verify", "present_dim", "false_done")),
        ("Part 2", "PPO evidence (lambda 10, seed 0): correct, ball in view",
         counts_split(rl_rows, "rl_evidence", "present", "correct", 10, 0)),
        ("Part 2", "PPO evidence (lambda 10, seed 0): false done, ball absent",
         counts_split(rl_rows, "rl_evidence", "absent", "false_done", 10, 0)),
        ("Part 2", "best confidence threshold (lambda 10): correct, ball in view",
         counts_split(rl_rows, "rule_confidence", "present", "correct", 10)),
    ]
    if (P.PART3 / "stop_results.csv").exists():
        st = P.read_csv(P.PART3 / "stop_results.csv")
        table += [("Part 3", "PPO stopping (lambda 10, seed 0): correct, ball in view",
                   counts_split(st, "ppo_evidence", "present", "correct", 10, 0)),
                  ("Part 3", "PPO stopping (lambda 10, seed 0): false done, ball absent",
                   counts_split(st, "ppo_evidence", "absent", "false_done", 10, 0))]
    rows = []
    for part, what, (k, n) in table:
        lo, hi = clopper_pearson(k, n)
        rows.append(dict(part=part, what=what, k=k, n=n, rate=round(k / n, 3), ci95_low=round(lo, 3), ci95_high=round(hi, 3)))
    tests = [
        ("verifier vs twin, false done with the ball absent", counts_part1(fresh1, "verify", "absent", "false_done"),
         counts_part1(fresh1, "twin", "absent", "false_done")),
        ("verifier vs confidence agent, false done with the ball absent",
         counts_part1(fresh1, "verify", "absent", "false_done"), counts_part1(fresh1, "confidence", "absent", "false_done")),
        ("PPO evidence vs best confidence threshold, correct with the ball in view (lambda 10)",
         counts_split(rl_rows, "rl_evidence", "present", "correct", 10, 0),
         counts_split(rl_rows, "rule_confidence", "present", "correct", 10)),
    ]
    return rows, [(name, a, b, fisher_exact(a[0], a[1], b[0], b[1])) for name, a, b in tests]


# =============================================================================
# 2-3. A calibrated P(correct): logistic regression on what the robot senses, fitted on training scenes
# =============================================================================
def features(r, variant):
    az = min(abs(float(r["az_deg"])) / 20.0, 1.5)
    if variant == "confidence":
        return [rl.confidence(r["peak"]), az, 1.0]
    return [rl.confidence(r["peak"]), float(r["named"]), float(r["other"]), float(r["bright"]), az, 1.0]


def fit_logistic(X, y, l2=1e-3, iters=50):
    """Newton's method for L2-regularised logistic regression (no sklearn in the course environment)."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (p - y) + l2 * w
        hess = X.T @ (X * (p * (1 - p))[:, None]) + l2 * np.eye(len(w))
        w -= np.linalg.solve(hess, grad)
    return w


def first_looks(split):
    return [ep[0] for ep in rl.episodes(split).values()]


def predict(w, rows, variant):
    X = np.array([features(r, variant) for r in rows])
    return 1 / (1 + np.exp(-X @ w))


def reliability(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            table.append((edges[b], edges[b + 1], int(m.sum()), float(p[m].mean()), float(y[m].mean())))
            ece += m.sum() / len(p) * abs(p[m].mean() - y[m].mean())
    return table, float(ece)


def aurc(score, y):
    """Risk-coverage: accept the most trusted first. -> coverage, risk (fraction wrong among accepted), area.

    Scenes with the same score cannot be ordered by it (the hue fraction takes only 26 values), so
    inside each tie every scene counts as the tie's average: the curve expected for a random order,
    not one that depends on the order of the rows in the file.
    """
    order = np.argsort(-score, kind="stable")
    s, wrong = np.asarray(score)[order], 1.0 - np.asarray(y, float)[order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])          # where each group of equal scores begins
    sums = np.add.reduceat(wrong, starts)
    sizes = np.diff(np.r_[starts, len(s)])
    wrong = np.repeat(sums / sizes, sizes)
    k = np.arange(1, len(y) + 1)
    risk = np.cumsum(wrong) / k
    return k / len(y), risk, float(risk.mean())


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    say = lines.append

    rows, tests = intervals()
    say("1. EXACT 95 % INTERVALS (Clopper-Pearson) on the fresh scenes (seeds 401-500, light x 1 unless stated)")
    for r in rows:
        say(f"   {r['part']}  {r['what']:62s} {r['k']:3d}/{r['n']:<3d} = {r['rate']:5.1%}   95 % CI [{r['ci95_low']:5.1%}, {r['ci95_high']:5.1%}]")
    say("   Fisher's exact test (two-sided):")
    for name, a, b, p in tests:
        say(f"   {name}: {a[0]}/{a[1]} vs {b[0]}/{b[1]}   p = {p:.1e}")

    train, held = first_looks("train"), first_looks("test") + first_looks("fresh")
    y_tr = np.array([int(r["correct"]) for r in train], float)
    y = np.array([int(r["correct"]) for r in held], float)
    models = {v: fit_logistic(np.array([features(r, v) for r in train]), y_tr) for v in rl.VARIANTS}
    p_ev, p_co = predict(models["evidence"], held, "evidence"), predict(models["confidence"], held, "confidence")
    peak = np.array([float(r["peak"]) for r in held])
    named = np.array([float(r["named"]) for r in held])

    say(f"\n2. CALIBRATION on {len(held)} held-out scenes (test seeds 1-20 at 6 lights + fresh 401-500; observation after"
        f" the 2 s turn; {int(y.sum())} correct). A calibrated p: among scenes given p ~ 0.8, 80 % are correct.")
    cal = []
    for name, p in (("HeatNet peak, read as a probability", peak), ("logistic, confidence only", p_co),
                    ("logistic, pixel evidence", p_ev)):
        table, ece = reliability(p, y)
        cal.append((name, table, ece))
        say(f"   {name:38s} ECE = {ece:.3f}")
        for lo, hi, n, pm, acc in table:
            say(f"      p in [{lo:.1f}, {hi:.1f}): {n:4d} scenes, mean p {pm:.2f}, actually correct {acc:.2f}")

    say("\n3. CHOW'S RULE: DONE when the calibrated p > lambda / (1 + lambda), against PPO (fresh scenes, light x 1; PPO median"
        " of 3 seeds)")
    fresh = first_looks("fresh")
    yf = np.array([int(r["correct"]) for r in fresh])
    present = np.array([r["condition"] == "present" for r in fresh])
    rl_rows = P.read_csv(P.PART2 / "rl_results.csv")
    chow = []
    for variant in rl.VARIANTS:
        pf = predict(models[variant], fresh, variant)
        for lam in rl.LAMBDAS:
            done = pf > lam / (1 + lam)
            ok, fd = int((done & (yf == 1) & present).sum()), int((done & (yf == 0) & ~present).sum())
            ppo_ok = np.median([counts_split(rl_rows, f"rl_{variant}", "present", "correct", lam, ts)[0] for ts in rl.TRAIN_SEEDS])
            ppo_fd = np.median([counts_split(rl_rows, f"rl_{variant}", "absent", "false_done", lam, ts)[0] for ts in rl.TRAIN_SEEDS])
            chow.append(dict(variant=variant, lam=lam, p_star=round(lam / (1 + lam), 3), chow_present_ok=ok,
                             chow_absent_false_done=fd, ppo_present_ok=ppo_ok, ppo_absent_false_done=ppo_fd))
            say(f"   {variant:10s} lambda {lam:2d} (p* {lam / (1 + lam):.2f}):  Chow {ok:3d}/100 correct, {fd:3d}/100 false done"
                f"   |  PPO {ppo_ok:3.0f}/100, {ppo_fd:3.0f}/100")

    say("\n4. RISK-COVERAGE on the same held-out scenes: AURC (mean fraction wrong among accepted; lower is better)")
    curves = {}
    best = float(np.mean(np.maximum(0, np.arange(1, len(y) + 1) - y.sum()) / np.arange(1, len(y) + 1)))
    for name, score in (("HeatNet peak", peak), ("hue fraction (the verifier's evidence)", named),
                        ("logistic, confidence only", p_co), ("logistic, pixel evidence", p_ev)):
        cov, risk, area = aurc(score, y)
        curves[name] = (cov, risk, area)
        say(f"   {name:40s} AURC {area:.3f}   excess over a perfect score (E-AURC) {area - best:.3f}")
    say(f"   (a perfect score, which accepts every correct scene first: AURC {best:.3f}; accepting every scene: "
        f"{1 - y.mean():.3f} wrong)")

    with (P.STATS / "analysis_intervals.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (P.STATS / "analysis_chow.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(chow[0])); w.writeheader(); w.writerows(chow)
    text = "\n".join(lines)
    print(text)
    (P.STATS / "analysis_log.txt").write_text(text + "\n", encoding="utf-8")
    figures(cal, curves)
    return 0


def figures(cal, curves):
    colours = {"HeatNet peak, read as a probability": STYLE["rule_confidence"]["color"],
               "logistic, confidence only": STYLE["rl_confidence"]["color"],
               "logistic, pixel evidence": STYLE["rl_evidence"]["color"],
               "HeatNet peak": STYLE["rule_confidence"]["color"],
               "hue fraction (the verifier's evidence)": STYLE["verify"]["color"]}
    markers = {"HeatNet peak, read as a probability": "D", "logistic, confidence only": "^", "logistic, pixel evidence": "s"}
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":", label="perfectly calibrated")
    for name, table, ece in cal:
        table = [t for t in table if t[2] >= 5]          # a bin of 1-4 scenes says nothing
        pm, acc, n = (np.array([t[i] for t in table]) for i in (3, 4, 2))
        ax.plot(pm, acc, color=colours[name], lw=2, label=f"{name} (ECE {ece:.2f})")
        ax.scatter(pm, acc, s=12 + 1.5 * n, color=colours[name], marker=markers[name], zorder=3)
    ax.text(0.98, 0.02, "marker area ~ scenes in the bin;\nbins of fewer than 5 scenes not drawn", ha="right",
            va="bottom", fontsize=7, color=MUTED, transform=ax.transAxes)
    ax.set_xlabel("what the score says: P(correct)", color=INK)
    ax.set_ylabel("how often it really was correct", color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("Is the network's confidence a probability?", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "calibration.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ls = {"HeatNet peak": "-.", "hue fraction (the verifier's evidence)": "-", "logistic, confidence only": "--",
          "logistic, pixel evidence": "-"}
    for name, (cov, risk, area) in curves.items():
        ax.plot(cov, risk, color=colours[name], ls=ls[name], lw=2, label=f"{name} (AURC {area:.3f})")
    ax.set_xlabel("coverage: fraction of scenes it says DONE on", color=INK)
    ax.set_ylabel("risk: fraction of those DONEs that are wrong", color=INK)
    ax.set_xlim(0, 1); ax.set_ylim(0, None)
    ax.set_title("Refusing by each score: wrong \"done\"s vs coverage", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "risk_coverage.png", dpi=150)
    plt.close(fig)
    print(f"-> {OUT / 'calibration.png'}, {OUT / 'risk_coverage.png'}")


if __name__ == "__main__":
    raise SystemExit(main())
