"""Part 2 and 3 figures, from results/part2/rl_results.csv, data/rl_cache.csv and results/part3/stop_results.csv.

    python tools/rl_plot.py      # -> results/figures/rl_lambda.png, rl_light.png, rl_policy.png, stop.png

1. rl_lambda.png   the price of a false "done" (lambda) against what each learned agent does
2. rl_light.png    the light sweep: present balls kept, absent balls wrongly accepted
3. rl_policy.png   what PPO learned: where each agent says DONE, with the test scenes on top
4. stop.png        Part 3: when each agent decides, and the reward it earns at each lambda
"""

from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in tools/)
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]       # for project.py, rl.py and stop.py

import rl  # noqa: E402

OUT = rl.P.FIGURES
# categorical slots from the reference palette, fixed per agent; each also has its own marker + line style
STYLE = {
    "verify": dict(color="#2a78d6", marker="o", ls="-", label="verify (hand-written rule)"),
    "rl_evidence": dict(color="#1baf7a", marker="s", ls="-", label="PPO, pixel evidence"),
    "rl_confidence": dict(color="#eda100", marker="^", ls="--", label="PPO, confidence only (RL twin)"),
    "rule_confidence": dict(color="#c2427a", marker="D", ls="-.", label="best confidence threshold (rule)"),
    "twin": dict(color="#eb6834", marker="x", ls=":", label="twin (no check)"),
}


def stretched(peak):
    """rl.confidence on an array: the scale the version 2 policies were trained on."""
    return -np.log10(np.maximum(1.0 - np.asarray(peak, float), 1e-4)) / 4
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def counts(rows, agent, cond, dim, key, lam=None):
    """Per training seed (or once for a rule agent), the count out of 20."""
    seeds = rl.TRAIN_SEEDS if agent.startswith("rl_") else [""]
    return [sum(int(r[key]) for r in rows if r["agent"] == agent and r["condition"] == cond and float(r["dim"]) == dim
                and r.get("split", "test") == "test" and (lam is None or r["lam"] == str(lam)) and r["train_seed"] == str(s))
            for s in seeds]


def lambda_figure(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    lams = np.array(rl.LAMBDAS)
    for ax, cond, key, title in ((axes[0], "present", "correct", "ball in view: correct \"done\" (higher is better)"),
                                 (axes[1], "absent", "false_done", "ball behind the robot: false \"done\" (lower is better)")):
        for agent in ("verify", "twin"):
            v = counts(rows, agent, cond, 1.0, key)[0]
            ax.axhline(v, color=STYLE[agent]["color"], ls=STYLE[agent]["ls"], lw=2, label=STYLE[agent]["label"])
        for agent in ("rl_evidence", "rl_confidence", "rule_confidence"):
            c = np.array([counts(rows, agent, cond, 1.0, key, lam) for lam in rl.LAMBDAS])
            st = STYLE[agent]
            ax.fill_between(lams, c.min(1), c.max(1), color=st["color"], alpha=0.15, lw=0)
            ax.plot(lams, np.median(c, 1), color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=8,
                    label=st["label"])
        ax.set_xscale("log")
        ax.set_xticks(lams, [f"{lam}\n(p* {lam / (1 + lam):.2f})" for lam in lams])
        ax.set_ylim(-1, 21)
        ax.set_xlabel("price of a false \"done\", lambda  (refuse when P(correct) < p*)", color=INK)
        ax.set_ylabel("scenes out of 20", color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style_axes(ax)
    axes[1].legend(frameon=False, fontsize=8, loc="center right")
    fig.suptitle("Test seeds 1-20: PPO (median of 3 seeds, band min-max) and the best threshold from training scenes",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "rl_lambda.png", dpi=150)
    plt.close(fig)


def light_figure(rows):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    dims = np.array(rl.TEST_DIMS)
    for ax, cond, key, title in ((axes[0], "present", "correct", "ball in view: correct \"done\""),
                                 (axes[1], "absent", "false_done", "ball behind the robot: false \"done\"")):
        for agent in ("verify", "rl_evidence", "rule_confidence", "twin"):
            st = STYLE[agent]
            c = np.array([counts(rows, agent, cond, d, key, 10 if agent.startswith(("rl_", "rule_")) else None) for d in dims])
            ax.plot(dims, np.median(c, 1), color=st["color"], marker=st["marker"], ls=st["ls"], lw=2, ms=8,
                    label=st["label"])
        ax.axvspan(0.05, 0.3, color=GRID, alpha=0.6, lw=0)
        ax.text(0.17, 10.0, "never trained\nthis dark", ha="center", va="center", fontsize=8, color=MUTED)
        ax.set_xlim(0.05, 1.05)
        ax.set_ylim(-1, 21)
        ax.set_xlabel("every light multiplied by", color=INK)
        ax.set_ylabel("scenes out of 20", color=INK)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Light sweep, test seeds 1-20 (lambda 10; PPO: median of 3 training seeds)", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "rl_light.png", dpi=150)
    plt.close(fig)


def policy_figure():
    from stable_baselines3 import PPO
    import torch

    test = [r for r in rl.P.read_csv(rl.CACHE) if r["split"] == "test" and r["k"] == "0"
            and float(r["dim"]) == 1.0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

    def done_margin(policy, obs):
        """P(DONE) minus the likelier of the other two actions: > 0 exactly where the deterministic policy says DONE."""
        with torch.no_grad():
            p = policy.policy.get_distribution(torch.as_tensor(obs)).distribution.probs.numpy()
        return p[:, rl.DONE] - np.delete(p, rl.DONE, axis=1).max(1)

    # left: the evidence agent over (named hue fraction, peak), other inputs at a centred, lit, first look
    ev = PPO.load(rl.model_path("evidence", 10, 0), device="cpu")
    named, peak = np.meshgrid(np.linspace(0, 1, 101), np.linspace(0, 1, 101))
    bright = np.median([float(r["bright"]) for r in test])
    obs = np.stack([stretched(peak.ravel()), named.ravel(), np.zeros(named.size), np.full(named.size, bright),
                    np.zeros(named.size), np.zeros(named.size)], 1).astype(np.float32)
    ax = axes[0]
    margin = done_margin(ev, obs).reshape(named.shape)
    ax.contourf(named, peak, margin, levels=[-1, 0, 1], colors=["#f6f5f2", "#d2efe3"])
    ax.contour(named, peak, margin, levels=[0], colors=[STYLE["rl_evidence"]["color"]], linewidths=2)
    for cond, mk, col in (("present", "o", INK), ("absent", "x", "#eb6834")):
        pts = [r for r in test if r["condition"] == cond]
        ax.scatter([float(r["named"]) for r in pts], [float(r["peak"]) for r in pts], marker=mk, s=40, c=col,
                   label=f"test scene, ball {'in view' if cond == 'present' else 'absent'}", zorder=3)
    ax.text(0.97, 0.03, "DONE", ha="right", color=STYLE["rl_evidence"]["color"], fontsize=12, weight="bold")
    ax.text(0.03, 0.03, "REFUSE / LOOK", ha="left", color=MUTED, fontsize=12, weight="bold")
    ax.set_xlabel("fraction of the patch with the named colour's hue (pixel evidence)", color=INK)
    ax.set_ylabel("heat-map peak (network confidence)", color=INK)
    ax.set_title("PPO, pixel evidence (lambda 10)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style_axes(ax)

    # right: the confidence agent over peak alone, with both classes' peaks underneath
    co = PPO.load(rl.model_path("confidence", 1, 0), device="cpu")
    pk = np.linspace(0, 1, 201)
    obs = np.stack([stretched(pk), np.zeros_like(pk), np.zeros_like(pk)], 1).astype(np.float32)
    ax = axes[1]
    bins = np.linspace(0, 1, 21)
    ax.hist([float(r["peak"]) for r in test if r["condition"] == "present"], bins=bins, color="#9aa0a6",
            label="ball in view", rwidth=0.85)
    ax.hist([float(r["peak"]) for r in test if r["condition"] == "absent"], bins=bins, histtype="step", lw=2,
            color="#eb6834", label="ball absent")
    says_done = done_margin(co, obs) > 0            # where the learned agent says DONE (centred ball, first look)
    ymax = ax.get_ylim()[1]
    ax.fill_between(pk, 0, ymax, where=says_done, color="#fbe7b8", alpha=0.7, lw=0, zorder=0,
                    label="learned (lambda 1): DONE here")
    ax.set_ylim(0, ymax)
    ax.set_xlabel("heat-map peak (network confidence)", color=INK)
    ax.set_ylabel("test scenes", color=INK)
    ax.set_title("PPO, confidence only (lambda 1): absent balls get in", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "rl_policy.png", dpi=150)
    plt.close(fig)


def stop_figure():
    """Part 3: when each agent decides (fresh scenes), and the reward it earns at each price lambda."""
    import stop

    rows = [r for r in rl.P.read_csv(rl.P.PART3 / "stop_results.csv") if r["split"] == "fresh" and float(r["dim"]) == 1.0]

    def pick(agent, lam="", ts=""):
        return [r for r in rows if r["agent"] == agent and r["lam"] == str(lam) and r["train_seed"] == str(ts)]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    ax = axes[0]
    t = np.round(np.arange(0, stop.HORIZON + 1) * stop.TICK, 1)
    lines = [("oracle (knows the truth)", pick("oracle"), MUTED, ":", None),
             ("PPO, pixel evidence (lambda 10)", pick("ppo_evidence", 10, 0), STYLE["rl_evidence"]["color"], "-", "s"),
             ("best sequential rule (lambda 10)", pick("rule_evidence", 10), STYLE["rule_confidence"]["color"], "-.", "D"),
             ("fixed 2 s schedule (Parts 1, 2)", pick("schedule_verify"), STYLE["verify"]["color"], "--", "o")]
    for label, rs, colour, ls, mk in lines:
        for cond, alpha in (("present", 1.0), ("absent", 0.45)):
            stops = np.array([float(r["stop_s"]) for r in rs if r["condition"] == cond])
            frac = [(stops <= x + 1e-9).mean() for x in t]
            ax.step(t, frac, where="post", color=colour, ls=ls, lw=2, alpha=alpha,
                    label=label if cond == "present" else None)
    ax.text(0.97, 0.62, "solid: ball in view\nfaded: ball absent", transform=ax.transAxes, ha="right", fontsize=8,
            color=MUTED)
    ax.set_xlabel("seconds since the instruction", color=INK)
    ax.set_ylabel("fraction of scenes decided", color=INK)
    ax.set_title("When does each agent decide? (100 fresh scenes)", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(1.0, 0.36))
    style_axes(ax)

    ax = axes[1]
    lams = np.array(stop.LAMBDAS)

    def reward(rs, lam):
        return np.mean([-stop.TICK_COST * float(r["stop_s"]) / stop.TICK +
                        ((1.0 if int(r["correct"]) else -lam) if r["decision"] == "DONE" else 0.0) for r in rs])

    ax.plot(lams, [reward(pick("oracle"), lam) for lam in lams], color=MUTED, ls=":", lw=2, label="oracle (upper bound)")
    ax.plot(lams, [reward(pick("schedule_verify"), lam) for lam in lams], color=STYLE["verify"]["color"], ls="--", lw=2,
            marker="o", label="verifier on the fixed 2 s schedule")
    for agent, colour, mk, ls, label in (("ppo_evidence", STYLE["rl_evidence"]["color"], "s", "-", "PPO, pixel evidence"),
                                         ("ppo_confidence", STYLE["rl_confidence"]["color"], "^", "--", "PPO, confidence only")):
        per = np.array([[reward(pick(agent, lam, ts), lam) for ts in stop.TRAIN_SEEDS] for lam in lams])
        ax.fill_between(lams, per.min(1), per.max(1), color=colour, alpha=0.15, lw=0)
        ax.plot(lams, np.median(per, 1), color=colour, marker=mk, ls=ls, lw=2, ms=7, label=label)
    ax.plot(lams, [reward(pick("rule_evidence", lam), lam) for lam in lams], color=STYLE["rule_confidence"]["color"],
            ls="-.", marker="D", lw=2, label="best sequential rule, evidence")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xscale("log")
    ax.set_xticks(lams, [str(lam) for lam in lams])
    ax.set_xlabel("price of a false \"done\", lambda", color=INK)
    ax.set_ylabel("mean reward per scene (fresh)", color=INK)
    ax.set_title("Reward: deciding early pays, if the evidence is there", color=INK, fontsize=10, loc="left")
    ax.set_ylim(-0.02, 0.52)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 0.24))
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(OUT / "stop.png", dpi=150)
    plt.close(fig)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    rows = list(rl.P.read_csv(rl.P.PART2 / "rl_results.csv"))
    lambda_figure(rows)
    light_figure(rows)
    policy_figure()
    print(f"-> {OUT / 'rl_lambda.png'}, {OUT / 'rl_light.png'}, {OUT / 'rl_policy.png'}")
    if (rl.P.PART3 / "stop_results.csv").exists():
        stop_figure()
        print(f"-> {OUT / 'stop.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
