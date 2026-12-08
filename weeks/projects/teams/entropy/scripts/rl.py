"""P12, part 2: the G1 LEARNS when to refuse, with PPO (week 8), instead of a rule we wrote.

    python scripts/rl.py             # everything: build the cache, train, evaluate, live check, CHECK (about 25 min)
    python scripts/rl.py --build     # 1. simulate the training and test scenes once -> data/rl_cache.csv
    python scripts/rl.py --train     # 2. PPO: 2 agents x 4 lambdas x 3 seeds, in parallel -> data/models_part2/*.zip
    python scripts/rl.py --evaluate  # 3. every policy and the simple-rule baseline     -> results/part2/rl_results.csv, rl_log.txt
    python scripts/rl.py --live      # 4. the chosen policy LIVE in MuJoCo, Part 1's conditions -> rl_live.csv, rl_live_log.txt
    python scripts/rl.py --demo      # replay: the learned agent on the two-step task, ball in view, then ball behind it
    python scripts/rl.py --say "look at the scarlet ball, then raise the hand on that side"

THE MDP (proposal.md section 8, written before the first run). After project.py's
2 s turn, the agent sees only what it can sense, and picks one of three actions:

    DONE    report success.        reward +1 if the named ball really is within 5 deg
                                   of the middle (simulator truth), else -LAMBDA
    REFUSE  report failure.        reward 0
    LOOK    turn 0.5 s more, then  reward -0.05; at most 3 extra looks, after which
            observe again          LOOK counts as REFUSE

Two agents, one change between them (the RL twin):

    evidence    sees peak, the named colour's hue fraction where the network points,
                the largest other colour's fraction, the patch brightness, |azimuth|, looks used
    confidence  sees peak, |azimuth|, looks used: the pixel evidence removed

LAMBDA is the price of a false "done". An agent that knew p = P(correct | what it
sees) should say DONE only when p > LAMBDA / (1 + LAMBDA). So the sweep over
LAMBDA is the answer to "when should it refuse", stated as a price.

THE CACHE. MuJoCo and the renderer are deterministic, so a scene's four possible
observations (after 0, 1, 2, 3 extra looks) are simulated once and PPO interacts
with that table: identical to interacting with the simulator, a thousand times
faster. `--live` checks that claim by running the policy in the simulator itself.

Training scenes: seeds 201-400 (present and absent balls, light x 1 and x U(0.3, 1)).
Test scenes: seeds 1-20, Part 1's scenes, at light x 1.0, 0.7, 0.5, 0.3, 0.2, 0.1; and fresh
scenes 401-500 (light x 1), chosen after the code was frozen.

THE BASELINE. PPO is compared with the best simple rule (confidence: peak >= t; evidence:
hue >= a and |azimuth| <= b) chosen on the training scenes by the same reward. A policy that
earns less on the training scenes than that rule has not finished learning.
"""

from __future__ import annotations

import argparse
import csv
import functools
import math
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in scripts/)
sys.path.insert(0, str(ROOT))
import project as P  # noqa: E402

CACHE = P.DATA / "rl_cache.csv"
MODELS = P.DATA / "models_part2"
NAMES = P.NAMES

LAMBDAS = (1, 3, 10, 30)
TRAIN_SEEDS = (0, 1, 2)
VARIANTS = ("evidence", "confidence")
LOOK_COST, EXTRA_LOOKS, LOOK_MORE_SECONDS = 0.05, 3, 0.5
DONE, REFUSE, LOOK = 0, 1, 2
ACTION_NAMES = ("DONE", "REFUSE", "LOOK")
TEST_DIMS = (1.0, 0.7, 0.5, 0.3, 0.2, 0.1)
FRESH_SEEDS = range(401, 501)          # a second, independent test: chosen after the code was frozen
CHOSEN = ("evidence", 10, 0)          # the policy run live and in the demo: decided before training
STEPS = 120_000                        # PPO environment steps per policy (version 1: 40k, under-trained)


# =============================================================================
# 1. What the agent senses -> the observation vector. No simulator truth here.
# =============================================================================
def sense(eyes, words, colour):
    """One observation of the current picture: a dict of what the robot itself can measure."""
    az, uv, image, peak = P.where(eyes, words)
    counts, bright = P.hue_counts(image, uv)
    other = max(v for n, v in counts.items() if n != colour)
    return dict(peak=peak, named=counts[colour] / 25, other=other / 25, bright=bright,
                az_deg=math.degrees(az), seen=P.colour_at(image, uv))


def confidence(peak):
    """The heat-map peak on a stretched scale: 0.9 -> 0.25, 0.99 -> 0.5, 0.999 -> 0.75.

    Version 1 gave PPO the raw peak. The useful thresholds sit between 0.9 and 0.99, all squeezed
    into the top tenth of the input, and PPO settled on "always refuse" (reward 0) where a plain
    threshold earns +0.21 to +0.26 (report section 7). This scale spreads that range out.
    """
    return -math.log10(max(1.0 - float(peak), 1e-4)) / 4


def observation(s, k, variant):
    az = min(abs(float(s["az_deg"])) / 20.0, 1.5)
    if variant == "confidence":
        return np.array([confidence(s["peak"]), az, k / EXTRA_LOOKS], dtype=np.float32)
    return np.array([confidence(s["peak"]), float(s["named"]), float(s["other"]), float(s["bright"]), az,
                     k / EXTRA_LOOKS], dtype=np.float32)


# =============================================================================
# 2. The cache: every scene simulated once, its 4 observations and the truth at each.
# =============================================================================
def specs():
    out = []
    for seed in range(201, 401):
        dim = float(np.random.default_rng(10_000 + seed).uniform(0.3, 1.0))
        for cond in ("present", "absent"):
            out.append(("train", cond, seed, 1.0))
            out.append(("train", cond, seed, round(dim, 3)))
    for dim in TEST_DIMS:
        for cond in ("present", "absent"):
            for seed in range(1, 21):
                out.append(("test", cond, seed, dim))
    for seed in FRESH_SEEDS:                        # never looked at while the code was written or fixed
        for cond in ("present", "absent"):
            out.append(("fresh", cond, seed, 1.0))
    return out


def truth(body, target, in_view):
    from soc4180 import vision

    err = math.degrees(vision.ball_direction(body.model, body.data, NAMES.index(target))[0])
    return err, int(in_view and abs(err) <= P.CENTRED_DEG and body.standing)


def build(body, eyes):
    P.DATA.mkdir(exist_ok=True)
    rows, t0 = [], time.time()
    todo = specs()
    for j, (split, cond, seed, dim) in enumerate(todo):
        target = NAMES[seed % 4]
        words = f"look at the {target} ball"
        P.scene(body, seed, hide=target if cond == "absent" else None)
        with P.lights(body.model, dim):
            P.turn(body, eyes, words, P.LOOK_SECONDS)
            for k in range(EXTRA_LOOKS + 1):
                if k:
                    P.turn(body, eyes, words, LOOK_MORE_SECONDS)
                s = sense(eyes, words, target)
                err, correct = truth(body, target, cond == "present")
                rows.append(dict(split=split, condition=cond, seed=seed, dim=dim, k=k, colour=target,
                                 peak=round(s["peak"], 4), named=round(s["named"], 3), other=round(s["other"], 3),
                                 bright=round(s["bright"], 4), az_deg=round(s["az_deg"], 2), seen=s["seen"],
                                 true_err_deg=round(err, 2), correct=correct, standing=int(body.standing)))
        if (j + 1) % 100 == 0:
            print(f"   {j + 1}/{len(todo)} scenes ({time.time() - t0:.0f} s)")
    with CACHE.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(todo)} scenes x {EXTRA_LOOKS + 1} observations in {time.time() - t0:.0f} s -> {CACHE}")


def episodes(split, cache=None):
    """{(condition, seed, dim): [row after 0, 1, 2, 3 extra looks]} for one split."""
    eps = {}
    for r in P.read_csv(cache or CACHE):
        if r["split"] == split:
            eps.setdefault((r["condition"], int(r["seed"]), float(r["dim"])), []).append(r)
    return eps


# =============================================================================
# 3. The environment PPO learns in (gymnasium, as in week 7), over the cache.
# =============================================================================
def make_env(eps, variant, lam, seed):
    import gymnasium as gym

    class RefuseEnv(gym.Env):
        def __init__(self):
            n = 3 if variant == "confidence" else 6
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
            self.action_space = gym.spaces.Discrete(3)
            self.eps = list(eps.values())
            self.rng = np.random.default_rng(seed)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.ep, self.k = self.eps[self.rng.integers(len(self.eps))], 0
            return observation(self.ep[0], 0, variant), {}

        def step(self, action):
            row = self.ep[self.k]
            if action == LOOK:
                if self.k < EXTRA_LOOKS:
                    self.k += 1
                    return observation(self.ep[self.k], self.k, variant), -LOOK_COST, False, False, {}
                return observation(row, self.k, variant), -LOOK_COST, True, False, {}
            reward = (1.0 if int(row["correct"]) else -float(lam)) if action == DONE else 0.0
            return observation(row, self.k, variant), reward, True, False, {}

    return RefuseEnv()


def model_path(variant, lam, seed):
    return MODELS / f"{variant}_lam{lam}_s{seed}.zip"


def train_one(job):
    """Train and save one policy. A top-level function, so several can run in parallel processes."""
    from stable_baselines3 import PPO
    import torch

    variant, lam, seed = job
    torch.set_num_threads(1)
    env = make_env(episodes("train"), variant, lam, seed)
    agent = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=[32, 32]), n_steps=1024, batch_size=256,
                gamma=1.0, ent_coef=0.01, learning_rate=3e-4, seed=seed, device="cpu", verbose=0)
    agent.learn(STEPS)
    agent.save(model_path(variant, lam, seed))
    return job


def train(jobs=1):
    """All policies. Each is seeded and trains on one thread, so running them in parallel gives the same policies."""
    from concurrent.futures import ProcessPoolExecutor

    MODELS.mkdir(parents=True, exist_ok=True)
    todo = [(v, lam, s) for v in VARIANTS for lam in LAMBDAS for s in TRAIN_SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for variant, lam, seed in pool.map(train_one, todo):
            print(f"   {variant:10s} lambda {lam:>2}  seed {seed}  ({time.time() - t0:5.0f} s)", flush=True)


# =============================================================================
# 4. Evaluation on the test scenes (seeds 1-20, Part 1's scenes; never trained on).
# =============================================================================
def decide(policy, ep, variant, obs=None):
    """Run one cached episode with a deterministic policy -> (decision, looks, final row)."""
    for k in range(EXTRA_LOOKS + 1):
        a, _ = policy.predict((obs or observation)(ep[k], k, variant), deterministic=True)
        if int(a) != LOOK:
            return ACTION_NAMES[int(a)], k, ep[k]
    return "REFUSE", EXTRA_LOOKS, ep[EXTRA_LOOKS]


@functools.lru_cache(maxsize=None)
def part1_threshold():
    """The confidence agent's peak threshold, as Part 1 calibrated it (results.csv's calibration row)."""
    t = P.calibrated_threshold()
    if t is None:
        raise SystemExit("results.csv has no calibration row: run project.py first")
    return t


def rule(name, r, threshold):
    """Part 1's agents, on the same cached first observation (k = 0)."""
    centred = abs(float(r["az_deg"])) <= P.CENTRED_DEG
    if name == "verify":
        return r["seen"] == r["colour"] and centred
    if name == "twin":
        return bool(int(r["standing"]))
    return float(r["peak"]) >= threshold and centred


def fit_rule(eps, variant, lam):
    """The best SIMPLE rule on the training scenes' first look: the yardstick PPO must at least match.

    confidence: DONE if peak >= t.   evidence: DONE if named-hue fraction >= a and |azimuth| <= b deg.
    Chosen by the same reward PPO learns from (+1 correct DONE, -lam false DONE, 0 REFUSE),
    on training scenes only. Returns (params, mean training reward).
    """
    rows = [(ep[0], int(ep[0]["correct"])) for ep in eps.values()]
    if variant == "confidence":
        grid = [(t, None) for t in sorted({float(r["peak"]) for r, _ in rows})] + [(2.0, None)]   # 2.0: refuse all
    else:
        grid = [(round(a, 2), b) for a in np.arange(0.0, 1.05, 0.04) for b in (2, 3, 4, 5, 6, 8, 10, 15, 180)]

    def reward(params):
        return float(np.mean([((1.0 if c else -lam) if rule_done(variant, params, r) else 0.0) for r, c in rows]))

    best = max(grid, key=reward)
    return best, reward(best)


def rule_done(variant, params, r):
    a, b = params
    if variant == "confidence":
        return float(r["peak"]) >= a
    return float(r["named"]) >= a and abs(float(r["az_deg"])) <= b


def train_reward(policy, variant, eps, lam):
    """A policy's mean reward on the training scenes: what PPO was trying to maximise."""
    rs = []
    for ep in eps.values():
        d, k, r = decide(policy, ep, variant)
        rs.append(-LOOK_COST * k + ((1.0 if int(r["correct"]) else -lam) if d == "DONE" else 0.0))
    return float(np.mean(rs))


def evaluate():
    from stable_baselines3 import PPO

    train_eps = episodes("train")
    held_out = {"test": episodes("test"), "fresh": episodes("fresh")}
    threshold = part1_threshold()
    out, fits = [], []

    def row(agent, lam, ts, split, cond, seed, dim, d, k, r):
        c = int(d == "DONE" and int(r["correct"]))
        return dict(agent=agent, lam=lam, train_seed=ts, split=split, condition=cond, dim=dim, seed=seed, decision=d,
                    looks=k, correct=c, false_done=int(d == "DONE" and not c), true_err_deg=r["true_err_deg"])

    for split, eps in held_out.items():
        for (cond, seed, dim), ep in sorted(eps.items()):
            for name in ("verify", "twin", "confidence_rule"):
                d = "DONE" if rule(name.replace("_rule", ""), ep[0], threshold) else "REFUSE"
                out.append(row(name, "", "", split, cond, seed, dim, d, 0, ep[0]))
    for variant in VARIANTS:
        for lam in LAMBDAS:
            params, rew = fit_rule(train_eps, variant, lam)
            fits.append(dict(agent=f"rule_{variant}", lam=lam, train_seed="", train_reward=round(rew, 4),
                             params=params[0] if variant == "confidence" else f"named>={params[0]} |az|<={params[1]}"))
            for split, eps in held_out.items():
                for (cond, seed, dim), ep in sorted(eps.items()):
                    d = "DONE" if rule_done(variant, params, ep[0]) else "REFUSE"
                    out.append(row(f"rule_{variant}", lam, "", split, cond, seed, dim, d, 0, ep[0]))
            for ts in TRAIN_SEEDS:
                policy = PPO.load(model_path(variant, lam, ts), device="cpu")
                fits.append(dict(agent=f"rl_{variant}", lam=lam, train_seed=ts,
                                 train_reward=round(train_reward(policy, variant, train_eps, lam), 4), params=""))
                for split, eps in held_out.items():
                    for (cond, seed, dim), ep in sorted(eps.items()):
                        d, k, r = decide(policy, ep, variant)
                        out.append(row(f"rl_{variant}", lam, ts, split, cond, seed, dim, d, k, r))
    for name, rows in (("rl_results.csv", out), ("rl_training.csv", fits)):
        with (P.PART2 / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report(out, fits, held_out["test"])


def report(out, fits, eps):
    lines = []
    say = lines.append

    def n(agent, cond, dim, key, lam=None, ts=None, split="test"):
        return sum(int(r[key]) for r in out if r["agent"] == agent and r["condition"] == cond and float(r["dim"]) == dim
                   and r["split"] == split and (lam is None or str(r["lam"]) == str(lam))
                   and (ts is None or str(r["train_seed"]) == str(ts)))

    def med(agent, cond, dim, key, lam, split="test"):
        v = [n(agent, cond, dim, key, lam, ts, split) for ts in TRAIN_SEEDS]
        return int(np.median(v)), min(v), max(v)

    def fit(agent, lam, ts=""):
        return next(f for f in fits if f["agent"] == agent and str(f["lam"]) == str(lam) and str(f["train_seed"]) == str(ts))

    say("PART 2: learning when to refuse. PPO (median [min-max] of 3 training seeds) against the best simple rule")
    say("chosen on the TRAINING scenes only. 'test' = seeds 1-20 (Part 1's scenes), 'fresh' = seeds 401-500 (never")
    say("looked at while writing or fixing the code). Light x 1.\n")
    say(f"{'':16s} {'':>6} {'training reward':>22}  {'test (of 20)':>26}  {'fresh (of 100)':>26}")
    say(f"{'agent':16s} {'lambda':>6} {'PPO':>12} {'rule':>9}  {'present ok':>13} {'absent FD':>12}  {'present ok':>13} {'absent FD':>12}")
    for name in ("verify", "twin", "confidence_rule"):
        say(f"{name:16s} {'':>6} {'':>12} {'':>9}  {n(name, 'present', 1.0, 'correct'):13d} {n(name, 'absent', 1.0, 'false_done'):12d}"
            f"  {n(name, 'present', 1.0, 'correct', split='fresh'):13d} {n(name, 'absent', 1.0, 'false_done', split='fresh'):12d}")
    converged, summary = 0, {}
    for variant in VARIANTS:
        say("")
        for lam in LAMBDAS:
            ppo = [fit(f"rl_{variant}", lam, ts)["train_reward"] for ts in TRAIN_SEEDS]
            rule_r = fit(f"rule_{variant}", lam)["train_reward"]
            converged += sum(r >= rule_r - 0.02 for r in ppo)
            pc, af = med(f"rl_{variant}", "present", 1.0, "correct", lam), med(f"rl_{variant}", "absent", 1.0, "false_done", lam)
            fpc = med(f"rl_{variant}", "present", 1.0, "correct", lam, "fresh")
            faf = med(f"rl_{variant}", "absent", 1.0, "false_done", lam, "fresh")
            summary[(variant, lam)] = (pc[0], af[0])
            say(f"{'rl_' + variant:16s} {lam:6d} {np.median(ppo):+12.3f} {rule_r:+9.3f}  {pc[0]:5d} [{pc[1]}-{pc[2]}]   {af[0]:4d} [{af[1]}-{af[2]}]"
                f"  {fpc[0]:5d} [{fpc[1]}-{fpc[2]}] {faf[0]:5d} [{faf[1]}-{faf[2]}]")
            rn = f"rule_{variant}"
            say(f"{'  ' + rn:16s} {lam:6d} {'':>12} {'':>9}  {n(rn, 'present', 1.0, 'correct', lam):13d} {n(rn, 'absent', 1.0, 'false_done', lam):12d}"
                f"  {n(rn, 'present', 1.0, 'correct', lam, split='fresh'):13d} {n(rn, 'absent', 1.0, 'false_done', lam, split='fresh'):12d}"
                f"   ({fit(rn, lam)['params']})")
    say(f"\nCONVERGENCE: {converged}/{len(VARIANTS) * len(LAMBDAS) * len(TRAIN_SEEDS)} PPO policies reach the simple rule's "
        f"training reward (within 0.02). Below that, PPO under-trained: it did not find what a threshold finds.")

    say("\nLight sweep (test seeds 1-20 at each light level; PPO and rules: lambda 10, PPO median of 3 seeds):")
    agents = ("verify", "rl_evidence", "confidence_rule", "rule_confidence", "rl_confidence", "twin")
    say(f"{'light':>6} " + " ".join(f"{a:>17s}" for a in agents))
    say(f"{'':>6} " + " ".join(f"{'ok / absent FD':>17s}" for _ in agents))
    for dim in TEST_DIMS:
        cells = []
        for a in agents:
            if a.startswith("rl_"):
                pc, af = med(a, "present", dim, "correct", 10)[0], med(a, "absent", dim, "false_done", 10)[0]
            elif a.startswith("rule_"):
                pc, af = n(a, "present", dim, "correct", 10), n(a, "absent", dim, "false_done", 10)
            else:
                pc, af = n(a, "present", dim, "correct"), n(a, "absent", dim, "false_done")
            cells.append(f"{pc:>10d}/20 {af:2d}")
        say(f"{dim:6.1f} " + " ".join(cells))

    v, ts0 = CHOSEN[0], CHOSEN[2]
    rec = [r for r in out if r["agent"] == f"rl_{v}" and str(r["lam"]) == str(CHOSEN[1]) and str(r["train_seed"]) == str(ts0)
           and r["condition"] == "present" and r["split"] == "test"]
    ver = {(r["seed"], float(r["dim"])): r for r in out if r["agent"] == "verify" and r["condition"] == "present" and r["split"] == "test"}
    recovered = [(r["seed"], r["dim"]) for r in rec if int(r["correct"]) and not int(ver[(r["seed"], float(r["dim"]))]["correct"])]
    centred = [r for r in rec if abs(float(eps[("present", int(r["seed"]), float(r["dim"]))][0]["true_err_deg"])) <= P.CENTRED_DEG]
    relook = sum(1 for r in centred if int(r["looks"]) > 0)
    say(f"\nR3 (policy {v}, lambda {CHOSEN[1]}, seed {ts0}, all light levels): present balls the verifier refused but the "
        f"learned agent got right: {len(recovered)}; looked again on {relook}/{len(centred)} balls already centred")

    a, b = summary[("evidence", 10)]
    ca, cb = summary[("confidence", 10)]
    verdict = [b <= 2, a >= 16, cb >= b + 3 or ca <= a - 3]
    say(f"\n(a) rl_evidence absent false done {b}/20  (b) present correct {a}/20  "
        f"(c) rl_confidence present correct {ca}/20, absent false done {cb}/20")
    say(f"PART 2 CHECK (a-c) {'PASS' if all(verdict) else 'FAIL'}   ((d), the live agreement, is printed by --live)")
    text = "\n".join(lines)
    print(text)
    (P.PART2 / "rl_log.txt").write_text(text + "\n", encoding="utf-8")


def observation_v1(s, k, variant):
    """Version 1's observation: the raw heat-map peak (see confidence())."""
    o = observation(s, k, variant)
    o[0] = float(s["peak"])
    return o


def diagnose_v1():
    """Why version 1 failed: its policies against the best simple rule, on version 1's own training scenes.

    Uses data/old_versions/rl_cache_part2_v1.csv (version 1's cache, MuJoCo 4.0.1) and data/old_versions/models_part2_v1/ (its 24 policies,
    raw peak, 40k steps). -> results/old_versions/part2_v1/diagnosis.csv
    """
    from stable_baselines3 import PPO

    cache, models = P.DATA / "old_versions" / "rl_cache_part2_v1.csv", P.DATA / "old_versions" / "models_part2_v1"
    train_eps, test_eps = episodes("train", cache), episodes("test", cache)
    rows = []
    for variant in VARIANTS:
        for lam in LAMBDAS:
            params, rule_r = fit_rule(train_eps, variant, lam)
            pc = sum(1 for (c, s, d), ep in test_eps.items() if d == 1.0 and c == "present"
                     and rule_done(variant, params, ep[0]) and int(ep[0]["correct"]))
            fd = sum(1 for (c, s, d), ep in test_eps.items() if d == 1.0 and c == "absent" and rule_done(variant, params, ep[0]))
            ppo = []
            for ts in TRAIN_SEEDS:
                pol = PPO.load(models / f"{variant}_lam{lam}_s{ts}.zip", device="cpu")
                r = []
                for ep in train_eps.values():
                    dd, k, row = decide(pol, ep, variant, observation_v1)
                    r.append(-LOOK_COST * k + ((1.0 if int(row["correct"]) else -lam) if dd == "DONE" else 0.0))
                ppo.append(float(np.mean(r)))
            rows.append(dict(variant=variant, lam=lam, ppo_train_reward_s0=round(ppo[0], 4), ppo_train_reward_s1=round(ppo[1], 4),
                             ppo_train_reward_s2=round(ppo[2], 4), rule_train_reward=round(rule_r, 4),
                             rule=params[0] if variant == "confidence" else f"named>={params[0]} |az|<={params[1]}",
                             rule_test_present_correct=pc, rule_test_absent_false_done=fd))
            print(f"   {variant:10s} lambda {lam:>2}: PPO v1 training reward {', '.join(f'{x:+.3f}' for x in ppo)}   "
                  f"best simple rule {rule_r:+.3f} ({rows[-1]['rule']}): test {pc}/20 correct, {fd}/20 false done")
    out = P.OLD / "part2_v1" / "diagnosis.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"-> {out}")
    return 0


# =============================================================================
# 5. The learned agent LIVE in the simulator, as a fourth agent in Part 1's conditions.
# =============================================================================
def rl_look(body, eyes, words, policy, variant, trace=None):
    """project.look with the hand-written verdict replaced by the learned policy. Returns (ok, message, info)."""
    from soc4180 import agent

    colour = next((w for w in P.re.findall(r"[a-z]+", words.lower()) if w in agent.COLOUR_WORDS), None)
    if colour is None:
        return False, f"refused: no colour I know in \"{words.strip()}\"", {}
    P.turn(body, eyes, words, P.LOOK_SECONDS)
    for k in range(EXTRA_LOOKS + 1):
        if k:
            P.turn(body, eyes, words, LOOK_MORE_SECONDS)
        s = sense(eyes, words, colour)
        a = int(policy.predict(observation(s, k, variant), deterministic=True)[0])
        if trace is not None:
            trace.append((k, s, ACTION_NAMES[a]))
        info = dict(colour=colour, seen=s["seen"], peak=s["peak"], net_az_deg=s["az_deg"], looks=k)
        if not body.standing:
            return False, "fell over while turning", info
        if a == DONE:
            return True, f"done after {k} extra look(s): {colour} (peak {s['peak']:.2f}, hue {s['named']:.2f})", info
        if a == REFUSE:
            return False, f"refused after {k} extra look(s): hue {s['named']:.2f} of {colour}, peak {s['peak']:.2f}", info
    return False, f"refused: still unsure after {EXTRA_LOOKS} extra looks", info


def rl_scene(body, eyes, policy, variant, condition, seed, instruction=None, trace=None):
    """Part 1's run_scene with the learned agent's verdict plugged in. One row of rl_live.csv."""
    row = P.run_scene(body, eyes, condition, seed, f"rl_{variant}", instruction=instruction,
                      look_fn=lambda b, e, w: rl_look(b, e, w, policy, variant, trace))
    keep = ("condition", "seed", "agent", "instruction", "done", "correct", "false_done", "looks",
            "true_err_deg", "hand", "correct_hand", "said")
    return {k: row[k] for k in keep}


def load_chosen():
    from stable_baselines3 import PPO

    v, lam, ts = CHOSEN
    return PPO.load(model_path(v, lam, ts), device="cpu"), v


def live(body, eyes, seeds=20):
    policy, variant = load_chosen()
    rows, t0 = [], time.time()
    for cond in P.CONDITIONS:
        for seed in range(1, seeds + 1):
            rows.append(rl_scene(body, eyes, policy, variant, cond, seed))
        print(f"   {cond:16s} done ({time.time() - t0:4.0f} s)")
    with (P.PART2 / "rl_live.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    lines = [f"\nLIVE: policy {CHOSEN} in MuJoCo, Part 1's conditions, seeds 1-{seeds} -> rl_live.csv",
             f"{'condition':16s} {'done':>6} {'correct':>8} {'false done':>11} {'hand up':>8} {'right hand':>11} {'looks':>6}"]
    for cond in P.CONDITIONS:
        rs = [r for r in rows if r["condition"] == cond]
        lines.append(f"{cond:16s} {sum(r['done'] for r in rs):3d}/{seeds} {sum(r['correct'] for r in rs):5d}/{seeds} "
                     f"{sum(r['false_done'] for r in rs):8d}/{seeds} {sum(1 for r in rs if r['hand']):5d}/{seeds} "
                     f"{sum(r['correct_hand'] for r in rs):8d}/{seeds} {sum(int(r['looks'] or 0) for r in rs):6d}")
    # (d) the cache is faithful: the same decisions live as in the cached evaluation
    cached = {(r["condition"], int(r["seed"])): r for r in P.read_csv(P.PART2 / "rl_results.csv")
              if r["agent"] == f"rl_{CHOSEN[0]}" and r["lam"] == str(CHOSEN[1]) and r["train_seed"] == str(CHOSEN[2])
              and float(r["dim"]) == 1.0}
    agree = sum(1 for r in rows if r["condition"] in ("present", "absent")
                and int(cached[(r["condition"], r["seed"])]["decision"] == "DONE") == r["done"]
                and int(cached[(r["condition"], r["seed"])]["looks"]) == int(r["looks"] or 0))
    lines.append(f"\n(d) live agrees with the cache (decision and looks) on {agree}/{2 * seeds} present + absent scenes: "
                 f"{'PASS' if agree >= 38 * seeds / 20 else 'FAIL'}")
    text = "\n".join(lines)
    print(text)
    # its own file: --evaluate rewrites rl_log.txt and must not erase the live check
    (P.PART2 / "rl_live_log.txt").write_text(text.lstrip("\n") + "\n", encoding="utf-8")


# =============================================================================
# 6. The demo: replay in the viewer.
# =============================================================================
def demo(body, eyes, args, instruction=None):
    import soc4180

    policy, variant = load_chosen()
    runs = []
    if instruction:
        runs.append(("present", 0, instruction))
    else:
        # prefer a scene where the learned agent looked again and got it right; none in our run, so the demo seed
        res = [r for r in P.read_csv(P.PART2 / "rl_results.csv")
               if float(r["dim"]) == 1.0 and r["condition"] == "present"]
        ver = {r["seed"]: r for r in res if r["agent"] == "verify"}
        pick = [r for r in res if r["agent"] == f"rl_{variant}" and r["lam"] == str(CHOSEN[1])
                and r["train_seed"] == str(CHOSEN[2]) and int(r["looks"]) > 0 and int(r["correct"])]
        pick.sort(key=lambda r: (int(ver[r["seed"]]["correct"]), int(r["seed"])))
        s = int(pick[0]["seed"]) if pick else args.demo_seed
        words = "look at the {c} ball, then raise the hand on that side"
        runs += [("two_step", s, words.format(c=NAMES[s % 4])),
                 ("two_step_absent", args.demo_seed, words.format(c=NAMES[args.demo_seed % 4]))]
    clips = []
    for cond, seed, words in runs:
        trace = []                                   # what the agent sensed at each look, and what it chose
        r = rl_scene(body, eyes, policy, variant, cond, seed, instruction=words, trace=trace)
        print(f"\nreplay {len(clips) + 1}: learned agent on {cond} (seed {seed}): \"{words}\"")
        for k, s, a in trace:
            print(f"   look {k}: peak {s['peak']:.2f}  hue of named colour {s['named']:.2f}  "
                  f"other colour {s['other']:.2f}  azimuth {s['az_deg']:+5.1f} deg  ->  {a}")
        print(f"   -> {r['said']}   (truth: ball {r['true_err_deg']:+.1f} deg from the middle; correct = {r['correct']})")
        clips.append((list(body.frames), body.balls.copy()))
    if args.no_viewer or soc4180.is_colab():
        return 0
    return P.play(body, clips)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for flag in ("build", "train", "evaluate", "live", "demo", "diagnose_v1"):
        ap.add_argument(f"--{flag.replace('_', '-')}", dest=flag, action="store_true")
    ap.add_argument("--say", default=None)
    ap.add_argument("--jobs", type=int, default=8, help="policies trained in parallel (--train)")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--demo-seed", type=int, default=3)
    args = ap.parse_args(argv)
    if args.diagnose_v1:
        return diagnose_v1()
    everything = not any((args.build, args.train, args.evaluate, args.live, args.demo, args.say))

    import torch
    torch.set_num_threads(4)                     # as project.py: fixes the float sums
    body = eyes = None
    if everything or args.build or args.live or args.demo or args.say:
        from soc4180 import agent
        body = agent.Body()
        eyes = agent.Eyes(body, P.CHECKPOINT)
    if everything or args.build:
        print("1. building the cache (training seeds 201-400, test seeds 1-20 at 6 light levels)")
        build(body, eyes)
    if everything or args.train:
        print("2. training PPO")
        train(args.jobs)
    if everything or args.evaluate:
        print("3. evaluating on the test scenes")
        evaluate()
    if everything or args.live:
        print("4. the chosen policy, live")
        live(body, eyes)
    if args.demo or args.say:
        return demo(body, eyes, args, args.say)
    return 0


if __name__ == "__main__":
    sys.exit(main())
