"""P12, part 3: the G1 learns WHEN TO STOP LOOKING (sequential RL with PPO), not only what to report.

    python scripts/stop.py             # everything: cache, train, evaluate, live check, CHECK (about 15 min)
    python scripts/stop.py --build     # 1. every scene's turn, observed every 0.1 s for 3 s -> data/stop_cache.csv
    python scripts/stop.py --train     # 2. PPO: 2 agents x 4 lambdas x 3 seeds, in parallel -> data/models_part3/
    python scripts/stop.py --evaluate  # 3. PPO, the fixed 2 s schedule, the best sequential rule, the oracle
                                       #    -> results/part3/stop_results.csv, stop_training.csv, stop_log.txt
    python scripts/stop.py --live      # 4. the chosen policy LIVE in MuJoCo, tick by tick -> results/part3/stop_live_log.txt
    python scripts/stop.py --say "look at the scarlet ball"  # one instruction, printed tick by tick

WHY A PART 3. Parts 1 and 2 turn for a fixed 2 s and then decide once. After the turn the ball is
already centred, so Part 2's LOOK was never worth its cost (prediction R3 failed) and its decision was
close to a one-step bandit. A probe showed the named ball is centred after about 0.3 s: most of the
2 s is waiting. Here the agent decides at EVERY 0.1 s of the turn, from the very first picture:

    LOOK    turn 0.1 s more, observe again    reward -TICK_COST
    DONE    report success                    +1 if the named ball is within 5 deg of the middle, else -LAMBDA
    REFUSE  report failure                    0
    after HORIZON looks (3.0 s) the episode ends as a refusal.

On the first picture the ball is almost never centred, so DONE there is almost always wrong: the
agent must learn to LOOK, and then to STOP. That is optimal stopping (Wald's sequential test): each
look costs time and buys certainty. Proposal section 11 has the predictions, dated before the first run.

THE CACHE. The turn does not depend on the decision (LOOK continues it, DONE/REFUSE end it), and MuJoCo
is deterministic, so each scene's 31 observations are simulated once; `--live` checks that claim.

THE YARDSTICKS. (1) the fixed schedule: Part 1's verifier rule after 2.0 s (it pays 20 looks);
(2) the best simple sequential rule, fitted on the training scenes by the same reward:
"DONE at the first tick with hue >= a, |azimuth| <= b deg, movement <= d deg; else refuse at tick tau";
(3) the oracle, which knows the truth: DONE at the first correct tick, else refuse at once. No policy
can earn more than the oracle, so "PPO's reward / oracle's reward" says how close to optimal it is.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in scripts/)
sys.path.insert(0, str(ROOT))
import project as P  # noqa: E402
import rl  # noqa: E402

CACHE = P.DATA / "stop_cache.csv"
MODELS = P.DATA / "models_part3"
TICK, HORIZON, TICK_COST = 0.1, 30, 0.02
LAMBDAS, TRAIN_SEEDS, VARIANTS = rl.LAMBDAS, rl.TRAIN_SEEDS, rl.VARIANTS
DONE, REFUSE, LOOK = rl.DONE, rl.REFUSE, rl.LOOK
ACTION_NAMES = rl.ACTION_NAMES
CHOSEN = ("evidence", 10, 0)            # the policy run live: decided before training
STEPS = 300_000
SCHEDULE_TICKS = round(P.LOOK_SECONDS / TICK)        # Part 1's fixed 2 s turn = 20 looks
FIELDS = ("peak", "named", "other", "bright", "az_deg")


# =============================================================================
# 1. The observation: what the robot senses now, how much it is still turning, the time used.
# =============================================================================
def observation(ep, t, variant):
    s = ep[t]
    az = min(abs(float(s["az_deg"])) / 20.0, 1.5)
    moved = min(abs(float(s["az_deg"]) - float(ep[t - 1]["az_deg"])) / 20.0, 1.5) if t else 0.0
    if variant == "confidence":
        return np.array([rl.confidence(s["peak"]), az, moved, t / HORIZON], dtype=np.float32)
    return np.array([rl.confidence(s["peak"]), float(s["named"]), float(s["other"]), float(s["bright"]), az, moved,
                     t / HORIZON], dtype=np.float32)


# =============================================================================
# 2. The cache: each scene's turn observed every 0.1 s, with the truth at each tick.
# =============================================================================
def build(body, eyes):
    P.DATA.mkdir(exist_ok=True)
    rows, t0 = [], time.time()
    todo = rl.specs()                       # Part 2's scenes: train 201-400, test 1-20 x 6 lights, fresh 401-500
    for j, (split, cond, seed, dim) in enumerate(todo):
        target = P.NAMES[seed % 4]
        words = f"look at the {target} ball"
        P.scene(body, seed, hide=target if cond == "absent" else None)
        with P.lights(body.model, dim):
            for t in range(HORIZON + 1):
                if t:
                    P.turn(body, eyes, words, TICK)
                s = rl.sense(eyes, words, target)
                err, correct = rl.truth(body, target, cond == "present")
                rows.append(dict(split=split, condition=cond, seed=seed, dim=dim, t=t, colour=target,
                                 peak=round(s["peak"], 4), named=round(s["named"], 3), other=round(s["other"], 3),
                                 bright=round(s["bright"], 4), az_deg=round(s["az_deg"], 2), seen=s["seen"],
                                 true_err_deg=round(err, 2), correct=correct, standing=int(body.standing)))
        if (j + 1) % 200 == 0:
            print(f"   {j + 1}/{len(todo)} scenes ({time.time() - t0:.0f} s)", flush=True)
    with CACHE.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{len(todo)} scenes x {HORIZON + 1} observations in {time.time() - t0:.0f} s -> {CACHE}")


def episodes(split):
    """{(condition, seed, dim): [row at tick 0, 1, ..., HORIZON]} for one split."""
    eps = {}
    for r in P.read_csv(CACHE):
        if r["split"] == split:
            eps.setdefault((r["condition"], int(r["seed"]), float(r["dim"])), []).append(r)
    return eps


# =============================================================================
# 3. The environment PPO learns in, over the cache.
# =============================================================================
def make_env(eps, variant, lam, seed):
    import gymnasium as gym

    class StopEnv(gym.Env):
        def __init__(self):
            n = 4 if variant == "confidence" else 7
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
            self.action_space = gym.spaces.Discrete(3)
            self.eps = list(eps.values())
            self.rng = np.random.default_rng(seed)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.ep, self.t = self.eps[self.rng.integers(len(self.eps))], 0
            return observation(self.ep, 0, variant), {}

        def step(self, action):
            if action == LOOK:
                if self.t < HORIZON:
                    self.t += 1
                    return observation(self.ep, self.t, variant), -TICK_COST, False, False, {}
                return observation(self.ep, self.t, variant), -TICK_COST, True, False, {}     # out of time: refused
            reward = (1.0 if int(self.ep[self.t]["correct"]) else -float(lam)) if action == DONE else 0.0
            return observation(self.ep, self.t, variant), reward, True, False, {}

    return StopEnv()


def model_path(variant, lam, seed):
    return MODELS / f"{variant}_lam{lam}_s{seed}.zip"


CURRICULUM = (0.3,) + tuple(LAMBDAS)     # version 2: the price rises stage by stage


def train_chain(job):
    """Version 2: one PPO policy per (agent, seed), trained at a RISING price lambda, saved at each of LAMBDAS.

    Version 1 trained each lambda from scratch (results/old_versions/part3_v1/): at lambda >= 3, and for confidence only at
    every lambda, PPO settled on "refuse on the first picture". Early in training a random agent pays -lambda
    for a DONE before the turn ends and the tick cost for looking, so refusing at once (a sure 0) wins before
    it ever finds the reward behind a few looks: a local optimum. The curriculum starts where looking pays
    even for a random agent (lambda 0.3) and raises the price, so the agent only has to move its threshold.
    """
    from stable_baselines3 import PPO
    import torch

    variant, seed = job
    torch.set_num_threads(1)
    eps = episodes("train")
    agent = None
    for lam in CURRICULUM:
        env = make_env(eps, variant, lam, seed)
        if agent is None:
            agent = PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=[64, 64]), n_steps=2048, batch_size=256,
                        gamma=1.0, ent_coef=0.01, learning_rate=3e-4, seed=seed, device="cpu", verbose=0)
        else:
            agent.set_env(env)
        agent.learn(STEPS, reset_num_timesteps=False)
        if lam in LAMBDAS:
            agent.save(model_path(variant, lam, seed))
    return job


def train(jobs=8):
    from concurrent.futures import ProcessPoolExecutor

    MODELS.mkdir(parents=True, exist_ok=True)
    todo = [(v, s) for v in VARIANTS for s in TRAIN_SEEDS]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for variant, seed in pool.map(train_chain, todo):
            print(f"   {variant:10s} seed {seed}: lambda {', '.join(map(str, CURRICULUM))} ({time.time() - t0:5.0f} s)", flush=True)


# =============================================================================
# 4. The yardsticks and the evaluation.
# =============================================================================
def decide(policy, ep, variant):
    """One cached episode, deterministic policy -> (decision, stop tick)."""
    for t in range(HORIZON + 1):
        a = int(policy.predict(observation(ep, t, variant), deterministic=True)[0])
        if a != LOOK:
            return ACTION_NAMES[a], t
    return "REFUSE", HORIZON


def reward_of(ep, decision, t, lam):
    return -TICK_COST * t + ((1.0 if int(ep[t]["correct"]) else -lam) if decision == "DONE" else 0.0)


def schedule(ep, who="verify"):
    """Part 1's agents on the fixed 2 s schedule: decide once, at tick 20."""
    return ("DONE" if rl.rule(who, ep[SCHEDULE_TICKS], rl.part1_threshold()) else "REFUSE"), SCHEDULE_TICKS


def oracle(ep):
    """Knows the truth: DONE at the first correct tick, else refuse at once. The upper bound on reward."""
    first = next((t for t, r in enumerate(ep) if int(r["correct"])), None)
    return ("DONE", first) if first is not None else ("REFUSE", 0)


def arrays(eps):
    """The cache as (episodes x ticks) arrays, for fitting rules fast."""
    eps = list(eps.values())
    get = lambda k: np.array([[float(r[k]) for r in ep] for ep in eps])  # noqa: E731
    az = get("az_deg")
    moved = np.abs(np.diff(az, axis=1, prepend=az[:, :1]))
    return dict(peak=get("peak"), named=get("named"), az=np.abs(az), moved=moved, correct=get("correct"))


RULE_TAUS = (3, 5, 10, 20, 30)


def rule_grid(variant, A):
    if variant == "evidence":
        firsts = [round(a, 2) for a in np.arange(0.04, 1.0, 0.08)]
    else:
        firsts = sorted(set(np.round(np.quantile(A["peak"], np.linspace(0.3, 0.999, 40)), 4)))
    return [(a, b, d) for a in firsts for b in (2, 3, 4, 5, 6, 8) for d in (0.5, 1, 2, 5, 360)]


def rule_outcomes(variant, params, A):
    """For a sequential rule: per episode, (accepted?, stop tick, correct at that tick) for every tau at once."""
    a, b, d = params
    key = "named" if variant == "evidence" else "peak"
    ok = (A[key] >= a) & (A["az"] <= b) & (A["moved"] <= d)
    first = np.where(ok.any(1), ok.argmax(1), 10**6)
    return first, A["correct"][np.arange(len(first)), np.minimum(first, HORIZON)]


def rule_reward(first, corr, tau, lam):
    accept = first < tau
    return float(np.mean(np.where(accept, -TICK_COST * first + np.where(corr > 0, 1.0, -lam), -TICK_COST * tau)))


def fit_rule(eps, variant, lam):
    """The best simple sequential rule on the training scenes: ((a, b, d, tau), mean training reward)."""
    A = arrays(eps)
    best, best_r = None, -1e9
    for params in rule_grid(variant, A):
        first, corr = rule_outcomes(variant, params, A)
        for tau in RULE_TAUS:
            r = rule_reward(first, corr, tau, lam)
            if r > best_r:
                best, best_r = params + (tau,), r
    return best, best_r


def rule_decide(variant, params, ep):
    a, b, d, tau = params
    key = "named" if variant == "evidence" else "peak"
    for t in range(tau):
        moved = abs(float(ep[t]["az_deg"]) - float(ep[t - 1]["az_deg"])) if t else 0.0
        if float(ep[t][key]) >= a and abs(float(ep[t]["az_deg"])) <= b and moved <= d:
            return "DONE", t
    return "REFUSE", tau


def evaluate():
    from stable_baselines3 import PPO

    train_eps = episodes("train")
    held = {"test": episodes("test"), "fresh": episodes("fresh")}
    out, fits = [], []

    def add(agent, lam, ts, split, key, ep, d, t):
        c = int(d == "DONE" and int(ep[t]["correct"]))
        out.append(dict(agent=agent, lam=lam, train_seed=ts, split=split, condition=key[0], seed=key[1], dim=key[2],
                        decision=d, stop_s=round(t * TICK, 1), correct=c, false_done=int(d == "DONE" and not c)))

    for split, eps in held.items():
        for key, ep in sorted(eps.items()):
            add("schedule_verify", "", "", split, key, ep, *schedule(ep))
            add("oracle", "", "", split, key, ep, *oracle(ep))
    for variant in VARIANTS:
        for lam in LAMBDAS:
            params, rew = fit_rule(train_eps, variant, lam)
            fits.append(dict(agent=f"rule_{variant}", lam=lam, train_seed="", train_reward=round(rew, 4),
                             params="a={} |az|<={} moved<={} tau={}".format(*params)))
            for split, eps in held.items():
                for key, ep in sorted(eps.items()):
                    add(f"rule_{variant}", lam, "", split, key, ep, *rule_decide(variant, params, ep))
            for ts in TRAIN_SEEDS:
                policy = PPO.load(model_path(variant, lam, ts), device="cpu")
                tr = [reward_of(ep, *decide(policy, ep, variant), lam) for ep in train_eps.values()]
                fits.append(dict(agent=f"ppo_{variant}", lam=lam, train_seed=ts, train_reward=round(float(np.mean(tr)), 4),
                                 params=""))
                for split, eps in held.items():
                    for key, ep in sorted(eps.items()):
                        add(f"ppo_{variant}", lam, ts, split, key, ep, *decide(policy, ep, variant))
    for name, rows in (("stop_results.csv", out), ("stop_training.csv", fits)):
        with (P.PART3 / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    report(out, fits)


def summarise(out, agent, lam, ts, split, dim=1.0):
    """Counts and times for one agent on one split at one light level."""
    rs = [r for r in out if r["agent"] == agent and r["split"] == split and float(r["dim"]) == dim
          and (lam is None or str(r["lam"]) == str(lam)) and (ts is None or str(r["train_seed"]) == str(ts))]
    pres = [r for r in rs if r["condition"] == "present"]
    absn = [r for r in rs if r["condition"] == "absent"]
    lam_v = float(lam) if lam not in (None, "") else 10.0
    rew = [(-TICK_COST * float(r["stop_s"]) / TICK) + ((1.0 if int(r["correct"]) else -lam_v) if r["decision"] == "DONE" else 0.0)
           for r in rs]
    return dict(n=len(pres), ok=sum(int(r["correct"]) for r in pres), fd=sum(int(r["false_done"]) for r in absn),
                t_present=float(np.mean([float(r["stop_s"]) for r in pres])) if pres else float("nan"),
                t_absent=float(np.mean([float(r["stop_s"]) for r in absn])) if absn else float("nan"),
                reward=float(np.mean(rew)) if rew else float("nan"))


def median_over_seeds(out, agent, lam, split, dim=1.0):
    per = [summarise(out, agent, lam, ts, split, dim) for ts in TRAIN_SEEDS]
    return {k: float(np.median([p[k] for p in per])) for k in per[0]}, per


def report(out, fits):
    lines = []
    say = lines.append
    say("PART 3: when to stop looking. Decisions every 0.1 s from the first picture; LOOK costs 0.02 a tick.")
    say("PPO: median of 3 training seeds. 'test' = seeds 1-20, 'fresh' = 401-500, light x 1. Times in seconds.")
    say("reward = mean reward per scene at that lambda (schedule and oracle scored at lambda 10 in the header rows).\n")
    head = f"{'agent':18s} {'lambda':>6}  {'ok':>4} {'FD':>3} {'t ok':>5} {'t abs':>5} {'reward':>7}   " \
           f"{'ok':>4} {'FD':>4} {'t ok':>5} {'t abs':>5} {'reward':>7} {'of oracle':>9}"
    say(f"{'':18s} {'':>6}  {'test (of 20 + 20)':^29s}   {'fresh (of 100 + 100)':^46s}")
    say(head)

    def line(name, lam, s, f, oracle_r):
        frac = f["reward"] / oracle_r if oracle_r > 0 else float("nan")
        say(f"{name:18s} {str(lam):>6}  {s['ok']:4.0f} {s['fd']:3.0f} {s['t_present']:5.2f} {s['t_absent']:5.2f} {s['reward']:+7.3f}   "
            f"{f['ok']:4.0f} {f['fd']:4.0f} {f['t_present']:5.2f} {f['t_absent']:5.2f} {f['reward']:+7.3f} {frac:9.0%}")

    o_s, o_f = summarise(out, "oracle", None, None, "test"), summarise(out, "oracle", None, None, "fresh")
    line("oracle (truth)", "", o_s, o_f, o_f["reward"])
    line("schedule 2 s", 10, summarise(out, "schedule_verify", None, None, "test"),
         summarise(out, "schedule_verify", None, None, "fresh"), o_f["reward"])
    converged, total = 0, 0
    keep = {}
    for variant in VARIANTS:
        say("")
        for lam in LAMBDAS:
            rule_r = next(f["train_reward"] for f in fits if f["agent"] == f"rule_{variant}" and f["lam"] == lam)
            ppo_r = [f["train_reward"] for f in fits if f["agent"] == f"ppo_{variant}" and f["lam"] == lam]
            converged += sum(r >= rule_r - 0.02 for r in ppo_r)
            total += len(ppo_r)
            s, _ = median_over_seeds(out, f"ppo_{variant}", lam, "test")
            f, _ = median_over_seeds(out, f"ppo_{variant}", lam, "fresh")
            keep[(variant, lam)] = (s, f)
            # the oracle's reward does not depend on lambda (it never says a false DONE)
            line(f"ppo_{variant}", lam, s, f, o_f["reward"])
            rs, rf = (summarise(out, f"rule_{variant}", lam, None, sp) for sp in ("test", "fresh"))
            prm = next(x["params"] for x in fits if x["agent"] == f"rule_{variant}" and x["lam"] == lam)
            line(f"  rule_{variant}", lam, rs, rf, o_f["reward"])
            say(f"{'':26s}(rule: {prm}; training reward rule {rule_r:+.3f}, PPO {', '.join(f'{r:+.3f}' for r in ppo_r)})")
    say(f"\nCONVERGENCE: {converged}/{total} PPO policies reach the best sequential rule's training reward (within 0.02).")

    say("\nLight sweep (test seeds 1-20 at each light; lambda 10, PPO median of 3 seeds): ok/20, false done/20, mean time on present")
    for dim in rl.TEST_DIMS:
        cells = []
        for agent, lam in (("schedule_verify", None), ("ppo_evidence", 10), ("rule_evidence", 10), ("ppo_confidence", 10)):
            s = median_over_seeds(out, agent, lam, "test", dim)[0] if agent.startswith("ppo") else summarise(out, agent, lam, None, "test", dim)
            cells.append(f"{agent + ' ' + str(lam or ''):>20s} {s['ok']:3.0f} {s['fd']:2.0f} {s['t_present']:4.2f}s")
        say(f"x{dim:3.1f} " + " ".join(cells))

    (s, f), (cs, _) = keep[("evidence", 10)], keep[("confidence", 10)]
    sched = summarise(out, "schedule_verify", None, None, "test")
    say(f"\nS1 faster: PPO evidence decides on present balls in {s['t_present']:.2f} s (schedule {sched['t_present']:.2f} s), "
        f"{s['ok']:.0f}/20 correct, {s['fd']:.0f}/20 false done (predicted <= 0.6 s, >= 18, <= 1): "
        f"{'HELD' if s['t_present'] <= 0.6 and s['ok'] >= 18 and s['fd'] <= 1 else 'FAILED'}")
    say(f"S2 refuses sooner: absent balls refused in {s['t_absent']:.2f} s (predicted <= 1.0 s): "
        f"{'HELD' if s['t_absent'] <= 1.0 else 'FAILED'}")
    s3 = cs["fd"] >= s["fd"] + 3 or cs["ok"] <= s["ok"] - 3
    say(f"S3 the trap: PPO confidence {cs['ok']:.0f}/20 correct, {cs['fd']:.0f}/20 false done: {'HELD' if s3 else 'FAILED'}")
    say(f"S4 converged: {converged}/{total} (predicted >= 20): {'HELD' if converged >= 20 else 'FAILED'}")
    frac = f["reward"] / o_f["reward"]
    say(f"S5 near the bound: PPO evidence earns {frac:.0%} of the oracle's reward on fresh scenes (predicted >= 85 %): "
        f"{'HELD' if frac >= 0.85 else 'FAILED'}")
    ok = [s["fd"] <= 2, s["ok"] >= 16, s["t_present"] <= 1.0]
    say(f"\n(a) absent false done {s['fd']:.0f}/20  (b) present correct {s['ok']:.0f}/20  (c) mean time on present "
        f"{s['t_present']:.2f} s")
    say(f"PART 3 CHECK (a-c) {'PASS' if all(ok) else 'FAIL'}   ((d), the live agreement, is printed by --live)")
    text = "\n".join(lines)
    print(text)
    (P.PART3 / "stop_log.txt").write_text(text + "\n", encoding="utf-8")


# =============================================================================
# 5. Live in MuJoCo: the chosen policy decides tick by tick while the robot turns.
# =============================================================================
def load_chosen():
    from stable_baselines3 import PPO

    v, lam, ts = CHOSEN
    return PPO.load(model_path(v, lam, ts), device="cpu"), v


def live_episode(body, eyes, policy, variant, words, colour, cond, seed, dim=1.0, show=False):
    """Run one scene live: sense, decide, turn 0.1 s, repeat. -> (decision, stop tick, correct, trace)."""
    P.scene(body, seed, hide=colour if cond == "absent" else None)
    seen, trace = [], []
    with P.lights(body.model, dim):
        for t in range(HORIZON + 1):
            if t:
                P.turn(body, eyes, words, TICK)
            s = rl.sense(eyes, words, colour)
            seen.append(s)
            a = int(policy.predict(observation(seen, t, variant), deterministic=True)[0])
            trace.append((t, s, ACTION_NAMES[a]))
            if show:
                print(f"   t={t * TICK:3.1f} s  peak {s['peak']:.3f}  hue {s['named']:.2f}  azimuth {s['az_deg']:+6.1f} deg"
                      f"  -> {ACTION_NAMES[a]}")
            if a != LOOK:
                err, correct = rl.truth(body, colour, cond == "present")
                return ACTION_NAMES[a], t, correct, err, trace
    err, correct = rl.truth(body, colour, cond == "present")
    return "REFUSE", HORIZON, correct, err, trace


def live(body, eyes, seeds=20):
    policy, variant = load_chosen()
    cached = {(r["condition"], int(r["seed"])): r for r in P.read_csv(P.PART3 / "stop_results.csv")
              if r["agent"] == f"ppo_{variant}" and r["lam"] == str(CHOSEN[1]) and r["train_seed"] == str(CHOSEN[2])
              and r["split"] == "test" and float(r["dim"]) == 1.0}
    agree, lines = 0, []
    for cond in ("present", "absent"):
        for seed in range(1, seeds + 1):
            colour = P.NAMES[seed % 4]
            d, t, correct, _, _ = live_episode(body, eyes, policy, variant, f"look at the {colour} ball", colour, cond, seed)
            c = cached[(cond, seed)]
            same = d == c["decision"] and abs(t * TICK - float(c["stop_s"])) < 1e-6
            agree += same
            lines.append(f"{cond:8s} seed {seed:2d}: live {d:6s} at {t * TICK:3.1f} s   cache {c['decision']:6s} at "
                         f"{float(c['stop_s']):3.1f} s   {'same' if same else 'DIFFERENT'}")
    lines.append(f"\n(d) live agrees with the cache (decision and stop tick) on {agree}/{2 * seeds} scenes: "
                 f"{'PASS' if agree >= 38 * seeds / 20 else 'FAIL'}")
    text = f"LIVE: policy {CHOSEN} in MuJoCo, deciding every 0.1 s, test seeds 1-{seeds}, light x 1\n" + "\n".join(lines)
    print(text)
    (P.PART3 / "stop_live_log.txt").write_text(text + "\n", encoding="utf-8")


def say(body, eyes, words, hide=False, seed=0):
    from soc4180 import agent

    colour = next((w for w in P.re.findall(r"[a-z]+", P.canonical(words)) if w in agent.COLOUR_WORDS), None)
    if colour is None:
        print(f"refused: no colour I know in \"{words}\"")
        return 0
    policy, variant = load_chosen()
    print(f"\"{words}\" (seed {seed}, ball {'hidden' if hide else 'in view'}), policy {CHOSEN}:")
    d, t, correct, err, _ = live_episode(body, eyes, policy, variant, P.canonical(words), colour,
                                         "absent" if hide else "present", seed, show=True)
    print(f"-> {d} after {t * TICK:.1f} s   (truth: ball {err:+.1f} deg from the middle; correct = {correct})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for flag in ("build", "train", "evaluate", "live"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--say", default=None)
    ap.add_argument("--hide", action="store_true", help="with --say: hide the named ball")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    everything = not any((args.build, args.train, args.evaluate, args.live, args.say))

    import torch
    torch.set_num_threads(4)
    body = eyes = None
    if everything or args.build or args.live or args.say:
        from soc4180 import agent
        body = agent.Body()
        eyes = agent.Eyes(body, P.CHECKPOINT)
    if args.say:
        return say(body, eyes, args.say, args.hide, args.seed)
    if everything or args.build:
        print("1. building the cache (every 0.1 s for 3 s, Part 2's scenes)")
        build(body, eyes)
    if everything or args.train:
        print("2. training PPO")
        train(args.jobs)
    if everything or args.evaluate:
        print("3. evaluating")
        evaluate()
    if everything or args.live:
        print("4. the chosen policy, live")
        live(body, eyes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
