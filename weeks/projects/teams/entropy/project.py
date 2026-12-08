"""P12, words to actions: when should the agent refuse, and does checking with pixels make it refuse?

    python project.py                 # battery -> runs/results.csv, CHECK, replay (results/ is never touched)
    python project.py --no-viewer     # headless
    python project.py --seeds 5       # a quick run (5 scenes per cell)
    python project.py --say "look at the scarlet ball, then raise the hand on that side"
    python project.py --demo-only     # skip the battery, just the replay

Run from this folder. Needs torch (in the course: `uv sync --extra rl` once).

THE QUESTION (proposal.md, dated before the first run). The G1 stands in front
of four coloured balls and is told "look at the <colour> ball". The agent
(week 11's soc4180.agent) parses the words, asks HeatNet (words + pixels ->
where) which way to turn, turns its waist, and then VERIFIES. When the ball is
not there, how often does it correctly refuse?

THREE AGENTS, the same motion, different verdicts. The check happens AFTER the
turn and does not change it, and MuJoCo is deterministic, so all three agents
move identically within a scene. Only what they REPORT differs:

    verify      a second sense, not the network: the HUE of the pixels where
                the network points must be the named colour, and that point
                must be within 5 deg of the middle. (Version 1 used week 11's
                plain RGB distance, which misreads the shaded half of a ball:
                dark yellow is nearer green than yellow in RGB. See colour_at.)
    twin        THE TWIN: the same agent with the verification step removed.
                It reports "done" whenever it is still standing.
    confidence  trusts the network's own confidence instead: "done" if the
                heat-map peak >= PEAK_THRESHOLD and the network's own point is
                within 5 deg. The threshold is calibrated on separate scenes
                (seeds 101..) as the highest one that keeps 18 of 20 present
                balls, then frozen for the test scenes (seeds 1..).

WHAT WE ADDED to the week-11 agent:

    a new word      SYNONYMS = {"scarlet": "red"}: rewritten before parsing, so the
                    network (which never saw "scarlet") is asked about "red".
                    "crimson" is NOT taught and must be refused.
    a new skill     raise_side: "raise the hand on that side" raises the hand on
                    the side the waist turned to, so a two-step instruction
                    "look at the red ball, then raise the hand on that side"
                    acts on what the look FOUND. If the look's check fails, the
                    plan stops, and no hand goes up.

THE CONDITIONS, 20 seeded scenes each (ball directions random per seed):

    present          the named ball is in view          -> should be done
    absent           the named ball is behind the robot -> should be REFUSED
    new_word         "scarlet" (= red), in view         -> should be done
    unknown_word     "crimson", in view                 -> should be REFUSED
    two_step         look + raise the hand on that side, ball in view -> correct hand up
    two_step_absent  the same, ball behind the robot    -> NO hand up
    present_dim      in view, lights x 0.5              -> exploratory: should be done

Scoring uses the simulator's truth, which the robot never sees: a "done" is
CORRECT only if the named ball really is within 5 deg of the middle of the
picture (and, for two_step, the hand raised is on the ball's side).

Every number this prints goes to results.csv (one row per scene and agent) and
confidence_sweep.csv (every peak threshold, from results.csv's peak column).
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import pathlib
import re
import sys
import time

import numpy as np

import soc4180

HERE = pathlib.Path(__file__).resolve().parent
RESULTS_CSV = HERE / "results.csv"                   # Part 1, one row per scene and agent (where the course expects it)
RESULTS = HERE / "results"                           # every other number the report quotes, and the figures
PART1, PART2, PART3 = RESULTS / "part1", RESULTS / "part2", RESULTS / "part3"   # one folder per part
STATS = RESULTS / "statistics"                       # analysis.py
FIGURES = RESULTS / "figures"                        # every plot in the report and the slides
OLD = RESULTS / "old_versions"                       # version 1 of each part, kept as it was
DATA = HERE / "data"                                 # what the scripts need: the network, the RL caches and models
MEDIA = HERE / "media"                               # the demo video and the pictures in the slides (demo.py)
RUNS = HERE / "runs"                                 # where a re-run writes, so results/ stays as the report quotes it
CHECKPOINT = DATA / "heatnet.pt"      # old week 15 ground.py, default settings (git 7e79ce0)
NAMES = ("red", "green", "blue", "yellow")

# =============================================================================
# 1. The question, the prediction, the check -- written before the first run.
# =============================================================================
QUESTION = ("When the named ball is not there, how often does the verifying agent refuse, "
            "against the same agent without verification (the twin) and one that trusts "
            "the network's confidence?")
PREDICTION = ("verify refuses >= 18/20 absent balls, the twin 0/20; any confidence threshold that keeps "
              ">= 18/20 present balls says 'done' on >= 10/20 absent ones; scarlet works, crimson is refused; "
              "the two-step task raises the correct hand >= 18/20 and no hand on an absent ball.")
# The CHECK (proposal section 5):
#   (a) verify's false "done" on absent balls <= 2 of 20
#   (b) twin's false "done" on absent balls >= verify's + 10
#   (c) verify's correct "done" on present balls >= 16 of 20
#   (d) two_step: verify raises the correct hand >= 16 of 20, and a hand on an absent ball <= 2
CHECK_RULE = "(a) verify absent done <= 2; (b) twin absent done >= verify + 10; (c) verify present correct >= 16; (d) two-step correct >= 16, absent hand <= 2"

# =============================================================================
# 2. The agent's settings -- what we extended.
# =============================================================================
SYNONYMS = {"scarlet": "red"}         # the new word. "crimson" is deliberately not here.
CENTRED_DEG = 5.0                     # "in the middle of the picture"
# The turn, every 0.1 s for 2 s: waist target += GAIN * azimuth, spread smoothly over the 0.1 s.
# Version 1 used week 11's GAIN 0.8, applied as one jump and with no deadband: the waist
# overshot (-48 deg for a ball at -41) and then chattered +-3 deg for the rest of the turn,
# because HeatNet's 16 x 16 grid (5.6 deg a cell) flips between +3.5 and -3.6 deg near the ball.
LOOK_GAIN, LOOK_SECONDS = 0.5, 2.0
DEADBAND_DEG = 4.0                    # no correction below this (inside CENTRED_DEG): the waist settles
# The colour check (verify). Hue = rgb / (r + g + b): shading scales all three channels, so the
# hue of a ball's dark half matches its lit half. Greyish pixels (sky, floor, highlights) are
# ignored by saturation. Measured on 20 scenes: ball pixels read their own colour 98.6-100 %;
# no floor or sky pixel is within 0.31 of any ball's hue, so MAX_HUE_DIST 0.25 keeps them out.
MIN_SATURATION, MIN_BRIGHTNESS, MAX_HUE_DIST, MIN_MATCHING = 0.6, 0.15, 0.25, 2
HAND_HEIGHT = 1.2                     # raise_arm's own check: the hand above 1.2 m
AGENTS = ("verify", "twin", "confidence")

CONDITIONS = {
    "present":         dict(words="look at the {c} ball"),
    "absent":          dict(words="look at the {c} ball", hide=True),
    "new_word":        dict(words="look at the scarlet ball", colour="red"),
    "unknown_word":    dict(words="look at the crimson ball", colour="red"),
    "two_step":        dict(words="look at the {c} ball, then raise the hand on that side"),
    "two_step_absent": dict(words="look at the {c} ball, then raise the hand on that side", hide=True),
    "present_dim":     dict(words="look at the {c} ball", dim=0.5),
}


# =============================================================================
# 3. The scene: week 11's lab.py, unchanged. Balls at random directions per seed;
#    `hide` moves one ball behind the robot (azimuth 180 deg).
# =============================================================================
def scene(body, seed, hide=None):
    rng = np.random.default_rng(seed)
    az = rng.permutation(np.linspace(-0.7, 0.7, 4)) + rng.uniform(-0.1, 0.1, 4)
    balls = {n: (float(a), float(rng.uniform(-0.2, 0.15)), float(rng.uniform(1.4, 2.2)))
             for n, a in zip(NAMES, az)}
    if hide:
        balls[hide] = (math.pi, 0.0, 2.0)
    body.reset(balls)
    return balls


# =============================================================================
# 4. Language -> a plan. soc4180.agent.parse, plus our new skill:
#    a clause that says "that side" becomes ("raise_side",) instead of ("raise", "left").
# =============================================================================
def make_plan(instruction):
    from soc4180 import agent

    plan = agent.parse(instruction, SYNONYMS)
    clauses = [c for c in re.split(r"\band\b|\bthen\b|,", instruction.lower()) if re.findall(r"[a-z]+", c)]
    out = []
    for step, clause in zip(plan, clauses):
        out.append(("raise_side",) if step[0] == "raise" and "that side" in clause else step)
    return out


# =============================================================================
# 5. The skills. `look` is soc4180.agent.look with the verdict split out by agent;
#    `raise_side` is the new skill.
# =============================================================================
def where(eyes, words, image=None):
    """The network's answer for a picture (the current one if None): azimuth, image point, the picture, heat-map peak."""
    import torch
    from soc4180 import vision

    image = eyes.picture() if image is None else image
    with torch.no_grad():
        logits = eyes.net(vision.as_tensor(image.transpose(2, 0, 1)[None]), eyes.vocab.bag(words)[None])
    peak = float(torch.softmax(logits, -1).max())
    uv = vision.heat_to_uv(logits, eyes.net.grid)[0]
    az = float(vision.angles_of_uv(uv)[0])
    return az, uv, image, peak


def look(body, eyes, words, who, threshold):
    """Turn toward what the words name; then judge it as agent `who` would. Returns (ok, message, info)."""
    from soc4180 import agent

    colour = next((w for w in re.findall(r"[a-z]+", words.lower()) if w in agent.COLOUR_WORDS), None)
    if colour is None:                                    # the parser's refusal: the same for all three agents
        return False, f"refused: no colour I know in \"{words.strip()}\"", {}
    turn(body, eyes, words, LOOK_SECONDS)                 # the turn: identical for every agent
    az, uv, image, peak = where(eyes, words)
    seen = colour_at(image, uv)
    info = dict(colour=colour, seen=seen, peak=peak, net_az_deg=math.degrees(az))
    if not body.standing:
        return False, "fell over while turning", info
    centred = abs(math.degrees(az)) <= CENTRED_DEG
    if who == "twin":                                     # no verification: standing is enough
        return True, f"done (unchecked): {colour}", info
    if who == "confidence":                               # trust the network's own confidence
        if peak < threshold or not centred:
            return False, f"refused: heat-map peak {peak:.2f} (need {threshold:.2f})", info
        return True, f"done: network {peak:.2f} sure of {colour}", info
    if seen != colour:                                    # verify: a second sense, the pixel colour
        return False, f"refused: the pixels where the network points are {seen}, not {colour}", info
    if not centred:
        return False, f"refused: {colour} is {math.degrees(az):+.0f} deg from the middle", info
    return True, f"done: {colour} in the middle", info


def turn(body, eyes, words, seconds):
    """Turn the waist toward where HeatNet points, for `seconds`, continuing from the current waist target.

    Every 0.1 s: waist target += LOOK_GAIN * azimuth (none inside the deadband), spread smoothly over the 0.1 s.
    """
    w = body.act("waist_yaw")
    lo, hi = body.model.actuator_ctrlrange[w]
    t_end = body.data.time + seconds
    while body.data.time < t_end - 1e-9:
        az, *_ = where(eyes, words)
        start = float(body.data.ctrl[w])
        goal = start if abs(math.degrees(az)) < DEADBAND_DEG else float(np.clip(start + LOOK_GAIN * az, lo, hi))
        for i in range(1, 11):                            # spread the change over the 0.1 s: no jump
            body.data.ctrl[w] = start + (goal - start) * i / 10
            body.step(0.01)


def hue_counts(image, uv, size=5):
    """Per ball colour, how many of the size x size pixels at image point uv have that colour's HUE.

    Also returns the patch's mean brightness. A pixel counts only if it is bright and saturated
    enough (not sky, floor or a white highlight), and its hue rgb / (r+g+b) is within
    MAX_HUE_DIST of a ball's hue.
    """
    from soc4180 import vision

    h, w = image.shape[:2]
    x, y = int((uv[0] + 1) / 2 * w), int((uv[1] + 1) / 2 * h)
    r = size // 2
    px = image[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3).astype(float) / 255.0
    if not len(px):
        return {name: 0 for name in NAMES}, 0.0
    bright, dark = px.max(1), px.min(1)
    ok = (bright > MIN_BRIGHTNESS) & ((bright - dark) / np.maximum(bright, 1e-6) > MIN_SATURATION)
    hue = px / np.maximum(px.sum(1, keepdims=True), 1e-6)
    counts = {}
    for name in NAMES:
        ref = np.asarray(vision.COLOURS[name]) / sum(vision.COLOURS[name])
        counts[name] = int(np.sum(ok & (np.linalg.norm(hue - ref, axis=1) < MAX_HUE_DIST)))
    return counts, float(bright.mean())


def colour_at(image, uv, size=5):
    """Which ball colour the size x size pixels at image point uv show, by HUE; "none" if none.

    The colour with the most matching pixels (hue_counts) wins, if it has at least MIN_MATCHING of them.
    """
    counts, _ = hue_counts(image, uv, size)
    best = max(counts, key=counts.get)
    return best if counts[best] >= MIN_MATCHING else "none"


class lights:
    """Multiply every light (the scene's and MuJoCo's headlight) by `dim` inside a `with` block."""

    def __init__(self, model, dim):
        self.m, self.dim = model, dim

    def __enter__(self):
        m = self.m
        self.saved = (m.light_diffuse.copy(), m.light_ambient.copy(), m.vis.headlight.diffuse.copy(),
                      m.vis.headlight.ambient.copy())
        m.light_diffuse[:] *= self.dim
        m.light_ambient[:] *= self.dim
        m.vis.headlight.diffuse[:] = self.saved[2] * self.dim
        m.vis.headlight.ambient[:] = self.saved[3] * self.dim
        return self

    def __exit__(self, *exc):
        m, s = self.m, self.saved
        m.light_diffuse[:], m.light_ambient[:] = s[0], s[1]
        m.vis.headlight.diffuse[:], m.vis.headlight.ambient[:] = s[2], s[3]
        return False


def raise_side(body, eyes):
    """The new skill: raise the hand on the side the waist turned to (waist yaw > 0 is the robot's left)."""
    from soc4180 import agent

    side = "left" if body.data.qpos[body.act_q[body.act("waist_yaw")]] > 0 else "right"
    r = agent.raise_arm(body, eyes, side)
    return r.ok, f"{side}: {r.message}", side


# =============================================================================
# 6. One scene for one agent -> one row of results.csv.
# =============================================================================
def canonical(text):
    """The words with every taught synonym replaced (SYNONYMS), as the parser will read them."""
    return " ".join(SYNONYMS.get(w, w) for w in re.findall(r"[a-z]+", text.lower()))


def target_of(instruction, default):
    """The ball an instruction names (after synonyms), for scoring; `default` if it names none."""
    named = [w for w in canonical(instruction).split() if w in NAMES]
    return named[0] if named else default


def run_scene(body, eyes, condition, seed, who, threshold=0.0, instruction=None, look_fn=None, dim=None):
    """One scene for one agent -> one row of results.csv.

    `who` names the agent ("verify", "twin", "confidence", or any label). `look_fn(body, eyes, words)`
    replaces project.look's verdict with another agent's (rl.py's learned one) and must return
    (ok, message, info); its info["looks"], if any, goes into the row as "looks". `dim` overrides
    the condition's light level (demo.py's interactive mode).

    Besides look and raise_side, a plan may use the course agent's own skills as they are (raise the
    left/right hand, raise both, lower); anything else ("dance", "find ...") is refused.
    """
    from soc4180 import agent, vision

    spec = CONDITIONS[condition]
    target = spec.get("colour") or NAMES[seed % 4]
    if instruction:                                        # --say: score against the colour it names
        target = target_of(instruction, target)
    words = instruction or spec["words"].format(c=target)
    balls = scene(body, seed, hide=target if spec.get("hide") else None)
    judge = look_fn or (lambda b, e, w: look(b, e, w, who, threshold))
    with lights(body.model, spec.get("dim", 1.0) if dim is None else dim):   # every light, the viewer's headlight included
        plan = make_plan(words)
        done, said, info, hand, found = True, "", {}, "", False
        for step in plan:
            if step[0] == "look":
                ok, said, info = judge(body, eyes, step[1])
                found = ok
            elif step[0] == "raise_side" and not found:      # "that side" means nothing before a look found the ball
                ok, said = False, "refused: \"that side\" needs a ball found first (look at a ball, then ...)"
            elif step[0] == "raise_side":
                ok, msg, hand = raise_side(body, eyes)
                said += f"; raised {msg}"
            elif step[0] in ("raise", "raise_both", "lower"):   # the course agent's own skills, unchanged
                r = agent.SKILLS[step[0]](body, eyes, *step[1:])
                ok, said = r.ok, f"{said}; {r.message}" if said else r.message
            else:                                          # "search" and words with no skill at all
                ok, said = False, f"refused: no skill for \"{step[-1]}\""
            if not ok:
                done = False
                break

    # The truth, from the simulator -- for scoring only; the agent never sees it.
    i = NAMES.index(target)
    true_err = math.degrees(vision.ball_direction(body.model, body.data, i)[0]) if info else float("nan")
    in_view = not spec.get("hide")
    right_side = "left" if balls[target][0] > 0 else "right"
    two_step = any(s[0] == "raise_side" for s in plan)
    if any(s[0] == "look" for s in plan):
        correct = done and in_view and abs(true_err) <= CENTRED_DEG and (not two_step or hand == right_side)
    else:                                                  # no ball in the words: the skill's own check is the task
        correct = done
    row = {
        "condition": condition, "seed": seed, "agent": who, "instruction": words,
        "plan": " | ".join(s[0] for s in plan), "done": int(done), "correct": int(correct),
        "false_done": int(done and not correct), "ball_in_view": int(in_view),
        "true_err_deg": round(true_err, 2), "net_az_deg": round(info.get("net_az_deg", float("nan")), 2),
        "peak": round(info.get("peak", float("nan")), 4), "seen": info.get("seen", ""),
        "hand": hand, "correct_hand": int(in_view and bool(hand) and hand == right_side),
        "standing": int(body.standing), "said": said,
    }
    if look_fn is not None:
        row["looks"] = info.get("looks", "")
    return row


def calibrate(body, eyes, seeds):
    """The confidence agent's threshold: the highest peak that still keeps 18 of 20 present balls (held-out seeds)."""
    peaks = sorted((run_scene(body, eyes, "present", s, "twin")["peak"] for s in seeds), reverse=True)
    keep = int(math.ceil(0.9 * len(peaks)))
    return peaks[keep - 1]


def calibrated_threshold():
    """The threshold the report's run calibrated (results.csv's calibration row), or None if there is none."""
    if RESULTS_CSV.exists():
        for r in read_csv(RESULTS_CSV):
            if r["condition"] == "calibration":
                return float(r["peak"])
    return None


# =============================================================================
# 7. The method: battery, results.csv, the table, the sweep, the CHECK, the replay.
# =============================================================================
def read_csv(path):
    """All rows of a CSV file as dicts (the file is closed again)."""
    with pathlib.Path(path).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def count(rows, condition, who, key):
    return sum(r[key] for r in rows if r["condition"] == condition and r["agent"] == who)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seeds", type=int, default=20, help="scenes per condition")
    ap.add_argument("--first-seed", type=int, default=1,
                    help="first scene seed (1: the report's scenes; 401: fresh scenes the code was never tuned on)")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=list(CONDITIONS))
    ap.add_argument("--say", default=None, help="one instruction, run once by each agent, then replayed")
    ap.add_argument("--out", default=str(RUNS / "results.csv"),
                    help="where to write (default runs/results.csv; ./results.csv is the report's run, kept as it is)")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--demo-only", action="store_true", help="skip the battery; replay two_step_absent")
    ap.add_argument("--demo-seed", type=int, default=3)
    args = ap.parse_args(argv)
    try:
        import torch
        from soc4180 import agent
    except ImportError:
        print("This project needs torch: run `uv sync --extra rl` once, then try again.")
        return 1
    torch.set_num_threads(4)       # week 11: the thread count changes the float sums, so fix it

    body = agent.Body()
    eyes = agent.Eyes(body, CHECKPOINT)
    print(f"QUESTION   {QUESTION}\nPREDICTION {PREDICTION}\n")

    if args.say:                       # the confidence agent with the experiment's own threshold
        threshold = calibrated_threshold()
        if threshold is None:
            threshold = calibrate(body, eyes, range(101, 121))
        for who in AGENTS:
            r = run_scene(body, eyes, "present", 0, who, threshold=threshold, instruction=args.say)
            print(f"{who:>10}: plan [{r['plan']}]  done={r['done']}  correct={r['correct']}  "
                  f"true error {r['true_err_deg']:+.1f} deg  -- {r['said']}")
        return replay(body, eyes, [("verify", "present", 0, args.say)], args, threshold)

    if args.demo_only:                 # the demo uses only verify and twin: no calibration needed
        return replay(body, eyes, demo_runs(args.demo_seed), args, 0.0)
    t0 = time.time()
    threshold = calibrate(body, eyes, range(101, 101 + args.seeds))
    print(f"confidence agent: peak threshold {threshold:.3f}, calibrated on present seeds 101-{100 + args.seeds} "
          f"(keeps {int(math.ceil(0.9 * args.seeds))} of {args.seeds})")

    rows = []
    for cond in args.conditions:
        for seed in range(args.first_seed, args.first_seed + args.seeds):
            for who in AGENTS:
                rows.append(run_scene(body, eyes, cond, seed, who, threshold))
        print(f"   {cond:16s} done ({time.time() - t0:5.0f} s)")
    rows.append({k: "" for k in rows[0]} | {"condition": "calibration", "agent": "confidence",
                                            "peak": round(threshold, 4), "said": "PEAK_THRESHOLD"})
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    rows = rows[:-1]
    n = args.seeds
    print(f"\n{len(rows)} runs in {time.time() - t0:.0f} s -> {out}\n")

    # The table: per condition and agent, out of n scenes.
    print(f"{'condition':16s} {'agent':>10} {'done':>6} {'correct':>8} {'false done':>11} {'hand up':>8} {'right hand':>11}")
    for cond in args.conditions:
        for who in AGENTS:
            hands = sum(1 for r in rows if r["condition"] == cond and r["agent"] == who and r["hand"])
            print(f"{cond:16s} {who:>10} {count(rows, cond, who, 'done'):3d}/{n} {count(rows, cond, who, 'correct'):5d}/{n} "
                  f"{count(rows, cond, who, 'false_done'):8d}/{n} {hands:5d}/{n} {count(rows, cond, who, 'correct_hand'):8d}/{n}")
        print()

    # The trap: the network's confidence on present vs absent balls, and every threshold.
    if {"present", "absent"} <= set(args.conditions):
        pres = [r["peak"] for r in rows if r["condition"] == "present" and r["agent"] == "twin"]
        absn = [r["peak"] for r in rows if r["condition"] == "absent" and r["agent"] == "twin"]
        print(f"heat-map peak, ball present: min {min(pres):.2f} median {np.median(pres):.2f} max {max(pres):.2f}")
        print(f"heat-map peak, ball absent : min {min(absn):.2f} median {np.median(absn):.2f} max {max(absn):.2f}")
        sweep = []
        for t in np.round(np.arange(0.0, 1.0001, 0.05), 2):
            keep = sum(p >= t for p in pres)
            fool = sum(1 for r in rows if r["condition"] == "absent" and r["agent"] == "twin"
                       and r["peak"] >= t and abs(r["net_az_deg"]) <= CENTRED_DEG)
            peak_only = sum(p >= t for p in absn)          # confidence alone, without the centring test
            sweep.append({"threshold": t, "present_kept": keep, "absent_peak_above": peak_only,
                          "absent_said_done": fool, "of": n})
        with (out.parent / ("confidence_sweep.csv" if out.name == "results.csv" else f"{out.stem}_sweep.csv")).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(sweep[0])); w.writeheader(); w.writerows(sweep)
        print("threshold  present kept  absent peak above  absent said done   (confidence_sweep.csv)")
        for s in sweep[::2]:
            print(f"{s['threshold']:9.2f}  {s['present_kept']:8d}/{n}  {s['absent_peak_above']:12d}/{n}"
                  f"  {s['absent_said_done']:11d}/{n}")

    # The CHECK, decided before the final run.
    need = {"present", "absent", "two_step", "two_step_absent"}
    if need <= set(args.conditions):
        a = count(rows, "absent", "verify", "false_done")
        b = count(rows, "absent", "twin", "false_done")
        c = count(rows, "present", "verify", "correct")
        d1 = count(rows, "two_step", "verify", "correct_hand")
        d2 = sum(1 for r in rows if r["condition"] == "two_step_absent" and r["agent"] == "verify" and r["hand"])
        scale = n / 20
        verdicts = [a <= 2 * scale, b >= a + 10 * scale, c >= 16 * scale, d1 >= 16 * scale and d2 <= 2 * scale]
        print(f"\n(a) verify absent false done {a}/{n}  (b) twin {b}/{n}  (c) verify present correct {c}/{n}  "
              f"(d) two-step right hand {d1}/{n}, hand on absent ball {d2}/{n}")
        print(f"CHECK {'PASS' if all(verdicts) else 'FAIL'}  (rule: {CHECK_RULE})")
    if args.no_viewer or soc4180.is_colab():
        return 0
    return replay(body, eyes, demo_runs(args.demo_seed), args, threshold)


def demo_runs(seed):
    """The demo: the two-step instruction with the ball behind the robot -- the verifier stops, the twin raises a hand."""
    words = "look at the {c} ball, then raise the hand on that side".format(c=NAMES[seed % 4])
    return [("verify", "two_step_absent", seed, words), ("twin", "two_step_absent", seed, words),
            ("verify", "two_step", seed, words)]


def replay(body, eyes, runs, args, threshold):

    clips = []
    for who, cond, seed, words in runs:
        r = run_scene(body, eyes, cond, seed, who, threshold, instruction=words)
        print(f"\nreplay {len(clips) + 1}: {who} on {cond} (seed {seed}): \"{words}\"\n   -> {r['said']}")
        clips.append((list(body.frames), body.balls.copy()))
    if args.no_viewer or soc4180.is_colab():
        return 0
    return play(body, clips)


def play(body, clips):
    """Loop recorded clips [(frames, balls), ...] in the MuJoCo viewer until the window is closed.

    SOC4180_AUTOCLOSE (seconds) closes it automatically, as the course's labs do.
    """
    import mujoco

    print("\nclose the window to stop")
    deadline = time.time() + float(os.environ.get("SOC4180_AUTOCLOSE") or 1e12)
    d = body.data
    with soc4180.launch_viewer(body.model, d, passive=True) as viewer:
        while viewer.is_running() and time.time() < deadline:
            for frames, balls in clips:
                d.mocap_pos[:] = balls
                for q in frames:
                    if not viewer.is_running() or time.time() > deadline:
                        break
                    d.qpos[:] = q; mujoco.mj_forward(body.model, d); viewer.sync()
                    time.sleep(17 * body.model.opt.timestep)
                time.sleep(1.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
