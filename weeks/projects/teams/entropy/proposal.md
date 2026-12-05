# Project proposal (one page)

**Team:** Entropy · **Members:** Nigmanxodjayev Turgunpulat (team leader), Axmedov Jasurbek, Sayfillayev Sardorbek, Yorqulov Abdulvoris · **Catalogue entry:** P12 · **Date:** 2026-11-27
(the predictions below were written before the first run of `project.py`)

## 1. The question (one sentence)

> When the G1 is told "look at the <colour> ball" and the ball is **not there**, how
> often does the verifying agent correctly refuse, compared with the same agent without
> its verification step and with an agent that trusts the network's own confidence?
> And does the answer carry through a new word ("scarlet") and a new two-step skill
> ("look at the red ball, then raise the hand on that side")?

The quantities that answer it, each a count out of 20 scenes:

- **false "done"**: the agent reports success although the named ball is not in view (lower is better)
- **correct "done"**: the agent reports success and the ball really is within 5 deg of the
  middle of the picture. The simulator measures this; the robot never sees it (higher is better)
- for the two-step skill: **correct hand raised** / **a hand raised on a ball that was not there**

## 2. The prediction (written before the first real run)

1. **Ball present:** verifier correct "done" >= 18 / 20; the twin also >= 18 / 20, because
   the check costs nothing when the ball is there (week 11: 2.0 deg error on trained phrasings).
2. **Ball absent:** the twin says "done" in 20 / 20, since it has no way to refuse. The verifier
   refuses >= 18 / 20, because the pixels where the network points are floor or another ball, not
   the named colour.
3. **Trusting confidence:** no threshold on the heat-map peak works. A threshold that keeps
   >= 18 / 20 present scenes still says "done" on >= 10 / 20 absent scenes, because week 11
   measured confident peaks (up to 0.98) for absent balls.
4. **New word:** "scarlet" (taught as a synonym of red) is carried out like "red" (>= 18 / 20).
   "crimson" (not taught) is refused 20 / 20 by every agent: the parser refuses before the network
   is asked.
5. **Two-step skill, the stretch:** with the ball present the verifier raises the correct hand in
   >= 18 / 20. With it absent the twin still raises a hand in 20 / 20, acting on a belief that
   was never true; the verifier raises none.
6. **Exploratory, lights x 0.5:** the verifier now refuses balls that are there (correct
   "done" <= 10 / 20), because its colour check compares against the ball's colour under
   full light. The twin's "done" count stays 20 / 20. This is the cost of a check:
   refusing when it should not.

## 3. The twin

The same agent, scenes, seeds and instructions, with **one** thing changed: the
verification step after the turn is removed. The twin reports "done" whenever it is
still standing. A third condition, *confidence*, replaces the pixel check with a
threshold on the network's heat-map peak. It is a second comparison, not the twin.

## 4. The experiment

- Starts from: `weeks/11-pixels-and-language/lab.py` (scenes, `colour_of`) and
  `soc4180.agent` (`Body`, `Eyes`, `look`, `raise_arm`, `parse`). The network is HeatNet as
  trained by the old week 15 `ground.py`, restored from git (commit 7e79ce0) into
  `checkpoints/heatnet.pt` (now `data/heatnet.pt`).
- Conditions: ball present / ball absent (moved behind the robot) / new word / unknown word /
  two-step present / two-step absent.
- Repeats: 20 seeded scenes per condition, with ball directions random per seed. 20 makes a
  difference of 2 / 20 visible, and the margins we predict are much wider than that.
- One scene takes about 1-3 s and the whole battery a few minutes (to be measured).

## 5. The check rule (draft; frozen before the final run)

> PASS if, over 20 scenes each: (a) the verifier's false "done" on absent balls <= 2,
> (b) the twin's false "done" on absent balls >= the verifier's + 10,
> (c) the verifier's correct "done" on present balls >= 16, and
> (d) the verifier raises the correct hand in the two-step task >= 16 and raises a hand
> on an absent ball <= 2.

## 6. Risks and the fallback

- The checkpoint does not load with the current package: retrain HeatNet (about a minute on the
  CPU, the old `ground.py` recipe).
- Raising an arm with the waist turned may topple the robot. Then the two-step task becomes
  "look, return the waist to 0, then raise", and we report that change.

---

# Addendum, Part 2: learning *when* to refuse with RL (2026-11-28)

(written before the first run of `rl.py`; Part 1's predictions, twin and CHECK above are unchanged)

## 7. The question

> Part 1's verifier refuses by a rule we wrote by hand (hue match and 5 deg). Can the G1
> **learn** when to refuse from reward alone (PPO, week 8), and what does it learn when the
> evidence it may use is only the network's confidence?

## 8. The MDP

After the standard 2 s turn, the agent observes what it can sense and picks an action:

- **observation (evidence agent, 6 numbers):** heat-map peak; the fraction of the 5 x 5 patch
  where the network points that has the named colour's hue; the largest fraction of any *other*
  ball colour; the patch's brightness; |network azimuth| / 20 deg; looks used / 3.
- **observation (confidence agent = the RL twin, 3 numbers):** peak, |azimuth| / 20 deg,
  looks used / 3. One change: the pixel evidence is removed.
- **actions:** `DONE`, `REFUSE`, `LOOK` (turn 0.5 s more, then observe again; at most 3).
- **reward:** `DONE` +1 if the named ball really is within 5 deg of the middle (simulator truth),
  else **-lambda**; `REFUSE` 0; `LOOK` -0.05. Theory: an agent that knows p = P(correct | what it
  sees) should say `DONE` only when p > lambda / (1 + lambda). So lambda *is* the answer to
  "when should it refuse", stated as a price.
- **training:** Stable-Baselines3 PPO (MlpPolicy 32 x 32), lambda in {1, 3, 10, 30}, 3 training
  seeds each, on **training scenes** (seeds 201-400) of present and absent balls, light x 1 and
  light x U(0.3, 1). Tested on **seeds 1-20**, the same scenes as Part 1, never seen in training.
- MuJoCo is deterministic, so each training scene's 4 possible observations (after 0, 1, 2, 3
  extra looks) are simulated once and cached; PPO then interacts with that cache. We check
  the cache is faithful by running the chosen policy **live** in the simulator on the test scenes.

## 9. Predictions

- **R1.** The evidence agent at lambda = 10 learns a refusal as good as the hand-written verifier:
  false "done" on absent balls <= 1/20, correct "done" on present balls >= 18/20.
- **R2. The trap, learned.** The confidence agent (the RL twin) has no lambda that gives both
  >= 16/20 present correct and <= 2/20 absent false "done". As lambda grows it gives up present
  balls rather than becoming safe.
- **R3.** `LOOK` is worth learning: the evidence agent recovers at least one present ball that the
  hand-written verifier refused (a turn that had not finished), and looks again on < 25 % of
  centred balls.
- **R4. A light sweep** (x 1.0, 0.7, 0.5, 0.3, 0.2, 0.1), never trained below 0.3: false "done"
  stays <= 1/20 at every light level for both the verifier and the evidence agent (a darker
  picture can only fail the hue test); correct "done" falls below 10/20 at x 0.1.

## 10. The check rule for Part 2 (frozen now)

> PASS if, on test seeds 1-20, for the evidence agent at lambda = 10 (median of 3 training seeds):
> (a) absent false "done" <= 2, (b) present correct >= 16, and (c) the confidence agent at the same
> lambda has absent false "done" >= (a) + 3 **or** present correct <= (b) - 3; and (d) the live run
> agrees with the cache on >= 38 of 40 scenes.

## 11. Part 3: when to stop looking (added 2026-12-04, before its first run)

Parts 1 and 2 always turn for 2 s and then decide once, so Part 2's `LOOK` was almost never useful
(prediction R3 failed) and its decision was close to a one-step bandit. A probe of 12 training scenes
(seeds 201-206) showed why: the named ball is centred after about 0.3 s, so most of the 2 s is waiting.
Part 3 makes the decision **at every 0.1 s of the turn**, from the first picture:

- **actions:** `LOOK` (turn 0.1 s more, reward -0.02), `DONE` (+1 if the named ball is within 5 deg,
  else -lambda), `REFUSE` (0). After 3.0 s (30 looks) the episode ends as a refusal.
- **observation:** Part 2's, plus how far the network's azimuth moved in the last 0.1 s (is the turn
  still going?) and the time used. The confidence agent again loses only the pixel evidence.
- **why this is harder RL:** saying `DONE` on the first picture is almost always wrong (the ball is not
  yet centred), so the agent must learn to look, and then to stop: an optimal-stopping problem with up to
  31 decisions, a trade of time against certainty (Wald's sequential test).
- **yardsticks:** the fixed 2 s schedule with the verifier's rule; the best simple *sequential* rule
  ("DONE at the first tick with hue >= a, |azimuth| <= b, movement <= d; refuse at tick tau"), fitted on
  the training scenes; and an **oracle** that knows the truth (DONE at the first correct tick), the upper
  bound on reward.

Predictions (lambda = 10, median of 3 training seeds, test seeds 1-20 at light x 1 unless stated):

- **S1. Faster.** PPO with evidence decides on present balls in <= 0.6 s on average (the schedule: 2.0 s),
  with absent false "done" <= 1/20 and present correct >= 18/20.
- **S2. Refuses sooner.** It refuses absent balls in <= 1.0 s on average.
- **S3. The trap again.** PPO with confidence only: absent false "done" >= evidence + 3, or present
  correct <= evidence - 3.
- **S4. Converged.** >= 20 of 24 PPO policies reach the best sequential rule's training reward (within 0.02).
- **S5. Near the bound.** PPO with evidence earns >= 85 % of the oracle's reward on the fresh scenes (401-500).

**Check rule for Part 3 (frozen now).** PASS if, for PPO with evidence at lambda = 10 (median of 3 seeds),
on test seeds 1-20 at light x 1: (a) absent false "done" <= 2, (b) present correct >= 16, (c) mean decision
time on present balls <= 1.0 s, and (d) the live run in MuJoCo agrees with the cache (decision and stop
tick) on >= 38 of 40 scenes.

**Addendum, 2026-12-04, after Part 3's first run and before its second.** Version 1 (each lambda trained
from scratch, `results/old_versions/part3_v1/`) FAILED the check: at lambda >= 3, and for confidence only at every lambda,
PPO learned to refuse on the first picture (reward 0), while the best sequential rule earns +0.23 to +0.31
on the training scenes. Only evidence at lambda 1 learned to look (98 % of the oracle's reward, 0.29 s).
Version 2 changes one thing: a curriculum, the price rising 0.3 -> 1 -> 3 -> 10 -> 30 within one training
run per agent and seed (300k steps per stage). Predictions S1-S5 and the check rule are NOT changed; both
versions are scored against them and reported.
