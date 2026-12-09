# P12. Words to actions: when should the robot refuse?

**Team:** Entropy · **Members:** Nigmanxodjayev Turgunpulat (team leader), Axmedov Jasurbek, Sayfillayev Sardorbek, Yorqulov Abdulvoris · **Catalogue entry:** P12 · **Date:** 2026-11-27 (Part 2 added 2026-11-28, Part 3 added 2026-12-04)

All numbers below come from `results.csv` (Part 1) and the CSV files in `results/`. Unless we say
otherwise, a test cell is 20 seeded scenes.

## 1. The question and the prediction

The question, copied from `proposal.md`:

> When the G1 is told "look at the <colour> ball" and the ball is **not there**, how often
> does the verifying agent correctly refuse, compared with the same agent without its
> verification step and with an agent that trusts the network's own confidence? And does
> the answer carry through a new word ("scarlet") and a new two-step skill ("look at the
> red ball, then raise the hand on that side")?

Our predictions, written before the first run, and what we got:

| # | prediction | measured | verdict |
| --- | --- | --- | --- |
| 1 | ball present: verify and twin both correct >= 18/20 | 19/20 and 19/20 | held |
| 2 | ball absent: twin says "done" 20/20, verify refuses >= 18/20 | twin 20/20 wrong "done", verify refused 20/20 | held |
| 3 | any confidence threshold that keeps >= 18/20 present balls says "done" on >= 10/20 absent ones | 4-8 of 20 | failed (but the problem is real, see section 4) |
| 4 | "scarlet" works >= 18/20, "crimson" refused 20/20 | 20/20 and 20/20 | held |
| 5 | two-step: right hand >= 18/20, no hand for an absent ball | 19/20 and 0/20 (twin: 20/20 hands) | held |
| 6 | lights x 0.5: verify correct <= 10/20 | 18/20 | failed |

Later we added Part 2 (RL learns when to refuse) and Part 3 (RL learns when to stop looking). Their
predictions were also written in the proposal before their first runs (proposal sections 9 and 11).

## 2. The setup

**Robot and scene.** We used week 11's scene: the G1 stands on its servos, with a 64 x 64 head
camera and four coloured balls at random directions for each seed. For "absent" scenes we move the
named ball behind the robot. For dim scenes we multiply every light, including the headlight, by 0.5.

**Agent.** We used `soc4180.agent` from the course: `parse` turns words into skills, the waist turns
to where HeatNet points (the course's 20k-parameter network), and `raise_arm` lifts a hand.

**What we added:**
- the new word "scarlet" (a synonym for red). We left "crimson" out on purpose, to test an unknown word;
- a new skill, "raise the hand on that side": the hand on the side the waist turned to. If the look
  failed its check, no hand goes up;
- a calmer turn (gain 0.5, small deadband), because week 11's turn kept shaking left and right;
- a colour check based on hue: after the turn we look at the 5 x 5 pixels where the network points and
  check that at least 2 of them have the named colour's hue. Hue does not change much with shading.

**What the agent can sense:** only its camera image and its waist angle. We use the simulator's
true ball position only to score the result: "done" counts as correct if the ball is within 5 deg of
the middle.

**Code we used:** `project.py` is built on week 11's `lab.py` and the course package `soc4180`.
Libraries (all from the course `uv.lock`): MuJoCo (Apache-2.0), Stable-Baselines3 and Gymnasium
(MIT), PyTorch (BSD), NumPy (BSD), Matplotlib, imageio (BSD). The G1 model is the course's
(`vendor/ubrain/g1_body`, Apache-2.0). Only for the documents, not for any result: python-pptx (MIT)
built our first draft of the slides and Python-Markdown (BSD) the PDF of this report.

**Mistakes we fixed along the way.** After the first full run we found three problems and fixed them
without changing the predictions or the check rule. Version 1 is kept in `results/old_versions/part1_v1/`.
1. The turn shook: in scene 3 the waist changed direction 14 times in 2 s. The calmer turn gives 0.
2. Our first colour check used RGB distance. It recognised a ball's own colour on only 25-37 % of
   its pixels, and 0 % in dim light. The hue check gets 87-100 % (`results/part1/why_pixels.csv`).
3. Our "dim" setting first forgot the headlight. Now every light is dimmed.

## 3. The twin

All three agents move in exactly the same way. The check happens after the turn, so only the answer
is different:

| agent | says "done" when |
| --- | --- |
| verify (ours) | the hue check finds the named colour where the network points, and that point is near the middle |
| twin | always, if it is still standing (the verification step removed, nothing else changed) |
| confidence | the network's peak is above a threshold. The threshold was set on separate scenes (seeds 101-120) |

## 4. The results

From `results.csv`, 20 scenes per cell (verify / twin / confidence):

| condition | "done" | correct | wrong "done" | hand raised |
| --- | ---: | ---: | ---: | ---: |
| ball present | 19 / 20 / 18 | 19 / 19 / 18 | 0 / 1 / 0 | |
| ball absent | 0 / 20 / 6 | 0 | 0 / 20 / 6 | |
| new word "scarlet" | 20 / 20 / 19 | 20 / 20 / 19 | 0 | |
| unknown word "crimson" | 0 | 0 | 0 | |
| two-step | 19 / 20 / 18 | 19 / 19 / 18 | 0 / 1 / 0 | 19 / 20 / 18 |
| two-step, ball absent | 0 / 20 / 6 | 0 | 0 / 20 / 6 | 0 / 20 / 6 |
| dim light (x 0.5) | 18 / 20 / 16 | 18 / 18 / 16 | 0 / 2 / 0 | |

Over these 140 scenes our verifier said a wrong "done" 0 times, the twin 44 times and the
confidence agent 12 times. When the ball was behind the robot, the twin raised a hand in all 20
scenes and the verifier never did.

![false done](results/figures/false_done.png)

**Does it hold on new scenes?** We ran the same code on 100 new seeds (401-500) that we never looked
at while building it (`results/part1/fresh/`). Wrong "done" counts: verifier 1, twin 208, confidence 73
(out of 700 runs). The one mistake was a dim scene where the colour was right but the network's
angle was 4.7 deg off. We also re-ran on a second laptop and on MuJoCo 4.0.1 (`results/part1/reruns/`).
A few scenes change between machines, but the result is the same.

**Why confidence is a trap.** After the turn, present balls have a peak between 0.51 and 1.00 and
absent balls between 0.21 and 0.94. The ranges overlap, so no threshold separates them. A threshold
of 0.50 keeps every present ball but says "done" for 8 of 20 absent ones. A threshold of 0.95 refuses
every absent ball but loses 6 present ones (`results/part1/confidence_sweep.csv`).

![confidence](results/figures/confidence.png)

## 5. The check

The rule from the proposal, written before the first run:

> PASS if (a) verify's wrong "done" on absent balls <= 2, (b) the twin's >= verify's + 10,
> (c) verify's correct "done" on present balls >= 16, (d) verify raises the correct hand in the
> two-step task >= 16 and a hand for an absent ball <= 2.

Output: **CHECK PASS**. It also passes on the other machines and on the 100 new scenes
((a) 0/100, (b) 100/100, (c) 99/100, (d) 99/100 and 0/100).

## 6. Why

The twin fails because the network always returns some heat map. The waist turns to its peak and
the robot reports "done", even when the ball is behind it.

The verifier works because it checks with a second source: the raw pixel colour. A confident but
wrong network cannot make the floor look green.

We tested two explanations with extra runs:
- **Hue vs RGB** (`results/part1/why.csv`). On the same final images, both checks work in normal light,
  but in dim light RGB gets 0/20 and hue gets 18/20. This is why prediction 6 failed: we expected
  dim light to break the check, but that was only true for RGB.
- **Confidence is not evidence.** On the first image, before any turn, absent balls reach a peak of
  1.00 (6 of 20 are at 0.9 or more). The network can be almost certain about a ball that is not there.

## 7. Part 2: can the robot learn when to refuse? (RL)

In Part 1 we wrote the refusal rule by hand. In Part 2 we let PPO (Stable-Baselines3, week 8) learn
it from reward.

- **Actions:** DONE, REFUSE, or LOOK (turn a bit more and look again).
- **Reward:** DONE gives +1 if correct and -lambda if wrong; REFUSE gives 0; LOOK costs 0.05.
  Lambda is the price of a wrong "done". We trained lambda = 1, 3, 10, 30.
- **Two agents:** the "evidence" agent sees the confidence plus the pixel colour. The "confidence"
  agent (the RL twin) sees only the confidence.
- **Baseline:** for every lambda, the best simple threshold rule, found on the same training scenes.
- 24 policies in total (4 lambdas x 3 seeds x 2 agents). Training scenes 201-400, test scenes 1-20,
  new scenes 401-500.

Theory says that if the agent knew P(correct), it should only say DONE when
P > lambda / (1 + lambda). For lambda = 10 that means about 91 % sure.

**Version 1 failed.** PPO learned "always refuse" (reward 0) for most settings, even where a simple
threshold earned +0.21 to +0.29 (`results/old_versions/part2_v1/diagnosis.csv`). The useful confidence values were
all squeezed between 0.9 and 0.99, so PPO could not tell them apart. We fixed this by feeding
-log10(1 - peak) instead of the raw peak, and by training longer (120k steps). Version 1 is kept.

**Version 2 results** (median of 3 seeds, `results/part2/rl_results.csv`):

| agent | lambda | test: present correct / absent wrong (of 20) | new scenes (of 100) |
| --- | ---: | ---: | ---: |
| verify / twin (Part 1) | | 19 / 0 · 19 / 20 | 99 / 0 · 100 / 100 |
| PPO, evidence | 1-30 | 19 / 0 | 99 / 0 |
| PPO, confidence only | 1 | 18 / 6 | 79 / 18 |
| PPO, confidence only | 3 | 15 / 3 | 57 / 3 |
| PPO, confidence only | 10 | 0 / 0 (2 of 3 seeds refused everything) | 0 / 0 |
| best confidence threshold | 10 | 14 / 0 | 45 / 0 |

![lambda](results/figures/rl_lambda.png)

What we learned:
- With pixel evidence, PPO does as well as our hand-written verifier at every lambda.
- With confidence only, being safe is expensive. At lambda 10 the best threshold keeps only 45 of 100
  real balls, while the evidence agent keeps 99 with the same safety.
- PPO still gets stuck on "always refuse" for confidence only at lambda 10 and 30. 13 of 24 policies
  reached the simple rule's reward.
- From the policy map (`results/figures/rl_policy.png`): when the network is extremely confident
  (0.999), PPO stops checking the colour. That never hurt here, but it shows a learned rule is only
  as safe as its training scenes.

**Live check:** we ran the chosen policy (evidence, lambda 10, seed 0) in MuJoCo as a fourth agent.
It agrees with the cached evaluation on 40 of 40 scenes. In the light sweep (`results/part2/rl_log.txt`) the
verifier and PPO with evidence say 0 wrong "done" at every light level. In the dark they refuse
instead of lying.

**Predictions:** R1 held, R2 unclear, R3 failed (LOOK was never used), R4 held.
`PART 2 CHECK PASS`.

## 8. Part 3: can the robot learn when to stop looking?

R3 failed because the turn already lasts 2 s and the ball is centred after only about 0.3 s, so by
the time the agent decides, there is nothing left to look for. So in Part 3 (`stop.py`) the agent
decides during the turn: every 0.1 s it chooses LOOK (cost 0.02), DONE or REFUSE, for up to 3 s.
It also sees how much the network's angle moved in the last 0.1 s.

We compare against three things: the fixed 2 s schedule (Part 1), the best simple stopping rule
(grid search), and an "oracle" that knows the truth and stops at the first correct moment.

**Version 1 failed:** 21 of 24 policies learned to refuse on the very first image (`results/old_versions/part3_v1/`).
Saying DONE too early costs -lambda and every look costs a little, so refusing at once looked safest.
**Fix:** a curriculum. We train with lambda rising 0.3, 1, 3, 10, 30, so at the start looking clearly
pays off. We wrote this change into the proposal before running it.

**Version 2 results** (lambda 10, `results/part3/stop_log.txt`):

| agent | test: correct (of 20 in view), wrong "done" (of 20 absent) | new scenes (of 100 + 100) | time to decide | share of oracle reward |
| --- | --- | --- | --- | --- |
| oracle | 20, 0 | 100, 0 | 0.26 s | 100 % |
| verifier, fixed 2 s | 19, 0 | 99, 0 | 2.00 s | 20 % |
| best simple stopping rule | 19, 0 | 99, 0 | 0.41 s | 75 % |
| **PPO, evidence** | **18, 0** | **98, 0** | **0.29 s** | **87 %** |
| PPO, confidence only | 16, 0 | 85, 0 | 0.28 s | 79 % |

![stop](results/figures/stop.png)

- All 24 policies now beat the best simple rule (version 1: 3).
- PPO decides about 7 times faster than the 2 s schedule with the same safety. It refuses an absent
  ball on the first image, because there is no pixel of that colour to wait for.
- Live in MuJoCo the decision matches the cache on 40 of 40 scenes. Example: "look at the scarlet
  ball", seed 3: LOOK, LOOK, LOOK, DONE at 0.3 s.
- Deciding early has a cost in dim light: 13/20 correct against 17/20 for the 2 s schedule.

**Predictions:** S1, S2, S4, S5 held; S3 failed (confidence only did better than we expected).
`PART 3 CHECK PASS`.

**All predictions together (Parts 1-3): 10 held, 4 failed, 1 unclear.**

## 9. How sure are we? (`analysis.py`)

- **Confidence intervals** (exact, 95 %, new scenes): the verifier's 0/100 wrong "done" means at most
  3.6 %. The confidence agent's 36/100 means 26.6-46.2 %. Verifier vs twin, Fisher's exact test:
  p = 2e-59, so the difference is not luck.
- **Is the network's confidence a probability?** No. Scenes with a peak of 0.6-0.7 are correct only
  35 % of the time (calibration error 0.19). A small logistic model on what the robot senses is much
  better calibrated (error 0.04 with pixel evidence).
- **Theory vs PPO.** The rule "say DONE only if P > lambda / (1 + lambda)" is Chow's reject rule
  (1970). Using it with the logistic model gives 99 correct / 0 wrong at lambda 10 with evidence, the
  same as PPO. With confidence only it keeps 50 balls where PPO kept 0, so PPO's failure there was a
  training problem, not missing information (`results/statistics/analysis_chow.csv`).

## 10. Limits and what we would run next

Limits:
- RL here decides what to report and when to stop. It does not control the motors.
- The verifier checks colour, not which object it is, and it trusts the network's angle.
- In our scenes the ball always starts in view, so Part 3 never learned to search.
- Our dated first run cannot be reproduced to the last digit on other machines (rendering differs
  slightly). A few counts move by one to three scenes, mostly the confidence agent's, but the CHECK
  passes on every machine and the verifier and twin keep 0/20 and 20/20 on absent balls.
- We started using git in week 13. The prediction dates are written in `proposal.md`.

Next experiments:
1. **A decoy ball** of the same colour in view while the named one is hidden. Prediction: the verifier
   says "done" wrongly, so it would need a second check (size or position).
2. **Balls that start out of view**, so the stopping agent has to learn to search before refusing.
   Prediction: Part 3's agent refuses every one of them on the first picture, without turning, because it
   only ever saw balls that start in view and never learned to search.

## Appendix: reproduce

From this folder, with the course environment:

```powershell
python project.py --no-viewer          # Part 1: the table and the CHECK line
python scripts/reproduce.py --sim-python <course python>   # everything: tests, Parts 1-3, statistics, figures
python scripts/rl.py                   # retrain Part 2 (about 25 min)
python scripts/stop.py                 # retrain Part 3 (about 15 min)
```

Machine: Windows 11 laptop, Intel Core i7-13700HX, CPU only, MuJoCo 3.12. `reproduce.py` takes
about 5 minutes. A re-run of Part 1 writes to `runs/` and never overwrites `results.csv` or `results/`;
the RL scripts rewrite their own files in `results/` with the same numbers.
