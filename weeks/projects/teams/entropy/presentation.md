# P12 presentation: about 10 minutes, then questions

Every number here is in `results.csv` or `results/` (`part1/`, `part2/`, `part3/`, `statistics/`, `old_versions/`). Have them open in a second window so you can show the row when asked.

The deck is `P12_presentation.pptx` in this folder: 11 slides and 4 backup slides, the demo video
inside slide 5, and speaker notes on every slide. Open it in PowerPoint and press **F5** to start.
Arrow keys or click to move; during questions, type a slide number and press **Enter** (`9` Enter)
to jump to it. Presenter View (Alt+F5) shows the speaker notes on your laptop only.

## Before the day

1. On the presenting laptop, run `python scripts/reproduce.py --sim-python <course repo>\.venv\Scripts\python.exe` (README, *How to run*)
   and check that it ends with `ALL GOOD`: the tests, `CHECK PASS`, `PART 2 CHECK PASS`, `PART 3 CHECK (a-c) PASS`, live 40/40 twice.
   If a count differs by one from the slides, that is another machine (report sections 4 and 10), not an
   error: judge by the margins (0 vs 20).
2. Rehearse the demo. The live demo is `python project.py --demo-only`: the course template's replay
   in MuJoCo's viewer, clips 1-3 of slide 5. The extra, if there is time: `python scripts/demo.py --interactive`
   (type `:agent rl` for the PPO agent, or let the audience type `look at the scarlet ball`,
   `look at the crimson ball`). `python scripts/demo.py --mujoco` plays all four clips of the video in
   MuJoCo's viewer, if someone asks.
3. The fallback is already made: the demo video is inside slide 5 (click it to play it). Say it is a recording if you use it.
4. Decide who presents which slides: everyone should present something, and everyone should be
   able to explain the code they wrote ("coding for all"; README, *Who did what*).

## Slide by slide (11 slides in about 10 minutes, then 4 backup slides)

The order follows the course's presentation template: the problem, question and prediction, setup
and twin, live demo, table and CHECK, why, the two RL parts, and what surprised us. Backup slide 12
maps every course requirement to its slide.

| time | slide | what to say |
| --- | --- | --- |
| 0:00-0:15 | **1. Title** | The team. Robots that follow spoken instructions trust a vision network, and that network always answers, even when the object is not there. Our question: when should the robot say “I can’t”? The G1 in MuJoCo, four coloured balls. |
| 0:15-0:45 | **2. The problem** | Without a check our robot said “done” for a missing ball 20 times out of 20 and raised its hand toward nothing. Confidence does not help: missing balls reached 1.00. Where it applies: warehouses, home robots, hospitals, factories. A refused instruction can be repeated; a wrong action cannot be undone. |
| 0:45-1:15 | **3. Question and prediction** | The question as written in the proposal on 27 November, before the first run. Three of the predictions: the twin says “done” 20/20, the verifier refuses at least 18/20, a confidence threshold still lets at least 10/20 through. The CHECK rule was frozen the same day. All 15 predictions are scored on slide 11. |
| 1:15-3:00 | **4. Setup and the twin** | Two lanes, one pipeline: parse the words, HeatNet says where, the waist turns, our check reads the hue of the pixels where the network points, then act or refuse. The twin is the same agent with only the check removed: same scenes, seeds and movement, so the check is the only cause of a difference. A third agent trusts confidence instead (peak ≥ 0.663). We added “scarlet” (“crimson” left untaught on purpose), the two-step skill, the hue check and the RL agents. |
| 3:00-5:00 | **5. Live demo** (`python project.py --demo-only`) | The course template's replay in MuJoCo's viewer. Clip 1: the ball is behind the robot; it turns where the network points, the pixels are not yellow, so the verifier stops. Clip 2: the twin, same turn, raises a hand for nothing. Clip 3: ball in view, the correct hand. If there is time: `python scripts/demo.py --interactive`. If the live demo fails, click the video and **say it is a recording**. |
| 5:00-7:00 | **6. Table and CHECK line** | The table is `results.csv`, 20 scenes per cell. Ball absent: twin 20/20, verifier 0. Two-step, ball absent: the twin raised a hand 20 times, the verifier never. With the ball in view both are 19/20, so the check costs nothing. False “done” over 140 scenes: verifier 0, confidence 12, twin 44; on 700 fresh scenes, code frozen: 1, 73, 208. Then **CHECK PASS**, by the rule in the proposal. |
| 7:00-7:45 | **7. Why it works** | The check asks a second sense: the hue of the raw pixels, not the network's score. Hue, not RGB: shading darkens a ball but keeps its hue; our first version used RGB and read the dark half of a yellow ball as green. Tested by a run (`why.py`): in dim light RGB says “done” 0/20, hue 18/20. That is why prediction 6 failed. |
| 7:45-8:10 | **8. Why not trust confidence?** | Every threshold on one chart. None keeps the real balls and drops the missing ones: 0.50 keeps all 20 real balls but accepts 8/20 missing; 0.95 rejects every missing ball but loses 6 real ones. Confidence measures how focused the answer is, not whether the ball exists. |
| 8:10-8:45 | **9. Part 2: RL** | PPO (Stable-Baselines3, week 8) chooses DONE, REFUSE or LOOK; reward +1 for a correct “done”, −λ for a false one. On 100 fresh scenes at λ = 10, PPO with pixel evidence finds 99/100 real balls with 0 false “done”, like our verifier; with confidence only, the best safe threshold keeps 45/100. Version 1 learned “always refuse”; we fixed the input scale, trained 3× longer, and kept version 1. |
| 8:45-9:15 | **10. Part 3: when to stop looking** | PPO decides every 0.1 s from the first picture: look more, done or refuse. Version 1 failed again (21/24 refused at once); a curriculum on λ fixed it. Now it decides in 0.29 s instead of 2 s, 98/100 correct and 0 false “done” on fresh scenes, 87 % of the oracle's reward (the fixed schedule: 20 %). Live in MuJoCo it agrees 40/40. |
| 9:15-10:00 | **11. Our answer, and next** | Refuse when a second sense disagrees with the network, and check between every step of a plan. 15 predictions: 10 held, 4 failed, 1 unclear. The four surprises, then the next runs with their predictions: a decoy ball of the same colour, and balls that start out of view. Then questions. |
| backup | **12. Course requirements** | Every course requirement and the slide that shows it. |
| backup | **13. The twin and the runs** | For "what was the twin?" and "how many runs?": one row per claim, the one thing that changes, and the runs behind it. |
| backup | **14. Code and licences** | The course code we started from, the libraries and their licences, and what we added. |
| backup | **15. Theory check** | The network's peak is overconfident (ECE 0.19); a small logistic model is calibrated (0.04). Chow's rule (1970) reproduces PPO with evidence. 0/100 means at most 3.6 % (95 % CI); verifier vs twin p = 2.2e-59. |

## What you must understand before presenting

1. **Grounding.** HeatNet links words to pixels: words become a *query*, the picture becomes a
   grid of *keys*, and their dot products, put through a softmax, give a heat map of *where*
   (attention with one query). It **always** returns a heat map, even for a ball that is not
   there. A network has no built-in "I don't see it".
2. **Confidence is not correctness.** The peak of a softmax measures how concentrated the heat
   map is, not whether the thing exists. On still pictures, absent balls reached 1.00.
3. **Verification with a second sense.** The check must not use the same thing that may be
   wrong (week 11: with a loose threshold, the check shares the failing sense and cannot catch
   it). Ours reads the hue of the raw pixels (rgb / (r+g+b)), independent of the network's weights. Hue, not raw RGB: shading darkens a ball but leaves its hue alone.
4. **The trade-off of a check.** A check turns *false acceptances* into *false refusals*.
   Ours, version 1: 0 false "done", 8 false refusals out of 140; version 2: 0 and 0 on the dated run, and on 700 fresh scenes 1 false "done" and 8 false refusals. For a robot, refusing is the safe error:
   a refused instruction can be repeated, a hand raised on a false belief cannot be taken back.
5. **Errors compound in plans.** In a two-step plan the second step trusts the first. Without a
   check between steps, a wrong look became a wrong action 20 of 20 times (100 of 100 on fresh scenes).
6. **Measure before you trust code.** Version 1 passed its CHECK and still had three mistakes; we found them by tracing the waist and measuring pixel colours, not by reading the code.
7. **The method.** Predictions dated first. One change for the twin. Counts out of 20, not
   floats. The CHECK decided in advance. Failed predictions reported, each explanation tested
   by a run (`why.py`), and the untested one labelled a hypothesis.
8. **Truth is for scoring only.** `true_err_deg` comes from the simulator, which the robot
   never sees. It is how we *know* a "done" was right.

## Questions to expect (and the answers)

- **"Isn't Part 2 just a classifier?"** Part 2 nearly is, which is why we built Part 3: 31 decisions per
  episode, and DONE on the first picture is always wrong, so the agent must learn to look and then to stop.
  And for the one-step part, we checked the classifier view directly: a calibrated logistic model plus
  Chow's rule gives the same decisions as PPO with evidence (report section 9).
- **"Why did Part 3 version 1 fail, and isn't the curriculum a trick?"** Refusing at once is a sure 0;
  a random policy meets -lambda for early DONEs and the tick cost for looking, so PPO stops exploring before
  it finds the reward behind three looks. A curriculum (easy price first) is a standard remedy; we changed
  only that, wrote it into the proposal before the second run, kept version 1 (`results/old_versions/part3_v1/`), and
  scored both against the same frozen predictions.
- **"How do you know PPO is near-optimal?"** The oracle knows the truth and says DONE at the first
  correct tick; no policy can earn more. PPO with evidence earns 87-98 % of it, the 2 s schedule 20 %.
- **"Is 0 out of 100 significant?"** It means at most 3.6 % with 95 % confidence (Clopper-Pearson).
  The comparisons are far beyond chance: Fisher's exact test, p = 2e-59 (verifier vs twin).
- **"Why does the Part 3 agent refuse an absent ball instantly? Isn't that risky?"** No pixel of the
  named hue where the network points, on the first picture. In our scenes the ball always starts in
  view, so it is right; a ball starting out of view would be refused without a turn (report section 10).

- **"What was the twin?"** The same agent, scenes, seeds and movement, with only the
  verification step removed. Because MuJoCo is deterministic and the check runs after the turn,
  the movement is identical, so the verification is the only cause of the difference. Backup
  slide 13 names the twin for every other claim too.
- **"How many runs?"** 20 seeded scenes per condition per agent, 420 runs in all (plus 20
  calibration scenes on different seeds for the confidence threshold), and 700 more per agent on
  fresh scenes. Backup slide 13 has the count behind every claim.
- **"Why 0.663 for the confidence agent?"** Calibrated on held-out scenes (seeds 101-120) as
  the highest threshold keeping 18/20 present balls, then frozen before the test seeds 1-20.
  Choosing it on the test scenes would be cheating.
- **"Why is 'crimson' refused by all three, even the twin?"** The refusal happens in the
  *parser* (no colour word it knows) before the network is asked. The twin only removes the
  check *after* the turn. "scarlet" works because we taught it as a synonym; the network
  itself never saw it.
- **"Can it do anything else?"** The course's own skills still work, with their own check: type
  `raise the left hand` in `demo.py --interactive` and it is DONE only if the hand is above 1.2 m.
  "Raise the hand on that side" alone is refused (no ball found yet), and so is anything it has no
  skill for, like "dance", before it moves.
- **"You changed the code after the first run. Isn't that cheating?"** The CHECK rule and the
  predictions were not changed, both versions are reported, and version 1's files are in `results/old_versions/part1_v1/`.
  The fixes came from measurements (waist trace, pixel colours, light list), and both versions
  pass the same rule.
- **"Why hue and not RGB?"** Shading multiplies all three channels, so the dark half of a yellow
  ball is (0.55, 0.53, 0.09): nearer green than yellow in RGB distance, but the same hue as the
  lit half. Same pictures in dim light: RGB test 0/20, hue test 18/20 (`why.csv`).
- **"Why did the robot shake in version 1?"** HeatNet's 16 x 16 grid is 5.6 deg a cell, so near
  the ball its answer flips between +3.5 and -3.6 deg, and each answer was applied as a jump.
  A 4 deg deadband (inside the 5 deg rule) and smoothing stop it.
- **"Could a better confidence threshold work?"** No threshold separates them: absent balls
  reach 0.94 after the turn and 1.00 on the first picture. 0.50 keeps all 20 present balls and
  says "done" on 8/20 absent ones; 0.95 refuses every absent ball and loses 6 present ones
  (`confidence_sweep.csv`).
- **"Would it work on another machine?"** Counts may move by one or two scenes. The margins
  (0 vs 20 false "done") are far wider than that.
- **"Where did HeatNet come from?"** The old week 15 `ground.py`, default settings,
  checkpoint restored from git commit 7e79ce0, course code.
- **"Where is the RL?"** Part 2 (`rl.py`, report section 7). PPO from Stable-Baselines3, as in
  week 8, learns the decision after the turn: DONE, REFUSE or LOOK again. Reward +1 for a correct
  "done", -lambda for a false one, 0 for a refusal, -0.05 for a look. 24 policies: 2 agents x
  4 lambdas x 3 seeds.
- **"Why did PPO never look again?"** After the 2 s turn the ball is already centred in 371 of
  400 training scenes, and 372 after three more looks. Looking again costs 0.05 and almost never
  helps, so never looking is the correct policy. Prediction R3 failed, and we report it.
- **"You trained on a cache, not the simulator."** MuJoCo is deterministic, so each scene's four
  possible observations were simulated once. We checked: run live in MuJoCo, the policy made the
  same decision and the same number of looks in 40 of 40 scenes.
- **"Why did version 1 fail?"** PPO stopped at "always refuse" (reward 0) while a threshold on the
  training scenes earns +0.11 to +0.26. The useful thresholds (0.93-0.97) were squeezed into the top
  tenth of its input, and 40k steps were too few. We only saw it by comparing with that baseline. We
  kept version 1 (`results/old_versions/part2_v1/`), stretched the scale (-log10(1 - peak) / 4) and trained 120k steps.
- **"Does it work now?"** With evidence, yes: 19/20 and 0 false "done", and 99/100 and 0 on fresh
  scenes, at every lambda. With confidence only, PPO still stalls at lambda 10 and 30; the threshold
  works there, and 13 of 24 policies reach it. For a one-dimensional threshold, the simple rule is the
  better learner.
- **"So can confidence be made safe after all?"** Yes, at a price: the best threshold at lambda 10 says
  no false "done" but keeps only 45 of 100 real balls; pixel evidence keeps 99 with the same safety.
- **"Where is the RL on the G1?"** PPO decides what the G1 reports after its turn (DONE or REFUSE),
  not how it moves; the turn and the arm are the course's skills. LOOK is never used, so it is close
  to a one-step decision, a contextual bandit; Part 3 makes it a 31-step stopping problem. A learned turn controller is the next step.
- **"Is the test fair?"** Part 1's fixes were made after looking at scenes 1-20, so we froze the
  code and ran 100 fresh scenes (seeds 401-500) for both parts. PPO trained on seeds 201-400. The
  policy for the live run and the demo (evidence, lambda 10, seed 0) was chosen before training.
- **"Your numbers differ from the slides on this laptop / between runs."** The renderer differs in
  its last digits between machines, even on the same MuJoCo version: 15 of 420 decisions flip. All new
  numbers come from one laptop in the course environment (MuJoCo 3.12); the margins never change.
