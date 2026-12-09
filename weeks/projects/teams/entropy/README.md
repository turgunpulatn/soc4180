# P12. Words to actions: when should the robot refuse?

**Team Entropy:** Nigmanxodjayev Turgunpulat (team leader), Axmedov Jasurbek, Sayfillayev Sardorbek, Yorqulov Abdulvoris.

We tell the Unitree G1 (in MuJoCo) things like *"look at the scarlet ball, then raise the hand on
that side"*. The robot turns to where the network points, but sometimes the ball is not there.
Our question: when should the robot say "I can't"?

- **Part 1:** we added a new word ("scarlet") and a new skill ("raise the hand on that side") to the
  course's verifying agent, and compared it with a twin that has no verification step.
- **Part 2 (RL):** PPO learns when to refuse from reward.
- **Part 3 (RL):** PPO learns when to stop looking, deciding every 0.1 s during the turn.

**Main result:** with the ball behind the robot, the twin says "done" 20 out of 20 times, and our
verifier 0 out of 20. `CHECK PASS`. Details are in [report.md](report.md).

## Where things are

```text
entropy/
├── README.md               start here
├── proposal.md             the question and the predictions, dated before the runs
├── report.md               the report
├── P12_report.pdf          the same report as a PDF
├── presentation.md         the talk, minute by minute, and questions to expect
├── P12_presentation.pptx   the final slides (11 + 4 backup, the demo video inside)
├── project.py              Part 1: the experiment, the twin and the CHECK (run this for the check-in)
├── results.csv             Part 1 results, one row per scene and agent
│
├── scripts/
│   ├── why.py              Part 1: the runs behind our explanations
│   ├── rl.py               Part 2: PPO learns when to refuse
│   ├── stop.py             Part 3: PPO learns when to stop looking
│   ├── analysis.py         statistics: confidence intervals, calibration, Chow's rule
│   ├── demo.py             the demo for the talk
│   └── reproduce.py        runs everything and prints one summary
├── tests/                  the tests (test_p12.py)
├── tools/                  makes the figures, the PDF and a draft of the slides
│
├── results/                everything we measured
│   ├── part1/              confidence sweep, the "why" runs, fresh/ (100 new scenes), reruns/ (other machines)
│   ├── part2/              PPO results, training, live check
│   ├── part3/              stopping results, training, live check
│   ├── statistics/         intervals, Chow's rule
│   ├── figures/            the plots in the report and the slides
│   └── old_versions/       version 1 of each part, kept as it was
├── media/                  the demo video and the pictures we made of the scene
├── data/                   what the scripts need
│   ├── heatnet.pt          the course's network
│   ├── rl_cache.csv, stop_cache.csv     the simulated scenes the RL trains on
│   ├── models_part2/, models_part3/     the trained PPO policies
│   └── old_versions/       version 1's policies and cache
└── runs/                   your re-runs go here (not in git)
```

A re-run of Part 1 writes to `runs/`, so `results.csv` and `results/` stay as the report quotes them.
The RL scripts rewrite their own files in `results/`, with the same numbers.

## How to run

Use the course environment (`uv sync --extra rl` in the course repo), from this folder.

The main experiment (about 1 minute; prints the table and `CHECK PASS`):

```powershell
python project.py --no-viewer
```

The live demo in the talk (slide 5): the course template's replay in MuJoCo's viewer, the two-step
instruction. Ball behind the robot: the verifier stops and the twin raises a hand; then ball in view:
the verifier raises the correct hand.

```powershell
python project.py --demo-only
```

Type your own instruction and the robot does it in a window (press `f` for full screen). Try
`look at the scarlet ball`, `look at the crimson ball`, `raise the left hand`, then `:hide`, `:agent twin`
and `:agent rl` (the PPO agent):

```powershell
python scripts/demo.py --interactive
```

All four clips of the demo video, in MuJoCo's own viewer:

```powershell
python scripts/demo.py --mujoco
```

One instruction with each part's agent:

```powershell
python project.py --say "look at the scarlet ball, then raise the hand on that side"
```

```powershell
python scripts/rl.py --say "look at the crimson ball"
```

```powershell
python scripts/stop.py --say "look at the scarlet ball" --seed 3
```

The tests (about 20 seconds):

```powershell
python tests/test_p12.py
```

Everything at once: tests, all three parts, statistics, figures and the video (about 5 minutes). It
also draws a draft of the slides into `runs/` (needs python-pptx); the final deck is never touched:

```powershell
python scripts/reproduce.py --sim-python <course repo>\.venv\Scripts\python.exe
```

Retraining from scratch: `python scripts/rl.py` (about 25 min) and `python scripts/stop.py` (about 15 min).

## Course requirements

| requirement | where |
| --- | --- |
| Use RL | Part 2 (`scripts/rl.py`) and Part 3 (`scripts/stop.py`): Stable-Baselines3 PPO, as in week 8 |
| Use the G1 | every result is a G1 scene in MuJoCo: it turns its waist and raises an arm |
| Python | all of it |
| The twin | the same agent with the verification step removed (`project.py`) |
| Prediction before the run | `proposal.md`, dated 2026-11-27 (Part 2: 11-28, Part 3: 12-04) |
| The CHECK | the last line of `python project.py --no-viewer` |
| Every number from a CSV | `results.csv` and `results/` |
| Presentation + demo | `P12_presentation.pptx` and `presentation.md`; the demo runs live in MuJoCo's viewer (`python project.py --demo-only`), the video in slide 5 is the backup; backup slide 12 maps every requirement to its slide |

## Who did what

| part | files | member |
| --- | --- | --- |
| Part 1: new word and skill, the hue check, the twin, the CHECK | `project.py`, `scripts/why.py` | [name] |
| Part 2: PPO learns when to refuse | `scripts/rl.py`, `tools/rl_plot.py` | [name] |
| Part 3 and statistics | `scripts/stop.py`, `scripts/analysis.py` | [name] |
| Demo, figures, slides, tests | `scripts/demo.py`, `tools/`, `tests/`, `scripts/reproduce.py` | [name] |
