r"""Reproduce P12 in one command: tests, Part 1, Parts 2 and 3 (RL), the statistics, figures, demo video, a draft of the slides, one summary.

    python scripts/reproduce.py --sim-python <course repo>\.venv\Scripts\python.exe     (about 5 min)
    python scripts/reproduce.py --quick ...    # the tests, then a 5-scene Part 1 and the RL evaluation   (about 1 min)
    python scripts/reproduce.py --retrain ...  # also rebuild both RL caches and retrain all 48 policies   (about 45 min)

The simulation steps run in the course environment (--sim-python: MuJoCo 3.12, as uv.lock pins it,
where every version 2 number was made); the draft slides need python-pptx, so they run in the Python that
starts this script. Without --sim-python, everything runs in that one Python.

Each step runs its own script, exactly as a reader would run it, and its printed output goes to
`runs/logs/<step>.txt`. The summary at the end collects every CHECK line and stops at the first
failing step. Part 1 and why.py re-run into `runs/`, so `results/` (the numbers the report quotes)
is never overwritten; the RL evaluation and live check rewrite their files in `results/` identically.
The draft slides go to `runs/`; the final deck, P12_presentation.pptx, is never rebuilt.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in scripts/)
LOGS = ROOT / "runs" / "logs"


def steps(quick, retrain, sim_python=None):
    py = [sim_python or sys.executable, "-W", "ignore"]          # simulation, RL, figures, video
    here = [sys.executable, "-W", "ignore"]                      # the slides (python-pptx)
    out = [("tests", py + ["tests/test_p12.py"])]
    if quick:
        out.append(("part1 (5 scenes)", py + ["project.py", "--no-viewer", "--seeds", "5", "--out", "runs/quick_results.csv"]))
        out.append(("part2 evaluate", py + ["scripts/rl.py", "--evaluate"]))
        return out
    out.append(("part1", py + ["project.py", "--no-viewer"]))
    out.append(("part1 why", py + ["scripts/why.py"]))
    if retrain:
        out.append(("part2 cache", py + ["scripts/rl.py", "--build"]))
        out.append(("part2 train", py + ["scripts/rl.py", "--train"]))
        out.append(("part3 cache", py + ["scripts/stop.py", "--build"]))
        out.append(("part3 train", py + ["scripts/stop.py", "--train"]))
    out += [("part2 evaluate", py + ["scripts/rl.py", "--evaluate"]),
            ("part2 live", py + ["scripts/rl.py", "--live"]),
            ("part3 evaluate", py + ["scripts/stop.py", "--evaluate"]),
            ("part3 live", py + ["scripts/stop.py", "--live"]),
            ("statistics", py + ["scripts/analysis.py"]),
            ("figures", py + ["tools/plot.py"]),
            ("rl figures", py + ["tools/rl_plot.py"]),
            ("demo video", py + ["scripts/demo.py", "--video"]),
            ("demo still", py + ["scripts/demo.py", "--still"]),
            ("draft slides", here + ["tools/make_slides.py"])]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="tests, a 5-scene Part 1 and the RL evaluation only")
    ap.add_argument("--retrain", action="store_true", help="rebuild the RL cache and retrain the 24 policies")
    ap.add_argument("--sim-python", help="the course environment's Python, for every simulation step")
    args = ap.parse_args(argv)
    if not (ROOT / "data" / "models_part2").exists() and not args.retrain:
        print("no trained policies in data/models_part2: adding --retrain")
        args.retrain = True
    LOGS.mkdir(parents=True, exist_ok=True)
    summary, t_all = [], time.time()
    for name, cmd in steps(args.quick, args.retrain, args.sim_python):
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        text = p.stdout + p.stderr
        (LOGS / f"{re.sub(r'[^a-z0-9]+', '_', name)}.txt").write_text(text, encoding="utf-8")
        checks = [ln.strip() for ln in text.splitlines()
                  if re.search(r"CHECK (PASS|FAIL)|PART [23] CHECK|^\(d\) live|^Ran \d+ tests|^(OK|FAILED)", ln.strip())]
        status = "ok" if p.returncode == 0 else f"FAILED (exit {p.returncode})"
        print(f"    {status} in {time.time() - t0:.0f} s" + "".join(f"\n    {c[:150]}" for c in checks), flush=True)
        summary.append((name, status, checks))
        if p.returncode != 0:
            print(f"\nstopped: see {LOGS / (re.sub(r'[^a-z0-9]+', '_', name) + '.txt')}")
            break
    ok = all(s == "ok" for _, s, _ in summary) and not any("FAIL" in c and "PASS" not in c
                                                          for _, _, cs in summary for c in cs)
    print(f"\n{'=' * 72}\nSUMMARY ({time.time() - t_all:.0f} s; every step's output in {LOGS})")
    for name, status, checks in summary:
        verdicts = [c for c in checks if "CHECK" in c or c.startswith(("(d)", "Ran", "OK", "FAILED"))]
        print(f"  {name:18s} {status:10s} {' | '.join(v.split('  (rule')[0][:70] for v in verdicts)}")
    print(f"{'=' * 72}\n{'ALL GOOD' if ok else 'SOMETHING FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
