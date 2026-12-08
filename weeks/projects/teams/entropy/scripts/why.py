"""P12, the "why" runs: the explanations in report.md section 6, each tested.

    python scripts/why.py                      # ~1 min -> runs/why.csv (results/part1/why.csv is the report's run)
    python scripts/why.py --pixels             # the colour tests pixel by pixel -> runs/why_pixels.csv
    python scripts/why.py --turn               # version 1's turn against ours   -> runs/why_turn.csv

H1. Version 1's verifier refused balls that were really there because its colour test
    (week 11's: RGB distance <= 0.25 from the ball's colour, Eyes.colour_at) misreads the
    shaded half of a ball. Dark yellow (0.55, 0.53, 0.09) is nearer GREEN than yellow in RGB.
    TEST: after the same turn, read the SAME final picture with both tests, the old RGB one
    and project.py's hue test, on present, absent and dimmed scenes. If H1 is right, the hue
    test refuses fewer present balls, and it must not say "done" on an absent one.

H2. Our absent-ball peaks after the turn are lower than week 11's "up to 0.98" because
    week 11 measured still pictures, while our peak is read after the waist has turned
    toward whatever the network picked.
    TEST: the peak on the FIRST picture, before any turn, for the same scenes.
"""

from __future__ import annotations

import csv
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in scripts/)
sys.path.insert(0, str(ROOT))
import project as P  # noqa: E402  (the same scene, turn, check and settings as the experiment)

CONDITIONS = ("present", "absent", "present_dim")


def main(argv=None) -> int:
    import argparse

    import torch
    from soc4180 import agent, vision

    ap = argparse.ArgumentParser(description="the runs behind the report's explanations (H1, H2)")
    ap.add_argument("--out", default=str(P.RUNS / "why.csv"), help="where to write the CSV (default runs/why.csv)")
    out = pathlib.Path(ap.parse_args(argv).out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    body = agent.Body()
    eyes = agent.Eyes(body, P.CHECKPOINT)
    rows = []
    for cond in CONDITIONS:
        dim = P.CONDITIONS[cond].get("dim", 1.0)
        for seed in range(1, 21):
            colour = P.NAMES[seed % 4]
            words = f"look at the {colour} ball"
            P.scene(body, seed, hide=colour if cond == "absent" else None)
            with P.lights(body.model, dim):             # project.py's dimming: every light, the same pictures
                _, _, _, peak0 = P.where(eyes, words)                   # H2: before any turn
                P.look(body, eyes, words, "twin", 0.0)                   # the same turn every agent makes
                az, uv, image, peak = P.where(eyes, words)
            centred = abs(math.degrees(az)) <= P.CENTRED_DEG
            truth = math.degrees(vision.ball_direction(body.model, body.data, P.NAMES.index(colour))[0])
            rows.append({
                "condition": cond, "seed": seed, "colour": colour,
                "peak_first_picture": round(peak0, 4), "peak_after_turn": round(peak, 4),
                "net_az_deg": round(math.degrees(az), 2), "true_err_deg": round(truth, 2),
                "rgb_check_seen": eyes.colour_at(image, uv), "hue_check_seen": P.colour_at(image, uv),
                "rgb_check_done": int(centred and eyes.colour_at(image, uv) == colour),
                "hue_check_done": int(centred and P.colour_at(image, uv) == colour),
            })
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print("H1: the same final pictures read by both colour tests (20 scenes each)")
    print(f"{'condition':12s} {'RGB test done':>14} {'hue test done':>14}   (present: should be done; absent: must NOT be)")
    for cond in CONDITIONS:
        r = [x for x in rows if x["condition"] == cond]
        print(f"{cond:12s} {sum(x['rgb_check_done'] for x in r):11d}/20 {sum(x['hue_check_done'] for x in r):11d}/20")
    print("\nH1, per colour (present + present_dim, 10 scenes each): RGB test vs hue test done")
    for c in P.NAMES:
        r = [x for x in rows if x["condition"] != "absent" and x["colour"] == c]
        print(f"   {c:7s} RGB {sum(x['rgb_check_done'] for x in r):2d}/{len(r)}   hue {sum(x['hue_check_done'] for x in r):2d}/{len(r)}")

    print("\nH2: the heat-map peak, ball absent (20 scenes)")
    for k in ("peak_first_picture", "peak_after_turn"):
        v = [x[k] for x in rows if x["condition"] == "absent"]
        print(f"   {k:20s} min {min(v):.2f}  median {np.median(v):.2f}  max {max(v):.2f}  >= 0.9: {sum(y >= 0.9 for y in v)}/20")
    v = [x["peak_first_picture"] for x in rows if x["condition"] == "present"]
    print(f"   present, first picture min {min(v):.2f}  median {np.median(v):.2f}  max {max(v):.2f}")
    print(f"\n-> {out}")
    return 0


def ball_geoms(model):
    """{ball index: set of geom ids} for the mocap balls (ball i is mocap body i, as vision.place_ball sets it)."""
    out = {}
    for b in range(model.nbody):
        i = int(model.body_mocapid[b])
        if i >= 0:
            out[i] = {g for g in range(model.ngeom) if model.geom_bodyid[g] == b}
    return out


def pixels(body, eyes, seeds=range(1, 21), out=P.RUNS / "why_pixels.csv"):
    """The colour tests pixel by pixel, on the first picture of each scene, normal and half light.

    MuJoCo's segmentation picture says which object every pixel shows, so each ball's pixels are
    known exactly. For each, does the hue test (project.py) and the RGB test (week 11: nearest
    reference within 0.25) read the ball's own colour? And how near does any pixel that is NOT a
    ball (floor, sky, robot) come to a ball's hue? -> runs/why_pixels.csv
    (results/part1/why_pixels.csv is the report's run, kept as it is)
    """
    import mujoco
    from soc4180 import vision

    seg = mujoco.Renderer(body.model, 64, 64)
    seg.enable_segmentation_rendering()
    balls = ball_geoms(body.model)
    refs = {n: np.asarray(vision.COLOURS[n], float) for n in P.NAMES}
    hue_refs = {n: c / c.sum() for n, c in refs.items()}
    stats = {(n, dim): [0, 0, 0, 0, 0] for n in P.NAMES for dim in (1.0, 0.5)}  # pixels, hue ok, RGB ok, gated, gated hue ok
    nearest_other = {1.0: 9.0, 0.5: 9.0}
    nearest_gated = {1.0: 9.0, 0.5: 9.0}
    for dim in (1.0, 0.5):
        for seed in seeds:
            P.scene(body, seed)
            with P.lights(body.model, dim):
                image = eyes.picture().reshape(-1, 3).astype(float) / 255.0
                seg.update_scene(body.data, camera=vision.CAMERA)
                ids = seg.render()
            gid = np.where(ids[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), ids[..., 0], -1).reshape(-1)
            bright, dark = image.max(1), image.min(1)
            ok = (bright > P.MIN_BRIGHTNESS) & ((bright - dark) / np.maximum(bright, 1e-6) > P.MIN_SATURATION)
            hue = image / np.maximum(image.sum(1, keepdims=True), 1e-6)
            hd = np.stack([np.linalg.norm(hue - hue_refs[n], axis=1) for n in P.NAMES], 1)
            rd = np.stack([np.linalg.norm(image - refs[n], axis=1) for n in P.NAMES], 1)
            is_ball = np.zeros(len(gid), bool)
            for i, name in enumerate(P.NAMES):
                mask = np.isin(gid, list(balls[i]))
                is_ball |= mask
                s = stats[(name, dim)]
                s[0] += int(mask.sum())
                s[1] += int(np.sum(mask & ok & (hd.argmin(1) == i) & (hd.min(1) < P.MAX_HUE_DIST)))
                s[2] += int(np.sum(mask & (rd.argmin(1) == i) & (rd.min(1) <= 0.25)))
                s[3] += int(np.sum(mask & ok))
                s[4] += int(np.sum(mask & ok & (hd.argmin(1) == i) & (hd.min(1) < P.MAX_HUE_DIST)))
            ball2d = is_ball.reshape(64, 64)
            edge = ball2d.copy()                        # pixels within 1 pixel of a ball: blended at its rim
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    edge |= np.roll(np.roll(ball2d, dy, 0), dx, 1)
            edge = edge.reshape(-1) & ~is_ball
            if (edge & ok).any():
                nearest_other[dim] = min(nearest_other[dim], float(hd[edge & ok].min()))
            if (~is_ball & ~edge & ok).any():
                nearest_gated[dim] = min(nearest_gated[dim], float(hd[~is_ball & ~edge & ok].min()))
    rows = [dict(colour=n, light=dim, ball_pixels=s[0], hue_reads_own_colour=round(s[1] / max(s[0], 1), 4),
                 rgb_reads_own_colour=round(s[2] / max(s[0], 1), 4), gated_pixels=s[3],
                 hue_reads_own_colour_of_gated=round(s[4] / max(s[3], 1), 4)) for (n, dim), s in stats.items()]
    rows += [dict(colour="(not a ball)", light=dim, ball_pixels="", hue_reads_own_colour="",
                  rgb_reads_own_colour=f"nearest ball hue, blended pixels at a ball's rim: {d:.3f}", gated_pixels="",
                  hue_reads_own_colour_of_gated=(f"floor, sky and robot: {nearest_gated[dim]:.3f}" if nearest_gated[dim] < 9
                                                 else "floor, sky and robot: no pixel passes the gate"))
             for dim, d in nearest_other.items()]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("Pixels (first picture, seeds 1-20): the share of each ball's pixels read as its own colour")
    print("(all = every pixel of the ball; gated = the pixels the hue test uses: bright and saturated enough)")
    for r in rows:
        print(f"   {r['colour']:13s} light x{r['light']}: hue (all) {r['hue_reads_own_colour']}   RGB (all) "
              f"{r['rgb_reads_own_colour']}   hue (gated) {r['hue_reads_own_colour_of_gated']}")
    print(f"-> {out}")


def turn_trace(body, eyes, seeds=(3, 16), out=P.RUNS / "why_turn.csv"):
    """Version 1's turn (gain 0.8, one jump per 0.1 s, no deadband) against project.py's, waist every 0.1 s.

    -> runs/why_turn.csv (results/part1/why_turn.csv is the report's run, kept as it is).
    Reversals = changes of direction of more than 0.5 deg after the first 0.5 s.
    """
    rows = []
    w = body.act("waist_yaw")
    lo, hi = body.model.actuator_ctrlrange[w]
    q = body.act_q[w]
    for seed in seeds:
        colour = P.NAMES[seed % 4]
        words = f"look at the {colour} ball"
        for version in ("v1", "v2"):
            balls = P.scene(body, seed)
            for step in range(20):
                if version == "v1":
                    az, *_ = P.where(eyes, words)
                    body.data.ctrl[w] = float(np.clip(body.data.ctrl[w] + 0.8 * az, lo, hi))
                    body.step(0.1)
                else:
                    P.turn(body, eyes, words, 0.1)
                rows.append(dict(seed=seed, colour=colour, version=version, t=round(0.1 * (step + 1), 1),
                                 ball_azimuth_deg=round(math.degrees(balls[colour][0]), 1),
                                 waist_deg=round(math.degrees(body.data.qpos[q]), 2)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("Turn traces: version 1 (gain 0.8, jumps) vs version 2 (gain 0.5, smooth, deadband)")
    for seed in seeds:
        for version in ("v1", "v2"):
            tr = [r for r in rows if r["seed"] == seed and r["version"] == version]
            ws = np.array([r["waist_deg"] for r in tr])
            d = np.diff(ws[4:])
            d = d[np.abs(d) > 0.5]
            flips = int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))
            far = ws[np.argmax(np.abs(ws))]
            print(f"   seed {seed} ({tr[0]['colour']}, ball at {tr[0]['ball_azimuth_deg']:+.0f} deg) {version}: "
                  f"furthest waist {far:+.1f} deg, final {ws[-1]:+.1f} deg, direction reversals {flips}")
    print(f"-> {out}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] in ("--pixels", "--turn"):
        import torch
        from soc4180 import agent

        torch.set_num_threads(4)
        b = agent.Body()
        e = agent.Eyes(b, P.CHECKPOINT)
        (pixels if sys.argv[1] == "--pixels" else turn_trace)(b, e)
        raise SystemExit(0)
    raise SystemExit(main())
