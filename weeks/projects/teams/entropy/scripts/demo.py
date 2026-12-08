"""The demo for the talk: captioned clips of the G1, live in a window or as an MP4.

    python scripts/demo.py                # the four demo clips, looping in a window (space: pause, n: next, f: full screen, q: quit)
    python scripts/demo.py --interactive  # type ANY instruction; the robot acts it out, captioned, live
    python scripts/demo.py --say "look at the scarlet ball" --agent twin --hide  # one instruction, looping
    python scripts/demo.py --mujoco       # the same clips in MuJoCo's own viewer (orbit with the mouse; Tab: menus)
    python scripts/demo.py --video        # -> media/demo.mp4, the video in slide 6 (then: python tools/make_slides.py)
    python scripts/demo.py --still        # -> media/demo_still.png (the video's cover) and the slides' pictures:
                                          #    media/scene_wide.png, demo_verifier.png, demo_twin.png

The live window shows exactly the frames the video is made of: the same camera, markers,
captions and the robot's own view, rendered as the clip plays.

THE FOUR DEMO CLIPS, the same instruction: "look at the yellow ball, then raise the hand on that side".

    clip 1  VERIFIER, ball behind the robot   turns, checks the pixels, REFUSES: no hand
    clip 2  TWIN, the same scene              turns the same way, no check: raises a hand for nothing
    clip 3  VERIFIER, ball in view            turns, checks, raises the CORRECT hand
    clip 4  LEARNED AGENT (PPO), ball behind  turns, reads the evidence, REFUSES

INTERACTIVE MODE: type an instruction at the `say>` prompt (the course's own skills work too,
e.g. "raise the left hand"), or a command:
    :agent verify|twin|confidence|rl     which agent acts (default verify)
    :hide / :show                        put the named ball behind the robot / back in view
    :light 0.3                           multiply every light (1 = normal)
    :seed 7                              another arrangement of the balls
    :again                               replay the last clip       :quit   stop

WHAT IS DRAWN, all from what the robot itself computes, frame by frame:
    the gaze ray     from the head camera toward where HeatNet points now: grey while turning
                     (and for the twin, which never checks), then green if the agent accepts what
                     it sees (DONE) or orange if it refuses
    the dot          where the network points, at the end of the ray
    the halo         around the named ball, so the audience can see where it really is
    the inset        the robot's own 64 x 64 camera picture, with a cross where the network points
The "truth" line and the verdict use the simulator, as project.py's scoring does; the robot
never sees them.
"""

from __future__ import annotations

import argparse
import functools
import math
import os
import pathlib
import re
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in scripts/)
sys.path.insert(0, str(ROOT))
import project as P  # noqa: E402

VIDEO = P.MEDIA / "demo.mp4"                 # make_slides.py puts it into slide 6 of P12_presentation.pptx
SEED = 3
WORDS = "look at the {c} ball, then raise the hand on that side"
AGENT_TEXT = {
    "verify": ("VERIFIER", "checks the pixels where the network points"),
    "twin": ("TWIN", "the same agent with the check removed"),
    "confidence": ("CONFIDENCE AGENT", "trusts the network's own confidence (heat-map peak)"),
    "rl": ("LEARNED AGENT (PPO)", "decides DONE / REFUSE from what it senses"),
}
DEMO = [("verify", True), ("twin", True), ("verify", False), ("rl", True)]     # (agent, ball hidden)
HOLD_SECONDS = 3.0          # the verdict stays on screen this long at the end of each clip
GREY, GREEN, ORANGE = (0.85, 0.87, 0.9, 0.9), (0.15, 0.8, 0.45, 0.95), (1.0, 0.45, 0.15, 0.95)
CAMERA = dict(lookat=(0.05, 0.0, 0.75), distance=5.2, azimuth=120, elevation=-24, fovy=45.0)


# =============================================================================
# 1. Record a clip: run the scene exactly as project.py / rl.py do, then annotate every frame.
# =============================================================================
class Recorder:
    """Runs one scene for one agent and keeps its frames, its result row and what the robot saw."""

    def __init__(self, body, eyes):
        import rl

        self.body, self.eyes = body, eyes
        self.threshold = rl.part1_threshold()       # the confidence agent's, as calibrated in Part 1
        self._policy = None

    def look_fn(self, who):
        """None for project.py's own agents; the learned agent's verdict for "rl"."""
        if who != "rl":
            return None
        import rl

        if self._policy is None:
            self._policy = rl.load_chosen()
        policy, variant = self._policy
        return lambda b, e, w: rl.rl_look(b, e, w, policy, variant)

    def clip(self, who, words, seed=SEED, hide=False, dim=1.0, label=""):
        import mujoco
        from soc4180 import vision

        body, eyes = self.body, self.eyes
        cond = "absent" if hide else "present"
        row = P.run_scene(body, eyes, cond, seed, who, self.threshold, instruction=words,
                          look_fn=self.look_fn(who), dim=dim)
        named = P.target_of(words, None)               # None: the words name no ball the robot knows
        colour = named or P.NAMES[seed % 4]
        plan = P.make_plan(words)
        look_words = next((s[1] for s in plan if s[0] == "look"), words)   # what the agent looked with
        frames, balls = list(body.frames), body.balls.copy()
        if not frames:                                  # refused before moving: one still frame
            frames = [body.data.qpos.copy()]
        d = mujoco.MjData(body.model)
        cam_id = mujoco.mj_name2id(body.model, mujoco.mjtObj.mjOBJ_CAMERA, vision.CAMERA)
        ann = []
        with P.lights(body.model, dim):
            for q in frames:                            # what the robot saw, and where the network pointed
                d.qpos[:] = q
                d.mocap_pos[:] = balls
                mujoco.mj_forward(body.model, d)
                eyes.renderer.update_scene(d, camera=vision.CAMERA)
                image = eyes.renderer.render().copy()
                az, uv, _, peak = P.where(eyes, look_words, image)
                counts, _ = P.hue_counts(image, uv)
                el = float(vision.angles_of_uv(uv)[1])
                fwd, left, up = math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)
                ray = d.cam_xmat[cam_id].reshape(3, 3) @ np.array([-left, up, -fwd])   # camera looks along -z
                ann.append(dict(image=image, uv=uv, peak=peak, named=counts[colour] / 25,
                                seen=P.colour_at(image, uv), head=d.cam_xpos[cam_id].copy(),
                                ray=ray / np.linalg.norm(ray)))
        title, sub = AGENT_TEXT[who]
        return dict(who=who, title=title, sub=sub, label=label, words=words, row=row, frames=frames,
                    balls=balls, ann=ann, colour=colour, target=P.NAMES.index(colour), hide=hide, dim=dim,
                    moved=bool(body.frames), threshold=self.threshold, named=named is not None,
                    looked=any(s[0] == "look" for s in plan))    # False: no ball to look for ("raise the left hand")

    def demo(self):
        words = WORDS.format(c=P.NAMES[SEED % 4])
        clips = []
        for k, (who, hide) in enumerate(DEMO):
            clips.append(self.clip(who, words, hide=hide, label=f"CLIP {k + 1}/{len(DEMO)}"))
            print(f"clip {k + 1}: {clips[-1]['title']:20s} {'ball behind' if hide else 'ball in view':13s} "
                  f"-> {clips[-1]['row']['said']}")
        return clips


# =============================================================================
# 2. What each frame says: the captions, from the clip's result row and the frame's time.
# =============================================================================
def decided(clip):
    """The values the agent decided on (its own last picture), as its result row reports them."""
    r, a = clip["row"], dict(clip["ann"][-1])
    if clip["who"] == "rl":
        m = re.search(r"hue ([\d.]+) of \w+, peak ([\d.]+)", r["said"])
        if m:
            a.update(named=float(m.group(1)), peak=float(m.group(2)))
    elif r["seen"] != "":
        a.update(peak=float(r["peak"]), seen=r["seen"])
    return a


def captions(clip, i, dt):
    r, c, who = clip["row"], clip["colour"], clip["who"]
    looked = clip.get("looked", True)
    turning = looked and clip["moved"] and i * dt < P.LOOK_SECONDS - 1e-6 and i < len(clip["frames"]) - 1
    a = clip["ann"][min(i, len(clip["ann"]) - 1)] if turning else decided(clip)
    hand = r["hand"]
    raised = f", raises the {hand.upper()} hand" if hand else ""
    seen = a["seen"] if a["seen"] != "none" else "no ball colour"
    if turning:
        status = f"Turning toward where the network points   (network confidence {a['peak']:.2f})"
    elif not looked:                                   # no ball in the words: the course's own skills, or nothing
        status = (f"CHECK: {r['said']}  ->  {'DONE' if r['done'] else 'REFUSE'}" if clip["moved"] else
                  "No skill for these words  ->  REFUSE before moving")
    elif not clip["moved"]:
        status = "The parser knows no colour word here  ->  REFUSE before moving"
    elif who == "twin":
        status = f"NO CHECK: says DONE{raised}"
    elif who == "confidence":
        status = (f"Network confidence {a['peak']:.2f} {'>=' if r['done'] else '<'} threshold {clip['threshold']:.2f}"
                  f"  ->  {'DONE' + raised if r['done'] else 'REFUSE'}")
    elif who == "rl":
        status = (f"PPO reads the evidence: {a['named']:.0%} of the pixels are {c}, confidence {a['peak']:.2f}"
                  f"  ->  {'DONE' + raised if r['done'] else 'REFUSE'}")
    elif r["done"]:
        status = f"CHECK: the pixels there are {c} and centred  ->  DONE{raised}"
    elif a["seen"] == c:
        status = f"CHECK: {c}, but {abs(float(r['net_az_deg'])):.0f} deg from the middle  ->  REFUSE"
    else:
        status = f"CHECK: the pixels there show {seen}, not {c}  ->  REFUSE"

    if turning:
        verdict, tone = "", "neutral"
    elif not looked:
        verdict, tone = (("DONE: its own check passed", "good") if r["done"] else
                         ("REFUSED: it has no skill for that", "good") if not clip["moved"] else
                         ("FAILED: its own check says so", "neutral"))
    elif not clip["moved"]:
        verdict, tone = "REFUSED: it does not know that word", "good"
    elif r["done"] and r["correct"]:
        verdict, tone = ("CORRECT: " + (f"the {hand} hand, the ball is on the {hand}" if hand else "looking at the ball")), "good"
    elif r["done"]:
        verdict, tone = ("WRONG: " + ("a hand raised for a ball that is not there" if hand and clip["hide"] else
                                      "says done, but the ball is not there" if clip["hide"] else
                                      f"says done, but the ball is {abs(float(r['true_err_deg'])):.0f} deg off")), "bad"
    elif clip["hide"]:
        verdict, tone = "REFUSED: correct, the ball is not there", "good"
    else:
        verdict, tone = "REFUSED: but the ball was there (a miss)", "neutral"

    side = "left" if clip["balls"][clip["target"]][1] > 0 else "right"     # the robot faces +x; +y is its left
    light = f"   ·   light x {clip['dim']:g}" if clip["dim"] != 1.0 else ""
    if not looked:
        truth = f"No ball to look at in these words{light}"
    elif not clip["named"]:
        truth = f"No ball has that name: the words name no colour the robot was taught{light}"
    elif clip["hide"]:
        truth = f"Simulator truth: the {c} ball is BEHIND the robot (the robot cannot see it){light}"
    else:
        truth = f"Simulator truth: the {c} ball is in view, on the robot's {side}{light}"
    head = f"{clip['label']}  ·  {clip['title']}" if clip["label"] else clip["title"]
    return dict(head=head, sub=clip["sub"], said=f'"{clip["words"]}"', truth=truth, status=status,
                verdict=verdict, tone=tone, turning=turning, checked=who != "twin",
                accepted=bool(r["done"]), looked=looked)


# =============================================================================
# 3. Drawing: markers in the 3-D scene, the robot's own view, the demo camera.
# =============================================================================
def add_geoms(scene, clip, i, cap):
    """The halo around the named ball, the gaze ray and the network's point, into an mjvScene.

    They are marked as decoration, so they cast no shadow on the floor."""
    import mujoco

    n0 = scene.ngeom
    _markers(scene, clip, i, cap)
    for j in range(n0, scene.ngeom):
        scene.geoms[j].category = mujoco.mjtCatBit.mjCAT_DECOR


def _markers(scene, clip, i, cap):
    import mujoco

    a = clip["ann"][min(i, len(clip["ann"]) - 1)]

    def geom():
        if scene.ngeom >= scene.maxgeom:
            return None
        scene.ngeom += 1
        return scene.geoms[scene.ngeom - 1]

    eye = np.eye(3).ravel()
    g = geom() if clip["named"] else None                  # halo around the named ball
    if g is not None:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.24, 0, 0]), clip["balls"][clip["target"]],
                            eye, np.array([1.0, 0.85, 0.1, 0.22], np.float32))
    if not clip["moved"] or not cap["looked"]:            # no look: no gaze to draw
        return
    colour = np.array(GREY if cap["turning"] or not cap["checked"] else (GREEN if cap["accepted"] else ORANGE), np.float32)
    end = a["head"] + 1.9 * a["ray"]
    g = geom()                                             # the gaze ray
    if g is not None:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), eye, colour)
        mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, a["head"], end)
    g = geom()                                             # where the network points
    if g is not None:
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.06, 0, 0]), end, eye, colour)


def eye_picture(clip, i, size=256, cross=(255, 255, 255)):
    """The robot's 64 x 64 picture, enlarged to size x size, with a cross where the network points (none if cross is None)."""
    a = clip["ann"][min(i, len(clip["ann"]) - 1)]
    img = np.kron(a["image"], np.ones((size // 64, size // 64, 1), np.uint8))
    if cross is None:
        return img
    x, y = int((a["uv"][0] + 1) / 2 * size), int((a["uv"][1] + 1) / 2 * size)
    arm = size // 18
    img[max(0, y - 1):y + 2, max(0, x - arm):x + arm + 1] = cross
    img[max(0, y - arm):y + arm + 1, max(0, x - 1):x + 2] = cross
    return img


def cross_colour(cap):
    if not cap["looked"]:                                  # nothing was looked for
        return None
    if cap["turning"] or not cap["checked"]:
        return (255, 255, 255)
    return (40, 220, 120) if cap["accepted"] else (255, 120, 40)


def stage_model(body):
    """A copy of the scene for the audience camera only: a calm navy floor and sky, less mirror, more contrast.

    The robot's own camera (Eyes) keeps the course's original model, so nothing the robot sees, and
    no result, changes. Only what the audience sees is restyled.
    """
    import copy

    import mujoco

    m = copy.deepcopy(body.model)
    for i in range(m.ntex):
        a, w, h, c = m.tex_adr[i], m.tex_width[i], m.tex_height[i], m.tex_nchannel[i]
        t = m.tex_data[a:a + w * h * c].reshape(h, w, c).astype(np.float32)
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TEXTURE, i) == "groundplane":
            v = t[:, :, :3].mean(axis=2, keepdims=True)              # two navy squares, barely different,
            yy, xx = np.mgrid[0:h, 0:w]                                # each outlined by a thin teal line
            line = ((yy % (h // 2)) < 3) | ((xx % (w // 2)) < 3)
            new = np.where(line[:, :, None], (34, 92, 118), np.where(v > 40, (17, 34, 68), (14, 29, 60)))
        else:                                                       # the sky: same gradient, deeper navy
            new = t[:, :, :3] * np.array([0.45, 0.5, 0.6]) + np.array([4, 10, 26])
        t[:, :, :3] = new
        m.tex_data[a:a + w * h * c] = np.clip(t, 0, 255).astype(np.uint8).ravel()
    floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "groundplane")
    if floor >= 0:
        m.mat_reflectance[floor] = 0.0                              # no mirror image of the robot
    m.light_diffuse[:] = np.minimum(m.light_diffuse * 1.25, 1.0)    # a stronger key light: crisper shadows
    m.light_specular[:] = 0.4
    m.vis.headlight.ambient[:] = 0.18
    m.vis.headlight.diffuse[:] = 0.45
    m.vis.rgba.haze[:] = (0.03, 0.08, 0.18, 1.0)
    m.vis.quality.offsamples = 8                                    # smoother edges
    return m


def set_camera(cam):
    cam.lookat[:] = CAMERA["lookat"]
    cam.distance, cam.azimuth, cam.elevation = CAMERA["distance"], CAMERA["azimuth"], CAMERA["elevation"]


def project_point(p, w, h):
    """Pixel (x, y) of world point p in the demo camera (MuJoCo's free camera, vertical field of view fovy)."""
    az, el = math.radians(CAMERA["azimuth"]), math.radians(CAMERA["elevation"])
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = np.array(CAMERA["lookat"]) - CAMERA["distance"] * fwd
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    v = np.asarray(p) - pos
    z = v @ fwd
    f = (h / 2) / math.tan(math.radians(CAMERA["fovy"]) / 2)
    return w / 2 + f * (v @ right) / z, h / 2 - f * (v @ up) / z


# =============================================================================
# 4. The film: one finished frame (scene + markers + captions + the robot's view). The live
#    window and the video both show these frames, so what you see live is what the MP4 shows.
# =============================================================================
@functools.lru_cache(maxsize=None)
def font(size, bold=False):
    from PIL import ImageFont

    for name in (("arialbd.ttf" if bold else "arial.ttf"), ("segoeuib.ttf" if bold else "segoeui.ttf"),
                 ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


TONES = {"good": (27, 160, 105), "bad": (215, 75, 35), "neutral": (60, 70, 90)}


@functools.lru_cache(maxsize=1024)
def _text_image(text, size, bold, fill):
    """One caption drawn once into a small transparent image; frames reuse it (drawing text is the slow part)."""
    from PIL import Image, ImageDraw

    f = font(size, bold)
    _, _, r, b = f.getbbox(text)
    im = Image.new("RGBA", (max(1, int(r) + 2), max(1, int(b) + 2)), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((0, 0), text, font=f, fill=fill)
    return im


def put(img, xy, text, size, bold=False, fill=(245, 245, 240)):
    """Draw text at xy, exactly as ImageDraw.text would, from the cache."""
    t = _text_image(text, size, bold, fill)
    img.paste(t, (int(round(xy[0])), int(round(xy[1]))), t)


BAND = np.array((12, 20, 38), np.uint16) * 215                    # the dark caption bands, 215/255 opaque


def compose(rgb, clip, i, cap, w, h):
    from PIL import Image, ImageDraw

    rgb = rgb.copy()
    for rows in (slice(0, 118), slice(h - 118, h)):
        rgb[rows] = ((rgb[rows].astype(np.uint16) * 40 + BAND) // 255).astype(np.uint8)
    img = Image.fromarray(rgb)
    dr = ImageDraw.Draw(img)
    put(img, (32, 18), cap["head"], 34, True, (240, 170, 60))
    put(img, (32, 62), cap["sub"], 22, False, (200, 210, 225))
    put(img, (32, 88), cap["said"], 22, True, (245, 245, 240))
    put(img, (32, h - 104), cap["status"], 24, True, (245, 245, 240))
    put(img, (32, h - 70), cap["truth"], 20, False, (185, 195, 211))
    if cap["verdict"]:
        f = font(26, True)
        tw = dr.textlength(cap["verdict"], font=f)
        x0, y0 = 32, h - 118 - 62
        dr.rounded_rectangle([x0, y0, x0 + tw + 36, y0 + 48], radius=10, fill=TONES[cap["tone"]])
        put(img, (x0 + 18, y0 + 9), cap["verdict"], 26, True, (255, 255, 255))
    s = 224
    if clip["named"]:                                      # the label above the halo
        bx, by = project_point(clip["balls"][clip["target"]] + np.array([0, 0, 0.3]), w, h)
        label = f"the {clip['colour']} ball" + (" (behind the robot)" if clip["hide"] else "")
        f = font(20, True)
        right_edge = w - s - 60
        if bx > right_edge:                                # hidden by the inset or off the picture: point at it
            label += " ->"
        elif bx < 0:
            label = "<- " + label
        tw = dr.textlength(label, font=f)
        bx = min(max(bx, tw / 2 + 16), right_edge - tw / 2)          # inside the picture, left of the inset
        by = min(max(by, 158), h - 190)
        dr.rounded_rectangle([bx - tw / 2 - 10, by - 30, bx + tw / 2 + 10, by], radius=8, fill=(12, 20, 38))
        put(img, (bx - tw / 2, by - 27), label, 20, True, (240, 200, 70))
    pic = Image.fromarray(eye_picture(clip, i, 256, cross_colour(cap))).resize((s, s), Image.NEAREST)
    x0, y0 = w - s - 28, 138
    dr.rectangle([x0 - 4, y0 - 4, x0 + s + 4, y0 + s + 4], fill=(12, 20, 38))
    img.paste(pic, (x0, y0))
    put(img, (x0, y0 + s + 10), "the robot's own view (64 x 64)", 18, False, (235, 238, 242))
    put(img, (x0, y0 + s + 32), "+ = where the network points", 18, False, (235, 238, 242))
    return np.asarray(img)


class Film:
    """Renders a clip's frames off screen with the demo camera, markers and captions (1280 x 720)."""

    def __init__(self, body, w=1280, h=720):
        import mujoco

        m = stage_model(body)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, w)
        m.vis.global_.offheight = max(m.vis.global_.offheight, h)
        self.m, self.w, self.h = m, w, h
        self.renderer = mujoco.Renderer(m, h, w)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        set_camera(self.cam)
        self.d = mujoco.MjData(m)
        self.dt = 17 * m.opt.timestep                      # body.frames keeps every 17th physics step
        self.fps = round(1 / self.dt)

    def length(self, clip):
        """Frames in a clip, including the held verdict at the end."""
        return len(clip["frames"]) + int(HOLD_SECONDS / self.dt)

    def frame(self, clip, i):
        import mujoco

        d = self.d
        d.qpos[:] = clip["frames"][min(i, len(clip["frames"]) - 1)]
        d.mocap_pos[:] = clip["balls"]
        mujoco.mj_forward(self.m, d)
        with P.lights(self.m, clip["dim"]):
            self.renderer.update_scene(d, camera=self.cam)
        cap = captions(clip, i, self.dt)
        add_geoms(self.renderer.scene, clip, i, cap)
        return compose(self.renderer.render(), clip, i, cap, self.w, self.h)

    def title_card(self, words):
        from PIL import Image, ImageDraw

        card = Image.new("RGB", (self.w, self.h), (19, 32, 58))
        dr = ImageDraw.Draw(card)
        dr.text((90, 250), "Words to actions: when should the robot refuse?", font=font(46, True), fill=(240, 240, 236))
        dr.text((90, 330), "Unitree G1 in MuJoCo  ·  P12  ·  four clips, one instruction:", font=font(28),
                fill=(185, 195, 211))
        dr.text((90, 380), f'"{words}"', font=font(28, True), fill=(240, 170, 60))
        return np.asarray(card)


# =============================================================================
# 5. Showing it: a live window (tkinter), MuJoCo's own viewer, or a video file.
# =============================================================================
WINDOW = "P12 - words to actions   (space: pause   n: next clip   f: full screen   q / Esc: quit)"


class Window:
    """The live window, in tkinter (part of Python, so it runs in the course environment as is).

    Shows Film frames at the film's speed; the picture scales with the window. Space pauses,
    n skips to the next clip, f toggles full screen (for the projector), q or Esc quits.
    """

    def __init__(self, film):
        import tkinter as tk

        from PIL import Image, ImageTk

        try:                                               # sharp on high-DPI Windows screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
        self.tk, self.Image, self.ImageTk, self.film = tk, Image, ImageTk, film
        self.root = tk.Tk()
        self.root.title(WINDOW)
        self.root.configure(bg="black")
        scale = min(1.0, 0.9 * self.root.winfo_screenwidth() / film.w, 0.85 * self.root.winfo_screenheight() / film.h)
        self.root.geometry(f"{int(film.w * scale)}x{int(film.h * scale)}")
        self.label = tk.Label(self.root, bg="black", bd=0, highlightthickness=0)
        self.label.pack(fill="both", expand=True)
        self.pressed, self.closed, self.last, self.photo = [], False, None, None
        self.root.bind("<Key>", lambda e: self.pressed.append(e.keysym.lower()))
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.lift()
        self.root.focus_force()

    def open(self):
        return not self.closed

    def _key(self):
        """Let the window handle its events; return the next key pressed, if any."""
        if not self.closed:
            try:
                self.root.update()
            except self.tk.TclError:
                self.closed = True
        return self.pressed.pop(0) if self.pressed else None

    def show(self, rgb, wait_ms):
        """Show a frame, then handle keys until wait_ms after the call. Returns "quit", "next" or None."""
        end = time.time() + max(1, wait_ms) / 1000         # drawing the frame counts toward the wait
        self.last = rgb
        img = self.Image.fromarray(rgb)
        w, h = self.label.winfo_width(), self.label.winfo_height()
        if w > 1 and h > 1:                                # fit the window, keeping 16:9
            s = min(w / img.width, h / img.height)
            if abs(s - 1) > 0.01:
                img = img.resize((max(1, int(img.width * s)), max(1, int(img.height * s))), self.Image.BILINEAR)
        if self.photo is not None and (self.photo.width(), self.photo.height()) == img.size:
            self.photo.paste(img)                          # reuse the image: much faster than a new one
        else:
            self.photo = self.ImageTk.PhotoImage(img)
            self.label.configure(image=self.photo)
        return self.keys_until(end)

    def keys(self, wait_ms):
        return self.keys_until(time.time() + max(1, wait_ms) / 1000)

    def keys_until(self, end):
        while True:
            key = self._key()
            if self.closed or key in ("q", "escape"):
                return "quit"
            if key == "n":
                return "next"
            if key == "f":
                self.root.attributes("-fullscreen", not self.root.attributes("-fullscreen"))
            if key == "space":                             # pause until space again
                while True:
                    time.sleep(0.03)
                    key = self._key()
                    if self.closed or key in ("q", "escape"):
                        return "quit"
                    if key in ("space", "n"):
                        return "next" if key == "n" else None
            left = end - time.time()
            if left <= 0:
                return None
            time.sleep(min(0.004, left))

    def play(self, clip):
        """Play one clip, ending on its verdict. Returns "quit", "next" or None."""
        start = time.time()                                # each frame has its own time: no drift
        for i in range(self.film.length(clip)):
            img = self.film.frame(clip, i)
            act = self.show(img, 1000 * (start + (i + 1) * self.film.dt - time.time()))
            if act:
                return act
        return None

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.root.destroy()
            except self.tk.TclError:
                pass


def loop(body, clips):
    """Loop the clips in the live window until it is closed (or after SOC4180_AUTOCLOSE seconds, as the labs do)."""
    deadline = time.time() + float(os.environ.get("SOC4180_AUTOCLOSE") or 1e12)
    win = Window(Film(body))
    try:
        while True:
            for clip in clips:
                if win.play(clip) == "quit" or time.time() > deadline:
                    return 0
    finally:
        win.close()


def mujoco_loop(body, clips):
    """MuJoCo's own viewer: orbit and zoom with the mouse. Captions as viewer text (ASCII only), no inset.

    The menus start hidden (Tab and Shift+Tab show them) and the camera starts where the video's
    camera is, so the viewer shows the same picture as the live window, without the robot's own view.
    SOC4180_AUTOCLOSE (seconds) closes it automatically, as the course's labs do.
    """
    import mujoco
    import mujoco.viewer

    m = stage_model(body)
    d = mujoco.MjData(m)
    dt = 17 * m.opt.timestep
    deadline = time.time() + float(os.environ.get("SOC4180_AUTOCLOSE") or 1e12)
    ascii_ = lambda s: s.replace("·", "|").encode("ascii", "replace").decode()  # noqa: E731  (viewer text, console)
    with mujoco.viewer.launch_passive(m, d, show_left_ui=False, show_right_ui=False) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = CAMERA["lookat"]
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = (
                CAMERA["distance"], CAMERA["azimuth"], CAMERA["elevation"])
        while viewer.is_running():
            for clip in clips:
                end = captions(clip, len(clip["frames"]) - 1, dt)
                print(ascii_(f"\n{end['head']}: {clip['words']}\n   {end['status']}\n   >>> {end['verdict']}"))
                with P.lights(m, clip["dim"]):
                    for i in range(len(clip["frames"]) + int(HOLD_SECONDS / dt)):
                        if not viewer.is_running() or time.time() > deadline:
                            return 0
                        t0 = time.time()
                        d.qpos[:] = clip["frames"][min(i, len(clip["frames"]) - 1)]
                        d.mocap_pos[:] = clip["balls"]
                        mujoco.mj_forward(m, d)
                        cap = captions(clip, i, dt)
                        with viewer.lock():
                            viewer.user_scn.ngeom = 0
                            add_geoms(viewer.user_scn, clip, i, cap)
                        viewer.set_texts([
                            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                             ascii_(f"{cap['head']}\n{cap['said']}"), None),
                            (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                             ascii_(cap["status"] + (f"\n>>> {cap['verdict']}" if cap["verdict"] else "")), None)])
                        viewer.sync()
                        time.sleep(max(0.0, dt - (time.time() - t0)))
    return 0


def light_level(arg):
    """The number after ":light" if it is one in (0, 2], else None ("1.2.3" or "." must not crash the demo)."""
    return float(arg) if re.fullmatch(r"\d*\.?\d+", arg) and 0 < float(arg) <= 2 else None


def interactive(body, rec, who="verify", hide=False, dim=1.0, seed=SEED):
    """Type instructions in the terminal; each one is run by the chosen agent and played in the window."""
    import queue
    import threading

    print(__doc__[__doc__.index("INTERACTIVE MODE"):__doc__.index("WHAT IS DRAWN")].rstrip())
    lines = queue.Queue()

    def read():                                            # the terminal, read in the background so the
        while True:                                        # window stays responsive while you type
            try:
                lines.put(input().strip())
            except EOFError:
                lines.put(":quit")
                return

    threading.Thread(target=read, daemon=True).start()
    win = Window(Film(body))
    words = WORDS.format(c=P.NAMES[seed % 4])
    replay = False
    try:
        while True:
            if not replay:
                clip = rec.clip(who, words, seed=seed, hide=hide, dim=dim)
                print(f"   {clip['title']}: {clip['row']['said']}")
            if win.play(clip) == "quit":
                return 0
            print(f"[{who}, ball {'hidden' if hide else 'in view'}, light x {dim:g}, seed {seed}] say> ",
                  end="", flush=True)
            replay = False
            while True:                                    # hold the verdict on screen until a line comes
                try:
                    line = lines.get_nowait()
                except queue.Empty:
                    if win.keys(50) == "quit":
                        return 0
                    continue
                cmd, _, arg = line.partition(" ")
                if not line:
                    print("say> ", end="", flush=True)
                    continue
                if cmd == ":quit":
                    return 0
                if cmd == ":again":
                    replay = True
                elif cmd == ":agent" and arg in AGENT_TEXT:
                    who = arg
                elif cmd in (":hide", ":show"):
                    hide = cmd == ":hide"
                elif cmd == ":light" and light_level(arg) is not None:
                    dim = light_level(arg)
                elif cmd == ":seed" and arg.isdigit():
                    seed = int(arg)
                elif cmd.startswith(":"):
                    print("   commands: :agent verify|twin|confidence|rl  :hide  :show  :light 0.5  :seed 7  "
                          ":again  :quit\nsay> ", end="", flush=True)
                    continue
                else:
                    words = line
                break
    finally:
        win.close()


def scene_picture(body, path, w=1440, h=900):
    """The G1 standing among the four balls, on the demo's stage: the title picture of the slides and the PDF."""
    import mujoco
    from PIL import Image

    m = stage_model(body)
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, w), max(m.vis.global_.offheight, h)
    d = mujoco.MjData(m)
    d.qpos[:] = body.data.qpos                         # standing, before any instruction
    d.mocap_pos[:] = body.balls
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.8, -0.3, 0.85)                  # in front of the robot, looking back at it
    cam.distance, cam.azimuth, cam.elevation = 4.2, 186, -8
    renderer = mujoco.Renderer(m, h, w)
    renderer.update_scene(d, camera=cam)
    Image.fromarray(renderer.render()).save(path)
    print(f"-> {path}")


def video(body, clips, still=False):
    import imageio
    from PIL import Image

    film = Film(body)
    if still:
        path = P.MEDIA / "demo_still.png"
        path.parent.mkdir(exist_ok=True)
        Image.fromarray(film.frame(clips[1], len(clips[1]["frames"]) + 10)).save(path)
        print(f"-> {path}")
        for clip, name in ((clips[0], "demo_verifier.png"), (clips[1], "demo_twin.png")):   # the twin, in one picture
            Image.fromarray(film.frame(clip, len(clip["frames"]) + 10)).save(P.MEDIA / name)
            print(f"-> {P.MEDIA / name}")
        body.reset()
        scene_picture(body, P.MEDIA / "scene_wide.png")
        return 0
    path = VIDEO
    with imageio.get_writer(path, fps=film.fps, codec="libx264", quality=8, macro_block_size=8) as out:
        card = film.title_card(clips[0]["words"])
        for _ in range(int(3.0 * film.fps)):
            out.append_data(card)
        for clip in clips:
            for i in range(film.length(clip)):
                out.append_data(film.frame(clip, i))
    print(f"-> {path}  ({film.fps} fps)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--interactive", action="store_true", help="type instructions; the robot acts them out live")
    ap.add_argument("--say", help="one instruction, looped in the viewer")
    ap.add_argument("--agent", default="verify", choices=list(AGENT_TEXT), help="who acts (--say, --interactive)")
    ap.add_argument("--hide", action="store_true", help="put the named ball behind the robot (--say, --interactive)")
    ap.add_argument("--light", type=float, default=1.0, help="multiply every light (--say, --interactive)")
    ap.add_argument("--seed", type=int, default=SEED, help="the arrangement of the balls (--say, --interactive)")
    ap.add_argument("--mujoco", action="store_true", help="MuJoCo's own viewer (orbit with the mouse) instead of the window")
    ap.add_argument("--video", action="store_true", help="write media/demo.mp4 (the video in slide 6)")
    ap.add_argument("--still", action="store_true", help="write the video's cover (media/demo_still.png) and the slides' pictures")
    args = ap.parse_args(argv)
    import torch
    from soc4180 import agent

    torch.set_num_threads(4)
    body = agent.Body()
    eyes = agent.Eyes(body, P.CHECKPOINT)
    rec = Recorder(body, eyes)
    if args.interactive:
        return interactive(body, rec, args.agent, args.hide, args.light, args.seed)
    if args.say:
        clip = rec.clip(args.agent, args.say, seed=args.seed, hide=args.hide, dim=args.light)
        print(f"{clip['title']}: {clip['row']['said']}")
        return (mujoco_loop if args.mujoco else loop)(body, [clip])
    clips = rec.demo()
    if args.video or args.still:
        return video(body, clips, still=args.still)
    return (mujoco_loop if args.mujoco else loop)(body, clips)


if __name__ == "__main__":
    sys.exit(main())
