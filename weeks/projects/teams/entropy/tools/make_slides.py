"""Build the presentation: ../P12_presentation.pptx (16 slides, speaker notes, the demo video inside).

    python tools/make_slides.py

Every number on a slide is read from the result files in results/ (results.csv,
confidence_sweep.csv, rl_results.csv, stop_results.csv, analysis_*), and the charts are native PowerPoint charts made from them, so they can be
edited in PowerPoint. The demo video is data/demo.mp4 (python demo.py --video makes it); it is
embedded in the .pptx, so the one file is the whole presentation.
"""

from __future__ import annotations

import csv
import pathlib
import statistics
import sys

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in tools/)
OUT = HERE.parent / "P12_presentation.pptx"
FIG = HERE / "results" / "figures"
VIDEO, POSTER = HERE / "data" / "demo.mp4", HERE / "data" / "demo_still.png"

# The look: every slide deep navy with teal-to-blue line waves; one bright colour per agent.
NAVY, NAVY_CARD, INK, INK_SOFT = "081634", "112A5C", "F3F6FB", "A9B8D3"
LIGHT, LIGHT_ALT, CARD, RULE = "0D1E45", "112A5C", "112A5C", "2B4275"
ON_DARK, ON_DARK_SOFT, AMBER = "F3F6FB", "A9B8D3", "3FE0C5"     # AMBER is now the teal accent
HIGHLIGHT, TABLE_HEAD, PAPER = "0E4A6B", "1D5FA8", "FFFFFF"    # a card that stands out, table headers, figure panels
AGENT = {"verify": "4D9FFF", "twin": "FF7A4D", "confidence": "F2B33D", "rl": "2FD39A", "rl_conf": "F2B33D",
         "rule": "E06AA3"}
GOOD, BAD, AMBER_DARK = "3DDC97", "FF7A59", "F2B544"
FONT = "Calibri"
W, H = 13.333, 7.5
WAVE_BIG, WAVE_CORNER = FIG / "wave_big.png", FIG / "wave_corner.png"


def waves():
    """Draw the two background waves (many thin lines, teal to blue) as transparent PNGs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("w", ["#3FE0C5", "#2EA8E6", "#2A5BFF"])

    def draw(path, w, h, n, amp, base, fade_left):
        x = np.linspace(0, 1, 600)
        lines, cols = [], []
        for i in range(n):
            t = i / (n - 1)
            y = (base + amp * (0.55 * np.sin(2 * np.pi * (0.8 * x + 0.30 * t))
                               + 0.30 * np.sin(2 * np.pi * (1.9 * x - 0.55 * t) + 1.0)) * (0.35 + 0.65 * x)
                 + 0.18 * t * amp)
            lines.append(np.column_stack([x, y]))
            cols.append(cmap(t))
        fig = plt.figure(figsize=(w, h), dpi=200)
        fig.patch.set_alpha(0)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
        ax.patch.set_alpha(0)
        lc = LineCollection(lines, colors=cols, linewidths=0.6, alpha=0.75)
        ax.add_collection(lc)
        if fade_left:      # fade to transparent towards the left, so text sits on clean navy
            fig.canvas.draw()
            img = np.asarray(fig.canvas.buffer_rgba()).copy()
            ramp = np.clip(np.linspace(-0.25, 1.0, img.shape[1]), 0, 1) ** 1.5
            img[:, :, 3] = (img[:, :, 3] * ramp[None, :]).astype(np.uint8)
            plt.imsave(path, img)
        else:
            fig.savefig(path, transparent=True)
        plt.close(fig)

    FIG.mkdir(parents=True, exist_ok=True)
    draw(WAVE_BIG, W, 1.9, 70, 0.30, 0.42, fade_left=False)
    draw(WAVE_CORNER, 7.0, 1.6, 45, 0.30, 0.45, fade_left=True)


def rgb(h):
    return RGBColor.from_string(h)


# =============================================================================
# 1. The data: every number on the slides comes from here.
# =============================================================================
def read(name):
    with (HERE / "results" / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def data():
    with (HERE / "results.csv").open(encoding="utf-8", newline="") as fh:
        p1 = [r for r in csv.DictReader(fh) if r["condition"] != "calibration"]
    rl = read("part2/rl_results.csv")

    def n1(cond, agent, key):
        return sum(int(r[key]) for r in p1 if r["condition"] == cond and r["agent"] == agent)

    def n2(agent, cond, dim, key, lam=None, split="test"):
        seeds = ("0", "1", "2") if agent.startswith("rl_") else ("",)
        per = [sum(int(r[key]) for r in rl if r["agent"] == agent and r["condition"] == cond and r.get("split", "test") == split
                   and float(r["dim"]) == dim and r["train_seed"] == s and (lam is None or r["lam"] == str(lam)))
               for s in seeds]
        return int(statistics.median(per))

    d = {"p1": {(c, a, k): n1(c, a, k) for c in {r["condition"] for r in p1} for a in ("verify", "twin", "confidence")
                for k in ("done", "correct", "false_done", "correct_hand")},
         "hands_absent": {a: sum(1 for r in p1 if r["condition"] == "two_step_absent" and r["agent"] == a and r["hand"])
                          for a in ("verify", "twin", "confidence")},
         "false_total": {a: sum(int(r["false_done"]) for r in p1 if r["agent"] == a) for a in ("verify", "twin", "confidence")},
         "sweep": [r for r in read("part1/confidence_sweep.csv") if round(float(r["threshold"]) * 10) == float(r["threshold"]) * 10],
         "lams": (1, 3, 10, 30), "dims": (1.0, 0.7, 0.5, 0.3, 0.2, 0.1)}
    for a in ("rl_evidence", "rl_confidence", "rule_evidence", "rule_confidence"):
        for split in ("test", "fresh"):
            key = a if split == "test" else a + "_fresh"
            d[key] = {lam: (n2(a, "present", 1.0, "correct", lam, split), n2(a, "absent", 1.0, "false_done", lam, split))
                      for lam in d["lams"]}
        d[a + "_light"] = {dim: (n2(a, "present", dim, "correct", 10), n2(a, "absent", dim, "false_done", 10))
                           for dim in d["dims"]}
    for a in ("verify", "twin", "confidence_rule"):
        d[a + "_light"] = {dim: (n2(a, "present", dim, "correct"), n2(a, "absent", dim, "false_done")) for dim in d["dims"]}
        d[a + "_fresh"] = (n2(a, "present", 1.0, "correct", split="fresh"), n2(a, "absent", 1.0, "false_done", split="fresh"))
    # Part 1 on fresh scenes 401-500 (course environment), the version 1 diagnosis, PPO's training rewards
    with (HERE / "results" / "part1" / "fresh" / "results.csv").open(encoding="utf-8", newline="") as fh:
        fresh = [r for r in csv.DictReader(fh) if r["condition"] != "calibration"]
    d["p1_fresh"] = {a: dict(false=sum(int(r["false_done"]) for r in fresh if r["agent"] == a),
                             hands=sum(1 for r in fresh if r["agent"] == a and r["condition"] == "two_step_absent" and r["hand"]),
                             present=sum(int(r["correct"]) for r in fresh if r["agent"] == a and r["condition"] == "present"),
                             scenes=len({(r["condition"], r["seed"]) for r in fresh}))
                     for a in ("verify", "twin", "confidence")}
    d["v1"] = {(r["variant"], int(r["lam"])): r for r in read("old_versions/part2_v1/diagnosis.csv")}
    tr = read("part2/rl_training.csv")
    d["training"] = {(r["agent"], int(r["lam"]), r["train_seed"]): float(r["train_reward"]) for r in tr}
    d["converged"] = sum(1 for r in tr if r["agent"].startswith("rl_") and
                         float(r["train_reward"]) >= d["training"][("rule_" + r["agent"][3:], int(r["lam"]), "")] - 0.02)
    d["policies"] = sum(1 for r in tr if r["agent"].startswith("rl_"))
    d.update(part3())
    return d


def part3():
    """Part 3 (stop.py) and the statistics (analysis.py): every number the two new slides show."""
    import re

    st = read("part3/stop_results.csv")

    def summ(agent, lam="", ts="", split="fresh"):
        rs = [r for r in st if r["agent"] == agent and r["split"] == split and float(r["dim"]) == 1.0
              and r["lam"] == str(lam) and r["train_seed"] == str(ts)]
        pres = [r for r in rs if r["condition"] == "present"]
        lam_v = float(lam or 10)
        reward = statistics.mean(-0.2 * float(r["stop_s"]) + ((1.0 if int(r["correct"]) else -lam_v)
                                                             if r["decision"] == "DONE" else 0.0) for r in rs)
        return dict(ok=sum(int(r["correct"]) for r in pres), fd=sum(int(r["false_done"]) for r in rs),
                    t=statistics.mean(float(r["stop_s"]) for r in pres),
                    t_abs=statistics.mean(float(r["stop_s"]) for r in rs if r["condition"] == "absent"), reward=reward)

    def med(agent, lam, split="fresh"):
        per = [summ(agent, lam, ts, split) for ts in (0, 1, 2)]
        return {k: statistics.median(p[k] for p in per) for k in per[0]}

    oracle = summ("oracle")["reward"]
    out = {"stop": {"ev": med("ppo_evidence", 10), "ev_test": med("ppo_evidence", 10, "test"),
                    "co": med("ppo_confidence", 10), "co_test": med("ppo_confidence", 10, "test"), "sched": summ("schedule_verify"), "rule": summ("rule_evidence", 10),
                    "oracle": oracle}}
    tr = read("part3/stop_training.csv")
    rule_r = {int(r["lam"]): float(r["train_reward"]) for r in tr if r["agent"] == "rule_" + "evidence"}
    rule_r.update({("c", int(r["lam"])): float(r["train_reward"]) for r in tr if r["agent"] == "rule_confidence"})
    out["stop"]["converged"] = sum(1 for r in tr if r["agent"].startswith("ppo_") and float(r["train_reward"]) >=
                                   rule_r[int(r["lam"]) if r["agent"] == "ppo_evidence" else ("c", int(r["lam"]))] - 0.02)
    v1 = read("old_versions/part3_v1/stop_training.csv")
    out["stop"]["v1_refused"] = sum(1 for r in v1 if r["agent"].startswith("ppo_") and float(r["train_reward"]) == 0)
    live = (HERE / "results" / "part3" / "stop_live_log.txt").read_text(encoding="utf-8")
    out["stop"]["live"] = re.search(r"on (\d+/\d+) scenes", live).group(1)
    log = (HERE / "results" / "statistics" / "analysis_log.txt").read_text(encoding="utf-8")
    out["ece"] = {k: float(re.search(k + r"\s+ECE = ([0-9.]+)", log).group(1))
                  for k in ("HeatNet peak, read as a probability", "logistic, pixel evidence", "logistic, confidence only")}
    out["chow"] = {(r["variant"], int(r["lam"])): r for r in read("statistics/analysis_chow.csv")}
    out["ci"] = {r["what"]: r for r in read("statistics/analysis_intervals.csv")}
    out["fisher_twin"] = re.search(r"verifier vs twin.*p = (\S+)", log).group(1)
    return out


# =============================================================================
# 2. Drawing helpers.
# =============================================================================
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, dark=False, alt=False, notes="", big_wave=False):
        s = self.prs.slides.add_slide(self.blank)
        fill = s.background.fill
        fill.solid()
        fill.fore_color.rgb = rgb(NAVY if dark else LIGHT)
        if big_wave:     # the title and the closing slide: a wave across the bottom
            wave = s.shapes.add_picture(str(WAVE_BIG), 0, Inches(H - 1.9), Inches(W), Inches(1.9))
        else:        # content slides: a small wave in the top-right corner, behind the title
            wave = s.shapes.add_picture(str(WAVE_CORNER), Inches(W - 7.0), 0, Inches(7.0), Inches(1.6))
        wave.name = "background wave"
        wave._element.nvPicPr.cNvPr.set("descr", "")
        s.dark = dark
        self.n += 1
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s


def text(s, x, y, w, h, runs, size=16, color=None, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, name=None, spacing=None):
    """A text box. `runs` is a string, or a list of paragraphs, each a string or a list of (text, {options})."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = runs if isinstance(runs, list) else [runs]
    color = color or (ON_DARK if getattr(s, "dark", False) else INK)
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if spacing:
            p.space_after = Pt(spacing)
        for piece, opt in ([(para, {})] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = piece
            f = r.font
            f.name, f.size = FONT, Pt(opt.get("size", size))
            f.bold, f.italic = opt.get("bold", bold), opt.get("italic", italic)
            f.color.rgb = rgb(opt.get("color", color))
    return box


def card(s, x, y, w, h, fill=None, name=None, radius=0.06):
    shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill or (NAVY_CARD if getattr(s, "dark", False) else CARD))
    shape.line.fill.background()
    shape.shadow.inherit = False
    if name:
        shape.name = name
    return shape


def pill(s, x, y, label, fill, w=None):
    w = w or 0.16 + 0.105 * len(label)
    shape = card(s, x, y, w, 0.34, fill, radius=0.25)
    tf = shape.text_frame
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label.upper()
    r.font.name, r.font.size, r.font.bold = FONT, Pt(11), True
    r.font.color.rgb = rgb("FFFFFF")
    return shape


def header(s, eyebrow, title):
    text(s, 0.6, 0.42, 12.1, 0.3, eyebrow.upper(), size=13, bold=True, color=AMBER, name="eyebrow")
    text(s, 0.6, 0.72, 12.1, 0.8, title, size=34, bold=True, name="title")


def footer(s, deck, note):
    soft = ON_DARK_SOFT if s.dark else INK_SOFT
    text(s, 0.6, 7.0, 11.2, 0.25, note, size=10, color=soft, name="footer")
    text(s, 12.2, 7.0, 0.53, 0.25, str(deck.n), size=10, color=soft, align=PP_ALIGN.RIGHT, name="page")


def line_chart(s, x, y, w, h, title, categories, series, ymax=20, legend=True):
    """A native line chart: series = [(name, values, colour, dashed)]."""
    cd = CategoryChartData()
    cd.categories = categories
    for name, values, _, _ in series:
        cd.add_series(name, values)
    frame = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = frame.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tr = ch.chart_title.text_frame.paragraphs[0].runs[0].font
    tr.size, tr.bold, tr.name, tr.color.rgb = Pt(14), True, FONT, rgb(INK)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
        ch.legend.font.size, ch.legend.font.name = Pt(11), FONT
        ch.legend.font.color.rgb = rgb(INK_SOFT)
    va, ca = ch.value_axis, ch.category_axis
    va.minimum_scale, va.maximum_scale, va.major_unit = 0, ymax, ymax / 4
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(RULE)
    va.format.line.fill.background()
    for ax in (va, ca):
        ax.tick_labels.font.size, ax.tick_labels.font.name = Pt(11), FONT
        ax.tick_labels.font.color.rgb = rgb(INK_SOFT)
    ca.format.line.color.rgb = rgb(RULE)
    for plot_series, (_, _, colour, dashed) in zip(ch.plots[0].series, series):
        plot_series.smooth = False
        ln = plot_series.format.line
        ln.color.rgb, ln.width = rgb(colour), Pt(2.75)
        if dashed:
            ln.dash_style = MSO_LINE_DASH_STYLE.DASH
        mk = plot_series.marker
        mk.style, mk.size = XL_MARKER_STYLE.CIRCLE, 8
        mk.format.fill.solid()
        mk.format.fill.fore_color.rgb = rgb(colour)
        mk.format.line.color.rgb = rgb(colour)
    frame.name = title
    return frame


def table(s, rows, x, y, widths, size=14, colours=None):
    """A table: the first row is the header. `colours` maps a cell's text to its text colour (verdicts)."""
    tbl = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)),
                             Inches(0.42 * len(rows))).table
    for j, wid in enumerate(widths):
        tbl.columns[j].width = Inches(wid)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(TABLE_HEAD if r == 0 else (LIGHT if r % 2 else LIGHT_ALT))
            cell.margin_left = Inches(0.15)
            par = cell.text_frame.paragraphs[0]
            par.alignment = PP_ALIGN.LEFT if c == 0 or len(widths) == 3 else PP_ALIGN.CENTER
            run = par.add_run()
            run.text = val
            run.font.name, run.font.size = FONT, Pt(size)
            special = (colours or {}).get(val)
            run.font.bold = r == 0 or bool(special) or (c > 0 and len(widths) == 4 and r > 0)
            run.font.color.rgb = rgb(ON_DARK if r == 0 else (special or INK))
    return tbl


def picture(s, path, x, y, w=None, h=None, alt="", name=None):
    pic = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    if name:
        pic.name = name
    return pic


# =============================================================================
# 3. The slides.
# =============================================================================
def build(d):
    deck = Deck()
    p1 = d["p1"]

    # 1 -- title ------------------------------------------------------------
    s = deck.slide(dark=True, big_wave=True, notes=(
        "The Unitree G1 in MuJoCo, four coloured balls, and spoken instructions. Our question in one line: "
        "when should the robot say 'I can't'? (About 30 seconds.)"))
    # the right part of the slide, full height: crop the 16:10 render's sides to that shape, keeping the robot
    x0 = 6.35
    keep = ((W - x0) / H) / (1440 / 900)                    # the fraction of the image width that fits
    pic = s.shapes.add_picture(str(FIG / "scene_wide.png"), Inches(x0), 0, Inches(W - x0), Inches(H))
    pic.crop_left = 0.17
    pic.crop_right = 1 - keep - 0.17
    pic._element.nvPicPr.cNvPr.set("descr", "The G1 robot standing among four coloured balls in MuJoCo")
    text(s, 0.6, 1.0, 5.5, 0.3, "P12  ·  ROBOT AND AI  ·  UNITREE G1 IN MUJOCO", size=13, bold=True, color=AMBER)
    text(s, 0.6, 1.45, 5.6, 2.2, "Words to actions: when should the robot refuse?", size=40, bold=True)
    text(s, 0.6, 3.75, 5.4, 1.0, "A verifying agent with a new word, a new skill, and a learned (RL) sense "
         "of when to say “I can’t”.", size=17, color=ON_DARK_SOFT)
    text(s, 0.6, 4.75, 5.6, 0.9, ["TEAM ENTROPY  ·  SOC4180", "Nigmanxodjayev Turgunpulat (leader)  ·  Axmedov Jasurbek",
                               "Sayfillayev Sardorbek  ·  Yorqulov Abdulvoris"], size=13, color=ON_DARK_SOFT)

    # 2 -- the question -----------------------------------------------------
    s = deck.slide(notes=(
        "A network always points somewhere. The robot hears 'look at the yellow ball'; HeatNet returns a heat map "
        "and the waist turns to its peak, even when the yellow ball is behind the robot, and often confidently "
        "(peaks up to 1.00). Read the question. Stress that the predictions were written and dated before the "
        "first run. (About 1 minute.)"))
    header(s, "The question", "The network always points somewhere, even at a missing ball")
    text(s, 0.6, 2.0, 7.1, 4.5, [
        [("The G1 hears ", {}), ("“look at the yellow ball”", {"bold": True}),
         (". HeatNet (20k parameters, words + pixels → where) returns a heat map, and the waist turns to its peak.", {})],
        [("When the yellow ball is ", {}), ("behind", {"bold": True}),
         (" the robot, the network still answers, often confidently (peaks up to ", {}), ("1.00", {"bold": True}), (").", {})],
        [("Our question: ", {"bold": True}), ("how often does the robot correctly ", {}), ("refuse", {"bold": True}),
         ("? Does that hold for a new word and a new two-step skill? And can the robot ", {}),
         ("learn", {"bold": True}), (" when to refuse?", {})],
    ], size=18, spacing=14)
    card(s, 8.35, 1.95, 4.4, 4.75, HIGHLIGHT)
    picture(s, FIG / "head_camera.png", 8.6, 2.2, w=3.9, alt="The robot's 64 by 64 head camera picture: four balls")
    text(s, 8.6, 6.2, 3.9, 0.35, "What the robot sees: its 64 × 64 head camera", size=12, color=INK_SOFT,
         align=PP_ALIGN.CENTER)
    footer(s, deck, "Predictions written and dated in proposal.md before the first run")

    # 3 -- the agent ----------------------------------------------------------
    s = deck.slide(alt=True, notes=(
        "Parse, HeatNet, turn, check, act. Three agents make the same movement; only the verdict differs: the "
        "verifier checks the pixel hue, the twin has the check removed (one change), and the confidence agent "
        "trusts the network's heat-map peak. (About 1 minute.)"))
    header(s, "The agent", "Words → plan → look → check → act")
    steps = [("Parse", "words → skills; “scarlet” → red"), ("HeatNet", "picture + words → where"),
             ("Turn", "waist servo, 2 s, smooth"), ("Check", "is it really the named colour, in the middle?"),
             ("Act", "raise the hand on that side")]
    bw, gap = 2.1, 0.42
    for i, (t, sub) in enumerate(steps):
        x = 0.6 + i * (bw + gap)
        is_check = t == "Check"
        c = card(s, x, 1.95, bw, 1.55, HIGHLIGHT if is_check else CARD)
        c.name = f"step {t}"
        col, soft = (ON_DARK, ON_DARK_SOFT) if is_check else (INK, INK_SOFT)
        text(s, x + 0.15, 2.12, bw - 0.3, 0.4, t, size=20, bold=True, color=col, align=PP_ALIGN.CENTER)
        text(s, x + 0.15, 2.58, bw - 0.3, 0.85, sub, size=13, color=soft, align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.08), Inches(2.6), Inches(gap - 0.16), Inches(0.28))
            a.fill.solid()
            a.fill.fore_color.rgb = rgb(INK_SOFT)
            a.line.fill.background()
    agents = [("verify", "Verifier", "Checks the hue of the pixels where the network points: a second sense the network cannot fool."),
              ("twin", "Twin", "The same agent with only the check removed. Same scenes, same movement (MuJoCo is deterministic)."),
              ("confidence", "Confidence", "Trusts the network: “done” if the heat-map peak ≥ a threshold calibrated on held-out scenes.")]
    cw = (W - 1.2 - 2 * 0.4) / 3
    for i, (key, name, body) in enumerate(agents):
        x = 0.6 + i * (cw + 0.4)
        card(s, x, 4.0, cw, 2.05)
        pill(s, x + 0.3, 4.25, name, AGENT[key])
        text(s, x + 0.3, 4.8, cw - 0.6, 1.15, body, size=15, color=INK)
    footer(s, deck, "Built on soc4180.agent (Body, parse, raise_arm) and week 11’s four-ball scene")

    # 4 -- what we added -----------------------------------------------------
    s = deck.slide(notes=(
        "What we added to the course's agent: the word 'scarlet', taught as a synonym of red, and 'crimson' "
        "deliberately not taught; the skill 'raise the hand on that side', which acts on what the look found; a "
        "hue colour check, because the old RGB test read dark yellow as green; and the RL learner of Part 2. "
        "(About 30 seconds.)"))
    header(s, "What we added", "A new word, a new skill, a better check, and a learner")
    items = [("New word", "“scarlet” is taught as a synonym of red before parsing. “crimson” is deliberately not taught, so it must be refused."),
             ("New skill", "“raise the hand on that side” acts on what the look found. If the look’s check fails, the plan stops: no hand goes up."),
             ("Better check", "Hue = rgb / (r + g + b) does not change with shading. The old RGB test read the dark half of a yellow ball as green."),
             ("RL (PPO)", "The robot learns DONE / REFUSE / LOOK AGAIN from reward, with a price λ on every false “done”.")]
    cw = (W - 1.2 - 3 * 0.35) / 4
    for i, (t, body) in enumerate(items):
        x = 0.6 + i * (cw + 0.35)
        dark = t.startswith("RL")
        card(s, x, 2.0, cw, 3.05, HIGHLIGHT if dark else CARD)
        text(s, x + 0.3, 2.3, cw - 0.6, 0.5, t, size=22, bold=True, color=AMBER if dark else INK)
        text(s, x + 0.3, 2.95, cw - 0.6, 2.8, body, size=15, color=ON_DARK if dark else INK)
    footer(s, deck, "7 conditions × 20 seeded scenes × 3 agents = 420 runs, plus 24 PPO policies")

    # 5 -- demo ------------------------------------------------------------
    s = deck.slide(dark=True, notes=(
        "Click the video to play it (27 s), or run the live demo: python demo.py, or python demo.py --interactive "
        "to type instructions. Point at the gaze ray (where the network points) and the robot's own view (top right). "
        "Clip 1: the yellow ball is behind the robot; the network still points somewhere, the robot turns there, "
        "the pixels are not yellow, so it refuses. Clip 2: the twin, same turn, no check, raises its left hand for a "
        "ball that is not there. Clip 3: ball in view, ray turns green, correct hand. Clip 4: the PPO agent sees 0% "
        "yellow pixels and refuses. (About 1.5 minutes.)"))
    header(s, "Live demo", "“Look at the yellow ball, then raise the hand on that side”")
    vw = 8.3
    movie = s.shapes.add_movie(str(VIDEO), Inches(0.6), Inches(1.85), Inches(vw), Inches(vw * 9 / 16),
                               poster_frame_image=str(POSTER), mime_type="video/mp4")
    movie.name = "demo video"
    clips = [("verify", "1 · Verifier", "Ball behind it: turns, checks the pixels, refuses."),
             ("twin", "2 · Twin", "Same turn, no check: raises a hand for nothing."),
             ("verify", "3 · Verifier", "Ball in view: the correct hand."),
             ("rl", "4 · PPO", "Learned agent: refuses the absent ball.")]
    for i, (key, tag, body) in enumerate(clips):
        y = 1.85 + i * 1.19
        card(s, 9.2, y, 3.53, 1.05)
        pill(s, 9.4, y + 0.14, tag, AGENT[key])
        text(s, 9.4, y + 0.55, 3.2, 0.45, body, size=13)
    footer(s, deck, "Live: python demo.py   ·   your instruction: python demo.py --interactive")

    # 6 -- part 1 results ------------------------------------------------------
    ft, fr = d["false_total"], d["p1_fresh"]
    s = deck.slide(notes=(
        f"False 'done' over the 140 scenes of the dated run: verifier {ft['verify']}, confidence agent {ft['confidence']}, "
        f"twin {ft['twin']}. Because version 2's fixes were made after looking at scenes 1-20, we froze the code and ran "
        f"{fr['verify']['scenes']} fresh scenes (seeds 401-500) in the course environment: verifier {fr['verify']['false']}, "
        f"confidence {fr['confidence']['false']}, twin {fr['twin']['false']}. With the ball behind the robot the twin raised "
        f"a hand {fr['twin']['hands']} times out of 100, the verifier {fr['verify']['hands']}. The verifier's mistakes are "
        "mostly safe ones: refusing a ball that was there (6 of 100 dim scenes); its one false 'done' was a dim scene where "
        "the network's angle was 4.7 degrees off. CHECK PASS on every run. (About 1 minute.)"))
    header(s, "Part 1 · Results", "False “done”: the dated run, then 700 fresh scenes")
    cw = (W - 1.2 - 2 * 0.4) / 3
    for i, (key, name, sub) in enumerate([
            ("verify", "Verifier", f"fresh: {fr['verify']['false']} in 700 · {fr['verify']['hands']} hands for a missing ball"),
            ("confidence", "Confidence", f"fresh: {fr['confidence']['false']} in 700 · {fr['confidence']['hands']} hands"),
            ("twin", "Twin", f"fresh: {fr['twin']['false']} in 700 · {fr['twin']['hands']} of 100 hands")]):
        x = 0.6 + i * (cw + 0.4)
        card(s, x, 1.85, cw, 2.35, CARD)
        pill(s, x + (cw - (0.16 + 0.105 * len(name))) / 2, 2.05, name, AGENT[key])
        text(s, x, 2.45, cw, 1.1, f"{ft[key]}", size=66, bold=True, color=AGENT[key], align=PP_ALIGN.CENTER)
        text(s, x + 0.3, 3.6, cw - 0.6, 0.5, f"of 140  ·  {sub}", size=13, color=INK_SOFT, align=PP_ALIGN.CENTER)
    rows = [("20 scenes each (dated run)", "Verifier", "Twin", "Confidence"),
            ("Ball in view: correct “done”", *(str(p1[("present", a, "correct")]) for a in ("verify", "twin", "confidence"))),
            ("Ball absent: false “done”", *(str(p1[("absent", a, "false_done")]) for a in ("verify", "twin", "confidence"))),
            ("“scarlet” correct  ·  “crimson” refused",
             *(f"{p1[('new_word', a, 'correct')]}  ·  {20 - p1[('unknown_word', a, 'done')]}" for a in ("verify", "twin", "confidence")))]
    table(s, rows, 0.6, 4.5, (5.53, 2.2, 2.2, 2.2), size=15)
    footer(s, deck, "results.csv (dated run)  ·  results/part1/fresh/ (seeds 401–500, code frozen, course environment)  ·  CHECK PASS on both")

    # 7 -- the trap --------------------------------------------------------
    sw = d["sweep"]
    s = deck.slide(alt=True, notes=(
        "The trap: trusting the network's confidence. Absent balls reach a peak of 0.94 after the turn and 1.00 on "
        "the first picture. A threshold of 0.50 keeps all present balls but accepts 8 of 20 absent ones; 0.95 rejects "
        "every absent ball but loses 6 present ones. No threshold separates the two groups: safety costs present balls. "
        "(About 30 seconds.)"))
    header(s, "The trap", "Confidence is not evidence")
    card(s, 0.6, 1.85, 8.0, 4.85)
    line_chart(s, 0.75, 1.95, 7.7, 4.65, "Every confidence threshold (20 present, 20 absent scenes)",
               [f"{float(r['threshold']):.1f}" for r in sw],
               [("present balls accepted", [int(r["present_kept"]) for r in sw], AGENT["verify"], False),
                ("absent balls with a peak above it", [int(r["absent_peak_above"]) for r in sw], AGENT["twin"], True),
                ("absent: confidence agent says done", [int(r["absent_said_done"]) for r in sw], AGENT["confidence"], False)])
    text(s, 9.0, 1.95, 3.75, 4.7, [
        [("No threshold separates them.", {"bold": True, "size": 20})],
        [("Absent balls reach a peak of ", {}), ("0.94", {"bold": True}), (" after the turn, ", {}),
         ("1.00", {"bold": True}), (" on the first picture.", {})],
        [("0.50 keeps every present ball but says “done” on ", {}), ("8 of 20", {"bold": True}), (" absent ones.", {})],
        [("0.95 refuses every absent ball but loses ", {}), ("6 present", {"bold": True}), (" ones.", {})],
    ], size=16, spacing=12)
    footer(s, deck, "results/part1/confidence_sweep.csv  ·  x axis: the peak threshold; y axis: scenes out of 20")

    # 8 -- part 2: the MDP -------------------------------------------------------
    s = deck.slide(dark=True, notes=(
        "Part 2: can the robot learn when to refuse? The state is what the robot senses; the actions are DONE, "
        "REFUSE and LOOK again; the reward is +1 for a correct done and minus lambda for a false one. The best policy "
        "says DONE only when P(correct) > lambda / (1 + lambda), so lambda is the price of a false 'done'. The RL twin "
        "is the same PPO with the pixel evidence removed. Be ready for 'where is the RL on the G1?': PPO decides what "
        "the G1 reports after its turn, not its motors, and LOOK is never used, so it is close to a one-step decision "
        "(a contextual bandit); Part 3 is our answer to that. (About 1 minute.)"))
    header(s, "Part 2 · Reinforcement learning", "Can the robot learn when to refuse?")
    left = [("State: what the robot senses", "Heat-map peak, the fraction of pixels with the named colour’s hue, other colours, brightness, offset, looks used."),
            ("Actions", "DONE  ·  REFUSE  ·  LOOK again (0.5 s more turning, at most 3)"),
            ("Reward", "DONE: +1 if really centred, −λ if not  ·  REFUSE: 0  ·  LOOK: −0.05")]
    for i, (t, body) in enumerate(left):
        y = 1.85 + i * 1.6
        card(s, 0.6, y, 6.9, 1.42)
        text(s, 0.9, y + 0.2, 6.3, 0.4, t, size=18, bold=True)
        text(s, 0.9, y + 0.65, 6.3, 0.7, body, size=14, color=ON_DARK_SOFT)
    card(s, 7.9, 1.85, 4.83, 2.0, AMBER)
    text(s, 8.2, 2.05, 4.3, 0.45, "λ answers “when?”", size=20, bold=True, color=NAVY)
    text(s, 8.2, 2.6, 4.3, 1.2, [[("The best policy says DONE only when ", {}), ("P(correct) > λ / (1 + λ)", {"bold": True}),
                                  (". λ is the price of a false “done”.", {})]], size=15, color=NAVY)
    card(s, 7.9, 4.05, 4.83, 1.25)
    text(s, 8.2, 4.25, 4.3, 0.4, "The RL twin, and a yardstick", size=18, bold=True)
    text(s, 8.2, 4.68, 4.3, 0.6, "The same PPO with the pixel evidence removed. Both are measured against the best simple threshold.",
         size=13, color=ON_DARK_SOFT)
    text(s, 7.9, 5.5, 4.83, 1.2, "Stable-Baselines3 PPO (week 8), MLP 32 × 32  ·  λ ∈ {1, 3, 10, 30} × 3 seeds × 2 agents = "
         "24 policies  ·  trained on seeds 201–400; tested on seeds 1–20 and on 100 fresh scenes (401–500)",
         size=12, color=ON_DARK_SOFT)
    footer(s, deck, "rl.py  ·  predictions R1–R4 dated in proposal.md before training")

    # 9 -- version 1 failed --------------------------------------------------------
    v1 = d["v1"]
    s = deck.slide(alt=True, notes=(
        "Our first RL version failed, and we only found out by comparing it with the simplest possible baseline: a "
        "threshold chosen on the same training scenes with the same reward. With confidence only, at lambda 3, 10 and "
        "30, all PPO policies earned 0: they learned 'always refuse'. A threshold earns +0.26, +0.21, +0.11. With "
        "evidence at lambda 30, two of three seeds also refused everything. So version 1's conclusions 'no lambda "
        "works' and '97 percent certainty is unreachable' were wrong. Diagnosis: the useful confidence thresholds lie "
        "between 0.9 and 0.99, squeezed into the top tenth of PPO's input; and 40k steps were not enough. Fix: a "
        "stretched scale, -log10(1 - peak) / 4, and 120k steps. (About 1 minute.)"))
    header(s, "Part 2 · Version 1", "Our first PPO did not learn: it stopped at “always refuse”")
    rows = [("Training reward (higher is better)", "PPO v1, 3 seeds", "Best threshold", "What PPO did")]
    for variant, lam in (("confidence", 3), ("confidence", 10), ("confidence", 30), ("evidence", 30)):
        r = v1[(variant, lam)]
        ppo = [float(r[f"ppo_train_reward_s{k}"]) for k in range(3)]
        rows.append((f"{'Confidence only' if variant == 'confidence' else 'Pixel evidence'}, λ = {lam}",
                     "  ".join(f"{x:+.2f}" for x in ppo), f"{float(r['rule_train_reward']):+.2f}",
                     "refused everything" if max(ppo) == 0 else f"{sum(x == 0 for x in ppo)} of 3 refused everything"))
    table(s, rows, 0.6, 1.85, (4.0, 2.6, 2.0, 3.53), size=15)
    cw = (W - 1.2 - 0.4) / 2
    card(s, 0.6, 4.6, cw, 1.95)
    text(s, 0.9, 4.8, cw - 0.6, 0.4, "What we got wrong", size=18, bold=True, color=BAD)
    text(s, 0.9, 5.25, cw - 0.6, 1.25, "“No λ makes confidence safe and useful” and “97 % is unreachable”: PPO had simply not "
         "found what a threshold finds. The threshold at λ = 3 keeps 16/20 present balls with 2/20 false “done”.", size=14)
    card(s, 0.6 + cw + 0.4, 4.6, cw, 1.95)
    text(s, 0.9 + cw + 0.4, 4.8, cw - 0.6, 0.4, "Diagnosis and fix", size=18, bold=True, color=GOOD)
    text(s, 0.9 + cw + 0.4, 5.25, cw - 0.6, 1.25, "Useful thresholds sit between 0.9 and 0.99, squeezed into the top tenth of "
         "PPO’s input, and 40k steps were too few. Version 2: confidence as −log10(1 − peak) / 4, and 120k steps.", size=14)
    footer(s, deck, "results/old_versions/part2_v1/diagnosis.csv  ·  version 1 kept in results/old_versions/  ·  found by an outside review")

    # 10 -- version 2 results ----------------------------------------------------------
    ev, co, rc, lams = d["rl_evidence"], d["rl_confidence"], d["rule_confidence"], d["lams"]
    evf, rcf = d["rl_evidence_fresh"], d["rule_confidence_fresh"]
    cats = [f"λ = {lam}  (p* {lam / (1 + lam):.2f})" for lam in lams]
    s = deck.slide(notes=(
        f"Version 2. With pixel evidence, PPO matches the verifier at every lambda: {ev[10][0]}/20 correct and {ev[10][1]}/20 "
        f"false 'done', and on 100 fresh scenes {evf[10][0]}/100 and {evf[10][1]}/100. With confidence only, the best "
        f"threshold can be made safe, but only by refusing real balls: at lambda 10 it keeps {rc[10][0]}/20 here and "
        f"{rcf[10][0]}/100 on fresh scenes, with 0 false 'done'. Pixel evidence gets the same safety while keeping "
        f"{evf[10][0]}/100. PPO with confidence only still stalls at lambda 10 and 30 (2 of 3 seeds refuse everything): "
        f"{d['converged']} of {d['policies']} policies reach the threshold's training reward. (About 1 minute.)"))
    header(s, "Part 2 · Version 2", "Evidence is safe for free; confidence only at a price")
    line_chart(s, 0.6, 1.8, 6.0, 3.95, "Ball in view: correct “done” (higher is better)", cats,
               [("verifier (hand-written)", [p1[("present", "verify", "correct")]] * 4, AGENT["verify"], False),
                ("best confidence threshold", [rc[lam][0] for lam in lams], AGENT["rule"], True),
                ("PPO, confidence only", [co[lam][0] for lam in lams], AGENT["rl_conf"], True),
                ("PPO with pixel evidence", [ev[lam][0] for lam in lams], AGENT["rl"], False)])
    line_chart(s, 6.73, 1.8, 6.0, 3.95, "Ball absent: false “done” (lower is better)", cats,
               [("twin (no check)", [p1[("absent", "twin", "false_done")]] * 4, AGENT["twin"], False),
                ("best confidence threshold", [rc[lam][1] for lam in lams], AGENT["rule"], True),
                ("PPO, confidence only", [co[lam][1] for lam in lams], AGENT["rl_conf"], True),
                ("PPO with pixel evidence", [ev[lam][1] for lam in lams], AGENT["rl"], False)])
    text(s, 0.6, 5.95, 6.0, 0.9, [[("Pixel evidence: ", {"bold": True, "color": AGENT["rl"]}),
                                   (f"{ev[10][0]}/20 and {ev[10][1]} false at every λ; on 100 fresh scenes "
                                    f"{evf[10][0]}/100 correct, {evf[10][1]} false.", {})]], size=14)
    text(s, 6.73, 5.95, 6.0, 0.9, [[("Confidence only: ", {"bold": True, "color": BAD}),
                                    (f"safe at λ = 10 only by keeping {rcf[10][0]}/100 real balls (fresh). PPO still stalls "
                                     f"there: {d['converged']}/{d['policies']} policies reach the threshold.", {})]], size=14)
    footer(s, deck, "results/part2/rl_results.csv, rl_training.csv  ·  PPO: median of 3 seeds  ·  threshold chosen on training scenes only")

    # 11 -- what PPO learned -------------------------------------------------------
    s = deck.slide(alt=True, notes=(
        "Left: the evidence agent decides on hue. At confidence 0.5 it needs about 22-24 percent of the patch in the "
        "named hue, about 35 percent when the ball is 15 degrees off-centre. But near-certain confidence lowers the bar: "
        "at 0.999 it needs no matching pixel at all. That never cost it anything here, because after the turn no absent "
        "ball reached 0.99 (the highest of 2480 was 0.989), but before the turn absent balls do reach 1.00. A learned "
        "rule is only as safe as the situations it trained on; the hand-written verifier never trusts confidence. "
        "Right: with only confidence, absent balls sit inside the region it learned to accept. (About 1 minute.)"))
    header(s, "What PPO learned", "Hue decides, but near-certain confidence lowers the bar")
    card(s, 0.6, 1.8, 12.13, 4.3, PAPER)
    from PIL import Image
    iw, ih = Image.open(FIG / "rl_policy.png").size
    fw = 4.1 * iw / ih
    picture(s, FIG / "rl_policy.png", 0.6 + (12.13 - fw) / 2, 1.9, h=4.1,
            alt="Left: the evidence agent says DONE above about 22 percent matching pixels, less when the network is "
                "near-certain. Right: confidence of present and absent balls overlaps")
    text(s, 0.6, 6.3, 12.13, 0.6, [[("A learned blind spot: ", {"bold": True}),
                                    ("at confidence 0.999 PPO says DONE with no matching pixel. No absent ball reached 0.99 "
                                     "after the turn in training, so it never paid for it, but before the turn absent balls reach 1.00.", {})]],
         size=15)
    footer(s, deck, "results/figures/rl_policy.png  ·  thresholds measured on the 3 trained λ = 10 policies")

    # 12 -- light sweep -------------------------------------------------------------
    dims = d["dims"]
    lc = [f"× {dim:g}" for dim in dims]
    sets = [("twin (no check)", "twin_light", AGENT["twin"], False), ("verifier", "verify_light", AGENT["verify"], False),
            ("best confidence threshold", "rule_confidence_light", AGENT["rule"], True),
            ("PPO with pixel evidence", "rl_evidence_light", AGENT["rl"], False)]
    cl = d["confidence_rule_light"]
    s = deck.slide(notes=(
        "Stress test: the lights dimmed from x 1.0 down to x 0.1, below the darkest light PPO trained on (x 0.3). The "
        "verifier, PPO with pixel evidence and the lambda-10 confidence threshold say 0 false 'done' at every level: "
        "darkness makes them refuse, not lie. But Part 1's looser confidence agent says 'done' on up to "
        f"{max(v[1] for v in cl.values())} of 20 absent balls. Correct 'done' falls below x 0.3 for every checking agent. "
        "(About 30 seconds.)"))
    header(s, "Stress test · Light sweep", "Darkness makes the checking agents refuse, not lie")
    line_chart(s, 0.6, 1.8, 6.0, 4.1, "Ball in view: correct “done”", lc,
               [(n, [d[k][dim][0] for dim in dims], c, dash) for n, k, c, dash in sets])
    line_chart(s, 6.73, 1.8, 6.0, 4.1, "Ball absent: false “done”", lc,
               [(n, [d[k][dim][1] for dim in dims], c, dash) for n, k, c, dash in sets])
    text(s, 0.6, 6.1, 12.13, 0.75, [[("0 false “done” at every light level", {"bold": True}),
                                     (" for the verifier, PPO with pixel evidence and the λ = 10 threshold, even below the darkest "
                                      f"light PPO trained on. Not for every agent: Part 1’s confidence agent (0.663) says “done” on up to "
                                      f"{max(v[1] for v in cl.values())}/20 absent balls.", {})]], size=15)
    footer(s, deck, "results/part2/rl_results.csv  ·  6 light levels × 20 scenes × present / absent  ·  λ = 10; PPO: median of 3 seeds")

    # 13 -- part 3: when to stop looking -------------------------------------------------
    sp = d["stop"]
    ev, sc = sp["ev"], sp["sched"]
    s = deck.slide(alt=True, notes=(
        "Part 3 makes the RL truly sequential. Parts 1 and 2 always turn for 2 seconds, but the ball is centred after "
        "about 0.3 s, which is why Part 2 never looked again. Here PPO decides every 0.1 s from the first picture: look "
        "0.1 s more, done, or refuse. Saying done on the first picture is always wrong, so it must learn to look and then "
        f"to stop: optimal stopping. Our first version failed again: {sp['v1_refused']} of 24 policies learned to refuse on "
        "the first picture, a local optimum, since exploring costs and a sure 0 is safe. The fix is a curriculum: the price "
        f"lambda rises 0.3, 1, 3, 10, 30 in one training run. Now {sp['converged']} of 24 beat the best simple rule. At "
        f"lambda 10 PPO decides in {ev['t']:.2f} s instead of 2 s, with {ev['ok']:.0f}/100 correct and {ev['fd']:.0f} false "
        f"done on fresh scenes, and earns {ev['reward'] / sp['oracle']:.0%} of what an oracle that knows the truth earns; "
        f"the fixed schedule earns {sc['reward'] / sp['oracle']:.0%}. Live in MuJoCo it agrees with the cache on "
        f"{sp['live']} scenes. (About 1 minute.)"))
    header(s, "Part 3 · Sequential RL", "Learning when to stop looking: 0.3 s instead of 2 s")
    card(s, 0.6, 1.8, 8.1, 3.95, PAPER)
    from PIL import Image
    picture(s, FIG / "stop.png", 0.7, 1.9, w=7.9,
            alt="Left: PPO decides on almost every scene by 0.3 s, the fixed schedule at 2 s. Right: PPO with evidence "
                "earns close to the oracle's reward at every lambda, the fixed schedule far less")
    kpis = [(f"{ev['t']:.2f} s", f"to decide, ball in view (fixed schedule: {sc['t']:.0f} s)", AGENT["rl"]),
            (f"{ev['reward'] / sp['oracle']:.0%}", f"of the oracle’s reward (schedule: {sc['reward'] / sp['oracle']:.0%})", AGENT["rl"]),
            (f"{ev['ok']:.0f} · {ev['fd']:.0f}", "of 100 fresh: correct · false “done” (λ = 10)", AGENT["verify"])]
    for i, (big, small, col) in enumerate(kpis):
        y = 1.8 + i * 1.33
        card(s, 9.0, y, 3.73, 1.2)
        text(s, 9.25, y + 0.1, 3.3, 0.6, big, size=30, bold=True, color=col)
        text(s, 9.25, y + 0.72, 3.3, 0.45, small, size=12, color=INK_SOFT)
    text(s, 0.6, 5.95, 12.13, 0.9, [[("Version 1 failed: ", {"bold": True, "color": BAD}),
                                     (f"{sp['v1_refused']} of 24 policies learned “refuse on the first picture” (a sure 0). ", {}),
                                     ("Fix: ", {"bold": True, "color": GOOD}),
                                     (f"a curriculum, λ rising 0.3 → 30 in one run. Now {sp['converged']}/24 beat the best "
                                      f"simple rule; live MuJoCo agrees with the cache {sp['live']}.", {})]], size=15)
    footer(s, deck, "stop.py  ·  results/part3/stop_log.txt, stop_results.csv  ·  version 1 kept in results/old_versions/  ·  PPO: median of 3 seeds")

    # 14 -- theory check -----------------------------------------------------------------
    ece, chow, ci = d["ece"], d["chow"], d["ci"]
    s = deck.slide(notes=(
        "Is PPO's answer the right one? Two checks from theory. First, calibration: read as a probability, HeatNet's "
        f"peak is badly overconfident (expected calibration error {ece['HeatNet peak, read as a probability']:.2f}); "
        "a three-line logistic model on what the robot senses, fitted on training scenes, is calibrated "
        f"({ece['logistic, pixel evidence']:.2f}). Second, Chow's rule from 1970: with a calibrated probability, the "
        "optimal reject rule is exactly our p* = lambda / (1 + lambda). Applied directly it reproduces PPO with evidence at "
        "every lambda, and at lambda 10 with confidence only it keeps "
        f"{chow[('confidence', 10)]['chow_present_ok']}/100 where PPO stalled at 0. Finally the counts are statistics: "
        "0 of 100 false 'done' means at most 3.6 percent with 95 percent confidence, and verifier against twin is "
        f"p = {d['fisher_twin']} (Fisher's exact test). (About 1 minute.)"))
    header(s, "Theory check · confidence is not a probability", "Chow’s rule (1970) predicts what PPO learned")
    card(s, 0.6, 1.8, 5.0, 4.45, PAPER)
    picture(s, FIG / "calibration.png", 0.75, 1.88, h=4.3,
            alt="Reliability diagram: the network's peak lies far below the diagonal (overconfident); the logistic models "
                "lie on it")
    rows = [("Fresh scenes, of 100", "λ", "Chow’s rule", "PPO (Part 2)")]
    for variant, label in (("evidence", "Pixel evidence"), ("confidence", "Confidence only")):
        for lam in (3, 10):
            c = chow[(variant, lam)]
            rows.append((f"{label}: correct · false", str(lam), f"{c['chow_present_ok']} · {c['chow_absent_false_done']}",
                         f"{float(c['ppo_present_ok']):.0f} · {float(c['ppo_absent_false_done']):.0f}"))
    table(s, rows, 5.9, 1.8, (3.0, 0.6, 1.62, 1.61), size=13)
    v0 = ci["verifier: false done, ball absent"]
    text(s, 5.9, 4.15, 6.83, 2.2, [
        [("Chow: ", {"bold": True}), ("with a calibrated p, refuse when p < λ / (1 + λ). It matches PPO with evidence, and "
                                      "rescues confidence where PPO stalled.", {})],
        [("Calibration error (ECE): ", {"bold": True}),
         (f"network peak {ece['HeatNet peak, read as a probability']:.2f}  ·  logistic on evidence "
          f"{ece['logistic, pixel evidence']:.2f}.", {})],
        [("0 of 100 is not “never”: ", {"bold": True}),
         (f"at most {float(v0['ci95_high']):.1%} (95 % CI). Verifier vs twin: p = {d['fisher_twin']}.", {})]],
        size=14, spacing=8)
    footer(s, deck, "analysis.py  ·  results/statistics/analysis_log.txt, analysis_chow.csv, analysis_intervals.csv  ·  logistic fitted on training scenes only")

    # 15 -- scorecard -----------------------------------------------------------------
    s = deck.slide(alt=True, notes=(
        "Fifteen predictions, written before the runs: ten held, four failed, one is unclear. Say the failures plainly: "
        "the confidence threshold was less bad than predicted; dim light hurt the hue check less than predicted; PPO "
        "never learned to look again in Part 2 because the 2 s turn had already settled, which is why we built Part 3; "
        "and in Part 3 confidence alone did better than predicted: watching the confidence change during the turn "
        "carries information one glance does not. R2 is unclear: version 1 'confirmed' it only because PPO was "
        "under-trained. Part 3's predictions were scored on its second version, after a dated addendum; its first "
        "version failed its check. (About 30 seconds.)"))
    et, ct = sp["ev_test"], sp["co_test"]
    score3 = [("S1. Decides ≤ 0.6 s, safe", f"{et['t']:.2f} s · {et['ok']:.0f}/20 · {et['fd']:.0f}", et["t"] <= 0.6 and et["ok"] >= 18 and et["fd"] <= 1),
              ("S2. Refuses absent ≤ 1 s", f"{sp['ev_test']['t_abs']:.2f} s", sp["ev_test"]["t_abs"] <= 1.0),
              ("S3. Confidence-only worse by ≥ 3", f"{ct['ok']:.0f}/20 · {ct['fd']:.0f}", ct["fd"] >= et["fd"] + 3 or ct["ok"] <= et["ok"] - 3),
              ("S4. ≥ 20/24 converge", f"{sp['converged']}/24", sp["converged"] >= 20),
              ("S5. ≥ 85 % of the oracle", f"{ev['reward'] / sp['oracle']:.0%}", ev["reward"] / sp["oracle"] >= 0.85)]
    held = 6 + sum(ok for *_, ok in score3)
    failed = 3 + sum(not ok for *_, ok in score3)
    header(s, f"Predictions vs measurements  ·  {held} of 15 held, {failed} failed, 1 unclear", "Written before the runs, scored after")
    score = [("1. Ball in view: verifier, twin ≥ 18/20 correct", "19  ·  19", "held"),
             ("2. Absent: twin “done” 20/20, verifier refuses ≥ 18", "20  ·  20 refused", "held"),
             ("3. Threshold keeping ≥ 18 present lets ≥ 10 absent in", "4–8 of 20", "failed"),
             ("4. “scarlet” works; “crimson” refused", "20/20  ·  20/20", "held"),
             ("5. Two-step: correct hand ≥ 18; none if absent", "19/20  ·  0/20", "held"),
             ("6. Dim light (× 0.5): verifier keeps ≤ 10/20", "18/20 (hue)", "failed"),
             ("R1. PPO with evidence as good as the verifier", "19 · 0; fresh 99 · 0", "held"),
             ("R2. No λ: confidence ≥ 16/20 and ≤ 2 false", "16 · 2 (v1); 15 · 3 (v2)", "unclear"),
             ("R3. LOOK again recovers misses", "never looks again", "failed"),
             ("R4. ≤ 1/20 false at every light", "0 at all 6 levels", "held")]
    table(s, [("Parts 1 and 2", "Measured", "Verdict")] + score, 0.6, 1.8, (4.75, 2.45, 1.0), size=11,
          colours={"held": GOOD, "failed": BAD, "unclear": AMBER_DARK})
    table(s, [("Part 3 (v2)", "Measured", "Verdict")] + [(a, b, "held" if ok else "failed") for a, b, ok in score3],
          8.95, 1.8, (2.0, 1.03, 0.75), size=11, colours={"held": GOOD, "failed": BAD})
    footer(s, deck, f"CHECK PASS (Part 1)  ·  PART 2 CHECK PASS, live 40/40  ·  PART 3 CHECK: v1 FAIL, v2 PASS, live {sp['live']}")

    # 16 -- takeaways -----------------------------------------------------------------
    s = deck.slide(dark=True, big_wave=True, notes=(
        "Three answers to 'when should the robot refuse?': when a second sense disagrees with the network, not when the "
        "network is unsure; when P(correct) is below lambda / (1 + lambda), which RL can learn, but only with the "
        "evidence in its state, enough training, and a simple baseline to catch it when it stalls, as ours did; and "
        "between every step of a plan. Next: a decoy ball of the same colour, because a colour check verifies colour, "
        "not identity. Then questions."))
    header(s, "Takeaways", "When should the robot refuse?")
    points = [("1", "When a second sense disagrees with the network. Confidence alone can be made safe only by refusing half the real balls."),
              ("2", "When P(correct) < λ / (1 + λ): Chow’s rule. RL learns it, and when to stop looking (0.3 s, not 2 s), given the evidence, a curriculum, and a baseline to catch it when it stalls."),
              ("3", "Between every step of a plan. Without a check, a wrong look became a wrong action 100 times out of 100.")]
    for i, (num, body) in enumerate(points):
        y = 1.75 + i * 1.22
        dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.6), Inches(y), Inches(0.75), Inches(0.75))
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(AMBER)
        dot.line.fill.background()
        tf = dot.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = num
        r.font.name, r.font.size, r.font.bold = FONT, Pt(24), True
        r.font.color.rgb = rgb(NAVY)
        text(s, 1.65, y - 0.02, 11.0, 1.2, body, size=21)
    text(s, 0.6, 5.35, 12.1, 0.4, "Next: a decoy ball of the same colour. A colour check verifies colour, not identity.",
         size=15, color=ON_DARK_SOFT, italic=True)
    text(s, 0.6, 5.75, 12.1, 0.3, "Some parts of the code and text were written with the help of AI tools. "
         "We checked, ran and tested everything ourselves.", size=12, color=ON_DARK_SOFT)
    footer(s, deck, "Questions?")
    return deck


def main() -> int:
    for f in (VIDEO, POSTER):
        if not f.exists():
            print(f"missing {f}: run `python demo.py --video` and `python demo.py --still` first")
            return 1
    waves()
    deck = build(data())
    deck.prs.save(OUT)
    print(f"-> {OUT}  ({deck.n} slides, {OUT.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
