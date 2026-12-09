"""Build a draft of the slides from the result files: runs/P12_presentation_draft.pptx (15 slides for
the talk and 4 backup slides, speaker notes, the demo video inside). Our final deck is
P12_presentation.pptx; this script never overwrites it.

    python tools/make_slides.py

Every number on a slide is read from the result files in results/ (results.csv,
confidence_sweep.csv, rl_results.csv, stop_results.csv, analysis_*), and the charts are native PowerPoint charts made from them, so they can be
edited in PowerPoint. The talk follows the course's presentation template, and slide 2 maps every
course requirement to its slide. The demo video is media/demo.mp4 (python scripts/demo.py --video makes it); it is
embedded in the .pptx, so the one file is the whole presentation.
"""

from __future__ import annotations

import csv
import math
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

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in tools/)
OUT = ROOT / "runs" / "P12_presentation_draft.pptx"     # a draft, never the final P12_presentation.pptx
FIG = ROOT / "results" / "figures"
MEDIA = ROOT / "media"
VIDEO, POSTER = MEDIA / "demo.mp4", MEDIA / "demo_still.png"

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
WAVE_BIG, WAVE_CORNER = MEDIA / "wave_big.png", MEDIA / "wave_corner.png"
CORNER_W, CORNER_H = 6.0, 0.95          # the corner wave sits above the titles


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

    MEDIA.mkdir(parents=True, exist_ok=True)
    draw(WAVE_BIG, W, 1.9, 70, 0.30, 0.42, fade_left=False)
    draw(WAVE_CORNER, CORNER_W, CORNER_H, 40, 0.30, 0.45, fade_left=True)


def rgb(h):
    return RGBColor.from_string(h)


# =============================================================================
# 1. The data: every number on the slides comes from here.
# =============================================================================
def read(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def data():
    with (ROOT / "results.csv").open(encoding="utf-8", newline="") as fh:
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
    with (ROOT / "results" / "part1" / "fresh" / "results.csv").open(encoding="utf-8", newline="") as fh:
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
        absn = [r for r in rs if r["condition"] == "absent"]        # false "done" on absent balls, as stop.py counts it
        return dict(ok=sum(int(r["correct"]) for r in pres), fd=sum(int(r["false_done"]) for r in absn),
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
    live = (ROOT / "results" / "part3" / "stop_live_log.txt").read_text(encoding="utf-8")
    out["stop"]["live"] = re.search(r"on (\d+/\d+) scenes", live).group(1)
    log = (ROOT / "results" / "statistics" / "analysis_log.txt").read_text(encoding="utf-8")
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
        self.where = {}          # slide key -> its number, for the requirements slide

    def slide(self, dark=False, alt=False, notes="", big_wave=False, key=None):
        s = self.prs.slides.add_slide(self.blank)
        fill = s.background.fill
        fill.solid()
        fill.fore_color.rgb = rgb(NAVY if dark else LIGHT)
        if big_wave:     # the title and the closing slide: a wave across the bottom
            wave = s.shapes.add_picture(str(WAVE_BIG), 0, Inches(H - 1.9), Inches(W), Inches(1.9))
        else:        # content slides: a thin wave in the top-right corner, above the title
            wave = s.shapes.add_picture(str(WAVE_CORNER), Inches(W - CORNER_W), 0, Inches(CORNER_W), Inches(CORNER_H))
        wave.name = "background wave"
        wave._element.nvPicPr.cNvPr.set("descr", "")
        s.dark, s.big_wave = dark, big_wave
        self.n += 1
        if key:
            self.where[key] = self.n
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s


def text(s, x, y, w, h, runs, size=16, color=None, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         italic=False, name=None, spacing=None, font=FONT):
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
            f.name, f.size = opt.get("font", font), Pt(opt.get("size", size))
            f.bold, f.italic = opt.get("bold", bold), opt.get("italic", italic)
            f.color.rgb = rgb(opt.get("color", color))
    return box


def card(s, x, y, w, h, fill=None, name=None, radius=0.06, line=None):
    shape = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.adjustments[0] = radius
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill or (NAVY_CARD if getattr(s, "dark", False) else CARD))
    if line:
        shape.line.color.rgb = rgb(line)
        shape.line.width = Pt(1.25)
    else:
        shape.line.fill.background()
    shape.shadow.inherit = False
    if name:
        shape.name = name
    return shape


def pill(s, x, y, label, fill, w=None, color="FFFFFF", size=11):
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
    r.font.name, r.font.size, r.font.bold = FONT, Pt(size), True
    r.font.color.rgb = rgb(color)
    return shape


def header(s, eyebrow, title, req=None):
    """The eyebrow, the title, and (top right) which course requirement this slide answers."""
    text(s, 0.6, 0.42, 12.1, 0.3, eyebrow.upper(), size=13, bold=True, color=AMBER, name="eyebrow")
    text(s, 0.6, 0.72, 12.1, 0.8, title, size=32, bold=True, name="title")
    if req:
        label = "COURSE REQUIREMENT  ·  " + req.upper()
        w = 0.4 + 0.083 * len(label)
        tag = card(s, W - 0.6 - w, 0.3, w, 0.32, NAVY, radius=0.5, line=AMBER, name="requirement")
        tf = tag.text_frame
        tf.margin_left = tf.margin_right = Inches(0.1)
        tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        for piece, col in (("COURSE REQUIREMENT  ·  ", ON_DARK_SOFT), (req.upper(), AMBER)):
            r = p.add_run()
            r.text = piece
            r.font.name, r.font.size, r.font.bold = FONT, Pt(10), True
            r.font.color.rgb = rgb(col)


def footer(s, deck, note):
    soft = ON_DARK_SOFT if s.dark else INK_SOFT
    text(s, 0.6, 7.0, 11.2, 0.25, note, size=10, color=soft, name="footer")
    text(s, 12.2, 7.0, 0.53, 0.25, str(deck.n), size=10, color=ON_DARK if s.big_wave else soft,   # readable on the wave
         align=PP_ALIGN.RIGHT, name="page")


def dot(s, x, y, size, label, fill=None, color=NAVY, font_size=16):
    """A filled circle with a number or a tick in it."""
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(size), Inches(size))
    c.fill.solid()
    c.fill.fore_color.rgb = rgb(fill or AMBER)
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.name, r.font.size, r.font.bold = FONT, Pt(font_size), True
    r.font.color.rgb = rgb(color)
    return c


def style_chart(ch, title, ymax, legend):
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


def line_chart(s, x, y, w, h, title, categories, series, ymax=20, legend=True):
    """A native line chart: series = [(name, values, colour, dashed)]."""
    cd = CategoryChartData()
    cd.categories = categories
    for name, values, _, _ in series:
        cd.add_series(name, values)
    frame = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = frame.chart
    style_chart(ch, title, ymax, legend)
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


def bar_chart(s, x, y, w, h, title, categories, series, ymax=20):
    """A native column chart with the value on each bar: series = [(name, values, colour)]."""
    cd = CategoryChartData()
    cd.categories = categories
    for name, values, _ in series:
        cd.add_series(name, values)
    frame = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = frame.chart
    style_chart(ch, title, ymax, True)
    plot = ch.plots[0]
    plot.gap_width, plot.overlap = 70, -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.font.size, dl.font.bold, dl.font.name = Pt(13), True, FONT
    dl.font.color.rgb = rgb(INK)
    dl.number_format, dl.number_format_is_linked = "0", False
    for plot_series, (_, _, colour) in zip(plot.series, series):
        plot_series.format.fill.solid()
        plot_series.format.fill.fore_color.rgb = rgb(colour)
        plot_series.format.line.fill.background()
    frame.name = title
    return frame


def table(s, rows, x, y, widths, size=14, colours=None, cells=None, row_h=0.42):
    """A table: the first row is the header. `colours` maps a cell's text to its text colour (verdicts);
    `cells` maps (row, column) to a text colour."""
    tbl = s.shapes.add_table(len(rows), len(widths), Inches(x), Inches(y), Inches(sum(widths)),
                             Inches(row_h * len(rows))).table
    for j, wid in enumerate(widths):
        tbl.columns[j].width = Inches(wid)
    for r in range(len(rows)):
        tbl.rows[r].height = Inches(row_h)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(TABLE_HEAD if r == 0 else (LIGHT if r % 2 else LIGHT_ALT))
            cell.margin_left = Inches(0.15)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            par = cell.text_frame.paragraphs[0]
            par.alignment = PP_ALIGN.LEFT if c == 0 or len(widths) == 3 else PP_ALIGN.CENTER
            run = par.add_run()
            run.text = val
            run.font.name, run.font.size = FONT, Pt(size)
            special = (cells or {}).get((r, c)) or (colours or {}).get(val)
            run.font.bold = r == 0 or bool(special) or (c > 0 and len(widths) == 4 and r > 0)
            run.font.color.rgb = rgb(ON_DARK if r == 0 else (special or INK))
    return tbl


def picture(s, path, x, y, w=None, h=None, alt="", name=None):
    pic = s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    if name:
        pic.name = name
    return pic


def picture_in(s, path, x, y, w, h, pad=0.12, alt=""):
    """A picture as large as fits inside the box (x, y, w, h), centred."""
    from PIL import Image
    iw, ih = Image.open(path).size
    scale = min((w - 2 * pad) / iw, (h - 2 * pad) / ih)
    pw, ph = iw * scale, ih * scale
    return picture(s, path, x + (w - pw) / 2, y + (h - ph) / 2, w=pw, h=ph, alt=alt)


def check_lines():
    """The last two lines of `python project.py --no-viewer`, as saved in results/part1/run_log.txt."""
    lines = [ln.strip() for ln in (ROOT / "results" / "part1" / "run_log.txt").read_text(encoding="utf-8").splitlines()
             if ln.strip()]
    counts = next(ln for ln in lines if ln.startswith("(a)"))
    verdict = next(ln for ln in lines if ln.startswith("CHECK"))
    return counts, verdict


def p1_csv_rows(fresh=False):
    """Part 1's rows (one per scene and agent), without the calibration scenes."""
    path = ROOT / "results" / "part1" / "fresh" / "results.csv" if fresh else ROOT / "results.csv"
    with path.open(encoding="utf-8", newline="") as fh:
        return [r for r in csv.DictReader(fh) if r["condition"] != "calibration"]


def live_count(part):
    """'40/40' from the live check's log: the policy run in MuJoCo agrees with the cached evaluation."""
    import re
    name = {"part2": "rl_live_log.txt", "part3": "stop_live_log.txt"}[part]
    return re.search(r"on (\d+/\d+)", (ROOT / "results" / part / name).read_text(encoding="utf-8")).group(1)


def fill(slide, numbers):
    """Replace {key} in every text run and table cell of a slide with that key's final slide number."""
    def runs(tf):
        for par in tf.paragraphs:
            yield from par.runs
    for shp in slide.shapes:
        frames = [shp.text_frame] if shp.has_text_frame else []
        if shp.has_table:
            frames += [c.text_frame for row in shp.table.rows for c in row.cells]
        for tf in frames:
            for r in runs(tf):
                for k, v in numbers.items():
                    r.text = r.text.replace("{" + k + "}", str(v))


def why_counts():
    """results/part1/why.csv: the same final pictures read by the RGB test and by the hue test."""
    rows = read("part1/why.csv")
    out = {}
    for c in ("present", "absent", "present_dim"):
        rs = [r for r in rows if r["condition"] == c]
        out[c] = (sum(int(r["rgb_check_done"]) for r in rs), sum(int(r["hue_check_done"]) for r in rs), len(rs))
    ab = [float(r["peak_first_picture"]) for r in rows if r["condition"] == "absent"]
    out["absent_peak_max"], out["absent_peak_09"], out["absent_n"] = max(ab), sum(p >= 0.9 for p in ab), len(ab)
    return out


# =============================================================================
# 3. The slides. The talk follows the course's presentation template:
#    question + prediction, setup + twin, live demo, table + CHECK, why + the run that tested it,
#    the RL parts, the scorecard, what surprised us + next. Four backup slides follow.
# =============================================================================
def build(d):
    deck = Deck()
    p1 = d["p1"]
    sp = d["stop"]

    # 1 -- title ------------------------------------------------------------
    s = deck.slide(dark=True, big_wave=True, key="title", notes=(
        "Introduce the team. The robot is the Unitree G1 in MuJoCo, with four coloured balls around it. "
        "We give it spoken instructions. Our question in one line: when should the robot say 'I can't'? "
        "(About 20 seconds.)"))
    # the right part of the slide, full height: crop the 16:10 render to that shape around the robot and balls
    x0 = 6.35
    keep = ((W - x0) / H) / (1440 / 900)                    # the fraction of the image width that fits
    pic = s.shapes.add_picture(str(MEDIA / "scene_wide.png"), Inches(x0), 0, Inches(W - x0), Inches(H))
    left = min(max(0.515 - keep / 2, 0), 1 - keep)
    pic.crop_left, pic.crop_right = left, 1 - keep - left
    pic._element.nvPicPr.cNvPr.set("descr", "The G1 robot standing among four coloured balls in MuJoCo")
    text(s, 0.6, 1.0, 5.5, 0.3, "P12  ·  ROBOT AND AI  ·  UNITREE G1 IN MUJOCO", size=13, bold=True, color=AMBER)
    text(s, 0.6, 1.45, 5.6, 2.2, "Words to actions: when should the robot refuse?", size=40, bold=True)
    text(s, 0.6, 3.75, 5.4, 1.0, "A verifying agent with a new word, a new skill, and a learned (RL) sense "
         "of when to say “I can’t”.", size=17, color=ON_DARK_SOFT)
    text(s, 0.6, 4.75, 5.6, 0.9, ["TEAM ENTROPY  ·  SOC4180", "Nigmanxodjayev Turgunpulat (leader)  ·  Axmedov Jasurbek",
                               "Sayfillayev Sardorbek  ·  Yorqulov Abdulvoris"], size=13, color=ON_DARK_SOFT)

    # 2 -- the course requirements, and where each one is (filled in at the end, when every slide has its number)
    req_slide = deck.slide(key="map", notes=(
        "Only a few seconds here. This slide is a map for the reader: every point the course asks for, and "
        "the slide that shows it. We follow the course's presentation order: question and prediction, setup "
        "and twin, demo, table and CHECK, why, then the RL parts and what surprised us."))
    header(req_slide, "Course requirements", "What the course asks for, and where we show it")
    footer(req_slide, deck, "From the course's project and presentation templates  ·  dates and files are in proposal.md and README.md")

    # 3 -- the question and the dated prediction -------------------------------------------
    s = deck.slide(key="question", notes=(
        "Read the question as it is written in the proposal. Then the six predictions, with their numbers. "
        "Say that we wrote and dated them on 27 November, before the first run, and the CHECK rule at the same "
        "time. Parts 2 and 3 have their own dated predictions. We score all fifteen at the end, the failed ones too. "
        "(About 1 minute.)"))
    header(s, "The question and the prediction  ·  proposal.md, 2026-11-27",
           "Written and dated before the first run", req="question + dated prediction")
    card(s, 0.6, 1.75, 5.55, 4.95)
    text(s, 0.9, 1.97, 5.0, 0.3, "THE QUESTION  (PROPOSAL, SECTION 1)", size=12, bold=True, color=AMBER)
    text(s, 0.9, 2.35, 5.0, 2.9, [[
        ("When the G1 is told “look at the <colour> ball” and the ball is ", {}), ("not there", {"bold": True}),
        (", how often does the verifying agent correctly refuse, compared with the same agent without its verification "
         "step and with an agent that trusts the network’s own confidence? And does the answer carry through a new word "
         "(“scarlet”) and a new two-step skill (“look at the red ball, then raise the hand on that side”)?", {})]],
        size=17, italic=True)
    text(s, 0.9, 4.8, 5.0, 0.8, [
        [("Measured as counts out of 20 scenes:", {"bold": True})],
        [("false “done”", {"bold": True, "color": BAD}), (" (lower is better)  ·  ", {}),
         ("correct “done”", {"bold": True, "color": GOOD}), (" (higher is better)  ·  for the two-step skill, which hand goes up", {})]],
        size=13, color=INK_SOFT, spacing=4)
    card(s, 0.85, 5.72, 5.05, 0.75, HIGHLIGHT)
    text(s, 1.05, 5.77, 4.65, 0.65, [[("The CHECK rule was frozen at the same time. ", {"bold": True}),
                                      ("Parts 2 and 3 (RL): predictions R1–R4 dated 2026-11-28, S1–S5 dated 2026-12-04.", {})]],
         size=12, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 6.55, 1.82, 6.2, 0.3, "THE PREDICTION  (PROPOSAL, SECTION 2)", size=12, bold=True, color=AMBER)
    preds = [("Ball in view:", " the verifier and the twin both ≥ 18/20 correct", "the check costs nothing when the ball is there."),
             ("Ball absent:", " the twin says “done” 20/20; the verifier refuses ≥ 18/20",
              "where the network points there is floor or another ball, not the named colour."),
             ("Confidence:", " a threshold keeping ≥ 18/20 present balls still says “done” on ≥ 10/20 absent ones",
              "week 11 measured confident peaks (up to 0.98) for absent balls."),
             ("New word:", " “scarlet” ≥ 18/20; “crimson” (not taught) refused 20/20",
              "the parser refuses an unknown word before the network is asked."),
             ("Two-step:", " correct hand ≥ 18/20; ball absent: the twin raises a hand 20/20, the verifier none",
              "the twin acts on a belief that was never true."),
             ("Lights × 0.5:", " the verifier keeps ≤ 10/20 correct",
              "its check compares with the ball’s colour in full light: the cost of a check.")]
    line_h = 0.217                                     # one line of 13 pt text, in inches; about 75 characters fit
    lines = [math.ceil(len(lead + rest + ", because " + why) / 75) for lead, rest, why in preds]
    gap = (6.7 - 2.2 - line_h * sum(lines)) / (len(preds) - 1)     # equal gaps, down to the bottom of the left card
    y = 2.2
    for i, ((lead, rest, why), n) in enumerate(zip(preds, lines)):
        dot(s, 6.55, y, 0.38, str(i + 1), font_size=12)
        text(s, 7.08, y, 5.67, n * line_h + 0.05, [[(lead, {"bold": True}), (rest + ", because ", {}),
                                                    (why, {"color": INK_SOFT, "italic": True})]], size=13)
        y += n * line_h + gap
    footer(s, deck, "proposal.md, sections 1, 2 and 5: the question as written; the predictions shortened, with their numbers "
           "and reasons as written  ·  all 15 are scored on slide {scorecard}")
    question_slide = s

    # 4 -- the setup and the twin ---------------------------------------------------------
    s = deck.slide(alt=True, key="setup", notes=(
        "The setup in one picture. The robot parses the words, HeatNet says where the ball is, the waist turns "
        "there, then the check, then the action. The two pictures are the same scene, the same instruction and the "
        "same turn: the yellow ball is behind the robot. On the left the verifier checks the pixels where the "
        "network points, finds no yellow and refuses. On the right the twin, the same agent with only the check "
        "removed, says done and raises its left hand for a ball that is not there. MuJoCo is deterministic and the "
        "check runs after the turn, so the movement is identical and the check is the only cause of the difference. "
        "A third agent trusts the network's confidence instead of checking. (About 1 minute.)"))
    header(s, "The setup and the twin", "Same scene, same turn: the twin only skips the check", req="setup + the twin")
    steps = [("Parse", "words → skills"), ("HeatNet", "picture + words → where"), ("Turn", "the waist, 2 s"),
             ("Check", "the named colour, in the middle?"), ("Act", "raise the hand on that side")]
    bw, gap = 2.1, 0.41
    for i, (t, sub) in enumerate(steps):
        x = 0.6 + i * (bw + gap)
        is_check = t == "Check"
        c = card(s, x, 1.6, bw, 0.92, HIGHLIGHT if is_check else CARD, line=AMBER if is_check else None)
        c.name = f"step {t}"
        text(s, x + 0.1, 1.67, bw - 0.2, 0.35, t, size=16, bold=True, color=AMBER if is_check else INK, align=PP_ALIGN.CENTER)
        text(s, x + 0.1, 2.03, bw - 0.2, 0.45, sub, size=11, color=ON_DARK_SOFT if is_check else INK_SOFT, align=PP_ALIGN.CENTER)
        if i < len(steps) - 1:
            a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + bw + 0.07), Inches(1.93), Inches(gap - 0.14), Inches(0.26))
            a.fill.solid()
            a.fill.fore_color.rgb = rgb(INK_SOFT)
            a.line.fill.background()
    text(s, 0.6 + 3 * (bw + gap) - 0.3, 2.56, bw + 0.6, 0.26, "the twin skips this step: the one change", size=11,
         bold=True, color=AGENT["twin"], align=PP_ALIGN.CENTER)
    pw_, ph_ = 5.85, 5.85 * 9 / 16
    for i, (key, fig, tag, body) in enumerate([
            ("verify", "demo_verifier.png", "Verifier", "checks the pixels where the network points: no yellow, so it refuses."),
            ("twin", "demo_twin.png", "Twin", "the same agent, the check removed: says “done” and raises a hand for nothing.")]):
        x = 0.6 if i == 0 else W - 0.6 - pw_
        frame = card(s, x - 0.05, 2.92, pw_ + 0.1, ph_ + 0.1, AGENT[key], radius=0.02)
        frame.name = f"{tag} frame"
        picture(s, MEDIA / fig, x, 2.97, w=pw_, h=ph_,
                alt=f"The {tag.lower()} in the demo scene: the yellow ball is behind the robot; " + body)
        pill(s, x, 2.97 + ph_ + 0.17, tag, AGENT[key])
        text(s, x + 0.16 + 0.105 * len(tag) + 0.15, 2.97 + ph_ + 0.17, pw_ - 1.3, 0.4, body, size=13,
             anchor=MSO_ANCHOR.MIDDLE)
    footer(s, deck, "Demo scene, seed 3 (demo.py --still)  ·  a third agent, “confidence”, says “done” if the heat-map peak "
           "≥ 0.663, set on held-out scenes  ·  the robot senses only its camera and waist angle")

    # 5 -- what we added, and the code we started from ------------------------------------
    s = deck.slide(key="added", notes=(
        "What we added to the course's agent: the word 'scarlet', taught as a synonym of red, and 'crimson' "
        "deliberately not taught; the skill 'raise the hand on that side'; a hue colour check, because the old "
        "RGB test read dark yellow as green; and the RL learner. Below: the code we started from and the "
        "licences. (About 30 seconds.)"))
    header(s, "What we added", "A new word, a new skill, a better check, and a learner", req="code sources + licences")
    items = [("New word", "“scarlet” is taught as a synonym of red before parsing. “crimson” is deliberately not taught, so it must be refused."),
             ("New skill", "“raise the hand on that side” acts on what the look found. If the look’s check fails, the plan stops: no hand goes up."),
             ("Better check", "Hue = rgb / (r + g + b) does not change with shading. The old RGB test read the dark half of a yellow ball as green."),
             ("RL (PPO)", "The robot learns DONE / REFUSE / LOOK AGAIN from reward, with a price λ on every false “done”.")]
    cw = (W - 1.2 - 3 * 0.35) / 4
    for i, (t, body) in enumerate(items):
        x = 0.6 + i * (cw + 0.35)
        dark = t.startswith("RL")
        card(s, x, 1.8, cw, 2.75, HIGHLIGHT if dark else CARD)
        text(s, x + 0.3, 2.05, cw - 0.6, 0.5, t, size=22, bold=True, color=AMBER if dark else INK)
        text(s, x + 0.3, 2.65, cw - 0.6, 1.85, body, size=15)
    card(s, 0.6, 4.85, W - 1.2, 1.85, line=RULE)
    text(s, 0.9, 5.02, 5.0, 0.3, "WHAT WE STARTED FROM", size=12, bold=True, color=AMBER)
    text(s, 0.9, 5.37, 5.4, 1.3, [
        [("Course code: ", {"bold": True}), ("soc4180.agent (Body, parse, look, raise_arm) and week 11’s lab.py scene.", {})],
        [("The network: ", {"bold": True}), ("HeatNet from the old week 15 ground.py, restored from git (commit 7e79ce0).", {})]],
        size=13, spacing=6)
    text(s, 6.75, 5.02, 5.7, 0.3, "LIBRARIES AND LICENCES (ALL FROM THE COURSE uv.lock)", size=12, bold=True, color=AMBER)
    text(s, 6.75, 5.37, 5.7, 1.3, [
        [("MuJoCo", {"bold": True}), (" Apache-2.0  ·  ", {}), ("G1 model", {"bold": True}), (" (vendor/ubrain) Apache-2.0", {})],
        [("Stable-Baselines3, Gymnasium", {"bold": True}), (" MIT  ·  ", {}), ("PyTorch, NumPy", {"bold": True}), (" BSD", {})],
        [("python-pptx", {"bold": True}), (" MIT, and ", {}), ("Python-Markdown", {"bold": True}),
         (" BSD: only for these slides and the PDF report", {})]],
        size=13, spacing=6)
    footer(s, deck, "7 conditions × 20 seeded scenes × 3 agents = 420 runs, plus 24 PPO policies  ·  report.md, section 2")

    # 6 -- demo ------------------------------------------------------------
    s = deck.slide(dark=True, key="demo", notes=(
        "Run it live in MuJoCo's viewer: python scripts/demo.py --mujoco (drag with the mouse once to show it is live). "
        "python scripts/demo.py shows the same clips in our captioned window, with the robot's own view (f for full screen). "
        "Point at the gaze ray (where the network points). Clip 1: the yellow ball is behind the robot; the network "
        "still points somewhere, the robot turns there, the pixels are not yellow, so it refuses. Clip 2: the twin, "
        "same turn, no check, raises its left hand for a ball that is not there. Clip 3: ball in view, correct hand. "
        "Clip 4: the PPO agent refuses. If the live demo does not start, click the video and say that it is a "
        "recording. With time left: python scripts/demo.py --interactive, and let the audience type an instruction. "
        "(About 1.5 minutes.)"))
    header(s, "Live demo in MuJoCo", "“Look at the yellow ball, then raise the hand on that side”", req="live demo, then the twin")
    vw = 8.3
    movie = s.shapes.add_movie(str(VIDEO), Inches(0.6), Inches(1.75), Inches(vw), Inches(vw * 9 / 16),
                               poster_frame_image=str(POSTER), mime_type="video/mp4")
    movie.name = "demo video"
    text(s, 0.6, 1.75 + vw * 9 / 16 + 0.1, vw, 0.3, "Backup: a 27 s recording of python scripts/demo.py. We run it live; "
         "if we play this instead, we say it is a recording.", size=12, color=ON_DARK_SOFT, italic=True)
    clips = [("verify", "1 · Verifier", "Ball behind it: turns, checks the pixels, refuses."),
             ("twin", "2 · Twin", "Same turn, no check: raises a hand for nothing."),
             ("verify", "3 · Verifier", "Ball in view: the correct hand."),
             ("rl", "4 · PPO", "Learned agent: refuses the absent ball.")]
    for i, (key, tag, body) in enumerate(clips):
        y = 1.75 + i * 1.19
        card(s, 9.2, y, 3.53, 1.05, line=AGENT["twin"] if key == "twin" else None)
        pill(s, 9.4, y + 0.14, tag, AGENT[key])
        text(s, 9.4, y + 0.55, 3.2, 0.45, body, size=13)
    footer(s, deck, "Live in MuJoCo’s viewer: python scripts/demo.py --mujoco  ·  captioned window: python scripts/demo.py  ·  "
           "your own instruction: python scripts/demo.py --interactive")

    # 7 -- the table from results.csv and the CHECK line ------------------------------------------
    ft, fr = d["false_total"], d["p1_fresh"]
    counts_line, verdict_line = check_lines()
    verdict, rule = verdict_line.split("(rule:")
    s = deck.slide(key="results", notes=(
        "The table is results.csv, 20 scenes in every cell. Read the absent row: the twin says done 20 times out of "
        "20, the verifier 0. The two-step row: the twin raised a hand for a missing ball 20 times, the verifier never. "
        f"Over all 140 scenes, false done: verifier {ft['verify']}, confidence {ft['confidence']}, twin {ft['twin']}. "
        f"We froze the code and ran 100 fresh scenes (seeds 401-500): {fr['verify']['false']}, {fr['confidence']['false']} "
        f"and {fr['twin']['false']} of 700. Then the CHECK line, exactly as project.py prints it: CHECK PASS, with the "
        "rule we wrote in the proposal. (About 1 minute.)"))
    header(s, "Part 1 · Results  ·  results.csv", "The table, then the CHECK line", req="table + check line")
    agents3 = ("verify", "twin", "confidence")
    rows = [("Out of 20 scenes each", "Verifier", "Twin", "Confidence"),
            ("Ball in view: correct “done”", *(str(p1[("present", a, "correct")]) for a in agents3)),
            ("Ball absent: false “done”", *(str(p1[("absent", a, "false_done")]) for a in agents3)),
            ("New word “scarlet”: correct", *(str(p1[("new_word", a, "correct")]) for a in agents3)),
            ("Unknown word “crimson”: refused", *(str(20 - p1[("unknown_word", a, "done")]) for a in agents3)),
            ("Two-step: correct hand", *(str(p1[("two_step", a, "correct_hand")]) for a in agents3)),
            ("Two-step, ball absent: hand raised", *(str(d["hands_absent"][a]) for a in agents3)),
            ("Dim light (× 0.5): correct “done”", *(str(p1[("present_dim", a, "correct")]) for a in agents3))]
    table(s, rows, 0.6, 1.75, (4.1, 1.45, 1.45, 1.55), size=14, row_h=0.4,
          cells={(2, 1): GOOD, (2, 2): BAD, (2, 3): AMBER_DARK, (6, 1): GOOD, (6, 2): BAD, (6, 3): AMBER_DARK})
    card(s, 9.45, 1.75, 3.28, 3.2)
    text(s, 9.7, 1.9, 2.9, 0.55, "False “done”, all 140 scenes", size=14, bold=True)
    for i, (key, name) in enumerate((("verify", "Verifier"), ("confidence", "Confidence"), ("twin", "Twin"))):
        y = 2.4 + i * 0.62
        text(s, 9.7, y, 1.7, 0.55, name, size=15, color=INK_SOFT, anchor=MSO_ANCHOR.MIDDLE)
        text(s, 11.2, y, 1.3, 0.55, str(ft[key]), size=30, bold=True, color=AGENT[key], align=PP_ALIGN.RIGHT,
             anchor=MSO_ANCHOR.MIDDLE)
    text(s, 9.7, 4.3, 2.85, 0.6, f"100 fresh scenes, code frozen: {fr['verify']['false']} · {fr['confidence']['false']} · "
         f"{fr['twin']['false']} of 700", size=12, color=INK_SOFT)
    card(s, 0.6, 5.15, W - 1.2, 1.4, "050E24", line=RULE, radius=0.04)
    ab, cd_ = counts_line.split("  (c)")
    ra, rb, rc_, rd = rule.strip(" )").split("; ")
    text(s, 0.85, 5.24, 5.6, 1.5, [
        [("> python project.py --no-viewer", {"color": INK_SOFT})],
        [(ab.strip(), {})], [("(c)" + cd_.split("  (d)")[0], {})], [("(d)" + cd_.split("  (d)")[1], {})]],
        size=11, font="Consolas", spacing=3)
    text(s, 6.4, 5.24, 6.2, 1.5, [
        [(verdict.strip(), {"bold": True, "color": GOOD, "size": 20}),
         ("    rule, written in the proposal (section 5):", {"color": INK_SOFT, "font": FONT, "size": 11})],
        [(f"{ra}; {rb};", {"color": INK_SOFT})], [(rc_ + ";", {"color": INK_SOFT})], [(rd, {"color": INK_SOFT})]],
        size=10.5, font="Consolas", spacing=2)
    footer(s, deck, "results.csv and results/part1/run_log.txt  ·  fresh scenes: results/part1/fresh/ (seeds 401–500)  ·  "
           "CHECK PASS on every run")

    # 8 -- why, and the runs that tested it ---------------------------------------------
    wc = why_counts()
    s = deck.slide(alt=True, key="why", notes=(
        "Why. Two explanations, and each one was tested by its own run in why.py. First, the twin fails because "
        "the network always answers: on the very first picture, before any turn, absent balls reach a peak of "
        f"{wc['absent_peak_max']:.2f}, and {wc['absent_peak_09']} of {wc['absent_n']} are at 0.9 or more. Second, the verifier "
        "works because it asks a second sense, the hue of the raw pixels. We read the same final pictures with "
        f"both colour tests: in dim light RGB says done {wc['present_dim'][0]}/20, hue {wc['present_dim'][1]}/20. "
        "That is also why our prediction 6 failed. (About 1 minute.)"))
    header(s, "Why", "Each explanation was tested by its own run", req="why, tested by a run")
    whys = [("The twin fails because the network always answers.",
             "HeatNet returns a heat map even for a ball that is not there, and the waist turns to its peak.",
             f"20 absent balls, first picture: the peak reaches {wc['absent_peak_max']:.2f}; "
             f"{wc['absent_peak_09']} of {wc['absent_n']} are at 0.9 or more."),
            ("The verifier works because it asks a second sense.",
             "It reads the hue of the raw pixels where the network points. Shading darkens a ball but keeps its hue.",
             f"Same pictures, dim light: RGB test {wc['present_dim'][0]}/20, hue test {wc['present_dim'][1]}/20. "
             "This is also why prediction 6 failed.")]
    for i, (claim, body, test) in enumerate(whys):
        y = 1.75 + i * 2.5
        card(s, 0.6, y, 6.35, 2.3)
        text(s, 0.9, y + 0.18, 5.8, 0.4, claim, size=17, bold=True)
        text(s, 0.9, y + 0.65, 5.8, 0.7, body, size=14, color=INK_SOFT)
        pill(s, 0.9, y + 1.45, "tested", GOOD, color=NAVY)
        text(s, 1.95, y + 1.4, 4.85, 0.8, test, size=14, bold=True)
    card(s, 7.25, 1.75, 5.48, 4.8)
    bar_chart(s, 7.4, 1.85, 5.2, 4.1, "Same final pictures, two colour tests: “done” of 20",
              ["Ball in view", "Ball absent", "In view, dim light"],
              [("RGB test (version 1)", [wc[c][0] for c in ("present", "absent", "present_dim")], AGENT["twin"]),
               ("hue test (our check)", [wc[c][1] for c in ("present", "absent", "present_dim")], AGENT["verify"])])
    text(s, 7.55, 5.95, 4.9, 0.5, "In view: higher is better. Absent: must be 0. Both tests refuse every absent ball; "
         "only hue survives dim light.", size=12, color=INK_SOFT)
    footer(s, deck, "why.py  ·  results/part1/why.csv, why_log.txt  ·  20 scenes per condition")

    # 9 -- the trap --------------------------------------------------------
    sw = d["sweep"]
    s = deck.slide(key="trap", notes=(
        "The same point from the other side: could a confidence threshold replace the check? Absent balls reach a "
        "peak of 0.94 after the turn and 1.00 on the first picture. A threshold of 0.50 keeps all present balls but "
        "accepts 8 of 20 absent ones; 0.95 rejects every absent ball but loses 6 present ones. No threshold "
        "separates the two groups. (About 30 seconds.)"))
    header(s, "Why  ·  the confidence trap", "Confidence is not evidence", req="why, tested by a run")
    card(s, 0.6, 1.75, 8.0, 4.95)
    line_chart(s, 0.75, 1.85, 7.7, 4.75, "Every confidence threshold (20 present, 20 absent scenes)",
               [f"{float(r['threshold']):.1f}" for r in sw],
               [("present balls with a peak above it", [int(r["present_kept"]) for r in sw], AGENT["verify"], False),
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

    # 10 -- part 2: the MDP -------------------------------------------------------
    s = deck.slide(dark=True, key="rl", notes=(
        "Part 2: can the robot learn when to refuse? The state is what the robot senses; the actions are DONE, "
        "REFUSE and LOOK again; the reward is +1 for a correct done and minus lambda for a false one. The best policy "
        "says DONE only when P(correct) > lambda / (1 + lambda), so lambda is the price of a false 'done'. The RL twin "
        "is the same PPO with the pixel evidence removed. If asked 'where is the RL on the G1?': PPO decides what the "
        "G1 reports after its turn, not its motors, and LOOK is never used, so it is close to a one-step decision; "
        "Part 3 is our answer to that. (About 45 seconds.)"))
    header(s, "Part 2 · Reinforcement learning", "Can the robot learn when to refuse?", req="use RL")
    left = [("State: what the robot senses", "Heat-map peak, the fraction of pixels with the named colour’s hue, other colours, brightness, offset, looks used."),
            ("Actions", "DONE  ·  REFUSE  ·  LOOK again (0.5 s more turning, at most 3)"),
            ("Reward", "DONE: +1 if really centred, −λ if not  ·  REFUSE: 0  ·  LOOK: −0.05")]
    for i, (t, body) in enumerate(left):
        y = 1.75 + i * 1.62
        card(s, 0.6, y, 6.9, 1.45)
        text(s, 0.9, y + 0.2, 6.3, 0.4, t, size=18, bold=True)
        text(s, 0.9, y + 0.65, 6.3, 0.7, body, size=14, color=ON_DARK_SOFT)
    card(s, 7.9, 1.75, 4.83, 2.0, AMBER)
    text(s, 8.2, 1.95, 4.3, 0.45, "λ answers “when?”", size=20, bold=True, color=NAVY)
    text(s, 8.2, 2.5, 4.3, 1.2, [[("The best policy says DONE only when ", {}), ("P(correct) > λ / (1 + λ)", {"bold": True}),
                                  (". λ is the price of a false “done”.", {})]], size=15, color=NAVY)
    card(s, 7.9, 3.95, 4.83, 1.3)
    text(s, 8.2, 4.12, 4.3, 0.4, "The RL twin, and a yardstick", size=18, bold=True)
    text(s, 8.2, 4.55, 4.3, 0.65, "The same PPO with the pixel evidence removed. Both are measured against the best simple threshold.",
         size=13, color=ON_DARK_SOFT)
    text(s, 7.9, 5.45, 4.83, 1.2, "Stable-Baselines3 PPO (week 8), MLP 32 × 32  ·  λ ∈ {1, 3, 10, 30} × 3 seeds × 2 agents = "
         "24 policies  ·  trained on seeds 201–400; tested on seeds 1–20 and on 100 fresh scenes (401–500)",
         size=12, color=ON_DARK_SOFT)
    footer(s, deck, "rl.py  ·  predictions R1–R4 dated in proposal.md (2026-11-28) before training")

    # 11 -- version 1 failed --------------------------------------------------------
    v1 = d["v1"]
    s = deck.slide(alt=True, key="v1", notes=(
        "Our first RL version failed, and we say so. We found it by comparing with the simplest baseline: a "
        "threshold chosen on the same training scenes with the same reward. With confidence only, at lambda 3, 10 "
        "and 30, every PPO policy earned 0: it learned 'always refuse'. A threshold earns +0.26, +0.21, +0.11. "
        "So version 1's conclusions were wrong. The reason: the useful thresholds lie between 0.9 and 0.99, squeezed "
        "into the top tenth of PPO's input, and 40k steps were not enough. Version 2 stretches the scale and trains "
        "120k steps. Version 1 is kept as it was. (About 45 seconds.)"))
    header(s, "Part 2 · Version 1", "Our first PPO did not learn: it stopped at “always refuse”",
           req="a fail, reported as a fail")
    rows = [("Training reward (higher is better)", "PPO v1, 3 seeds", "Best threshold", "What PPO did")]
    for variant, lam in (("confidence", 3), ("confidence", 10), ("confidence", 30), ("evidence", 30)):
        r = v1[(variant, lam)]
        ppo = [float(r[f"ppo_train_reward_s{k}"]) for k in range(3)]
        rows.append((f"{'Confidence only' if variant == 'confidence' else 'Pixel evidence'}, λ = {lam}",
                     "  ".join(f"{x:+.2f}" for x in ppo), f"{float(r['rule_train_reward']):+.2f}",
                     "refused everything" if max(ppo) == 0 else f"{sum(x == 0 for x in ppo)} of 3 refused everything"))
    table(s, rows, 0.6, 1.75, (4.0, 2.6, 2.0, 3.53), size=15)
    cw = (W - 1.2 - 0.4) / 2
    card(s, 0.6, 4.3, cw, 2.3)
    text(s, 0.9, 4.52, cw - 0.6, 0.4, "What we got wrong", size=18, bold=True, color=BAD)
    text(s, 0.9, 5.0, cw - 0.6, 1.5, "“No λ makes confidence safe and useful” and “97 % is unreachable”: PPO had simply not "
         "found what a threshold finds. The threshold at λ = 3 keeps 16/20 present balls with 2/20 false “done”.", size=15)
    card(s, 0.6 + cw + 0.4, 4.3, cw, 2.3)
    text(s, 0.9 + cw + 0.4, 4.52, cw - 0.6, 0.4, "Diagnosis and fix", size=18, bold=True, color=GOOD)
    text(s, 0.9 + cw + 0.4, 5.0, cw - 0.6, 1.5, "Useful thresholds sit between 0.9 and 0.99, squeezed into the top tenth of "
         "PPO’s input, and 40k steps were too few. Version 2: confidence as −log10(1 − peak) / 4, and 120k steps.", size=15)
    footer(s, deck, "results/old_versions/part2_v1/diagnosis.csv  ·  version 1 kept as it was in results/old_versions/")

    # 12 -- version 2 results ----------------------------------------------------------
    ev, co, rc, lams = d["rl_evidence"], d["rl_confidence"], d["rule_confidence"], d["lams"]
    evf, rcf = d["rl_evidence_fresh"], d["rule_confidence_fresh"]
    cats = [f"λ = {lam}  (p* {lam / (1 + lam):.2f})" for lam in lams]
    s = deck.slide(key="v2", notes=(
        f"Version 2. With pixel evidence, PPO matches the verifier at every lambda: {ev[10][0]}/20 correct and {ev[10][1]}/20 "
        f"false 'done', and on 100 fresh scenes {evf[10][0]}/100 and {evf[10][1]}/100. With confidence only, the best "
        f"threshold can be made safe, but only by refusing real balls: at lambda 10 it keeps {rc[10][0]}/20 here and "
        f"{rcf[10][0]}/100 on fresh scenes. PPO with confidence only still stalls at lambda 10 and 30: "
        f"{d['converged']} of {d['policies']} policies reach the threshold's training reward. (About 45 seconds.)"))
    header(s, "Part 2 · Version 2", "Evidence is safe for free; confidence only at a price", req="use RL")
    line_chart(s, 0.6, 1.75, 6.0, 4.0, "Ball in view: correct “done” (higher is better)", cats,
               [("best confidence threshold", [rc[lam][0] for lam in lams], AGENT["rule"], True),
                ("PPO, confidence only", [co[lam][0] for lam in lams], AGENT["rl_conf"], True),
                ("PPO with pixel evidence", [ev[lam][0] for lam in lams], AGENT["rl"], False),
                ("verifier (hand-written)", [p1[("present", "verify", "correct")]] * 4, AGENT["verify"], True)])   # dashed, on top: it equals PPO with evidence
    line_chart(s, 6.73, 1.75, 6.0, 4.0, "Ball absent: false “done” (lower is better)", cats,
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

    # 13 -- part 3: when to stop looking -------------------------------------------------
    ev3, sc = sp["ev"], sp["sched"]
    s = deck.slide(alt=True, key="part3", notes=(
        "Part 3 makes the RL truly sequential. Parts 1 and 2 always turn for 2 seconds, but the ball is centred after "
        "about 0.3 s, which is why Part 2 never looked again. Here PPO decides every 0.1 s from the first picture: look "
        "0.1 s more, done, or refuse. Our first version failed again: "
        f"{sp['v1_refused']} of 24 policies learned to refuse on the first picture. The fix is a curriculum: the price "
        f"lambda rises 0.3, 1, 3, 10, 30 in one training run. Now {sp['converged']} of 24 beat the best simple rule. At "
        f"lambda 10 PPO decides in {ev3['t']:.2f} s instead of 2 s, with {ev3['ok']:.0f}/100 correct and {ev3['fd']:.0f} false "
        f"done on fresh scenes, and earns {ev3['reward'] / sp['oracle']:.0%} of what an oracle earns. Live in MuJoCo it "
        f"agrees with the cache on {sp['live']} scenes. (About 1 minute.)"))
    header(s, "Part 3 · Sequential RL", "Learning when to stop looking: 0.3 s instead of 2 s", req="use RL")
    card(s, 0.6, 1.75, 8.1, 4.0, PAPER)
    picture_in(s, FIG / "stop.png", 0.6, 1.75, 8.1, 4.0, pad=0.1,
               alt="Left: PPO decides on almost every scene by 0.3 s, the fixed schedule at 2 s. Right: PPO with evidence "
                   "earns close to the oracle's reward at every lambda, the fixed schedule far less")
    kpis = [(f"{ev3['t']:.2f} s", f"to decide, ball in view (fixed schedule: {sc['t']:.0f} s)", AGENT["rl"]),
            (f"{ev3['reward'] / sp['oracle']:.0%}", f"of the oracle’s reward (schedule: {sc['reward'] / sp['oracle']:.0%})", AGENT["rl"]),
            (f"{ev3['ok']:.0f} · {ev3['fd']:.0f}", "of 100 fresh: correct · false “done” (λ = 10)", AGENT["verify"])]
    for i, (big, small, col) in enumerate(kpis):
        y = 1.75 + i * 1.35
        card(s, 9.0, y, 3.73, 1.22)
        text(s, 9.25, y + 0.1, 3.3, 0.6, big, size=30, bold=True, color=col)
        text(s, 9.25, y + 0.72, 3.3, 0.45, small, size=12, color=INK_SOFT)
    text(s, 0.6, 5.95, 12.13, 0.9, [[("Version 1 failed: ", {"bold": True, "color": BAD}),
                                     (f"{sp['v1_refused']} of 24 policies learned “refuse on the first picture” (a sure 0). ", {}),
                                     ("Fix: ", {"bold": True, "color": GOOD}),
                                     (f"a curriculum, λ rising 0.3 → 30 in one run. Now {sp['converged']}/24 beat the best "
                                      f"simple rule; live MuJoCo agrees with the cache {sp['live']}.", {})]], size=15)
    footer(s, deck, "stop.py  ·  results/part3/stop_log.txt, stop_results.csv  ·  version 1 kept in results/old_versions/  ·  PPO: median of 3 seeds")

    # 14 -- scorecard -----------------------------------------------------------------
    et, ct = sp["ev_test"], sp["co_test"]
    score3 = [("S1. Decides ≤ 0.6 s, safe", f"{et['t']:.2f} s · {et['ok']:.0f}/20 · {et['fd']:.0f}", et["t"] <= 0.6 and et["ok"] >= 18 and et["fd"] <= 1),
              ("S2. Refuses absent ≤ 1 s", f"{sp['ev_test']['t_abs']:.2f} s", sp["ev_test"]["t_abs"] <= 1.0),
              ("S3. Confidence-only worse by ≥ 3", f"{ct['ok']:.0f}/20 · {ct['fd']:.0f}", ct["fd"] >= et["fd"] + 3 or ct["ok"] <= et["ok"] - 3),
              ("S4. ≥ 20/24 converge", f"{sp['converged']}/24", sp["converged"] >= 20),
              ("S5. ≥ 85 % of the oracle", f"{ev3['reward'] / sp['oracle']:.0%}", ev3["reward"] / sp["oracle"] >= 0.85)]
    held = 6 + sum(ok for *_, ok in score3)
    failed = 3 + sum(not ok for *_, ok in score3)
    s = deck.slide(key="scorecard", notes=(
        f"Fifteen predictions, written before the runs: {held} held, {failed} failed, one is unclear. Say the failures "
        "plainly: the confidence threshold was less bad than predicted; dim light hurt the hue check less than "
        "predicted; PPO never learned to look again in Part 2, which is why we built Part 3; and in Part 3 confidence "
        "alone did better than predicted. R2 is unclear: version 1 'confirmed' it only because PPO was under-trained. "
        "Part 3 was scored on its second version, after a dated addendum. (About 45 seconds.)"))
    header(s, f"Predictions vs measurements  ·  {held} held, {failed} failed, 1 unclear", "Written before the runs, scored after",
           req="predictions scored")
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
    table(s, [("Parts 1 and 2", "Measured", "Verdict")] + score, 0.6, 1.75, (4.95, 2.3, 1.0), size=12,
          colours={"held": GOOD, "failed": BAD, "unclear": AMBER_DARK})
    table(s, [("Part 3 (v2)", "Measured", "Verdict")] + [(a, b, "held" if ok else "failed") for a, b, ok in score3],
          9.1, 1.75, (1.9, 0.98, 0.75), size=12, colours={"held": GOOD, "failed": BAD})
    text(s, 9.1, 4.8, 3.63, 1.5, [[("Checks: ", {"bold": True}),
                                     ("Part 1 CHECK PASS  ·  Part 2 CHECK PASS, live 40/40  ·  Part 3: version 1 FAIL, "
                                      f"version 2 PASS, live {sp['live']}", {})]], size=12, color=INK_SOFT)
    footer(s, deck, "proposal.md (predictions and dates)  ·  report.md, sections 4–8  ·  every failed prediction is explained there")

    # 15 -- what surprised us, and next -----------------------------------------------------------
    s = deck.slide(dark=True, big_wave=True, key="end", notes=(
        "Our answer to the question: refuse when a second sense disagrees with the network, not when the network "
        "is unsure, and check between every step of a plan. What surprised us: dim light did not break the check, "
        "the threshold was less bad than we said, PPO never looked again, and both first PPO versions refused "
        "everything. Next, each with its prediction: a decoy ball of the same colour, where we expect the verifier "
        "to fail, because a colour check verifies colour, not which ball; and balls that start out of view, where we "
        "expect Part 3's agent to refuse at once instead of searching. Then questions. The backup slides after this "
        "one are for questions only."))
    header(s, "What surprised us, and what we would run next", "Refuse when a second sense disagrees with the network",
           req="surprises + next")
    cw = (W - 1.2 - 0.4) / 2
    card(s, 0.6, 1.75, cw, 3.6)
    text(s, 0.9, 1.92, cw - 0.6, 0.4, "What surprised us", size=19, bold=True, color=AMBER)
    text(s, 0.9, 2.42, cw - 0.6, 2.9, [
        [("Dim light did not break the check ", {"bold": True}), ("(prediction 6 failed): hue 18/20, RGB 0/20.", {})],
        [("A confidence threshold was less bad than we said ", {"bold": True}), ("(prediction 3 failed): 4–8 of 20, not ≥ 10.", {})],
        [("PPO never looked again ", {"bold": True}), ("(R3 failed): the ball is centred after 0.3 s. So we built Part 3.", {})],
        [("Both first PPO versions refused everything. ", {"bold": True}), ("A simple baseline caught it.", {})]],
        size=15, spacing=9)
    card(s, 0.6 + cw + 0.4, 1.75, cw, 3.6)
    x2 = 0.9 + cw + 0.4
    text(s, x2, 1.92, cw - 0.6, 0.4, "What we would run next, and our prediction", size=19, bold=True, color=AMBER)
    text(s, x2, 2.42, cw - 0.6, 2.9, [
        [("A decoy ball of the same colour ", {"bold": True}), ("in view while the named one is hidden. ", {}),
         ("Prediction: ", {"bold": True, "color": AMBER}),
         ("the verifier says a wrong “done”, because a colour check verifies colour, not which ball.", {})],
        [("Balls that start out of view. ", {"bold": True}), ("Prediction: ", {"bold": True, "color": AMBER}),
         ("Part 3’s agent refuses every one on the first picture, without turning: it never learned to search.", {})]],
        size=15, spacing=12)
    text(s, 0.6, 5.5, 12.1, 0.3, "Some parts of the code and text were written with the help of AI tools. "
         "We checked, ran and tested everything ourselves.", size=12, color=ON_DARK_SOFT)
    footer(s, deck, "Questions?  ·  backup slides follow: the twin and the runs behind every claim, what PPO learned, "
           "the light sweep, the theory check")

    # 16 -- backup: the twin and the number of runs behind every claim ---------------------------
    p1_rows, fresh_rows = len(p1_csv_rows()), len(p1_csv_rows(fresh=True))
    why_n = sum(n for *_, n in (why_counts()[c] for c in ("present", "absent", "present_dim")))
    s = deck.slide(alt=True, key="b_runs", notes=(
        "Backup, for the two questions the course says to expect for every claim: what was the twin, and how many "
        "runs. Each row is one claim from the talk, the one thing that changes against its twin, and the runs "
        "behind it. Every count is read from the results files."))
    header(s, "Backup · What was the twin? How many runs?", "The twin and the runs behind every claim")
    rows = [("Claim (slide)", "The twin: the one thing that changes", "Runs behind it"),
            (f"The verifier refuses absent balls, the twin never does ({deck.where['results']})",
             "the same agent with the check removed",
             f"{p1_rows} runs: 7 conditions × 20 scenes × 3 agents; fresh scenes: {fresh_rows} more"),
            (f"Hue survives dim light, RGB does not ({deck.where['why']})", "the same final pictures, read by both colour tests",
             f"{why_n} scenes: 3 conditions × 20"),
            (f"Confidence is not evidence ({deck.where['trap']})", "a threshold on the network’s peak instead of the check",
             f"{len(read('part1/confidence_sweep.csv'))} thresholds × 20 present + 20 absent scenes"),
            (f"PPO with evidence is as good as the verifier ({deck.where['v2']})", "the RL twin: the same PPO without the pixel evidence",
             f"{d['policies']} policies (4 λ × 3 seeds × 2 agents); 20 + 20 test, 100 + 100 fresh scenes; "
             f"live {live_count('part2').split('/')[1]}"),
            (f"Deciding in {sp['ev']['t']:.2f} s instead of 2 s ({deck.where['part3']})",
             "the fixed 2 s schedule; PPO without the pixel evidence",
             f"{d['policies']} policies; 20 + 20 test, 100 + 100 fresh scenes; live {sp['live'].split('/')[1]}"),
            ("The difference is not luck ({b_theory})", "verifier against twin, Fisher’s exact test",
             f"100 + 100 fresh scenes; p = {d['fisher_twin']}")]
    table(s, rows, 0.6, 1.75, (4.55, 3.9, 3.68), size=13, row_h=0.62)
    runs_slide = s
    footer(s, deck, "results.csv, results/part1/fresh/, why.csv, confidence_sweep.csv, rl_results.csv, stop_results.csv, "
           "analysis_log.txt  ·  every scene is a seeded G1 scene in MuJoCo")

    # 17 -- backup: what PPO learned -------------------------------------------------------
    s = deck.slide(alt=True, key="b_policy", notes=(
        "Backup, for questions. Left: the evidence agent decides on hue. At confidence 0.5 it needs about 22-24 percent "
        "of the patch in the named hue. But near-certain confidence lowers the bar: at 0.999 it needs no matching pixel "
        "at all. That never cost it anything here, because after the turn no absent ball reached 0.99, but before the "
        "turn absent balls do reach 1.00. Right: with only confidence, absent balls sit inside the region it accepts."))
    header(s, "Backup · What PPO learned", "Hue decides, but near-certain confidence lowers the bar")
    card(s, 0.6, 1.75, 12.13, 4.35, PAPER)
    picture_in(s, FIG / "rl_policy.png", 0.6, 1.75, 12.13, 4.35, pad=0.1,
               alt="Left: the evidence agent says DONE above about 22 percent matching pixels, less when the network is "
                   "near-certain. Right: confidence of present and absent balls overlaps")
    text(s, 0.6, 6.3, 12.13, 0.6, [[("A learned blind spot: ", {"bold": True}),
                                    ("at confidence 0.999 PPO says DONE with no matching pixel. No absent ball reached 0.99 "
                                     "after the turn in training, so it never paid for it, but before the turn absent balls reach 1.00.", {})]],
         size=15)
    footer(s, deck, "results/figures/rl_policy.png  ·  thresholds measured on the 3 trained λ = 10 policies")

    # 18 -- backup: light sweep -------------------------------------------------------------
    dims = d["dims"]
    lc = [f"× {dim:g}" for dim in dims]
    sets = [("twin (no check)", "twin_light", AGENT["twin"], False),
            ("best confidence threshold", "rule_confidence_light", AGENT["rule"], True),
            ("PPO with pixel evidence", "rl_evidence_light", AGENT["rl"], False),
            ("verifier", "verify_light", AGENT["verify"], True)]            # dashed, on top, where it meets PPO
    cl = d["confidence_rule_light"]
    s = deck.slide(key="b_light", notes=(
        "Backup, for questions. The lights dimmed from x 1.0 down to x 0.1, below the darkest light PPO trained on "
        "(x 0.3). The verifier, PPO with pixel evidence and the lambda-10 threshold say 0 false 'done' at every level: "
        "darkness makes them refuse, not lie. Part 1's looser confidence agent says 'done' on up to "
        f"{max(v[1] for v in cl.values())} of 20 absent balls."))
    header(s, "Backup · Light sweep", "Darkness makes the checking agents refuse, not lie")
    line_chart(s, 0.6, 1.75, 6.0, 4.15, "Ball in view: correct “done”", lc,
               [(n, [d[k][dim][0] for dim in dims], c, dash) for n, k, c, dash in sets])
    line_chart(s, 6.73, 1.75, 6.0, 4.15, "Ball absent: false “done”", lc,
               [(n, [d[k][dim][1] for dim in dims], c, dash) for n, k, c, dash in sets])
    text(s, 0.6, 6.1, 12.13, 0.75, [[("0 false “done” at every light level", {"bold": True}),
                                     (" for the verifier, PPO with pixel evidence and the λ = 10 threshold, even below the darkest "
                                      f"light PPO trained on. Not for every agent: Part 1’s confidence agent (0.663) says “done” on up to "
                                      f"{max(v[1] for v in cl.values())}/20 absent balls.", {})]], size=15)
    footer(s, deck, "results/part2/rl_results.csv  ·  6 light levels × 20 scenes × present / absent  ·  λ = 10; PPO: median of 3 seeds")

    # 19 -- backup: theory check -----------------------------------------------------------------
    ece, chow, ci = d["ece"], d["chow"], d["ci"]
    s = deck.slide(alt=True, key="b_theory", notes=(
        "Backup, for questions. Read as a probability, HeatNet's peak is overconfident (calibration error "
        f"{ece['HeatNet peak, read as a probability']:.2f}); a small logistic model on what the robot senses is calibrated "
        f"({ece['logistic, pixel evidence']:.2f}). Chow's rule from 1970 says: with a calibrated probability, refuse when "
        "p < lambda / (1 + lambda). Applied directly it reproduces PPO with evidence, and at lambda 10 with confidence "
        f"only it keeps {chow[('confidence', 10)]['chow_present_ok']}/100 where PPO stalled at 0. 0 of 100 false 'done' "
        f"means at most 3.6 percent with 95 percent confidence; verifier against twin, p = {d['fisher_twin']}."))
    header(s, "Backup · Theory check", "Chow’s rule (1970) predicts what PPO learned")
    card(s, 0.6, 1.75, 5.0, 4.6, PAPER)
    picture_in(s, FIG / "calibration.png", 0.6, 1.75, 5.0, 4.6, pad=0.15,
               alt="Reliability diagram: the network's peak lies far below the diagonal (overconfident); the logistic models "
                   "lie on it")
    rows = [("Fresh scenes, of 100", "λ", "Chow’s rule", "PPO (Part 2)")]
    for variant, label in (("evidence", "Pixel evidence"), ("confidence", "Confidence only")):
        for lam in (3, 10):
            c = chow[(variant, lam)]
            rows.append((f"{label}: correct · false", str(lam), f"{c['chow_present_ok']} · {c['chow_absent_false_done']}",
                         f"{float(c['ppo_present_ok']):.0f} · {float(c['ppo_absent_false_done']):.0f}"))
    table(s, rows, 5.9, 1.75, (3.0, 0.6, 1.62, 1.61), size=13)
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

    # some slides name other slides: fill in the final numbers, then the requirements slide
    for sl in (question_slide, runs_slide):
        fill(sl, deck.where)
    requirements(req_slide, deck.where, failed)
    return deck


def requirements(s, at, failed):
    """Slide 2: each course requirement, what shows it, and its slide."""
    def pages(*keys):
        n = [at[k] for k in keys]
        return f"slide {n[0]}" if len(n) == 1 else f"slides {n[0]}–{n[-1]}" if n == list(range(n[0], n[-1] + 1)) \
            else "slides " + ", ".join(map(str, n))
    reqs = [("Question and prediction, dated", "proposal.md, 2026-11-27, before the first run", pages("question")),
            ("Setup and the twin", "one change: the twin has no check", pages("setup")),
            ("Code we started from, licences", "course code, HeatNet, libraries", pages("added")),
            ("Live demo in MuJoCo, then the twin", "demo.py --mujoco; a recording as backup", pages("demo")),
            ("The table and the CHECK line", "results.csv · CHECK PASS", pages("results")),
            ("Why, tested by a run", "why.py: peaks, hue vs RGB, thresholds", pages("why", "trap")),
            ("Use RL", "Stable-Baselines3 PPO, Parts 2 and 3", pages("rl", "v1", "v2", "part3")),
            ("Failures reported as failures", f"{failed} of 15 predictions failed; version 1 kept", pages("v1", "scorecard")),
            ("Every number from a results file", f"named in each footer; runs per claim: slide {at['b_runs']}", "every slide"),
            ("What surprised us, and next", "and our answer to the question", pages("end"))]
    cw, rh = (W - 1.2 - 0.35) / 2, 0.92
    for i, (what, how, where) in enumerate(reqs):
        col, row = divmod(i, 5)
        x, y = 0.6 + col * (cw + 0.35), 1.75 + row * (rh + 0.1)
        card(s, x, y, cw, rh)
        dot(s, x + 0.22, y + (rh - 0.42) / 2, 0.42, "✓", font_size=15)
        text(s, x + 0.85, y + 0.12, cw - 2.45, 0.4, what, size=15, bold=True)
        text(s, x + 0.85, y + 0.5, cw - 2.45, 0.35, how, size=12, color=INK_SOFT)
        pw = 1.35
        pill(s, x + cw - pw - 0.2, y + (rh - 0.34) / 2, where, HIGHLIGHT, w=pw, color=AMBER, size=11)


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="build the slides")
    ap.add_argument("--out", default=str(OUT), help=f"where to write the draft (default: runs/{OUT.name})")
    out = pathlib.Path(ap.parse_args(argv).out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for f in (VIDEO, POSTER):
        if not f.exists():
            print(f"missing {f}: run `python scripts/demo.py --video` and `python scripts/demo.py --still` first")
            return 1
    waves()
    deck = build(data())
    for path in (out, out.with_name(out.stem + " (new).pptx")):
        try:
            deck.prs.save(path)
            break
        except PermissionError:          # the deck is open in PowerPoint: try the name next to it
            print(f"{path.name} is open in another program")
    else:
        print("both are open in PowerPoint: close them, or pass --out <another file>")
        return 1
    print(f"-> {path}  ({deck.n} slides, {path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
