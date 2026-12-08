"""Build the report as a designed PDF: P12_report.pdf (A4), from report.md.

    python tools/make_report_pdf.py

The text is report.md as it is; this script only lays it out. The first page adds the main
result and a map of the course requirements; both are read from the result files (results.csv,
results/), like the slides. Each required section is marked, and each table and figure names the
file its numbers come from. The PDF is printed by Microsoft Edge (or Chrome) in headless mode,
so nothing beyond the course environment and the `markdown` package is needed.
"""

from __future__ import annotations

import html
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import markdown

ROOT = pathlib.Path(__file__).resolve().parent.parent   # the project folder (this file is in tools/)
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "P12_report.pdf"
FIG = ROOT / "results" / "figures"
MEDIA = ROOT / "media"

# Each numbered section of report.md: the course requirement it answers (None: not a required section).
REQUIRED = {
    "1": "The question and the prediction, dated before the first run",
    "2": "The setup: robot, scene, what the agent may sense, code sources and licences",
    "3": "The twin: the same run with exactly one thing changed",
    "4": "The results: every number from results.csv, with the runs behind each cell",
    "5": "The check: a rule decided before the final run",
    "6": "Why: the explanation and the run that tested it",
    "7": "Use RL: PPO learns when to refuse",
    "8": "Use RL: PPO learns when to stop looking",
    "9": None,
    "10": "What we would run next, each with its prediction",
    "Appendix": "Reproduce: the command, the time it takes and the machine",
}
# Where each table's numbers come from, in the order the tables appear in report.md.
TABLE_SOURCE = [
    "Predictions: proposal.md (dated 2026-11-27) · measured: results.csv",
    "The three agents of project.py: the twin differs from the verifier in one thing only",
    "results.csv · 20 seeded scenes per cell · verifier / twin / confidence",
    "results/part2/rl_results.csv · PPO: median of 3 training seeds",
    "results/part3/stop_log.txt, stop_results.csv · λ = 10 · PPO: median of 3 seeds",
]
FIGURES = {
    "false_done": ("Figure 1. Says “done” in each condition, 20 scenes per bar. Hatched: said “done” but wrong.",
                   "results.csv · drawn by tools/plot.py"),
    "confidence": ("Figure 2. Every confidence threshold: present balls kept against absent balls accepted.",
                   "results/part1/confidence_sweep.csv · drawn by tools/plot.py"),
    "lambda": ("Figure 3. Part 2: correct and wrong “done” for each price λ of a wrong “done”.",
               "results/part2/rl_results.csv · drawn by tools/rl_plot.py"),
    "stop": ("Figure 4. Part 3: when each agent decides, and the share of the oracle’s reward it earns.",
             "results/part3/stop_results.csv · drawn by tools/rl_plot.py"),
}
FIG_FILE = {"false_done": "false_done.png", "confidence": "confidence.png", "lambda": "rl_lambda.png", "stop": "stop.png"}


# =============================================================================
# 1. The numbers on the first page, read from the result files.
# =============================================================================
def facts():
    import make_slides

    d = make_slides.data()
    logs = {"Part 1": ROOT / "results" / "part1" / "run_log.txt", "Part 2": ROOT / "results" / "part2" / "rl_log.txt",
            "Part 3": ROOT / "results" / "part3" / "stop_log.txt"}
    checks = {}
    for part, path in logs.items():
        m = re.search(r"CHECK(?: \(a-c\))? (PASS|FAIL)", path.read_text(encoding="utf-8"))
        checks[part] = m.group(1) if m else "?"
    live = re.search(r"on (\d+/\d+)", (ROOT / "results" / "part2" / "rl_live_log.txt").read_text(encoding="utf-8"))
    return dict(false=d["false_total"], fresh=d["p1_fresh"], checks=checks, live2=live.group(1) if live else "?",
                live3=d["stop"]["live"])


# =============================================================================
# 2. report.md -> the body HTML, with the requirements marked.
# =============================================================================
def typeset(s):
    """Small typography in running text (code is left alone): ≥ ≤ × λ °, and the CHECK badges."""
    s = s.replace(" &gt;= ", " ≥ ").replace(" &lt;= ", " ≤ ")
    s = re.sub(r"(\d) x (\d)", r"\1 × \2", s)
    s = re.sub(r"\(x (\d)", r"(× \1", s)
    s = re.sub(r"lights x (\d)", r"lights × \1", s)
    s = re.sub(r"(\d) lambdas x", r"\1 values of λ ×", s)
    s = re.sub(r"\b[Ll]ambda\b", "λ", s)
    s = re.sub(r"(\d) deg\b", r"\1°", s)
    s = re.sub(r"<strong>CHECK PASS</strong>", '<span class="badge pass">CHECK PASS</span>', s)
    s = re.sub(r"<code>(PART [23] CHECK PASS)</code>", r'<span class="badge pass">\1</span>', s)
    return s


def body_html(md_text):
    lines = md_text.splitlines()
    # the title and the team line become the first page's header; the rest is the body
    start = next(i for i, ln in enumerate(lines) if ln.startswith("All numbers below"))
    item = re.compile(r"\s*(- |\d+\. )")
    fixed, fence = [], False
    for ln in lines[start:]:
        fence ^= ln.startswith("```")
        if (not fence and item.match(ln) and fixed and fixed[-1].strip() and not item.match(fixed[-1])
                and not fixed[-1].startswith("  ")):
            fixed.append("")                               # Python-Markdown needs a blank line before a list
        fixed.append(ln)
    body = "\n".join(fixed)
    out = markdown.markdown(body, extensions=["tables", "fenced_code"])

    # figures, with a caption and the file they are drawn from
    def figure(m):
        key = m.group(1).strip().replace(" ", "_")
        cap, src = FIGURES[key]
        img = (FIG / FIG_FILE[key]).as_uri()
        return (f'<figure><img src="{img}" alt="{html.escape(cap)}"><figcaption>{cap}'
                f'<span class="src">Source: {src}</span></figcaption></figure>')

    out = re.sub(r'<p><img alt="([^"]+)" src="[^"]+"\s*/?></p>', figure, out)

    parts = re.split(r"(<pre>.*?</pre>)", out, flags=re.S)                 # keep code blocks as they are
    out = "".join(p if p.startswith("<pre>") else typeset(p) for p in parts)

    def heading(m):
        title = m.group(1)
        num = re.match(r"(\d+)\.\s*(.*)", title)
        key, text = (num.group(1), num.group(2)) if num else ("Appendix", title.split(":", 1)[-1].strip().capitalize())
        anchor = f"s{key}" if num else "appendix"
        req = REQUIRED.get(key)
        tag = (f'<div class="req"><span class="req-mark">COURSE REQUIREMENT</span>{html.escape(req)}</div>'
               if req else '<div class="req extra"><span class="req-mark">BEYOND THE REQUIREMENTS</span>'
                           'statistics: intervals, calibration and theory</div>')
        number = f'<span class="num">{key}</span>' if num else '<span class="num app">A</span>'
        return f'<section class="sec" id="{anchor}">{tag}<h2>{number}<span>{text}</span></h2>'

    out = re.sub(r"<h2>(.*?)</h2>", heading, out)
    out = out.replace('<section class="sec"', '</section><section class="sec"')
    out = out.replace("</section>", "", 1) + "</section>"

    # tables: a caption naming the file the numbers come from; verdicts as coloured pills
    k = iter(TABLE_SOURCE)

    def table(m):
        src = next(k, "")
        t = m.group(0)
        t = re.sub(r"<td>(held|failed|unclear)([^<]*)</td>",
                   lambda v: f'<td><span class="pill {v.group(1)}">{v.group(1)}</span>{v.group(2)}</td>', t)
        t = re.sub(r"<tr>(\s*<td><strong>)", r'<tr class="best">\1', t)
        return f'<div class="tbl">{t}<div class="src">Source: {src}</div></div>'

    out = re.sub(r"<table>.*?</table>", table, out, flags=re.S)

    # quotes from the proposal: a boxed, labelled quote
    out = out.replace("<blockquote>", '<blockquote><div class="qlabel">Quoted from proposal.md, '
                                      'written and dated before the first run</div>')
    return out


# =============================================================================
# 3. The first page: header, main result, the requirements map.
# =============================================================================
def first_page(f):
    fr, fa = f["fresh"], f["false"]
    tiles = "".join(
        f'<div class="tile {cls}"><div class="who">{name}</div><div class="big">{fa[key]}</div>'
        f'<div class="of">wrong “done” in 140 scenes</div>'
        f'<div class="fresh">new scenes: <b>{fr[key]["false"]}</b> of 700</div></div>'
        for key, name, cls in (("verify", "Verifier (ours)", "v"), ("twin", "Twin: no check", "t"),
                               ("confidence", "Confidence agent", "c")))
    badges = "".join(f'<span class="badge {"pass" if v == "PASS" else "fail"}">{p} · CHECK {v}</span>'
                     for p, v in f["checks"].items())
    rows = [
        ("The question", "§1", "#s1", "one question, with the count that answers it"),
        ("The prediction, dated before the first run", "§1", "#s1", "proposal.md, 2026-11-27; 15 predictions scored"),
        ("The twin: exactly one change", "§3", "#s3", "the verification step removed, nothing else"),
        ("The measurement: every number from results.csv", "§4", "#s4", "results.csv and results/; each table names its file"),
        ("The check, decided before the final run", "§5", "#s5", " · ".join(f"{p}: {v}" for p, v in f["checks"].items())),
        ("A FAIL reported as a FAIL", "§1, §7, §8", "#s1", "4 failed predictions and 2 failed first versions, each diagnosed"),
        ("Why, tested by a run", "§6", "#s6", "hue vs RGB on the same images; confidence before the turn"),
        ("Margins and counts, not floats", "§4, §9", "#s9", "counts out of 20 and 100 scenes, with 95 % intervals"),
        ("Use RL", "§7, §8", "#s7", f"PPO (Stable-Baselines3); live in MuJoCo {f['live2']} and {f['live3']}"),
        ("Outside code cited with its licence", "§2", "#s2", "course package, MuJoCo, SB3, PyTorch, the G1 model"),
        ("What we would run next", "§10", "#s10", "two experiments, each with a prediction"),
        ("Reproduce: command, time, machine", "Appendix", "#appendix", "python project.py --no-viewer: about 1 minute"),
    ]
    table = "".join(f'<tr><td class="ok">✓</td><td>{a}</td><td><a href="{h}">{w}</a></td><td>{n}</td></tr>'
                    for a, w, h, n in rows)
    wave, scene = (MEDIA / "wave_big.png").as_uri(), (MEDIA / "scene_wide.png").as_uri()
    return f"""
<header class="cover">
  <img class="wave" src="{wave}" alt="">
  <div class="cover-text">
    <div class="eyebrow">SOC4180 · Term project P12 · Unitree G1 in MuJoCo</div>
    <h1>Words to actions: when should the robot refuse?</h1>
    <div class="team"><b>Team Entropy</b> · Nigmanxodjayev Turgunpulat (team leader) · Axmedov Jasurbek ·
      Sayfillayev Sardorbek · Yorqulov Abdulvoris</div>
    <div class="date">Report · predictions dated 2026-11-27 (Part 2: 2026-11-28, Part 3: 2026-12-04)</div>
  </div>
  <div class="cover-pic"><img src="{scene}" alt="The G1 among four coloured balls in MuJoCo"></div>
</header>

<div class="result">
  <div class="result-head">
    <div class="label">Main result · how often each agent says a wrong “done”: the 140 dated test scenes (7 conditions × 20) and 700 new scenes</div>
    <div class="badges">{badges}</div>
  </div>
  <div class="tiles">{tiles}</div>
</div>

<div class="reqmap">
  <div class="reqmap-head">Course requirements and where this report meets them</div>
  <table><thead><tr><th></th><th>requirement</th><th>where</th><th>evidence</th></tr></thead>
  <tbody>{table}</tbody></table>
</div>
"""


CSS = """
@page { size: A4; margin: 15mm 15mm 17mm 15mm;
  @bottom-left { content: "P12 · Words to actions · Team Entropy"; font: 7.5pt 'Segoe UI', sans-serif; color: #8592a8; }
  @bottom-right { content: counter(page) " / " counter(pages); font: 7.5pt 'Segoe UI', sans-serif; color: #8592a8; }
}
:root { --navy: #0d1e45; --ink: #1c2638; --soft: #5b6880; --rule: #dde3ec; --teal: #0f9c8f; --tealbg: #e6f6f3;
        --blue: #2a78c0; --red: #d04a5a; --amber: #d99a20; --green: #1d8a5a; }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font-family: Calibri, 'Segoe UI', sans-serif; font-size: 10pt; line-height: 1.34; color: var(--ink); margin: 0; }
p { margin: 0 0 6pt; }
b, strong { color: #0b1630; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #eef2f7; padding: 0 3px; border-radius: 3px; color: #233a66; }
a { color: inherit; text-decoration: none; }

/* first page */
.cover { position: relative; display: flex; background: var(--navy); border-radius: 10px; overflow: hidden;
         color: #f2f5fa; height: 62mm; }
.cover .wave { position: absolute; left: 0; bottom: 0; width: 100%; height: 22mm; object-fit: cover; opacity: .9; }
.cover-text { position: relative; flex: 1; padding: 8mm 7mm 0 8mm; }
.eyebrow { font: 600 7.6pt 'Segoe UI', sans-serif; letter-spacing: .12em; text-transform: uppercase; color: #3fe0c5; }
.cover h1 { font: 700 21pt/1.12 'Segoe UI', sans-serif; margin: 2.5mm 0 3mm; color: #fff; }
.team { font-size: 9pt; color: #d6deea; line-height: 1.35; }
.team b { color: #fff; }
.date { font-size: 8pt; color: #a9b8d3; margin-top: 1.5mm; }
.cover-pic { position: relative; width: 52mm; flex: none; }
.cover-pic img { width: 100%; height: 100%; object-fit: cover; object-position: 50% 40%; }
.cover-pic::before { content: ""; position: absolute; inset: 0; background: linear-gradient(90deg, var(--navy), transparent 35%); }

.result { margin-top: 5mm; }
.result-head { display: flex; justify-content: space-between; align-items: center; gap: 4mm; margin-bottom: 2.5mm; }
.label { font: 600 8.4pt 'Segoe UI', sans-serif; color: var(--soft); }
.badges { display: flex; gap: 1.5mm; flex: none; }
.badge { display: inline-block; font: 700 7.4pt 'Segoe UI', sans-serif; letter-spacing: .04em; padding: 1.2mm 2.4mm;
         border-radius: 20px; white-space: nowrap; }
.badge.pass { background: #dff5ea; color: #136b44; border: 1px solid #9ad8b8; }
.badge.fail { background: #fde6e3; color: #a3311f; border: 1px solid #f2a89c; }
.tiles { display: grid; grid-template-columns: repeat(3, 1fr); gap: 3.5mm; }
.tile { border: 1px solid var(--rule); border-top: 4px solid; border-radius: 8px; padding: 2.5mm 3.5mm 3mm; }
.tile.v { border-top-color: var(--blue); } .tile.t { border-top-color: var(--red); } .tile.c { border-top-color: var(--amber); }
.who { font: 700 8.6pt 'Segoe UI', sans-serif; color: var(--soft); text-transform: uppercase; letter-spacing: .05em; }
.big { font: 700 28pt/1.05 'Segoe UI', sans-serif; margin-top: 1mm; }
.tile.v .big { color: var(--blue); } .tile.t .big { color: var(--red); } .tile.c .big { color: var(--amber); }
.of { font-size: 8.6pt; color: var(--soft); }
.fresh { font-size: 8.6pt; margin-top: 1mm; padding-top: 1mm; border-top: 1px dashed var(--rule); }

.reqmap { margin-top: 5mm; border: 1.5px solid var(--teal); border-radius: 8px; overflow: hidden; }
.reqmap-head { background: var(--teal); color: #fff; font: 700 9pt 'Segoe UI', sans-serif; padding: 2mm 3.5mm; letter-spacing: .02em; }
.reqmap table { width: 100%; border-collapse: collapse; font-size: 8.8pt; }
.reqmap th { text-align: left; font: 600 7.4pt 'Segoe UI', sans-serif; color: var(--soft); text-transform: uppercase;
             letter-spacing: .06em; padding: 1.6mm 2mm 1mm; border-bottom: 1px solid var(--rule); }
.reqmap td { padding: 1.25mm 2mm; border-bottom: 1px solid #edf1f6; vertical-align: top; }
.reqmap tr:last-child td { border-bottom: none; }
.reqmap td.ok { color: var(--teal); font-weight: 700; width: 5mm; text-align: center; }
.reqmap td:nth-child(2) { font-weight: 700; color: #0b1630; width: 62mm; }
.reqmap td:nth-child(3) { white-space: nowrap; width: 20mm; }
.reqmap td:nth-child(3) a { color: var(--teal); font-weight: 700; }
.reqmap td:nth-child(4) { color: var(--soft); }

/* body */
.intro { margin-top: 6mm; }
p:has(+ .tbl), p:has(+ blockquote), p:has(+ figure), p:has(+ ul), p:has(+ ol) { break-after: avoid; }
h2 code { font-size: 10pt; background: none; padding: 0; color: inherit; }
.sec { margin-top: 4.8mm; }
.req { font-size: 8.2pt; color: #0c6e65; background: var(--tealbg); border-left: 3px solid var(--teal);
       padding: 1.2mm 2.5mm; border-radius: 0 5px 5px 0; margin-bottom: 1.8mm; break-after: avoid; }
.req.extra { color: var(--soft); background: #f1f4f8; border-left-color: #a9b6c9; }
.req-mark { font: 700 6.9pt 'Segoe UI', sans-serif; letter-spacing: .1em; margin-right: 2.2mm; }
h2 { font: 700 13.6pt/1.2 'Segoe UI', sans-serif; color: var(--navy); margin: 0 0 2.5mm; display: flex; align-items: baseline;
     gap: 2.5mm; break-after: avoid; }
h2 .num { display: inline-flex; justify-content: center; align-items: center; min-width: 6.5mm; height: 6.5mm; border-radius: 50%;
          background: var(--navy); color: #fff; font-size: 9pt; transform: translateY(-1px); }
h2 .num.app { background: var(--teal); }
ul, ol { margin: 0 0 6pt; padding-left: 5.5mm; }
li { margin-bottom: 1.6pt; }

blockquote { margin: 2mm 0 3.5mm; padding: 2.8mm 4mm 2.2mm; background: #f4f7fb; border: 1px solid var(--rule);
             border-left: 4px solid var(--navy); border-radius: 0 7px 7px 0; break-inside: avoid; }
blockquote p { margin: 0; font-style: italic; color: #26324a; }
.qlabel { font: 700 6.9pt 'Segoe UI', sans-serif; letter-spacing: .1em; text-transform: uppercase; color: var(--soft); margin-bottom: 1.2mm; }

.tbl { margin: 2.5mm 0 4mm; break-inside: avoid; }
.tbl table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 8.9pt; border: 1px solid var(--rule);
             border-radius: 7px; overflow: hidden; }
.tbl th { background: var(--navy); color: #fff; font: 600 8.2pt 'Segoe UI', sans-serif; text-align: left; padding: 1.8mm 2.2mm; }
.tbl td { padding: 1.1mm 2.2mm; border-top: 1px solid #e8edf3; vertical-align: top; }
.tbl tbody tr:nth-child(even) td { background: #f7f9fc; }
.tbl tr.best td { background: #e9f3fc !important; }
.src { font-size: 7.6pt; color: var(--soft); margin-top: 1.2mm; }
.src::before { content: "▸ "; color: var(--teal); }
.pill { display: inline-block; font: 700 7.4pt 'Segoe UI', sans-serif; padding: .3mm 2mm; border-radius: 10px; margin-right: 1mm; }
.pill.held { background: #dff5ea; color: #136b44; } .pill.failed { background: #fde6e3; color: #a3311f; }
.pill.unclear { background: #fdf1d8; color: #8a5a00; }
.badge { vertical-align: 1px; }

figure { margin: 2mm 0 3.5mm; break-inside: avoid; border: 1px solid var(--rule); border-radius: 8px; padding: 2.5mm 3mm 2mm; }
figure img { display: block; max-width: 100%; max-height: 52mm; margin: 0 auto; }
figcaption { font-size: 8.4pt; color: #2b3852; margin-top: 1.5mm; }
figcaption .src { display: block; margin-top: .6mm; }

pre { background: var(--navy); color: #e8eef8; border-radius: 7px; padding: 3mm 4mm; font: 8.4pt/1.5 Consolas, monospace;
      white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; color: inherit; padding: 0; font-size: inherit; }
"""


def build_html(f):
    md = (ROOT / "report.md").read_text(encoding="utf-8")
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>P12 · Words to actions · Team Entropy</title>'
            f"<style>{CSS}</style></head><body>{first_page(f)}<div class=\"intro\">{body_html(md)}</div></body></html>")


# =============================================================================
# 4. Print it: Edge (or Chrome) headless, which handles the CSS page rules.
# =============================================================================
def browser():
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if pathlib.Path(p).exists():
            return p
    return shutil.which("msedge") or shutil.which("chrome") or shutil.which("google-chrome") or shutil.which("chromium")


def main() -> int:
    exe = browser()
    if not exe:
        print("needs Microsoft Edge or Google Chrome to print the PDF")
        return 1
    page = build_html(facts())
    with tempfile.TemporaryDirectory() as tmp:
        src, pdf, profile = pathlib.Path(tmp) / "report.html", pathlib.Path(tmp) / "report.pdf", pathlib.Path(tmp) / "profile"
        src.write_text(page, encoding="utf-8")
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={profile}",
                        "--allow-file-access-from-files", f"--print-to-pdf={pdf}", src.as_uri()],
                       check=True, capture_output=True, timeout=120)
        import time

        last, deadline = -1, time.time() + 90              # Edge returns at once and writes the file a moment later
        while time.time() < deadline:
            size = pdf.stat().st_size if pdf.exists() else -1
            if size > 0 and size == last:
                break
            last = size
            time.sleep(1.0)
        if not pdf.exists():
            print("the browser wrote no PDF")
            return 1
        shutil.copyfile(pdf, OUT)
    from pypdf import PdfReader

    print(f"-> {OUT}  ({len(PdfReader(OUT).pages)} pages, {OUT.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
