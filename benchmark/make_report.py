"""Build report.pdf from results/practice.json.

    python -m pip install reportlab && python benchmark/make_report.py

Every result of the official run is computed from the JSON. PROFILE holds the few
numbers measured with other tools; TODO.md sections 1c-1e have their sources.

The brief asks for a report in the team's own words, so this builds a working
draft: DRAFT stamps every page and prints the notes that only the team can answer.
Set it to False once the text has been rewritten.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

DRAFT = True
ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/sidd-27/infer_experiment"
RAW = f"{REPO}/blob/main/results/practice.json"
VARIANTS = ("baseline", "optimized", "ablation")
PRIMARY = {"burst": "p95_ttft_ms", "pressure": "p95_worst_gap_ms"}

# torch.profiler and nvidia-smi on the T4: (wall ms before graphs, wall ms now, kernel ms now)
PROFILE = {
    "decode, 1 row": (45.5, 20.0, 18.3),
    "decode, 2 rows": (62.8, 35.5, 34.1),
    "decode, 4 rows": (92.8, 66.9, 64.9),
    "decode, 8 rows": (149.7, 130.9, 124.1),
    "128-token chunk": (40.0, 27.5, 27.1),
}

INK, MUTED, GRID = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#e2e2e2")
NAVY, AMBER = colors.HexColor("#1f3864"), colors.HexColor("#fff4d6")
SERIES = {"optimized": "#257de0", "baseline": "#f47230", "ablation": "#00b894"}

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.4, leading=13, spaceAfter=6, textColor=INK)
ITEM = ParagraphStyle("item", parent=BODY, leftIndent=14, bulletIndent=3, spaceAfter=3)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=NAVY,
                    spaceBefore=9, spaceAfter=5, keepWithNext=1)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=10, spaceBefore=4, spaceAfter=3, keepWithNext=1)
TITLE = ParagraphStyle("title", parent=H1, fontSize=17, leading=21, spaceBefore=0, spaceAfter=3)
NOTE = ParagraphStyle("note", parent=BODY, fontSize=8.2, leading=11, textColor=MUTED, spaceAfter=8)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.4, leading=11, spaceAfter=0)
TEAM = ParagraphStyle("team", parent=BODY, fontSize=8.8, leading=12, spaceAfter=0)


def records(trial: dict) -> dict:
    return {k: v for k, v in trial.items() if isinstance(v, dict) and "token_ids" in v}


def gaps(commits: list[float]) -> list[float]:
    return [b - a for a, b in zip(commits, commits[1:])]


def ttft(rec: dict) -> float:
    return rec["commit_ms"][0] - rec["scheduled_arrival_ms"]


class Results:
    def __init__(self):
        data = json.loads((ROOT / "results" / "practice.json").read_text(encoding="utf-8"))
        self.env, self.work = data["environment"], data["workloads"]
        self.requests = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))

    def trials(self, work: str, variant: str) -> list[dict]:
        return self.work[work][variant]["trials"]

    def med(self, work: str, variant: str, key: str) -> float:
        return st.median(t["metrics"][key] for t in self.trials(work, variant))

    def gain(self, work: str, variant: str = "optimized") -> float:
        return self.med(work, "baseline", PRIMARY[work]) / self.med(work, variant, PRIMARY[work])

    def slowest(self, work: str) -> float:
        return self.med(work, "baseline", PRIMARY[work]) / max(
            t["metrics"][PRIMARY[work]] for t in self.trials(work, "optimized"))

    def share(self, work: str, key: str) -> str:
        return f"{100 * self.med(work, 'optimized', key) / self.med(work, 'baseline', key):.0f}%"

    def middle(self, work: str, variant: str) -> dict:
        """Requests of the trial with the median primary metric."""
        return records(sorted(self.trials(work, variant), key=lambda t: t["metrics"][PRIMARY[work]])[1])

    def counter(self, work: str, variant: str, key: str) -> float:
        return st.median(t["counters"][key] for t in self.trials(work, variant))

    def second_wait(self, work: str, variant: str) -> float:
        """Longest wait between a request's first and second token."""
        return max(gaps(r["commit_ms"])[0] for r in self.middle(work, variant).values())


def table(rows, widths, wrap=False):
    if wrap:
        rows = [rows[0]] + [[Paragraph(c, CELL) for c in r] for r in rows[1:]]
    t = Table(rows, colWidths=[w * inch for w in widths], hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f8")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c4d9")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ] + ([] if wrap else [("ALIGN", (2, 0), (-1, -1), "RIGHT")])))
    return t


def team(text: str):
    """A question only the team can answer; left out of the final version."""
    if not DRAFT:
        return Spacer(0, 0)
    t = Table([[Paragraph(f"<b>TEAM:</b> {text}", TEAM)]], colWidths=[6.9 * inch], hAlign="LEFT")
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), AMBER),
                           ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return KeepTogether([t, Spacer(0, 7)])


def panel(d, x0, title, xlabel, series, top, ticks, xticks, dots):
    """One line chart with every line named at its right end."""
    y0, w, h = 30, 172, 100
    n = max(len(v) for v in series.values())
    px = lambda i: x0 + (i - 1) / (n - 1) * w
    py = lambda v: y0 + v / top * h
    d.add(String(x0 - 26, y0 + h + 16, title, fontName="Helvetica-Bold", fontSize=8.6, fillColor=INK))
    for v, name in ticks:
        d.add(Line(x0, py(v), x0 + w, py(v), strokeColor=GRID, strokeWidth=0.7))
        d.add(String(x0 - 5, py(v) - 2.6, name, fontName="Helvetica", fontSize=7.4, fillColor=MUTED, textAnchor="end"))
    for i in xticks:
        d.add(String(px(i), y0 - 11, str(i), fontName="Helvetica", fontSize=7.4, fillColor=MUTED, textAnchor="middle"))
    d.add(String(x0 + w / 2, y0 - 23, xlabel, fontName="Helvetica", fontSize=7.8, fillColor=MUTED, textAnchor="middle"))
    for name, values in series.items():
        color = colors.HexColor(SERIES[name])
        d.add(PolyLine([c for i, v in enumerate(values, 1) for c in (px(i), py(v))],
                       strokeColor=color, strokeWidth=1.6, strokeLineJoin=1, strokeLineCap=1))
        for i, v in enumerate(values, 1):
            if dots or i == len(values):
                d.add(Circle(px(i), py(v), 2.6, fillColor=color, strokeColor=colors.white, strokeWidth=0.8))
        d.add(String(px(len(values)) + 6, py(values[-1]) - 2.6, name, fontName="Helvetica", fontSize=7.8, fillColor=INK))


def figure(r: Results):
    order = [q["request_id"] for q in r.requests["burst"]]
    first = {v: [ttft(r.middle("burst", v)[i]) / 1000 for i in order] for v in VARIANTS}
    steady = {v: gaps(r.middle("pressure", v)["s0"]["commit_ms"]) for v in VARIANTS}
    d = Drawing(6.9 * inch, 149)
    panel(d, 28, "Burst: time to first token, seconds", "request, in arrival order", first, 9,
          [(v, str(v)) for v in (0, 3, 6, 9)], (1, 4, 8, 12), True)
    panel(d, 278, "Pressure: gap before each token of stream s0, ms", "gap number", steady, 500,
          [(v, str(v)) for v in (0, 100, 200, 300, 400, 500)], (1, 12, 24, 36, 47), False)
    return d


def build(r: Results) -> None:
    P = lambda text, style=BODY: Paragraph(text, style)
    code = lambda s: f"<font face='Courier' size='8.6'>{s}</font>"
    link = lambda url, s: f"<a href='{url}' color='#1f5fb8'>{s}</a>"
    items = lambda *texts: [Paragraph(t, ITEM, bulletText="\u2022") for t in texts]
    opt, base, abl = (r.middle("pressure", v) for v in ("optimized", "baseline", "ablation"))
    env, story = r.env, []
    add = story.extend

    add([
        P("Drafts on Two Clocks: Exact Batched Inference on One T4", TITLE),
        P(f"{env['gpu']}, PyTorch {env['torch']}, Transformers {env['transformers']}, Qwen2.5-1.5B FP16 "
          f"(revision {env['target_revision'][:12]}). Code: {link(REPO, REPO.split('//')[1])}. "
          f"Raw run data: {link(RAW, 'results/practice.json')}, measured at commit 92c22ab.", NOTE),
        team("this is a working draft. Its numbers come from the raw run, but its text was written with AI help. The "
             "brief asks for the team's own writing, so rewrite each section in your own words and answer the yellow notes."),
    ])

    # 1 ---------------------------------------------------------------------------------------------
    add([
        P("1. Hypothesis", H1),
        P("The engine gives up some throughput for two things: tokens that match the one-request reference bit for bit, "
          "and short, even steps for streams that are already running. A trace with one wrong token earns no latency "
          "points, and a speedup beyond 2&times; earns nothing extra, so certainty was worth more than raw speed."),
        P("What the design predicts for each workload:"),
        *items(
            "<b>Burst.</b> The last request's first token waits for all prompt work ahead of it and for the decode work done "
            "in between. Letting at most four streams decode at once should bring that token forward.",
            "<b>Pressure.</b> The gap between two tokens is one step long. If a step is never more than four decode rows and "
            f"one 128-token prompt chunk, the gap should stay near {PROFILE['decode, 4 rows'][1]} + "
            f"{PROFILE['128-token chunk'][1]} = {PROFILE['decode, 4 rows'][1] + PROFILE['128-token chunk'][1]:.0f} ms, "
            "however many prompts are waiting."),
        Spacer(0, 3),
        team("what did you expect on each workload before you measured, and what turned out differently?"),
    ])

    # 2 ---------------------------------------------------------------------------------------------
    add([
        P("2. Design", H1),
        P(f"One full step ({code('submission.py')}, {code('TwoClockEngine.step')})", H2),
        *[Paragraph(t, ITEM, bulletText=f"{i}.") for i, t in enumerate((
            "<b>Admit.</b> New requests join a FIFO queue. While fewer than eight are active, the oldest gets a KV slot.",
            "<b>Reuse.</b> If another request in this replay has already computed the next 128-token blocks of a prompt, "
            "their KV is copied. An exact repeat of a finished prompt gets its first token without a forward.",
            "<b>Plan.</b> Streams join decode in admission order until four are running. A running stream is never paused.",
            "<b>Decode.</b> All running streams advance by one token in one forward, and the tokens are emitted at once.",
            "<b>Prefill.</b> Up to 128 tokens of the oldest waiting prompt run. When nothing is decoding, up to 512 tokens "
            "of several prompts can run. The last chunk of a prompt gives its first token."), 1)],
        Spacer(0, 3),
        P("Cache ownership", H2),
        P("One zeroed FP16 tensor holds the KV of 16 slots with 832 positions each. A request owns its slot from admission to "
          "its last token and is the only one that writes to it. Other requests may copy finished prompt blocks from it, which "
          "is safe because decoding only appends after the prompt. When the request ends, its slot stays readable until it is "
          "needed again, longest unused first. Every engine starts with an empty cache, so nothing carries over between trials."),
        P("How the output stays exact", H2),
        P("In FP16 the rounding depends on which GPU kernel runs, and PyTorch picks another kernel when requests are stacked or "
          "padded. Each request therefore gets the kernel calls it would get alone: separate or strided-batched matrix products, "
          "one unpadded attention call per request, and prompts in the reference's 128-token chunks. Ties go to the lowest token "
          "id. With this, every logit and every prompt KV value was bitwise equal to the reference in all probes (batch sizes 1, "
          "2, 3, 4, 5 and 8, and 15 prompt lengths). That was shown for this T4 and PyTorch build only."),
        P("Such a forward launches 1,700 to 5,800 small kernels, which took the CPU longer to start than the GPU to run. "
          "Everything between two attention calls is therefore recorded once as a CUDA graph and replayed with one launch. "
          "The graphs hold no request state and are recorded before the clock starts (about 13 s)."),
        table([["File", "Contents"],
               [code("submission.py"), "adapter, the step above, counters"],
               [code("engine/scheduler.py"), "decode cap, prompt chunks, fixed-chunk ablation"],
               [code("engine/cache.py"), "KV slots, prefix blocks and their owners"],
               [code("engine/forward.py"), "exact forward: separate rows, attention, KV writes"],
               [code("engine/graphs.py"), "the same forward recorded as CUDA graphs"],
               [code("benchmark/practice.py"), "baseline, replay clock, raw JSON"]], (2.1, 4.8), wrap=True),
        Spacer(0, 6),
    ])

    # 3 ---------------------------------------------------------------------------------------------
    rows = [["Workload", "Variant", "Exact", "p95 TTFT, ms", "p95 worst gap, ms", "Makespan, ms", "Peak, MiB"]]
    for w in ("burst", "pressure"):
        for v in VARIANTS:
            ts = r.trials(w, v)
            rows.append([w.capitalize(), v, f"{min(t['exact_fraction'] for t in ts):.3f}", f"{r.med(w, v, 'p95_ttft_ms'):.1f}",
                         f"{r.med(w, v, PRIMARY[w]):.1f}" if w == "pressure" else "\u2014",
                         f"{r.med(w, v, 'makespan_ms'):.1f}", f"{st.median(t['peak_allocated_mib'] for t in ts):.0f}"])
    pb = [t["metrics"]["p95_worst_gap_ms"] for t in r.trials("pressure", "baseline")]
    add([
        P("3. Measurements", H1),
        P("Each variant ran three times per workload with fresh state, in one process and on the same tokenized inputs. The "
          "<b>baseline</b> is the reference from the brief: one request per forward and one 128-token chunk per step. The "
          "<b>ablation</b> keeps our cache, exact forward, graphs and prefix reuse, but has no decode cap and always runs one "
          "fixed 128-token chunk for the oldest prompt. It shows what scheduling alone adds. The table gives medians of three "
          "trials; for <i>Exact</i>, the share of requests whose tokens all match the baseline, it gives the lowest trial."),
        table(rows, (0.85, 0.9, 0.65, 1.05, 1.35, 1.1, 0.95)),
        Spacer(0, 6),
        *items(
            f"<b>Burst p95 TTFT: {r.gain('burst'):.2f}&times; faster</b> (slowest trial {r.slowest('burst'):.2f}&times;). "
            f"The ablation reaches {r.gain('burst', 'ablation'):.2f}&times;.",
            f"<b>Pressure p95 worst gap: {r.gain('pressure'):.2f}&times; shorter</b> (slowest trial "
            f"{r.slowest('pressure'):.2f}&times;). The ablation reaches {r.gain('pressure', 'ablation'):.2f}&times;. The baseline "
            f"gap was {min(pb):.0f}\u2013{max(pb):.0f} ms here. Its median was 336\u2013470 ms in our five official runs, so this "
            "ratio depends strongly on the run.",
            f"<b>Guards</b> (limit 125% of baseline): makespan {r.share('burst', 'makespan_ms')} on Burst and "
            f"{r.share('pressure', 'makespan_ms')} on Pressure, Pressure p95 TTFT {r.share('pressure', 'p95_ttft_ms')}.",
            "<b>Memory.</b> The peak is what PyTorch allocated after a reset before each replay. It leaves out about 1.6 GiB that "
            "the driver holds for the recorded graphs. The device showed about 5.4 of 15 GiB in use during a replay.",
            "<b>Other traces.</b> On 32 random traces within the official limits, run at commit f45df63 before prefill was "
            "limited to one prompt per step, every token matched and every guard passed. "
            "The official formula gave 17.9 of 20 points on Burst and 19.6 of 20 on Pressure, with one run per trace."),
        Spacer(0, 6),
        KeepTogether([figure(r), P("Figure 1. The trial with the median result for each variant: 12 Burst requests, and the "
                                   "47 gaps of one Pressure stream.", NOTE)]),
    ])

    # 4 ---------------------------------------------------------------------------------------------
    s0 = opt["s0"]["commit_ms"]
    prompts_done = max(q["commit_ms"][0] for q in opt.values() if q["commit_ms"][0] < s0[-1])
    busy = st.median(b - a for a, b in zip(s0, s0[1:]) if b <= prompts_done)
    quiet = st.median(b - a for a, b in zip(s0, s0[1:]) if a >= prompts_done)
    c = lambda w, v, k: r.counter(w, v, k)
    b0 = {v: ttft(r.middle("burst", v)["b0"]) for v in VARIANTS}
    prof = [["Forward", "", "Before graphs, ms", "With graphs, ms", "GPU kernels, ms", "GPU share"]]
    prof += [[k, "", f"{a:.1f}", f"{b:.1f}", f"{g:.1f}", f"{100 * g / b:.0f}%"] for k, (a, b, g) in PROFILE.items()]
    add([
        P("4. Analysis", H1),
        P("A win: more forwards, but an earlier first token", H2),
        P(f"On Burst the optimized engine runs <b>{c('burst', 'optimized', 'forwards'):.0f} forwards</b> and the ablation only "
          f"{c('burst', 'ablation', 'forwards'):.0f}, yet its p95 TTFT is "
          f"{r.med('burst', 'ablation', PRIMARY['burst']) / r.med('burst', 'optimized', PRIMARY['burst']):.2f}&times; better. "
          f"The step counter explains it: the average step takes {c('burst', 'optimized', 'avg_step_ms'):.0f} ms instead of "
          f"{c('burst', 'ablation', 'avg_step_ms'):.0f} ms. In exact mode every decode row reads all the weights again, so "
          "a forward costs about the same per row at any batch size (table below). Decoding eight streams together "
          "finishes nothing sooner. It only makes each step longer and holds back the prompts that are waiting."),
        table(prof, (1.35, 0.05, 1.35, 1.3, 1.3, 1.0)),
        P("One forward on the T4, measured with torch.profiler. GPU share is kernel time divided by wall time with graphs.", NOTE),
        P(f"The Pressure trace shows the same effect (Figure 1, right). While prompts are being read, the gap of stream s0 stays "
          f"near {busy:.0f} ms. After that it drops to {quiet:.0f} ms, the cost of four decode rows alone. In the ablation it grows "
          f"to {max(gaps(abl['s0']['commit_ms'])):.0f} ms as more streams join decode, and in the baseline to "
          f"{max(gaps(base['s0']['commit_ms'])):.0f} ms. Both phases are slower than the predicted "
          f"{PROFILE['decode, 4 rows'][1] + PROFILE['128-token chunk'][1]:.0f} and {PROFILE['decode, 4 rows'][1]:.0f} ms, likely "
          "because the T4 lowers its clock under steady load: it runs at its 70 W limit and is busy 97\u201398% of the time, against "
          "43\u201344% for the baseline."),
        P("A regression: late requests wait for their second token", H2),
        P("The decode cap moves waiting time from the first token to the second. A late request gets its first token early, then "
          f"waits until one of the four running streams ends. The longest such wait is "
          f"{r.second_wait('burst', 'optimized') / 1000:.1f} s on Burst and {r.second_wait('pressure', 'optimized') / 1000:.1f} s on "
          f"Pressure, against {r.second_wait('burst', 'baseline') / 1000:.1f} and "
          f"{r.second_wait('pressure', 'baseline') / 1000:.1f} s in the baseline. The contest does not score this gap, but a user would "
          f"notice it. The first Burst request also starts later ({b0['optimized']:.0f} ms against {b0['baseline']:.0f} ms), because "
          "an idle engine reads up to 512 prompt tokens in its first step."),
        P("Failures and limits", H2),
        *items(
            "<b>A one-step tie changed a token.</b> The first engine padded and stacked requests. It reached 4.26&times; and "
            "3.58&times;, but about 0.1% of tokens differed in our probes. In one case the two best logits were 24.2344 and "
            "24.2188, one FP16 step apart, so the batch shape decided the winner. This is why the exact mode exists.",
            "<b>Garbage collection stalled a stream.</b> One full Python collection takes 220\u2013270 ms with the model loaded and "
            "once made a 310 ms gap. Loaded objects are now hidden from the collector while an engine is alive.",
            "<b>A single request gains little.</b> With nothing to batch or share, one request is only 1.18\u20131.31&times; faster. "
            "The GPU is already busy 98% of a prompt chunk, so this is close to the limit for these kernels.",
            f"<b>The time-based chunk size has no effect.</b> Its 20 ms target is below the cost of one exact step, so the budget is "
            f"always negative ({c('pressure', 'optimized', 'jitter_misses'):.0f} missed targets per Pressure replay) and the "
            "chunk stays at 128 tokens while streams run."),
        Spacer(0, 3),
        team("which of these surprised you, and what would you try next? The live check asks you to trace one scheduler or "
             "cache decision, so pick one you can explain from the code."),
    ])

    # 5 ---------------------------------------------------------------------------------------------
    add([
        P("5. Contributions", H1),
        table([["Source", "What the repository shows"],
               ["Commits a1fb580 to 7f298dd (Dhruv-K-Jain)",
                "first engine: KV slots, batched decode, adaptive chunks, prefix blocks, grouped KV writes; practice driver and baseline; first T4 "
                "results; profiling and sweep tools"],
               ["Commits from 6a8815c on (sidd-27)",
                "exact mode and its probes, decode cap, CUDA graphs, reuse from live slots, garbage-collector fix, random traces, "
                "simulator, resource profile, final T4 results"],
               ["AI assistance", "the commits from 6a8815c on are marked as co-authored by Claude (Claude Code). It helped with "
                "code, measurements, notes and this draft"],
               ["Reused code", "PyTorch, and the Qwen2 model code and two helper functions from Hugging Face Transformers"]],
              (2.1, 4.8), wrap=True),
        Spacer(0, 7),
        team("add your names and who did what. Say whether AI was used before commit 6a8815c, which files came with the event, "
             f"and cite the source of the \"Reservoir\" jitter-cap idea named in {code('engine/scheduler.py')}."),
        KeepTogether([
            P("Reproduce the results", H1),
            P("On a Colab T4, from the submitted commit:"),
            P("<br/>".join(code(s) for s in (
                "python benchmark/setup_t4.py",
                "python benchmark/prepare_inputs.py --out public-inputs.json",
                "python benchmark/practice.py --public-inputs public-inputs.json --out results/practice.json"))),
        ]),
    ])

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(LETTER[0] - 0.8 * inch, 0.45 * inch, f"Page {doc.page}")
        if DRAFT:
            canvas.drawString(0.8 * inch, 0.45 * inch, "WORKING DRAFT, written with AI help. To be rewritten by the team before submission.")
        canvas.restoreState()

    SimpleDocTemplate(
        str(ROOT / "report.pdf"), pagesize=LETTER, leftMargin=0.8 * inch, rightMargin=0.8 * inch,
        topMargin=0.7 * inch, bottomMargin=0.75 * inch, title="Drafts on Two Clocks: Exact Batched Inference on One T4",
    ).build(story, onFirstPage=page, onLaterPages=page)


if __name__ == "__main__":
    build(Results())
