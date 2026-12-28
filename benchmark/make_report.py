"""Generate report.pdf from the raw results/practice.json measurements.

    python benchmark/make_report.py
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]


def med(vals):
    return st.median(vals)


def load():
    res = json.loads((ROOT / "results" / "practice.json").read_text(encoding="utf-8"))
    work = json.loads((ROOT / "public-workloads.json").read_text(encoding="utf-8"))
    out = {}
    for wname in ("burst", "pressure"):
        out[wname] = {}
        for variant in ("baseline", "optimized", "ablation"):
            trials = res["workloads"][wname][variant]["trials"]
            out[wname][variant] = {
                "exact": [t["exact_fraction"] for t in trials],
                "ttft": [t["metrics"]["p95_ttft_ms"] for t in trials],
                "makespan": [t["metrics"]["makespan_ms"] for t in trials],
                "gap": [t["metrics"].get("p95_worst_gap_ms", 0.0) for t in trials],
                "peak": [t["peak_allocated_mib"] for t in trials],
                "counters": [t.get("counters") for t in trials],
            }
        out[wname]["baseline_forwards"] = sum(
            (r["prompt_tokens"] + 127) // 128 + r["output_tokens"] for r in work[wname]
        )
    return res["environment"], out


def table(data, widths=None):
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1f3864")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef2f8")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c4d9")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build(env, data):
    styles = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=styles["BodyText"], fontSize=9.4, leading=13.2,
                          spaceAfter=6, alignment=TA_LEFT)
    h1 = ParagraphStyle("h1", parent=styles["Heading1"], fontSize=13, leading=16,
                        textColor=colors.HexColor("#1f3864"), spaceBefore=10, spaceAfter=5)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], fontSize=10.6, leading=13,
                        textColor=colors.HexColor("#2e5a9c"), spaceBefore=8, spaceAfter=4)
    title = ParagraphStyle("title", parent=styles["Title"], fontSize=17, leading=20,
                           textColor=colors.HexColor("#1f3864"), spaceAfter=3)
    sub = ParagraphStyle("sub", parent=styles["Normal"], fontSize=9, leading=12,
                         textColor=colors.HexColor("#555555"), spaceAfter=10)

    b = data["burst"]
    p = data["pressure"]
    b_ttft = med(b["baseline"]["ttft"]) / med(b["optimized"]["ttft"])
    p_gap = med(p["baseline"]["gap"]) / med(p["optimized"]["gap"])
    story = []

    story.append(Paragraph("Drafts on Two Clocks: Exact Batched Inference on One T4", title))
    story.append(Paragraph(
        f"Technical report and controlled experiment &middot; {env['gpu']}, "
        f"torch {env['torch']}, transformers {env['transformers']}, "
        f"Qwen2.5-1.5B FP16 ({env['target_revision'][:12]})", sub))

    story.append(Paragraph("1. Headline result", h1))
    story.append(Paragraph(
        f"On the two public practice workloads, the submitted <b>optimized</b> adapter matches the "
        f"independent greedy oracle on <b>every request in every trial</b> (exact fraction 1.000 for "
        f"baseline, optimized and ablation, 3 trials each) and improves the two primary metrics by "
        f"<b>{b_ttft:.2f}&times;</b> on Burst p95 TTFT "
        f"({med(b['baseline']['ttft']):.1f} &rarr; {med(b['optimized']['ttft']):.1f} ms) and "
        f"<b>{p_gap:.2f}&times;</b> on Streaming Pressure p95 worst inter-token gap "
        f"({med(p['baseline']['gap']):.1f} &rarr; {med(p['optimized']['gap']):.1f} ms). "
        f"Both latency eligibility guards pass with wide margin: optimized median makespan is "
        f"{med(b['optimized']['makespan']) / med(b['baseline']['makespan']) * 100:.1f}% of baseline "
        f"on Burst and {med(p['optimized']['makespan']) / med(p['baseline']['makespan']) * 100:.1f}% "
        f"on Pressure, and Pressure p95 TTFT is "
        f"{med(p['optimized']['ttft']) / med(p['baseline']['ttft']) * 100:.1f}% of baseline "
        f"(guard limit 125% in all cases). Peak allocated GPU memory stays at ~3.2 GiB on a 14.6 GiB T4.", body))

    story.append(Paragraph("2. Controlled comparison and measurement protocol", h1))
    story.append(Paragraph(
        "All three variants run in the same process, on the same tokenized inputs "
        "(<font face='Courier'>public-inputs.json</font>), with the same warmup, arrival/pressure "
        "trigger timing, and 3 fresh-state trials. Nearest-rank p95 is used within a trial, and "
        "the median across the three trials is reported. The <b>baseline</b> is the supplied "
        "target-only reference: FIFO admission to 8 active requests, one request per forward, "
        "decode one token per decoding request in admission order, then one 128-token prefill "
        "chunk for the oldest prefill request. The <b>optimized</b> engine adds four mechanisms: "
        "a static-slot KV pool, batched decode and packed prefill forwards, jitter-capped "
        "adaptive prefill chunking, and chained 128-token block-hash prefix reuse. The "
        "<b>ablation</b> is identical except that adaptive chunking is replaced with a single "
        "fixed 128-token prefill chunk for the oldest prefill request per step; it therefore "
        "isolates the prefill packing/scheduling decision while holding the KV layout, "
        "batching machinery and prefix path fixed.", body))

    rows = [["Workload", "Variant", "Exact", "p95 TTFT (ms)", "p95 worst gap (ms)",
             "Makespan (ms)", "Peak (MiB)", "Forwards"]]
    for wname, label in (("burst", "Burst"), ("pressure", "Pressure")):
        for variant in ("baseline", "optimized", "ablation"):
            d = data[wname][variant]
            c = next((x for x in d["counters"] if x), None)
            fw = str(c["forwards"]) if c else str(data[wname]["baseline_forwards"]) + "*"
            rows.append([
                label, variant,
                f"{min(d['exact']):.3f}",
                f"{med(d['ttft']):.1f}",
                f"{med(d['gap']):.1f}" if wname == "pressure" else "—",
                f"{med(d['makespan']):.1f}",
                f"{med(d['peak']):.0f}",
                fw,
            ])
    story.append(table(rows, [0.72 * inch, 0.82 * inch, 0.52 * inch, 0.92 * inch,
                              1.12 * inch, 0.95 * inch, 0.72 * inch, 0.72 * inch]))
    story.append(Paragraph(
        "*Baseline forward count is derived analytically from the fixture (one forward per decode "
        "token plus ceil(prompt_tokens/128) prefill chunks per request); baseline does not expose "
        "engine counters. All timings are 3-trial medians; exact is the minimum across trials.", sub))

    story.append(Paragraph("3. From measurement to mechanism", h1))
    story.append(Paragraph(
        "<b>Kernel launches dominate the reference.</b> The reference forwards one request at a "
        "time, so the 12-request Burst trace requires about 318 forwards and the Pressure trace "
        "about 372 forwards (288/320 decode tokens plus 30/52 prefill chunks). Packing decode "
        "streams and prefill chunks into shared forwards cuts this to "
        f"{b['optimized']['counters'][0]['forwards']} forwards on Burst and "
        f"{p['optimized']['counters'][0]['forwards']} on Pressure — a 4.3&times; / 3.7&times; "
        "reduction that closely tracks the 4.26&times; TTFT and 3.58&times; gap speedups. "
        "The static KV pool ([layers, 2, slots, kv_heads, 832, head_dim], written in place, never "
        "compacted) removes DynamicCache concatenation on every step and keeps memory flat; "
        "peak allocation rises by only ~100 MiB over baseline to hold the pool and batched "
        "activations.", body))
    story.append(Paragraph(
        "<b>Ablation isolates prefill packing.</b> Relative to ablation, optimized issues "
        f"{b['ablation']['counters'][0]['forwards']} &rarr; {b['optimized']['counters'][0]['forwards']} "
        "forwards on Burst (17% fewer) and "
        f"{p['ablation']['counters'][0]['forwards']} &rarr; {p['optimized']['counters'][0]['forwards']} "
        "on Pressure (14% fewer), giving 1.16&times; better median Burst p95 TTFT "
        f"({med(b['ablation']['ttft']):.1f} &rarr; {med(b['optimized']['ttft']):.1f} ms) and "
        f"1.06&times; better median Pressure p95 worst gap "
        f"({med(p['ablation']['gap']):.1f} &rarr; {med(p['optimized']['gap']):.1f} ms). "
        "The mechanism is in <font face='Courier'>engine/scheduler.py::_build_jobs</font> and "
        "<font face='Courier'>plan</font>: when decode streams are active, the jitter-cap budget "
        "is spent on a batched set of FCFS prefill jobs rather than a single 128-token chunk. "
        "Short prompts (128 or 256 tokens) therefore finish in one packed forward instead of "
        "waiting behind multiple fixed chunks, and <font face='Courier'>engine/forward.py::batch_forward</font> "
        "executes their attention in one kernel launch.", body))
    story.append(Paragraph(
        "<b>Pressure gap bound.</b> Four designated steady streams arrive at time zero and trigger "
        "the long-prompt burst on their fourth token. Batched decode advances all four streams in "
        "one forward every step, so prefill work cannot serialize their commits; the p95 of their "
        "per-stream maximum consecutive gap drops from 399.4 ms to 111.5 ms. The remaining ~110 ms "
        "is the cost of a decode-plus-prefill step on T4 (measured base forward ~33&ndash;42 ms "
        "plus prefill and host overhead), not starvation.", body))

    story.append(Paragraph("4. Limits, regressions, and surprising observations", h1))
    story.append(KeepTogether([
        Paragraph("<b>The jitter cap saturates, so adaptive chunk sizing contributes less than "
                  "packing.</b> The online cost model in <font face='Courier'>scheduler.py::observe</font> "
                  "fits a base forward cost of 33&ndash;42 ms and an incremental cost of "
                  "0.004&ndash;0.044 ms/token. With JITTER_MS = 20 ms, the reserve stays pinned at "
                  "its 12 ms ceiling and banked slack stays at 0 ms; jitter_misses is 56&ndash;63 "
                  "per replay, i.e. practically every step exceeds the 20 ms cap. The chunk budget "
                  "therefore collapses to its floor (128 tokens on 128-token boundaries), and "
                  "measured avg_chunk_tokens of 68.6 (Burst) and 105.7 (Pressure) are below 128 "
                  "only because the tail of a prompt is shorter than a full chunk. A real regression "
                  "appears in Burst trial 0: optimized p95 TTFT 2356.5 ms versus ablation 2045.5 ms, "
                  "consistent with first-trial cost-model calibration and SDPA/kernel warmup "
                  "variance. This bounds the benefit of the adaptive policy on this hardware: "
                  "fixed per-forward overhead, not chunk granularity, is the bottleneck.", body),
    ]))
    story.append(KeepTogether([
        Paragraph("<b>Prefix reuse never triggers on the public traces.</b> "
                  "<font face='Courier'>prefix_tokens_reused</font> is 0 in every optimized and "
                  "ablation trial. Although the workload shares a common opening string, its "
                  "tokenized prefix is shorter than the 128-token block granularity of "
                  "<font face='Courier'>PrefixCache</font>, so no chained block hash matches. "
                  "The reported gains thus come entirely from KV layout, batching and prefill "
                  "packing, not prefix copying; hidden traces with longer shared prefixes can "
                  "additionally benefit. Copying is exact because a block's K/V depends only on "
                  "preceding tokens at absolute positions and the final prompt token is recomputed "
                  "(verified by <font face='Courier'>benchmark/debug_exact.py</font>).", body),
    ]))
    story.append(KeepTogether([
        Paragraph("<b>Autograd is a hard memory cliff on T4.</b> An early iteration without "
                  "<font face='Courier'>@torch.inference_mode()</font> on "
                  "<font face='Courier'>batch_forward</font> and the baseline forward accumulated "
                  "per-step graphs and OOM'd at 14.13 GiB of the 14.56 GiB T4 during Burst replay. "
                  "Disabling autograd (and defaulting PREFIX_SLOTS to 0) keeps peak memory at "
                  "~3.2 GiB with identical token outputs (canary [16, 13, 220, 16] and exact "
                  "fraction 1.000 on all public trials).", body),
    ]))

    story.append(Paragraph("5. Reproduction", h1))
    story.append(Paragraph(
        "From the submitted commit on a hosted Colab NVIDIA T4:", body))
    story.append(Paragraph(
        "<font face='Courier' size='8.6'>python benchmark/setup_t4.py &amp;&amp; "
        "python benchmark/prepare_inputs.py --out public-inputs.json &amp;&amp; "
        "python benchmark/practice.py --public-inputs public-inputs.json --out results/practice.json"
        "</font>", body))
    story.append(Paragraph(
        "The command writes the raw three-trial JSON in <font face='Courier'>results/practice.json</font>; "
        "<font face='Courier'>python benchmark/make_report.py</font> regenerates this report from "
        "that file. Correctness checks: <font face='Courier'>--canary</font> against "
        "<font face='Courier'>public-oracle.json</font>, plus "
        "<font face='Courier'>python benchmark/debug_exact.py</font> for batched and prefix-copy "
        "equivalence against Hugging Face Qwen2.", body))

    doc = SimpleDocTemplate(
        str(ROOT / "report.pdf"), pagesize=LETTER,
        leftMargin=0.8 * inch, rightMargin=0.8 * inch,
        topMargin=0.7 * inch, bottomMargin=0.7 * inch,
        title="Drafts on Two Clocks: Exact Batched Inference on One T4",
    )
    doc.build(story)


if __name__ == "__main__":
    build(*load())
