"""Default tunables for the two-clock inference engine.

The jitter cap is the main knob: it bounds the time between consecutive
commits on a running stream by limiting the prefill work packed into a step.
All constants can be overridden with IIPC_* environment variables for sweeps
on the pinned Colab T4 runtime.
"""

from __future__ import annotations

import os

MAX_SEQ = 832          # 768 prompt + 64 output (official envelope)
PREFIX_BLOCK = 128     # chained block-hash granularity (matches oracle chunk boundary)
CHUNK_ALIGN = int(os.environ.get("IIPC_CHUNK_ALIGN", "128"))
PREFIX_SLOTS = int(os.environ.get("IIPC_PREFIX_SLOTS", "8"))  # extra slots that keep finished prompts, ~23 MiB each

# Adaptive chunking (Reservoir-style jitter cap, banked slack, quantile reserve).
JITTER_MS = float(os.environ.get("IIPC_JITTER_MS", "20.0"))
MIN_CHUNK = int(os.environ.get("IIPC_MIN_CHUNK", "32"))
MAX_IDLE_CHUNK = int(os.environ.get("IIPC_MAX_IDLE_CHUNK", "512"))
FIXED_CHUNK = 128      # ablation: fixed 128-token chunks, single prefill job
# 1 = one step may hold pieces of several prompts. In exact mode every piece is a forward
# of its own (~25 ms), so two short pieces beside a decode forward stretch the token gap.
PREFILL_PACK = os.environ.get("IIPC_PREFILL_PACK", "0") == "1"
PREFIX_REUSE = os.environ.get("IIPC_PREFIX_REUSE", "1") == "1"
# Reproduce the reference's logits bit for bit: every request gets the same cuBLAS
# and SDPA calls it would get alone. Slower per decode row, immune to FP16 ties.
EXACT = os.environ.get("IIPC_EXACT", "1") == "1"
# Stop admitting new streams to decode once this many run (0 = no cap). Running
# streams are never paused. Exact decode costs about the same per row at any batch
# size, so a wider batch finishes nothing sooner and only makes every step longer.
DECODE_CAP = int(os.environ.get("IIPC_DECODE_CAP", "4"))
CAP_ALWAYS = os.environ.get("IIPC_CAP_ALWAYS", "1") == "1"  # 0 = cap only while prompts wait
# Record the fixed-shape parts of exact forwards as CUDA graphs (engine/graphs.py).
GRAPHS = os.environ.get("IIPC_GRAPHS", "1") == "1"
GRAPH_TAILS = os.environ.get("IIPC_GRAPH_TAILS", "1") == "1"  # also every last-chunk length, 1-127
# Add one more 128-token chunk per step once this many prompts are queued (0 = never).
# It shortens Burst a little, but a Colab VM's CPU slows down for ~2 s in every ~12 s,
# and a wide step in that window stretches the gap between tokens past 200 ms.
WIDE_QUEUE = int(os.environ.get("IIPC_WIDE_QUEUE", "0"))
# Move long-lived objects out of the garbage collector's reach when an engine starts:
# a full collection over the loaded model takes 220-270 ms and can land inside a gap.
GC_FREEZE = os.environ.get("IIPC_GC_FREEZE", "1") == "1"
GQA_EXPAND = os.environ.get("IIPC_GQA_EXPAND", "1") == "1"
# Decode (q_len == 1, no mask, GQA) runs SDPA's FP32 math path directly on cached
# FP32 V and FP32 K pre-scaled by sqrt(scale), both repeated per query head.
# Same bits as SDPA(enable_gqa=True) on the T4, without its cast/copy/scale kernels.
DECODE_CACHED_SCALED = os.environ.get("IIPC_DECODE_CACHED_SCALED", "1") == "1"
HYBRID = os.environ.get("IIPC_HYBRID", "0") == "1"
VEC_WRITE = os.environ.get("IIPC_VEC_WRITE", "1") == "1"  # scatter K/V in one kernel per layer
ADMIT_ORDER = os.environ.get("IIPC_ADMIT_ORDER", "fifo")  # fifo | shortest
EARLY_EMIT = os.environ.get("IIPC_EARLY_EMIT", "1") == "1"  # emit decode commits before prefill forward
YIELD_LAYERS = int(os.environ.get("IIPC_YIELD_LAYERS", "0"))  # >0: split prefill at layer N, decode in between

RESERVE_INIT_MS = 2.0
RESERVE_MAX_MS = 12.0
RESERVE_ETA_MS = 0.4   # Robbins-Monro step size
RESERVE_EPS = 0.10     # target tail miss fraction
BANK_MAX_MS = 12.0

# Initial online cost model; both coefficients are fitted from real forwards.
BASE_MS_INIT = 10.0
PER_TOKEN_MS_INIT = 0.09
