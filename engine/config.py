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
PREFIX_SLOTS = int(os.environ.get("IIPC_PREFIX_SLOTS", "0"))  # extra immutable KV slots (0 saves VRAM)
PREFIX_MAX_ENTRIES = 512

# Adaptive chunking (Reservoir-style jitter cap, banked slack, quantile reserve).
JITTER_MS = float(os.environ.get("IIPC_JITTER_MS", "20.0"))
MIN_CHUNK = int(os.environ.get("IIPC_MIN_CHUNK", "32"))
MAX_IDLE_CHUNK = int(os.environ.get("IIPC_MAX_IDLE_CHUNK", "512"))
FIXED_CHUNK = 128      # ablation: fixed 128-token chunks, single prefill job
PREFILL_PACK = os.environ.get("IIPC_PREFILL_PACK", "1") == "1"
PREFIX_REUSE = os.environ.get("IIPC_PREFIX_REUSE", "1") == "1"
GQA_EXPAND = os.environ.get("IIPC_GQA_EXPAND", "1") == "1"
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
