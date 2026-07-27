"""End-to-end reproduction for openJiuwen-ai/agent-tools PR #2
(fix(infer_router): make KV-cache overlap decisive in worker selection).

Runs the SAME agent-turn workload through the REAL router and measures the
client-observed TTFT, once per branch (`dev` vs the PR branch).

Each trial is an independent conversation:
  1. fresh nonce -> prefix A (~PREFIX tok) + new tail (B = A + new, <= 32768 tok);
  2. warm ONLY worker w1's real vLLM prefix cache with A (direct to 8001);
  3. stub the KV-overlap lookup to ground truth (w1 holds this trial's prefix);
  4. send B through the REAL router; time client TTFT (max_tokens=1, prefill-bound)
     and record which worker the router chose.
w2 is never warmed with A, and each trial uses a unique nonce, so w2 is genuinely
cold for the measured request. On `dev` the router may misroute B to the cold w2
(cache miss); on the PR branch it always lands on w1 (hit). Since the PR branch is
`dev` plus this routing change only, the per-branch TTFT distribution isolates its
effect.

Requires two local vLLM workers (ports 8001/8002) and an editable install of the
checked-out tree. Run once per branch:
  python measure_cache_affinity_e2e.py --label dev --trials 15 --out dev.jsonl
  python measure_cache_affinity_e2e.py --label fix --trials 15 --out fix.jsonl
"""

import argparse
import json
import os
import sys
import time
import uuid

import httpx
from loguru import logger
from transformers import AutoTokenizer

logger.remove()
logger.add(sys.stdout, format="{message}", level="INFO")

MODEL = "Qwen/Qwen2.5-7B-Instruct"
W1_URL, W2_URL = "http://127.0.0.1:8001", "http://127.0.0.1:8002"


def make_text(tok, nonce, n):
    unit = ("The inference router must forward each request to the worker that "
            "already holds its prompt prefix in the KV cache. ")
    ids = tok(f"[ctx {nonce}] ", add_special_tokens=False).input_ids
    ids += tok(unit, add_special_tokens=False).input_ids * (n // 10 + 1)
    return tok.decode(ids[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="dev | fix (recorded in output)")
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--prefix-tokens", type=int, default=30_000)
    ap.add_argument("--new-tokens", type=int, default=2_000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.environ.setdefault("ENABLE_AUTH", "false")
    from fastapi.testclient import TestClient

    from openjiuwentools.infer_router.api import server
    from openjiuwentools.infer_router.config.config import create_settings, settings
    from openjiuwentools.infer_router.schemas.agent_hints import WorkerInfo, WorkerType

    # Load the model's real tokenizer instead of the default character-ordinal
    # fallback (which inflates token counts ~5x and stalls the router's event
    # loop). The Preprocessor reads the global settings proxy at startup, so set
    # the flag there; with no local dir the manager resolves the bare model id
    # and loads it from the HF cache. Public config knob -- no internals touched.
    settings.tokenizer_load_from_file = True

    cfg = create_settings()
    cfg.enable_auth = False
    cfg.kv_cache_enable_radix_tree = True
    cfg.kv_event_mode = "inner_event"
    cfg.tokenizer_load_from_file = True
    app = server.create_app(cfg)

    tok = AutoTokenizer.from_pretrained(MODEL)

    def mkw(wid, url, grp):
        return WorkerInfo(worker_id=wid, model=MODEL, url=url, group=grp,
                          worker_type=WorkerType.COMBINED, current_load=0.0)

    w1, w2 = mkw("w1", W1_URL, "g1"), mkw("w2", W2_URL, "g2")

    chosen = []
    real_route = server.router.route_to_workers

    def route_spy(hint, *a, **k):
        pid, did = real_route(hint, *a, **k)
        chosen.append(pid)
        return pid, did

    server.router.route_to_workers = route_spy

    def find_matches_stub(token_ids, model, *a, **k):
        return {"w1": len(token_ids)}

    server.kvcache_manager.find_matches = find_matches_stub

    def register_both():
        # Re-assert worker registration each trial: a background config-discovery
        # tick can reset worker_manager during the (slow) warm step, which would
        # make the measured request see "no available workers".
        server.worker_manager.workers = {"w1": w1, "w2": w2}
        server.worker_manager.groups = {}
        server.worker_manager.add_to_group(w1)
        server.worker_manager.add_to_group(w2)

    raw = httpx.Client()
    rows = []
    outf = open(args.out, "w")
    with TestClient(app) as client:
        for i in range(args.trials):
            nonce = uuid.uuid4().hex[:8]
            a_text = make_text(tok, f"A-{nonce}", args.prefix_tokens)
            b_text = a_text + make_text(tok, f"N-{nonce}", args.new_tokens)

            # warm ONLY w1 with this trial's prefix A (setup, not timed)
            register_both()
            raw.post(f"{W1_URL}/v1/completions",
                     json={"model": MODEL, "prompt": a_text, "max_tokens": 1,
                           "temperature": 0.0},
                     timeout=600.0).raise_for_status()

            # measured request: agent turn B through the real router
            register_both()
            server.scheduler.global_queue.clear()
            chosen.clear()
            t0 = time.perf_counter()
            r = client.post("/v1/completions",
                            json={"model": MODEL, "prompt": b_text, "max_tokens": 1,
                                  "temperature": 0.0, "stream": False})
            dt_ms = (time.perf_counter() - t0) * 1000.0
            r.raise_for_status()

            served = chosen[-1] if chosen else "?"
            hit = served == "w1"
            row = {"label": args.label, "trial": i, "served": served,
                   "hit": hit, "ttft_ms": round(dt_ms, 1)}
            rows.append(row)
            outf.write(json.dumps(row) + "\n")
            outf.flush()
            logger.info(f"[{args.label}] trial {i:2d}: served={served} "
                        f"{'HIT ' if hit else 'MISS'}  TTFT={dt_ms/1000:.3f}s")

    outf.close()
    misses = sum(1 for r in rows if not r["hit"])
    ttfts = [r["ttft_ms"] for r in rows]
    logger.info(f"\n[{args.label}] {len(rows)} trials: "
                f"miss_rate={misses}/{len(rows)}  "
                f"mean_TTFT={sum(ttfts)/len(ttfts)/1000:.3f}s  "
                f"wrote {args.out}")


if __name__ == "__main__":
    main()
