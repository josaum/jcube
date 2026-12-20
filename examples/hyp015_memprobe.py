"""Find the largest batch that fits in the GB10's *available* unified memory.

The GB10 shares one 121 GB pool between CPU and GPU, and other tenants were
holding ~86 GB, so the usable budget is far below the nominal device total.
Probes (batch x width) combinations bottom-up, recording peak allocation and
throughput, and stops a sweep at the first OOM instead of crashing the job.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch


def try_step(
    model: Any, opt: Any, loss_fn: Any, *, views: int, batch: int, width: int, vocab: int, dev: torch.device
) -> dict[str, Any]:
    """Run 3 steps at this shape; return timing or the OOM that stopped it."""
    n = views * batch
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ids = torch.randint(1, vocab, (n, width), device=dev)
        valid_mask = torch.ones(n, width, dtype=torch.bool, device=dev)

        for _ in range(2):  # warmup
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.embed(ids, valid_mask)
                loss, _ = loss_fn(z.float().view(views, batch, -1), num_directions=64)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        iters = 3
        for _ in range(iters):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                z = model.embed(ids, valid_mask)
                loss, _ = loss_fn(z.float().view(views, batch, -1), num_directions=64)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / iters * 1000.0
        peak = torch.cuda.max_memory_allocated() / 2**30
        return {
            "ok": True,
            "step_ms": round(ms, 1),
            "img_per_s": round(batch / (ms / 1000.0), 1),
            "peak_gib": round(peak, 2),
        }
    except torch.OutOfMemoryError as exc:
        return {"ok": False, "error": "OOM", "detail": str(exc)[:90]}
    finally:
        for nm in ("ids", "valid_mask", "z", "loss"):
            if nm in dir():
                pass
        gc.collect()
        torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--vocab", type=int, default=30522)
    ap.add_argument("--batches", nargs="+", type=int, default=[32, 64, 128, 256])
    ap.add_argument("--widths", nargs="+", type=int, default=[24, 32, 64])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.repo / "examples"))
    from hyp015_platonic_jepa import TextEncoder

    from event_jepa_cube.hyper_encoder import good_view_lejepa_loss

    dev = torch.device("cuda")
    free_b, total_b = torch.cuda.mem_get_info()
    print(f"device={torch.cuda.get_device_name(0)} torch={torch.__version__}", flush=True)
    print(f"unified memory: {free_b / 2**30:.1f} GiB free of {total_b / 2**30:.1f} GiB total\n", flush=True)

    model = TextEncoder(args.vocab, max_len=max(args.widths), pad_id=0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    results: dict[str, Any] = {
        "device": torch.cuda.get_device_name(0),
        "free_gib": round(free_b / 2**30, 1),
        "total_gib": round(total_b / 2**30, 1),
        "grid": {},
    }
    print(f"{'width':>6} {'batch':>6} {'views':>6} {'seqs':>7} {'step_ms':>9} {'img/s':>9} {'peak_GiB':>9}", flush=True)
    for width in args.widths:
        for batch in args.batches:
            r = try_step(
                model,
                opt,
                good_view_lejepa_loss,
                views=args.views,
                batch=batch,
                width=width,
                vocab=args.vocab,
                dev=dev,
            )
            key = f"w{width}_b{batch}"
            results["grid"][key] = r
            if r["ok"]:
                print(
                    f"{width:>6} {batch:>6} {args.views:>6} {args.views * batch:>7} "
                    f"{r['step_ms']:>9.1f} {r['img_per_s']:>9.1f} {r['peak_gib']:>9.2f}",
                    flush=True,
                )
            else:
                print(
                    f"{width:>6} {batch:>6} {args.views:>6} {args.views * batch:>7}   OOM -- stopping this width",
                    flush=True,
                )
                break

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
