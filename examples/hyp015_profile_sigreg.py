"""Profile where a Good-View LeJEPA training step actually spends its time.

Separates encoder forward, SIGReg loss, and backward so the real bottleneck is
measured rather than assumed, and scales ``num_directions`` from the current
default (64) to the paper's Appendix B setting (1024).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch


def cuda_time(fn: Any, *, warmup: int = 3, iters: int = 10) -> float:
    """Median wall time in ms for ``fn`` with CUDA sync."""
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=30522)
    ap.add_argument("--directions", nargs="+", type=int, default=[64, 256, 1024])
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(args.repo))
    from event_jepa_cube.hyper_encoder import good_view_lejepa_loss

    sys.path.insert(0, str(args.repo / "examples"))
    from hyp015_platonic_jepa import TextEncoder

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    print(f"device={dev} {name} torch={torch.__version__}", flush=True)

    v, b, d = args.views, args.batch, args.dim
    n_pts = v * b
    report: dict[str, Any] = {"device": name, "torch": torch.__version__, "V": v, "B": b, "D": d}

    # ---- 1. isolated SIGReg (forward only, and forward+backward) ----
    print(f"\n=== isolated SIGReg loss (N={n_pts} points, D={d}) ===", flush=True)
    sig: dict[str, Any] = {}
    for m in args.directions:
        z = torch.randn(v, b, d, device=dev, requires_grad=True)

        def fwd(z: torch.Tensor = z, m: int = m) -> None:
            good_view_lejepa_loss(z, num_directions=m)

        def fwd_bwd(z: torch.Tensor = z, m: int = m) -> None:
            loss, _ = good_view_lejepa_loss(z, num_directions=m)
            loss.backward()
            z.grad = None

        t_f = cuda_time(fwd)
        t_fb = cuda_time(fwd_bwd)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            loss, _ = good_view_lejepa_loss(z, num_directions=m)
            loss.backward()
            peak = torch.cuda.max_memory_allocated() / 2**20
            z.grad = None
        else:
            peak = float("nan")
        elems = n_pts * m * 17
        sig[str(m)] = {
            "fwd_ms": round(t_f, 2),
            "fwd_bwd_ms": round(t_fb, 2),
            "peak_mib": round(peak, 1),
            "NMK_elems": elems,
        }
        print(
            f"  M={m:5d}  fwd={t_f:7.2f} ms  fwd+bwd={t_fb:8.2f} ms  peak={peak:8.1f} MiB  N*M*K={elems / 1e6:.1f}M",
            flush=True,
        )
    report["sigreg"] = sig

    # ---- 2. encoder forward/backward for comparison ----
    print("\n=== encoder (BERT-S, 12L d=384) ===", flush=True)
    model = TextEncoder(args.vocab, max_len=args.max_len, pad_id=0).to(dev)
    ids = torch.randint(1, args.vocab, (n_pts, args.max_len), device=dev)
    valid_mask = torch.ones(n_pts, args.max_len, dtype=torch.bool, device=dev)

    def enc_fwd() -> None:
        with torch.no_grad():
            model.embed(ids, valid_mask)

    t_enc_f = cuda_time(enc_fwd, iters=5)
    print(f"  encoder fwd (no_grad) = {t_enc_f:.2f} ms", flush=True)
    report["encoder_fwd_ms"] = round(t_enc_f, 2)

    # ---- 3. end-to-end step at each M ----
    print("\n=== full step (encoder fwd + sigreg + backward) ===", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    e2e: dict[str, Any] = {}
    for m in args.directions:

        def step(m: int = m) -> None:
            opt.zero_grad(set_to_none=True)
            z = model.embed(ids, valid_mask)
            loss, _ = good_view_lejepa_loss(z.view(v, b, -1), num_directions=m)
            loss.backward()
            opt.step()

        t = cuda_time(step, warmup=2, iters=5)
        ips = b / (t / 1000.0)
        frac = sig[str(m)]["fwd_bwd_ms"] / t * 100.0
        e2e[str(m)] = {"step_ms": round(t, 1), "img_per_s": round(ips, 1), "sigreg_pct": round(frac, 1)}
        print(f"  M={m:5d}  step={t:8.1f} ms  {ips:7.1f} img/s  sigreg~{frac:5.1f}% of step", flush=True)
    report["end_to_end"] = e2e

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
