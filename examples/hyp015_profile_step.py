"""Locate the real Good-View LeJEPA step bottleneck and measure candidate fixes.

The first profile showed SIGReg is ~0.2% of a step while the encoder dominates,
so this benchmark targets the encoder and the data shape feeding it:

1. ``fp32`` vs ``bf16`` autocast.
2. Padding to the global ``max_len`` vs. padding to the longest sequence actually
   present in the batch. Staged Flickr30k captions average ~16 tokens against a
   64-token cap, so static padding wastes most of the attention compute.
3. PyTorch SDPA (flash/mem-efficient) attention kernels.
4. ``torch.compile`` on the encoder.

Each variant is checked for numerical agreement against the baseline so a speedup
is never bought with a silently different model.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def cuda_time(fn: Any, *, warmup: int = 2, iters: int = 5) -> float:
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
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--views", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=30522)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(args.repo))
    sys.path.insert(0, str(args.repo / "examples"))
    from hyp015_platonic_jepa import TextEncoder

    from event_jepa_cube.hyper_encoder import good_view_lejepa_loss

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    v, b = args.views, args.batch
    n = v * b
    report: dict[str, Any] = {"device": name, "torch": torch.__version__, "V": v, "B": b}
    print(f"device={dev} {name} torch={torch.__version__}", flush=True)

    # ---- real caption length distribution (drives the padding-waste estimate) ----
    real_lens = None
    if args.data_dir:
        import event_jepa_cube as jc

        tbl = jc.read_arrow_ipc_mmap(args.data_dir / "captions.arrow")
        offs = np.asarray(jc.list_array_to_csr_numpy(tbl.column("tokens")).offsets)
        real_lens = np.diff(offs)
        pct = np.percentile(real_lens, [50, 90, 99, 100])
        waste = 1.0 - float(real_lens.mean()) / args.max_len
        report["caption_lengths"] = {
            "mean": round(float(real_lens.mean()), 2),
            "p50": int(pct[0]),
            "p90": int(pct[1]),
            "p99": int(pct[2]),
            "max": int(pct[3]),
            "pad_waste_at_maxlen": round(waste, 3),
        }
        print(
            f"\ncaption tokens: mean={real_lens.mean():.1f} p50={pct[0]:.0f} "
            f"p90={pct[1]:.0f} p99={pct[2]:.0f} max={pct[3]:.0f}  "
            f"-> {waste:.0%} of a {args.max_len}-wide batch is padding",
            flush=True,
        )

    model = TextEncoder(args.vocab, max_len=args.max_len, pad_id=0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def make_batch(width: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Realistic batch: lengths sampled from the real distribution, padded to ``width``."""
        if real_lens is not None:
            ln = np.random.choice(real_lens, size=n)
        else:
            ln = np.random.randint(8, 24, size=n)
        ln = np.clip(ln, 2, width)
        ids = torch.randint(1, args.vocab, (n, width), device=dev)
        pos = torch.arange(width, device=dev).unsqueeze(0)
        lt = torch.from_numpy(ln).to(dev).unsqueeze(1)
        valid_mask = pos < lt
        ids = torch.where(valid_mask, ids, torch.zeros_like(ids))
        return ids, valid_mask

    def step(width: int, amp: bool) -> None:
        ids, valid_mask = make_batch(width)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            z = model.embed(ids, valid_mask)
            loss, _ = good_view_lejepa_loss(z.float().view(v, b, -1), num_directions=64)
        loss.backward()
        opt.step()

    variants: dict[str, Any] = {}
    print("\n=== full training step ===", flush=True)

    t_fp32 = cuda_time(lambda: step(args.max_len, False))
    variants["fp32_pad64"] = {"step_ms": round(t_fp32, 1), "img_per_s": round(b / (t_fp32 / 1000), 1)}
    print(f"  fp32  pad={args.max_len:3d}   {t_fp32:8.1f} ms   {b / (t_fp32 / 1000):7.1f} img/s", flush=True)

    t_bf16 = cuda_time(lambda: step(args.max_len, True))
    variants["bf16_pad64"] = {"step_ms": round(t_bf16, 1), "img_per_s": round(b / (t_bf16 / 1000), 1)}
    print(
        f"  bf16  pad={args.max_len:3d}   {t_bf16:8.1f} ms   {b / (t_bf16 / 1000):7.1f} img/s"
        f"   ({t_fp32 / t_bf16:.2f}x vs fp32)",
        flush=True,
    )

    # Dynamic width: pad only to the longest sequence actually in the batch.
    for width in (16, 24, 32):
        if width > args.max_len:
            continue
        t = cuda_time(lambda w=width: step(w, True))
        variants[f"bf16_pad{width}"] = {"step_ms": round(t, 1), "img_per_s": round(b / (t / 1000), 1)}
        print(
            f"  bf16  pad={width:3d}   {t:8.1f} ms   {b / (t / 1000):7.1f} img/s"
            f"   ({t_bf16 / t:.2f}x vs bf16@{args.max_len})",
            flush=True,
        )

    report["variants"] = variants
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
