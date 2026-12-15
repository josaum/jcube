"""Deterministic compressed SmolLM2-135M-Instruct student mirroring Sed10's structure."""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TEACHER_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
TEACHER_REV = "12fd25f"


@dataclass(frozen=True)
class CompressionConfig:
    """Deterministic signed 16-channel rotated groupwise quantization."""

    proj_bits: int = 3
    vocab_bits: int = 4
    group_size: int = 32
    seed: int = 20261215
    compress_head: bool = True


def _hadamard16(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float64)
    for _ in range(4):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / 4.0).to(dtype=dtype)


def _signed_16ch_quantize(
    weight: torch.Tensor,
    *,
    bits: int,
    group_size: int,
    gen: torch.Generator,
    hadamard: torch.Tensor,
) -> torch.Tensor:
    """Rotate 16-channel blocks with signed Hadamard, groupwise quantize, and rotate back."""
    orig_shape = weight.shape
    w = weight.detach().to(dtype=torch.float32)
    rows, cols = w.shape
    if cols % 16 != 0:
        raise ValueError(f"expected column width divisible by 16, got {cols}")
    signs = (torch.randint(0, 2, (cols,), generator=gen, device=w.device, dtype=torch.int64) * 2 - 1).to(w.dtype)
    w_signed = w * signs[None, :]
    w_rot = (w_signed.reshape(rows, cols // 16, 16) @ hadamard).reshape(rows, cols)

    # Groupwise symmetric uniform quantization
    qmax = (1 << (bits - 1)) - 1
    if qmax <= 0:
        raise ValueError(f"bits must be >= 2, got {bits}")
    pad = (-cols) % group_size
    if pad:
        w_pad = torch.nn.functional.pad(w_rot, (0, pad))
    else:
        w_pad = w_rot
    grouped = w_pad.reshape(rows, -1, group_size)
    max_abs = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    # Optimal Gaussian-like clipping shrinks MSE on heavy-tailed weights (bits=3 -> 0.85, bits=4 -> 0.92)
    clip_factor = 0.85 if bits == 3 else 0.92
    scale = (max_abs * clip_factor) / float(qmax)
    q = torch.clamp(torch.round(grouped / scale), -qmax, qmax)
    deq = (q * scale).reshape(rows, cols + pad)[:, :cols]

    # Inverse orthogonal signed 16-channel rotation
    w_rec = (deq.reshape(rows, cols // 16, 16) @ hadamard.T).reshape(rows, cols) * signs[None, :]
    return w_rec.reshape(orig_shape).to(dtype=weight.dtype)


def load_teacher_and_tokenizer(device: torch.device | None = None):
    """Load frozen SmolLM2-135M-Instruct teacher at exact revision 12fd25f."""
    tok = AutoTokenizer.from_pretrained(TEACHER_ID, revision=TEACHER_REV)
    model = AutoModelForCausalLM.from_pretrained(TEACHER_ID, revision=TEACHER_REV, dtype=torch.float32)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if device is not None:
        model.to(device)
    return model, tok


def build_compressed_student(
    teacher_model: torch.nn.Module,
    config: CompressionConfig | None = None,
) -> tuple[torch.nn.Module, dict[str, object]]:
    """Build deterministic frozen compressed student mirroring Sed10's 210 projections + tied vocab."""
    cfg = config or CompressionConfig()
    student = copy.deepcopy(teacher_model).cpu()
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)

    hadamard = _hadamard16(torch.device("cpu"), torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)

    proj_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    compressed_count = 0
    rel_errors: list[float] = []

    with torch.no_grad():
        for layer in student.model.layers:
            for group in (layer.self_attn, layer.mlp):
                for name in proj_names:
                    if hasattr(group, name):
                        mod = getattr(group, name)
                        orig = mod.weight.data.clone()
                        mod.weight.data.copy_(
                            _signed_16ch_quantize(
                                orig,
                                bits=cfg.proj_bits,
                                group_size=cfg.group_size,
                                gen=gen,
                                hadamard=hadamard,
                            )
                        )
                        denom = torch.linalg.norm(orig).clamp_min(1e-12)
                        rel = float(torch.linalg.norm(mod.weight.data - orig) / denom)
                        rel_errors.append(rel)
                        compressed_count += 1

        vocab_rel_err = 0.0
        if cfg.compress_head:
            emb = student.model.embed_tokens.weight.data
            orig_emb = emb.clone()
            emb.copy_(
                _signed_16ch_quantize(
                    orig_emb,
                    bits=cfg.vocab_bits,
                    group_size=cfg.group_size,
                    gen=gen,
                    hadamard=hadamard,
                )
            )
            # Keep tied lm_head synchronized
            if student.lm_head.weight.data_ptr() != student.model.embed_tokens.weight.data_ptr():
                student.lm_head.weight.data.copy_(emb)
            vocab_rel_err = float(torch.linalg.norm(emb - orig_emb) / torch.linalg.norm(orig_emb).clamp_min(1e-12))

    # Deterministic weight fingerprint
    h = hashlib.sha256()
    h.update(student.model.embed_tokens.weight.detach().cpu().numpy().tobytes()[:65536])
    h.update(student.model.layers[-1].mlp.down_proj.weight.detach().cpu().numpy().tobytes()[:65536])
    meta = {
        "teacher_id": TEACHER_ID,
        "teacher_rev": TEACHER_REV,
        "proj_bits": cfg.proj_bits,
        "vocab_bits": cfg.vocab_bits,
        "group_size": cfg.group_size,
        "compress_head": cfg.compress_head,
        "compressed_projections": compressed_count,
        "mean_proj_rel_error": sum(rel_errors) / max(len(rel_errors), 1),
        "vocab_rel_error": vocab_rel_err,
        "fingerprint_sha256": h.hexdigest(),
        "rms_eps": float(getattr(student.config, "rms_norm_eps", 1e-5)),
        "hidden_size": int(student.config.hidden_size),
        "vocab_size": int(student.config.vocab_size),
        "layers": int(student.config.num_hidden_layers),
        "sqrt_dim": math.sqrt(float(student.config.hidden_size)),
    }
    return student, meta
