"""Dependency-free LoRA for FLUNG-8B: inject, toggle off for the frozen reference, save / load, merge."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.checkpoint import checkpoint


class LoRALinear(nn.Module):
    """LoRA around a frozen nn.Linear. Setting `enabled = False` turns it back into the base layer."""

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        self.enabled = True

        in_f, out_f = base.in_features, base.out_features
        # fp32 params: an Adam step of lr~5e-5 is below bf16 resolution at |w|~0.015; autocast still runs the matmul in bf16
        dev, dt = base.weight.device, torch.float32
        self.lora_A = nn.Parameter(torch.empty((rank, in_f), device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros((out_f, rank), device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        if self.enabled:
            delta = (x.to(self.lora_A.dtype) @ self.lora_A.T) @ self.lora_B.T
            out = out + (delta * self.scale).to(out.dtype)
        return out


def inject_lora_and_checkpointing(
    model: nn.Module,
    *,
    rank: int = 16,
    alpha: float = 32.0,
    include_mlp: bool = True,
) -> list[nn.Parameter]:
    """Freezes all weights, adds LoRA to every block's attention (qkv, proj) and optionally its MLP (mlp.0, mlp.2),
    and wraps each block in gradient checkpointing. Call `prepare(model)` first, so the checkpointing wraps the
    block forward that reads the precomputed modulation table."""
    for p in model.parameters():
        p.requires_grad_(False)

    lora_params: list[nn.Parameter] = []
    for block in model.blocks:
        if not isinstance(block.attn.qkv, LoRALinear):
            block.attn.qkv = LoRALinear(block.attn.qkv, rank=rank, alpha=alpha)
        if not isinstance(block.attn.proj, LoRALinear):
            block.attn.proj = LoRALinear(block.attn.proj, rank=rank, alpha=alpha)
        lora_params.extend([block.attn.qkv.lora_A, block.attn.qkv.lora_B])
        lora_params.extend([block.attn.proj.lora_A, block.attn.proj.lora_B])

        if include_mlp:
            if not isinstance(block.mlp[0], LoRALinear):
                block.mlp[0] = LoRALinear(block.mlp[0], rank=rank, alpha=alpha)
            if not isinstance(block.mlp[2], LoRALinear):
                block.mlp[2] = LoRALinear(block.mlp[2], rank=rank, alpha=alpha)
            lora_params.extend([block.mlp[0].lora_A, block.mlp[0].lora_B])
            lora_params.extend([block.mlp[2].lora_A, block.mlp[2].lora_B])

        orig_fwd = block.forward

        def make_ckpt_fwd(fn):
            def ckpt_fwd(x, c, pe, attn_mask=None, past_kv=None, return_kv=False):
                if torch.is_grad_enabled():
                    return checkpoint(
                        fn, x, c, pe, attn_mask, past_kv, return_kv, use_reentrant=False
                    )
                return fn(
                    x, c, pe, attn_mask=attn_mask, past_kv=past_kv, return_kv=return_kv
                )

            return ckpt_fwd

        block.forward = make_ckpt_fwd(orig_fwd)

    model._lora_config = {"rank": rank, "alpha": alpha, "include_mlp": include_mlp}
    return lora_params


@contextlib.contextmanager
def reference_policy(model: nn.Module):
    """Temporarily switches all adapters off, so the same weights act as the frozen base model."""
    modules = [m for m in model.modules() if isinstance(m, LoRALinear)]
    prev = [m.enabled for m in modules]
    for m in modules:
        m.enabled = False
    try:
        yield
    finally:
        for m, state in zip(modules, prev):
            m.enabled = state


def get_lora_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Returns only the adapter tensors, on CPU (about 125 MB at rank 16)."""
    state: dict[str, Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            state[f"{name}.lora_A"] = module.lora_A.detach().cpu()
            state[f"{name}.lora_B"] = module.lora_B.detach().cpu()
    return state


def load_lora_state_dict(model: nn.Module, lora_state: dict[str, Tensor]) -> int:
    """Copies saved adapter tensors into the model's LoRA layers and returns how many were loaded."""
    loaded = 0
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            k_a, k_b = f"{name}.lora_A", f"{name}.lora_B"
            if k_a in lora_state and k_b in lora_state:
                with torch.no_grad():
                    module.lora_A.copy_(
                        lora_state[k_a].to(
                            device=module.lora_A.device, dtype=module.lora_A.dtype
                        )
                    )
                    module.lora_B.copy_(
                        lora_state[k_b].to(
                            device=module.lora_B.device, dtype=module.lora_B.dtype
                        )
                    )
                loaded += 2
    return loaded


@torch.no_grad()
def merge_lora(model: nn.Module) -> None:
    """Folds every adapter into its bf16 base weight and disables it: what a released checkpoint would contain."""
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            w = mod.base.weight
            w.copy_((w.float() + (mod.lora_B.float() @ mod.lora_A.float()) * mod.scale).to(w.dtype))
            mod.enabled = False


def load_adapter(model: nn.Module, path: str | Path, *, merge: bool = True) -> None:
    """Loads a checkpoint written by scripts/distill.py into the model, merged into the weights by default."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["lora_config"]
    inject_lora_and_checkpointing(model, rank=int(cfg["rank"]), alpha=float(cfg["alpha"]), include_mlp=bool(cfg["include_mlp"]))
    assert load_lora_state_dict(model, ckpt["lora_state_dict"]) > 0, f"no adapter tensors in {path}"
    if merge:
        merge_lora(model)
