"""Precomputed adaLN modulation for FLUNG-8B.

Every FLUNG block conditions on the noise level through adaLN: two MLPs (mod1, mod2) turn the time embedding into
shift / scale / gate vectors. The sampler only ever visits a few hundred (t, t_ref) pairs, so this module computes
those vectors once per pair, caches them on the GPU in bf16, moves the 2.6B frozen modulation parameters to CPU
(~4.7 GiB less VRAM) and patches the blocks to read from the table. Unseen pairs are computed on the fly on CPU.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .sampler import SDE_GAMMA, time_grid

LN_EPS = 1e-6


def _layernorm_mod(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    return F.layer_norm(x, (x.shape[-1],), None, None, LN_EPS) * (1.0 + scale) + shift


def _residual_gate(x: Tensor, gate: Tensor, residual: Tensor) -> Tensor:
    return x + gate * residual


@torch.no_grad()
def precompute_and_offload_modulation(
    model: nn.Module,
    *,
    step_grids: tuple[int, ...] = (16, 32, 64),
    max_cache_entries: int = 512,
) -> dict[str, Any]:
    """Precomputes every block's (shift1, scale1, gate1, shift2, scale2, gate2) vectors for the given step grids
    and t = 0, caches them in bf16 on the GPU, and moves the frozen modulation modules (mod1, mod2, time_embed,
    ref_time_embed; 2.6B parameters) to CPU."""
    if getattr(model, "_adaln_offloaded", False):
        return model._adaln_offload_stats

    gpu_device = model.embed_table.weight.device
    n_blocks = len(model.blocks)

    # Every (s, t_ref) pair the samplers visit: clean passes (0, 0) plus each grid step before and after the backtrack
    pairs: set[tuple[float, float]] = {(0.0, 0.0)}
    for steps in step_grids:
        ts = time_grid(steps, torch.device("cpu"), t_max=1.0)
        for i in range(steps):
            t_k = ts[i]
            t_next = ts[i + 1]
            dt = (t_k - t_next).clamp(min=0.0)
            a_k = (1.0 - SDE_GAMMA * dt).clamp(0.0, 1.0)
            s_k = float((1.0 - a_k * (1.0 - t_k)).item())
            tk_f, tn_f = float(t_k.item()), float(t_next.item())
            pairs.add((round(s_k, 5), round(tn_f, 5)))
            pairs.add((round(tk_f, 5), round(tn_f, 5)))

    mod_cache: dict[tuple[float, float], Tensor] = {}

    def _compute_table_entry_on_current_dev(
        s_val: float, tref_val: float, mod_dev: torch.device
    ) -> Tensor:
        t_t = torch.tensor([s_val], device=mod_dev, dtype=torch.float32)
        tref_t = (
            torch.tensor([tref_val], device=mod_dev, dtype=torch.float32)
            if model.flow_map
            else None
        )
        model_dtype = next(model.time_embed.parameters()).dtype
        with torch.autocast(device_type=mod_dev.type, dtype=model_dtype):
            c = model._time_cond(t_t, tref_t)
            rows = []
            for blk in model.blocks:
                sh1, sc1, g1 = blk.mod1(c)
                sh2, sc2, g2 = blk.mod2(c)
                # stack as [6, 1, 1, D] in bf16
                rows.append(
                    torch.stack([sh1, sc1, g1, sh2, sc2, g2], dim=0).to(torch.bfloat16)
                )
            return torch.stack(rows, dim=0).to(
                device=gpu_device, dtype=torch.bfloat16
            )  # [34, 6, 1, 1, D]

    # Fill the table while the modulation weights are still on the GPU
    for s_k, tr_k in sorted(pairs):
        mod_cache[(s_k, tr_k)] = _compute_table_entry_on_current_dev(
            s_k, tr_k, gpu_device
        )

    # Offload frozen modulation modules to CPU RAM
    offloaded_params = 0
    model.time_embed.to("cpu")
    offloaded_params += sum(p.numel() for p in model.time_embed.parameters())
    if getattr(model, "ref_time_embed", None) is not None:
        model.ref_time_embed.to("cpu")
        offloaded_params += sum(p.numel() for p in model.ref_time_embed.parameters())
    for blk in model.blocks:
        blk.mod1.to("cpu")
        blk.mod2.to("cpu")
        offloaded_params += sum(p.numel() for p in blk.mod1.parameters())
        offloaded_params += sum(p.numel() for p in blk.mod2.parameters())

    torch.cuda.empty_cache()

    def _get_block_mods(
        t: Tensor, t_ref: Tensor | None
    ) -> list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]]:
        # Fast path: one (t, t_ref) for all tokens, which holds for prefill, sampling and distillation
        t_flat = t.detach().reshape(-1)
        is_uniform_t = (
            t_flat.numel() == 1 or float((t_flat.max() - t_flat.min()).item()) == 0.0
        )
        is_uniform_ref = True
        if t_ref is not None:
            tr_flat = t_ref.detach().reshape(-1)
            is_uniform_ref = (
                tr_flat.numel() == 1
                or float((tr_flat.max() - tr_flat.min()).item()) == 0.0
            )

        if is_uniform_t and is_uniform_ref:  # the [1, 1, D] table entries broadcast over the batch
            s_val = float(t_flat[0].item())
            tr_val = (
                0.0
                if (t_ref is None or s_val == 0.0)
                else float(t_ref.detach().reshape(-1)[0].item())
            )
            key = (round(s_val, 5), round(tr_val, 5))
            entry = mod_cache.get(key)
            if entry is None:
                if len(mod_cache) >= max_cache_entries:
                    # Keep (0.0, 0.0), evict oldest non-zero key
                    for old_k in list(mod_cache.keys()):
                        if old_k != (0.0, 0.0):
                            mod_cache.pop(old_k)
                            break
                entry = _compute_table_entry_on_current_dev(
                    s_val, tr_val, torch.device("cpu")
                )
                mod_cache[key] = entry
            # Unbind per block without memory copy: list of 34 tuples of 6 [1, 1, D] views
            return [
                (
                    entry[i, 0],
                    entry[i, 1],
                    entry[i, 2],
                    entry[i, 3],
                    entry[i, 4],
                    entry[i, 5],
                )
                for i in range(n_blocks)
            ]

        # Per-token t (not used by the sampler): compute on CPU, then move to the GPU
        t_cpu = t.detach().to("cpu", dtype=torch.float32)
        tr_cpu = (
            t_ref.detach().to("cpu", dtype=torch.float32) if t_ref is not None else None
        )
        model_dtype = next(model.time_embed.parameters()).dtype
        with torch.autocast(device_type="cpu", dtype=model_dtype):
            c_cpu = model._time_cond(t_cpu, tr_cpu)
            out_list = []
            for blk in model.blocks:
                sh1, sc1, g1 = blk.mod1(c_cpu)
                sh2, sc2, g2 = blk.mod2(c_cpu)
                out_list.append(
                    (
                        sh1.to(gpu_device, torch.bfloat16),
                        sc1.to(gpu_device, torch.bfloat16),
                        g1.to(gpu_device, torch.bfloat16),
                        sh2.to(gpu_device, torch.bfloat16),
                        sc2.to(gpu_device, torch.bfloat16),
                        g2.to(gpu_device, torch.bfloat16),
                    )
                )
        return out_list

    # Blocks accept the precomputed 6-tuple in place of the conditioning vector `c`
    for blk in model.blocks:

        def _make_fast_block_fwd(b):
            def _fast_blk_fwd(
                x: Tensor,
                c: Any,
                pe: Tensor,
                attn_mask=None,
                past_kv=None,
                return_kv: bool = False,
            ):
                if isinstance(c, tuple):
                    shift1, scale1, gate1, shift2, scale2, gate2 = c
                else:
                    shift1, scale1, gate1 = b.mod1(c)
                    shift2, scale2, gate2 = b.mod2(c)
                h = _layernorm_mod(x, scale1, shift1)
                q, k, v = b._qkv(h, pe)
                cur_kv = (k, v)
                if past_kv is not None:
                    k = torch.cat([past_kv[0], k], dim=2)
                    v = torch.cat([past_kv[1], v], dim=2)
                attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
                bsz, nh, seqlen, hd = attn_out.shape
                attn_out = attn_out.transpose(1, 2).reshape(bsz, seqlen, nh * hd)
                x = _residual_gate(x, gate1, b.attn.proj(attn_out))
                h = _layernorm_mod(x, scale2, shift2)
                x = _residual_gate(x, gate2, b.mlp(h))
                return (x, cur_kv) if return_kv else x

            return _fast_blk_fwd

        blk.forward = _make_fast_block_fwd(blk)

    # Patch model.forward_decode and model.forward to feed precomputed per-block modulation tuples
    def _fast_forward_decode(
        x_t: Tensor,
        t: Tensor,
        position_ids: Tensor,
        caches: list | None,
        self_cond: Tensor | None = None,
        kv_mask: Tensor | None = None,
        t_ref: Tensor | None = None,
        return_flow: bool = False,
    ):
        x_t = model._embed_inputs(x_t, self_cond)
        h = model.input_head(x_t)
        block_mods = _get_block_mods(t, t_ref)
        pe = model.rope(x_t.shape[0], x_t.shape[1], position_ids, x_t.device)
        attn_mask = None
        if kv_mask is not None:
            active = torch.ones(x_t.shape[:2], dtype=torch.bool, device=x_t.device)
            attn_mask = torch.cat([kv_mask, active], dim=-1)[:, None, None, :]
        cur_kvs = []
        for i, block in enumerate(model.blocks):
            past = caches[i] if caches is not None else None
            h, cur_kv = block(
                h, block_mods[i], pe, attn_mask=attn_mask, past_kv=past, return_kv=True
            )
            cur_kvs.append(cur_kv)
        h = model.norm_out(h)
        if return_flow:
            return model.output_head(h), cur_kvs, model.flow_velocity_head(h)
        return model.output_head(h), cur_kvs

    orig_forward = model.forward

    def _fast_forward(
        x_t: Tensor,
        t: Tensor,
        self_cond: Tensor | None = None,
        doc_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        decode_caches: list | None = None,
        decode_kv_mask: Tensor | None = None,
        t_ref: Tensor | None = None,
        return_flow: bool = False,
        return_hidden: bool = False,
    ):
        if decode_caches is not None:
            return _fast_forward_decode(
                x_t,
                t,
                position_ids,
                decode_caches,
                self_cond=self_cond,
                kv_mask=decode_kv_mask,
                t_ref=t_ref,
                return_flow=return_flow,
            )
        x_t = model._embed_inputs(x_t, self_cond)
        h = model.input_head(x_t)
        block_mods = _get_block_mods(t, t_ref)
        attn_mask = (
            (doc_ids[:, :, None] == doc_ids[:, None, :]).unsqueeze(1)
            if doc_ids is not None
            else None
        )
        pe = model.rope(x_t.shape[0], x_t.shape[1], position_ids, x_t.device)
        for i, block in enumerate(model.blocks):
            h = block(h, block_mods[i], pe, attn_mask=attn_mask)
        h = model.norm_out(h)
        out = h if return_hidden else model.output_head(h)
        if return_flow:
            return out, model.flow_velocity_head(h)
        return out

    model.forward_decode = _fast_forward_decode
    model.forward = _fast_forward
    model._orig_forward_before_offload = orig_forward
    model._adaln_offloaded = True

    table_bytes = sum(v.numel() * v.element_size() for v in mod_cache.values())
    offloaded_gib = (offloaded_params * 2) / (1024**3)
    table_gib = table_bytes / (1024**3)
    stats = {
        "cached_pairs": len(mod_cache),
        "offloaded_params": offloaded_params,
        "offloaded_gib": round(offloaded_gib, 3),
        "table_gib": round(table_gib, 3),
        "net_vram_saved_gib": round(offloaded_gib - table_gib, 3),
    }
    model._adaln_offload_stats = stats
    return stats
