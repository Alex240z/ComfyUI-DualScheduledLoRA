import collections
import contextlib
import dataclasses
import json
import logging
import math

import torch
import torch.nn.functional as F

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.model_patcher
import comfy.utils
import comfy.weight_adapter.lora
import folder_paths
from comfy_api.latest import io

WRAPPER_KEY = "dual_scheduled_lora"
SPECS_ATTACHMENT_KEY = "dual_scheduled_lora_specs"
_WRAPPER_TYPES = (
    comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING,
    comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE,
    comfy.patcher_extension.WrappersMP.PREDICT_NOISE,
    comfy.patcher_extension.WrappersMP.APPLY_MODEL,
)
_DUAL_LORA_CACHE_MAX = 8
_LOWVRAM_PATCH_CACHE_MAX = 4096
_BAKED_PATCHER_CACHE_MAX = 16

DEFAULT_SCHEDULE_JSON = json.dumps(
    {
        "strengths": [[0.0, 1.0], [1.0, 1.0]],
        "modes": [[0.0, "hook"], [1.0, "hook"]],
    }
)

_DUAL_LORA_CACHE = collections.OrderedDict()


def _norm_strength(s):
    val = float(s)
    return 0.0 if abs(val) < 1e-8 else round(val, 6)


def _clamp01(v):
    return max(0.0, min(1.0, float(v)))


def _parse_strength_points(raw_strengths):
    default_pts = [(0.0, 1.0), (1.0, 1.0)]
    if not isinstance(raw_strengths, list) or len(raw_strengths) == 0:
        return default_pts

    pts = []
    if isinstance(raw_strengths[0], (int, float)):
        n = len(raw_strengths)
        denom = max(1, n - 1)
        for i, y in enumerate(raw_strengths):
            x = (i / denom) if n > 1 else 0.0
            pts.append((_clamp01(x), _clamp01(y)))
    else:
        for item in raw_strengths:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    pts.append((_clamp01(item[0]), _clamp01(item[1])))
                except (TypeError, ValueError):
                    continue

    if not pts:
        return default_pts

    pts.sort(key=lambda p: p[0])
    dedup = []
    for x, y in pts:
        if dedup and math.isclose(dedup[-1][0], x, abs_tol=1e-7):
            dedup[-1] = (x, y)
        else:
            dedup.append((x, y))
    return dedup


def _normalize_mode_name(val):
    if isinstance(val, str) and val.strip().lower().startswith("b"):
        return "bake"
    return "hook"


def _parse_mode_points(raw_modes):
    default_modes = [(0.0, "hook"), (1.0, "hook")]
    if not isinstance(raw_modes, list) or len(raw_modes) == 0:
        return default_modes

    pts = []
    if isinstance(raw_modes[0], str):
        n = len(raw_modes)
        denom = max(1, n - 1)
        for i, m in enumerate(raw_modes):
            x = (i / denom) if n > 1 else 0.0
            pts.append((_clamp01(x), _normalize_mode_name(m)))
    else:
        for item in raw_modes:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    pts.append((_clamp01(item[0]), _normalize_mode_name(item[1])))
                except (TypeError, ValueError):
                    continue

    if not pts:
        return default_modes

    pts.sort(key=lambda p: p[0])
    dedup = []
    for x, m in pts:
        if dedup and math.isclose(dedup[-1][0], x, abs_tol=1e-7):
            dedup[-1] = (x, m)
        else:
            dedup.append((x, m))
    return dedup


def parse_schedule(schedule_str):
    """Parse schedule JSON into sorted (strength_pts, mode_pts)."""
    if not schedule_str or not isinstance(schedule_str, str):
        return [(0.0, 1.0), (1.0, 1.0)], [(0.0, "hook"), (1.0, "hook")]
    try:
        parsed = json.loads(schedule_str)
    except (json.JSONDecodeError, TypeError):
        return [(0.0, 1.0), (1.0, 1.0)], [(0.0, "hook"), (1.0, "hook")]

    if isinstance(parsed, dict):
        return (
            _parse_strength_points(parsed.get("strengths")),
            _parse_mode_points(parsed.get("modes")),
        )
    if isinstance(parsed, list):
        return _parse_strength_points(parsed), [(0.0, "hook"), (1.0, "hook")]
    return [(0.0, 1.0), (1.0, 1.0)], [(0.0, "hook"), (1.0, "hook")]


def eval_linear(pts, t):
    if len(pts) == 1:
        return pts[0][1]
    if t <= pts[0][0]:
        return pts[0][1]
    if t >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= t <= x1:
            dx = x1 - x0
            if dx <= 1e-9:
                return y1
            return y0 + ((t - x0) / dx) * (y1 - y0)
    return pts[-1][1]


def eval_nearest_mode(mode_pts, t):
    if not mode_pts:
        return "hook"
    best = min(mode_pts, key=lambda p: abs(p[0] - t))
    return best[1]


def evaluate_dual_schedule(schedule_str, num_steps, strength_scale, sigmas=None, diffusion_model=None, ui_steps=None):
    """Return list of (baked_s, hook_s) tuples of length num_steps."""
    if num_steps <= 0:
        return []

    strength_pts, mode_pts = parse_schedule(schedule_str)
    pdd = getattr(diffusion_model, "pdd_sigmas", None) if diffusion_model is not None else None
    use_pdd = (
        sigmas is not None
        and pdd is not None
        and len(pdd) >= 2
        and ui_steps == len(pdd) - 1
        and num_steps < ui_steps
    )
    if use_pdd:
        pdd_grid = [float(v) for v in pdd[:-1]]
        denom_ui = max(1, ui_steps - 1)
        t_vals = []
        for i in range(num_steps):
            s = float(sigmas[i])
            idx = min(range(len(pdd_grid)), key=lambda j: abs(pdd_grid[j] - s))
            t_vals.append(idx / denom_ui if ui_steps > 1 else 0.0)
    else:
        denom = max(1, num_steps - 1)
        t_vals = [(i / denom if num_steps > 1 else 0.0) for i in range(num_steps)]

    scale = float(strength_scale)
    plan = []
    for t in t_vals:
        s_eff = _norm_strength(eval_linear(strength_pts, t) * scale)
        if s_eff == 0.0:
            plan.append((0.0, 0.0))
        elif eval_nearest_mode(mode_pts, t) == "bake":
            plan.append((s_eff, 0.0))
        else:
            plan.append((0.0, s_eff))
    return plan


def _load_lora_sd(lora_path):
    """Load and cache a converted LoRA state dict keyed by (path, mtime)."""
    import os

    mtime = os.path.getmtime(lora_path)
    cache_key = (lora_path, mtime)
    cached = _DUAL_LORA_CACHE.get(cache_key)
    if cached is not None:
        _DUAL_LORA_CACHE.move_to_end(cache_key)
        return cached

    sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
    sd = comfy.lora_convert.convert_lora(sd)
    _DUAL_LORA_CACHE[cache_key] = sd
    while len(_DUAL_LORA_CACHE) > _DUAL_LORA_CACHE_MAX:
        _DUAL_LORA_CACHE.popitem(last=False)
    return sd


def extract_hook_groups(base_model, loaded):
    """Build [(module, [entry_dict, ...]), ...] for forward-hook execution from comfy.lora.load_lora output."""
    mod_to_entries = {}
    skipped = 0
    lora_cls = comfy.weight_adapter.lora.LoRAAdapter

    for k, val in loaded.items():
        if isinstance(k, tuple):
            param_key, offset = k[0], k[1]
        else:
            param_key, offset = k, None

        if not isinstance(param_key, str) or not param_key.endswith(".weight"):
            skipped += 1
            continue

        if offset is not None and (not isinstance(offset, (tuple, list)) or len(offset) != 3 or offset[0] not in (0, 1)):
            skipped += 1
            continue

        mod_path = param_key[: -len(".weight")]
        try:
            mod = comfy.utils.get_attr(base_model, mod_path)
        except Exception:
            skipped += 1
            continue

        if isinstance(val, lora_cls) or getattr(val, "name", None) == "lora":
            up, down, alpha, mid, dora_scale, reshape = val.weights
            if dora_scale is not None or reshape is not None:
                skipped += 1
                continue
            rank = int(down.shape[0])
            base_scale = (float(alpha) / float(rank)) if (alpha is not None and rank > 0) else 1.0
            entry = {
                "kind": "lora",
                "down": down.cpu().contiguous(),
                "up": up.cpu().contiguous(),
                "mid": mid.cpu().contiguous() if mid is not None else None,
                "base_scale": base_scale,
                "offset": tuple(offset) if offset is not None else None,
            }
            mod_to_entries.setdefault(mod, []).append(entry)
        elif isinstance(val, tuple) and len(val) == 2 and val[0] == "diff" and isinstance(val[1], tuple) and len(val[1]) >= 1:
            w_diff = val[1][0]
            if w_diff.ndim != 2 or not isinstance(mod, torch.nn.Linear):
                skipped += 1
                continue
            entry = {
                "kind": "diff",
                "weight": w_diff.cpu().contiguous(),
                "offset": tuple(offset) if offset is not None else None,
            }
            mod_to_entries.setdefault(mod, []).append(entry)
        else:
            skipped += 1

    if skipped > 0:
        logging.warning(
            "DualScheduledLora: %d LoRA key(s) are not forward-hook compatible (bias/norm/DoRA/LoHa/LoKr/resize) and will apply only in Bake mode.",
            skipped,
        )

    return list(mod_to_entries.items())


def _patch_lists_identical(a, b):
    """Compare two ModelPatcher.patches[key] lists by value/identity without triggering Tensor.__eq__."""
    if a is b:
        return True
    if not a and not b:
        return True
    if not a or not b or len(a) != len(b):
        return False
    for pa, pb in zip(a, b):
        if pa is pb:
            continue
        if len(pa) != len(pb):
            return False
        if not (pa[0] == pb[0] and pa[1] is pb[1] and pa[2] == pb[2] and pa[3] == pb[3] and pa[4] is pb[4]):
            return False
    return True


def _patch_list_cache_key(patch_list):
    """Build a hashable identity key for a ModelPatcher.patches[key] list."""
    if not patch_list:
        return ()
    return tuple(
        (
            float(p[0]),
            id(p[1]),
            float(p[2]),
            tuple(p[3]) if isinstance(p[3], list) else p[3],
            id(p[4]) if p[4] is not None else None,
        )
        for p in patch_list
    )


def _get_lowvram_patch_cache(base_model):
    """Return per-model LRU cache of LowVramPatch instances so host pins survive Bake swaps."""
    cache = getattr(base_model, "_dsl_lowvram_patch_cache", None)
    if cache is None:
        cache = collections.OrderedDict()
        base_model._dsl_lowvram_patch_cache = cache
    return cache


def _resolve_param_module(base_model, key):
    """Resolve (module, param_name) for a weight/bias state-dict key, or (None, None)."""
    parts = key.rsplit(".", 1)
    if len(parts) != 2 or parts[1] not in ("weight", "bias"):
        return None, None
    try:
        mod = comfy.utils.get_attr(base_model, parts[0])
    except Exception:
        return None, None
    return mod, parts[1]


def _seed_lowvram_patch_cache(cache, pin_state, key, patch_list, lvp):
    if lvp is None or not patch_list or pin_state is None:
        return
    ck = (id(pin_state), key, _patch_list_cache_key(patch_list))
    existing = cache.get(ck)
    if existing is not None:
        if bool(lvp.__dict__.get("_pins")) and not bool(existing.__dict__.get("_pins")):
            cache[ck] = lvp
        cache.move_to_end(ck)
        return
    cache[ck] = lvp
    while len(cache) > _LOWVRAM_PATCH_CACHE_MAX:
        cache.popitem(last=False)


def _get_or_create_lowvram_patch(cache, pin_state, key, patch_list):
    ck = (id(pin_state), key, _patch_list_cache_key(patch_list))
    cached = cache.get(ck)
    if cached is not None:
        cache.move_to_end(ck)
        cached.clear_prepared()
        cached._pin_state = pin_state
        return cached
    lvp = comfy.model_patcher.LowVramPatch(key, {key: list(patch_list)})
    lvp._pin_state = pin_state
    cache[ck] = lvp
    while len(cache) > _LOWVRAM_PATCH_CACHE_MAX:
        cache.popitem(last=False)
    return lvp


def _seed_existing_lowvram_patches(base_model, patcher, pin_state):
    """Seed the LowVramPatch cache from an already-loaded ModelPatcher before switching."""
    if patcher is None or pin_state is None:
        return
    cache = _get_lowvram_patch_cache(base_model)
    for key, patch_list in patcher.patches.items():
        mod, param_key = _resolve_param_module(base_model, key)
        if mod is not None and hasattr(mod, "_v"):
            lvp = getattr(mod, param_key + "_lowvram_function", None)
            _seed_lowvram_patch_cache(cache, pin_state, key, patch_list, lvp)


def _reattach_cached_lowvram_patches(base_model, target_mp):
    """After a dynamic load, swap newly created LowVramPatch objects for cached pinned ones."""
    dynamic_pins = getattr(base_model, "dynamic_pins", None)
    if not dynamic_pins:
        return
    pin_state = dynamic_pins.get(target_mp.load_device)
    if not pin_state or not pin_state.get("hostbufs_initialized"):
        return
    cache = _get_lowvram_patch_cache(base_model)
    for key, patch_list in target_mp.patches.items():
        mod, param_key = _resolve_param_module(base_model, key)
        if mod is None or not hasattr(mod, "_v"):
            continue
        cur_lvp = getattr(mod, param_key + "_lowvram_function", None)
        if cur_lvp is None:
            continue
        ck = (id(pin_state), key, _patch_list_cache_key(patch_list))
        cached_lvp = cache.get(ck)
        if cached_lvp is not None:
            cache.move_to_end(ck)
            cached_lvp.clear_prepared()
            cached_lvp._pin_state = pin_state
            setattr(mod, param_key + "_lowvram_function", cached_lvp)
        else:
            if (
                hasattr(cur_lvp, "patches")
                and isinstance(cur_lvp.patches, dict)
                and key in cur_lvp.patches
                and len(cur_lvp.patches) > 1
            ):
                cur_lvp.patches = {key: list(patch_list)}
            cache[ck] = cur_lvp
            while len(cache) > _LOWVRAM_PATCH_CACHE_MAX:
                cache.popitem(last=False)


def _restore_loaded_backups_for_model(base_model, extra_patchers=()):
    """Restore any force-loaded weight/buffer backups on every ModelPatcher targeting `base_model`."""
    seen = set()
    patchers = []
    for p in extra_patchers:
        if p is not None and id(p) not in seen and getattr(p, "model", None) is base_model:
            seen.add(id(p))
            patchers.append(p)
    for lm in getattr(comfy.model_management, "current_loaded_models", ()):
        p = getattr(lm, "model", None)
        if p is not None and id(p) not in seen and getattr(p, "model", None) is base_model:
            seen.add(id(p))
            patchers.append(p)
    for p in patchers:
        if hasattr(p, "restore_loaded_backups"):
            p.restore_loaded_backups()
        elif getattr(p, "backup", None) and hasattr(p, "unpatch_model"):
            p.unpatch_model(getattr(p, "offload_device", None), unpatch_weights=True)


def _find_loaded_patcher_for_model(base_model, fallback=None):
    """Return the ModelPatcher matching `base_model.current_weight_patches_uuid`, or None."""
    cur_uuid = getattr(base_model, "current_weight_patches_uuid", None)
    if cur_uuid is None:
        return None
    candidates = [getattr(base_model, "_dsl_last_patcher", None), fallback]
    for p in candidates:
        if p is not None and getattr(p, "model", None) is base_model and getattr(p, "patches_uuid", None) == cur_uuid:
            return p
    for lm in getattr(comfy.model_management, "current_loaded_models", ()):
        p = getattr(lm, "model", None)
        if p is not None and getattr(p, "model", None) is base_model and getattr(p, "patches_uuid", None) == cur_uuid:
            return p
    return None


def _compute_hook_span_flags(baked_plan, hook_plan):
    """Enable persistent hooks across contiguous equal-baked spans whenever any step in the span uses hooks."""
    n = len(baked_plan)
    flags = [False] * n
    i = 0
    while i < n:
        cur_baked = baked_plan[i]
        j = i
        has_hook = False
        while j < n and baked_plan[j] == cur_baked:
            if any(abs(h) >= 1e-8 for h in hook_plan[j]):
                has_hook = True
            j += 1
        if has_hook:
            for k in range(i, j):
                flags[k] = True
        i = j
    return flags


def _pause_malloc_graph():
    try:
        import comfy.model_prefetch

        return comfy.model_prefetch.pause_malloc_graph()
    except Exception:
        return contextlib.nullcontext()


def _cleanup_prefetch_queues():
    try:
        import comfy.model_prefetch

        comfy.model_prefetch.cleanup_prefetch_queues()
    except Exception:
        pass


def _conv_dim_for_module(mod, weight_tensor):
    if isinstance(mod, torch.nn.Conv1d):
        return 1
    if isinstance(mod, torch.nn.Conv2d):
        return 2
    if isinstance(mod, torch.nn.Conv3d):
        return 3
    if weight_tensor.ndim >= 3:
        return min(3, weight_tensor.ndim - 2)
    return 0


def _cast_tensor_for_input(t, inp):
    if t.dtype == inp.dtype and t.device == inp.device:
        return t
    return t.to(device=inp.device, dtype=inp.dtype)


def _get_scale_buf(scale_bufs, device, dtype):
    buf = scale_bufs.get(dtype)
    if buf is not None and buf.device == device:
        return buf
    any_buf = next(iter(scale_bufs.values()))
    return any_buf.to(device=device, dtype=dtype)


def _merge_single_delta(mod, output, delta, offset):
    d_typed = delta.to(output.dtype)
    if offset is not None and offset[0] == 0:
        is_conv = isinstance(mod, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d))
        feat_dim = 1 if (is_conv or d_typed.ndim in (4, 5)) else -1
        out = output.clone() if output.requires_grad else output
        out.narrow(feat_dim, offset[1], offset[2]).add_(d_typed)
        return out
    if not output.requires_grad and d_typed.shape == output.shape:
        output.add_(d_typed)
        return output
    return output + d_typed


def _apply_hook_entries_inplace(mod, inp, output, entries_gpu, spec_scale_bufs):
    out = output
    for entry in entries_gpu:
        scale_bufs = spec_scale_bufs[entry["spec_idx"]]
        kind = entry["kind"]
        offset = entry["offset"]

        if kind == "lora_linear":
            x = inp.narrow(-1, offset[1], offset[2]) if (offset is not None and offset[0] == 1) else inp
            d = entry["d"]
            u_t = entry["u_t"]
            if d.dtype != x.dtype or d.device != x.device:
                d = d.to(device=x.device, dtype=x.dtype)
            s_buf = _get_scale_buf(scale_bufs, x.device, x.dtype)
            hidden = F.linear(x, d)
            hidden.mul_(s_buf)
            hidden_2d = hidden.reshape(-1, hidden.shape[-1])
            if (
                not out.requires_grad
                and out.is_contiguous()
                and out.ndim >= 2
                and u_t.dtype == out.dtype
                and u_t.device == out.device
                and hidden_2d.dtype == out.dtype
                and hidden_2d.device == out.device
                and hidden_2d.shape[0] * out.shape[-1] == out.numel()
            ):
                out_2d = out.view(-1, out.shape[-1])
                if offset is not None and offset[0] == 0:
                    out_2d[:, offset[1] : offset[1] + offset[2]].addmm_(hidden_2d, u_t)
                else:
                    out_2d.addmm_(hidden_2d, u_t)
            else:
                if u_t.dtype != hidden_2d.dtype or u_t.device != hidden_2d.device:
                    u_t_use = u_t.to(device=hidden_2d.device, dtype=hidden_2d.dtype)
                else:
                    u_t_use = u_t
                delta = torch.mm(hidden_2d, u_t_use).reshape(*out.shape[:-1], u_t_use.shape[1])
                out = _merge_single_delta(mod, out, delta, offset)
            continue

        if kind == "diff":
            x = inp.narrow(-1, offset[1], offset[2]) if (offset is not None and offset[0] == 1) else inp
            w_t = _cast_tensor_for_input(entry["w_t"], x)
            s_buf = _get_scale_buf(scale_bufs, x.device, w_t.dtype)
            delta = torch.mm(x.reshape(-1, x.shape[-1]), w_t).reshape(*out.shape[:-1], w_t.shape[1]) * s_buf
            out = _merge_single_delta(mod, out, delta, offset)
            continue

        # General LoRA path (Conv1d/2d/3d or Tucker mid decomposition)
        conv_dim = _conv_dim_for_module(mod, entry["d"])
        feat_dim = 1 if conv_dim > 0 else -1
        x = inp.narrow(feat_dim, offset[1], offset[2]) if (offset is not None and offset[0] == 1) else inp
        d = _cast_tensor_for_input(entry["d"], x)
        u = _cast_tensor_for_input(entry["u"], x)
        m = entry["mid"]
        if m is not None:
            m = _cast_tensor_for_input(m, x)
        s_buf = _get_scale_buf(scale_bufs, x.device, x.dtype)

        if conv_dim > 0:
            conv_fn = (F.conv1d, F.conv2d, F.conv3d)[conv_dim - 1]
            if d.ndim == 2:
                ksize = getattr(mod, "kernel_size", (1,) * conv_dim)
                kprod = math.prod(ksize)
                if kprod > 1 and d.shape[1] % kprod == 0:
                    d = d.view(d.shape[0], d.shape[1] // kprod, *ksize)
                else:
                    d = d.view(*d.shape, *([1] * conv_dim))
            if u.ndim == 2:
                u = u.view(*u.shape, *([1] * conv_dim))
            kw = {}
            for attr in ("stride", "padding", "dilation", "groups"):
                if hasattr(mod, attr):
                    kw[attr] = getattr(mod, attr)
            hidden = conv_fn(x, d, **kw)
            hidden.mul_(s_buf)
            if m is not None:
                if m.ndim == 2:
                    m = m.view(*m.shape, *([1] * conv_dim))
                hidden = conv_fn(hidden, m)
            delta = conv_fn(hidden, u)
        else:
            hidden = F.linear(x, d)
            hidden.mul_(s_buf)
            if m is not None:
                hidden = F.linear(hidden, m)
            delta = F.linear(hidden, u)

        out = _merge_single_delta(mod, out, delta, offset)

    return out


def _conds_have_vision_tokens(conds):
    if not conds:
        return False
    for cond_list in conds.values():
        for c in cond_list:
            tags = c.get("minimax_token_tags")
            if tags is not None and bool((tags == 0).any()):
                return True
            mc = c.get("model_conds")
            if isinstance(mc, dict):
                payload = mc.get("minimax_payload")
                val = getattr(payload, "cond", payload)
                if isinstance(val, dict):
                    ptags = val.get("text_token_tags")
                    if ptags is not None and bool((ptags == 0).any()):
                        return True
    return False


def _resolve_sigma_step_pos(sigma_val, sigmas):
    s_list = [float(sigmas[i]) for i in range(int(sigmas.shape[0]))]
    n_steps = len(s_list) - 1
    best_i = min(range(n_steps), key=lambda i: abs(s_list[i] - sigma_val))
    if abs(s_list[best_i] - sigma_val) <= 1e-4:
        return best_i
    for k in range(n_steps):
        if s_list[k] >= sigma_val > s_list[k + 1]:
            return k
    return best_i


def _build_plan_segments(baked_plan, hook_plan):
    segments = []
    start = 0
    cur = (baked_plan[0], hook_plan[0])
    for i in range(1, len(baked_plan)):
        nxt = (baked_plan[i], hook_plan[i])
        if nxt != cur:
            segments.append((start, i, cur[0], cur[1]))
            start = i
            cur = nxt
    segments.append((start, len(baked_plan), cur[0], cur[1]))
    return segments


def _zeros_like_noise(noise):
    if getattr(noise, "is_nested", False):
        import comfy.nested_tensor

        return comfy.nested_tensor.NestedTensor([torch.zeros_like(t) for t in noise.unbind()])
    return torch.zeros_like(noise)


@dataclasses.dataclass(frozen=True)
class _DualLoraSpec:
    lora_name: str
    loaded: dict
    hook_groups: list
    schedule_str: str
    strength_scale: float
    ui_steps: int
    skip_with_vision: bool
    preserve_sampler_state: bool


class _DualScheduledLoraCoordinator:
    """Coordinates one or more DualScheduledLora nodes on top of whatever other LoRAs exist at sample time."""

    def __init__(self, diffusion_model, specs):
        self.diffusion_model = diffusion_model
        self.specs = list(specs)
        self.preserve_sampler_state = all(s.preserve_sampler_state for s in self.specs)

        mod_entries = {}
        for spec_idx, spec in enumerate(self.specs):
            for mod, entries in spec.hook_groups:
                mod_entries.setdefault(mod, []).extend((spec_idx, e) for e in entries)
        self.combined_hook_groups = list(mod_entries.items())

        self._baked_cache = collections.OrderedDict()
        self._gpu_cache = {}
        self._spec_scale_bufs = []
        self._run_state = None
        self._active_mp = None
        self._step_hook_tuple = None
        self._forced_hook_tuple = None
        self._step_use_hooks = False
        self._forced_use_hooks = None
        self._hooks_attached = False
        self._hook_handles = []
        self._saved_force_flags = []
        self._hook_device_dtype = None

    def get_or_build_patcher(self, baked_tuple, guider_mp):
        if all(abs(b) < 1e-8 for b in baked_tuple):
            return guider_mp
        cache_key = (getattr(guider_mp, "patches_uuid", None), baked_tuple)
        cached = self._baked_cache.get(cache_key)
        if cached is not None:
            self._baked_cache.move_to_end(cache_key)
            return cached

        mp = guider_mp.clone()
        for wt in _WRAPPER_TYPES:
            mp.remove_wrappers_with_key(wt, WRAPPER_KEY)
        for spec, b in zip(self.specs, baked_tuple):
            if abs(b) >= 1e-8:
                patched_keys = mp.add_patches(spec.loaded, b)
                if not patched_keys:
                    logging.warning("DualScheduledLora: 0 patches applied for %s at strength=%s", spec.lora_name, b)
        self._baked_cache[cache_key] = mp
        while len(self._baked_cache) > _BAKED_PATCHER_CACHE_MAX:
            self._baked_cache.popitem(last=False)
        return mp

    def _try_surgical_switch_dynamic(self, prev_mp, target_mp, guider=None):
        is_dynamic_fn = getattr(target_mp, "is_dynamic", None)
        if not (callable(is_dynamic_fn) and is_dynamic_fn()) or prev_mp is None:
            return False

        base_model = target_mp.model
        prev_uuid = getattr(prev_mp, "patches_uuid", None)
        if prev_uuid is None or getattr(base_model, "current_weight_patches_uuid", None) != prev_uuid:
            return False
        if getattr(base_model, "device", None) != target_mp.load_device:
            return False
        dynamic_pins = getattr(base_model, "dynamic_pins", None)
        pin_state = dynamic_pins.get(target_mp.load_device) if dynamic_pins else None
        if not pin_state or not pin_state.get("hostbufs_initialized") or not pin_state.get("active"):
            return False
        if prev_mp.object_patches != target_mp.object_patches or prev_mp.weight_wrapper_patches != target_mp.weight_wrapper_patches:
            return False

        changed_keys = [
            k
            for k in (set(prev_mp.patches.keys()) | set(target_mp.patches.keys()))
            if not _patch_lists_identical(prev_mp.patches.get(k), target_mp.patches.get(k))
        ]
        if not changed_keys:
            base_model.current_weight_patches_uuid = target_mp.patches_uuid
            base_model._dsl_last_patcher = target_mp
            if guider is not None and hasattr(base_model, "current_patcher"):
                base_model.current_patcher = guider.model_patcher
            self._active_mp = target_mp
            return True

        resolved = []
        for k in changed_keys:
            mod, param_key = _resolve_param_module(base_model, k)
            if mod is None:
                return False
            if hasattr(mod, "_v") and k in target_mp.patches:
                weight, _, _ = comfy.model_patcher.get_key_weight(base_model, k)
                if weight is None or comfy.lora.calculate_shape(target_mp.patches[k], weight, k) != weight.shape:
                    return False
            resolved.append((k, mod, param_key))

        _cleanup_prefetch_queues()
        cache = _get_lowvram_patch_cache(base_model)
        for k, mod, param_key in resolved:
            if hasattr(mod, "_v"):
                old_patches = prev_mp.patches.get(k)
                old_lvp = getattr(mod, param_key + "_lowvram_function", None)
                _seed_lowvram_patch_cache(cache, pin_state, k, old_patches, old_lvp)

                mod._v_signature = None
                if hasattr(mod, "_v_relayout"):
                    mod._v_relayout = False
                grp = getattr(mod, "_combined_linear", None)
                if grp is not None:
                    grp._v_weight = None
                    for peer in getattr(grp, "linears", ()):
                        peer._v_signature = None
                        if hasattr(peer, "_v_relayout"):
                            peer._v_relayout = False

                new_patches = target_mp.patches.get(k)
                if new_patches:
                    setattr(
                        mod,
                        param_key + "_lowvram_function",
                        _get_or_create_lowvram_patch(cache, pin_state, k, new_patches),
                    )
                else:
                    setattr(mod, param_key + "_lowvram_function", None)
            else:
                if k in target_mp.backup:
                    bk = target_mp.backup.pop(k)
                    old_w, _, _ = comfy.model_patcher.get_key_weight(base_model, k)
                    if old_w is not None:
                        base_model.model_loaded_weight_memory = max(
                            0, base_model.model_loaded_weight_memory - old_w.numel() * old_w.element_size()
                        )
                    comfy.utils.set_attr_param(base_model, k, bk.weight)
                target_mp.patch_weight_to_device(k, device_to=target_mp.load_device, force_cast=True)
                new_w, _, _ = comfy.model_patcher.get_key_weight(base_model, k)
                if new_w is not None:
                    base_model.model_loaded_weight_memory += new_w.numel() * new_w.element_size()

        base_model.current_weight_patches_uuid = target_mp.patches_uuid
        base_model._dsl_last_patcher = target_mp
        if guider is not None and hasattr(base_model, "current_patcher"):
            base_model.current_patcher = guider.model_patcher
        self._active_mp = target_mp
        return True

    def _try_surgical_switch_static(self, prev_mp, target_mp, guider=None):
        is_dynamic_fn = getattr(target_mp, "is_dynamic", None)
        if (callable(is_dynamic_fn) and is_dynamic_fn()) or prev_mp is None:
            return False

        base_model = target_mp.model
        prev_uuid = getattr(prev_mp, "patches_uuid", None)
        if prev_uuid is None or getattr(base_model, "current_weight_patches_uuid", None) != prev_uuid:
            return False
        if getattr(base_model, "device", None) != target_mp.load_device:
            return False
        if getattr(base_model, "model_lowvram", False) or getattr(base_model, "model_loaded_weight_memory", 0) <= 0:
            return False
        if prev_mp.backup is not target_mp.backup:
            return False
        if prev_mp.object_patches != target_mp.object_patches or prev_mp.weight_wrapper_patches != target_mp.weight_wrapper_patches:
            return False

        changed_keys = [
            k
            for k in (set(prev_mp.patches.keys()) | set(target_mp.patches.keys()))
            if not _patch_lists_identical(prev_mp.patches.get(k), target_mp.patches.get(k))
        ]
        if not changed_keys:
            base_model.current_weight_patches_uuid = target_mp.patches_uuid
            base_model._dsl_last_patcher = target_mp
            if guider is not None and hasattr(base_model, "current_patcher"):
                base_model.current_patcher = guider.model_patcher
            self._active_mp = target_mp
            return True

        for k in changed_keys:
            try:
                weight, _, _ = comfy.model_patcher.get_key_weight(base_model, k)
            except Exception:
                return False
            if weight is None:
                return False
            if k in target_mp.patches and comfy.lora.calculate_shape(target_mp.patches[k], weight, k) != weight.shape:
                return False

        _cleanup_prefetch_queues()
        for k in changed_keys:
            if k in target_mp.backup:
                bk = target_mp.backup.pop(k)
                if bk.inplace_update:
                    comfy.utils.copy_to_param(base_model, k, bk.weight)
                else:
                    comfy.utils.set_attr_param(base_model, k, bk.weight)
            if k in target_mp.patches:
                target_mp.patch_weight_to_device(k, device_to=target_mp.load_device)
            else:
                w, _, _ = comfy.model_patcher.get_key_weight(base_model, k)
                if w is not None and w.device != target_mp.load_device:
                    comfy.utils.set_attr_param(base_model, k, w.to(device=target_mp.load_device))

        base_model.current_weight_patches_uuid = target_mp.patches_uuid
        base_model._dsl_last_patcher = target_mp
        if guider is not None and hasattr(base_model, "current_patcher"):
            base_model.current_patcher = guider.model_patcher
        self._active_mp = target_mp
        return True

    def switch_baked(self, baked_tuple, guider):
        guider_mp = guider.model_patcher
        target_mp = self.get_or_build_patcher(baked_tuple, guider_mp)
        base_model = target_mp.model
        if getattr(base_model, "current_weight_patches_uuid", None) == target_mp.patches_uuid:
            base_model._dsl_last_patcher = target_mp
            self._active_mp = target_mp
            return

        if self._hooks_attached:
            self._detach_hooks(cleanup_graphs=False)

        prev_mp = _find_loaded_patcher_for_model(base_model, fallback=self._active_mp or guider_mp)
        if self._try_surgical_switch_dynamic(prev_mp, target_mp, guider=guider):
            return
        if self._try_surgical_switch_static(prev_mp, target_mp, guider=guider):
            return

        preserved_sigs = {}
        is_dynamic_fn = getattr(target_mp, "is_dynamic", None)
        is_dyn = callable(is_dynamic_fn) and is_dynamic_fn()
        if is_dyn and prev_mp is not None:
            dynamic_pins = getattr(base_model, "dynamic_pins", None)
            pin_state = dynamic_pins.get(target_mp.load_device) if dynamic_pins else None
            _seed_existing_lowvram_patches(base_model, prev_mp, pin_state)

            unchanged_modules = set()
            for name, m in base_model.named_modules():
                w_key = f"{name}.weight" if name else "weight"
                b_key = f"{name}.bias" if name else "bias"
                if (
                    _patch_lists_identical(prev_mp.patches.get(w_key), target_mp.patches.get(w_key))
                    and _patch_lists_identical(prev_mp.patches.get(b_key), target_mp.patches.get(b_key))
                ):
                    unchanged_modules.add(m)
            for m in unchanged_modules:
                sig = getattr(m, "_v_signature", None)
                if sig is not None and hasattr(m, "_v"):
                    grp = getattr(m, "_combined_linear", None)
                    if grp is not None and any(lm not in unchanged_modules for lm in getattr(grp, "linears", ())):
                        continue
                    preserved_sigs[m] = (m._v, sig)

        _cleanup_prefetch_queues()
        _restore_loaded_backups_for_model(base_model, extra_patchers=(self._active_mp, prev_mp, guider_mp))

        extra_models = list(getattr(guider, "loaded_models", None) or [])
        comfy.model_management.load_models_gpu([target_mp] + extra_models)

        for m, (old_v, sig) in preserved_sigs.items():
            if getattr(m, "_v", None) == old_v and getattr(m, "_v_signature", None) is None:
                m._v_signature = sig

        if is_dyn:
            _reattach_cached_lowvram_patches(base_model, target_mp)

        base_model._dsl_last_patcher = target_mp
        if guider is not None and hasattr(base_model, "current_patcher"):
            base_model.current_patcher = guider.model_patcher
        self._active_mp = target_mp

    def _alloc_scale_bufs(self, device, dtype):
        bufs = []
        for _ in self.specs:
            d = {dtype: torch.zeros((), device=device, dtype=dtype)}
            if dtype != torch.float32:
                d[torch.float32] = torch.zeros((), device=device, dtype=torch.float32)
            bufs.append(d)
        return bufs

    def _get_gpu_entries(self, device, dtype):
        key = (device, dtype)
        cached = self._gpu_cache.get(key)
        if cached is not None:
            if len(self._spec_scale_bufs) != len(self.specs) or any(
                b.device != device for sdict in self._spec_scale_bufs for b in sdict.values()
            ):
                with _pause_malloc_graph():
                    self._spec_scale_bufs = self._alloc_scale_bufs(device, dtype)
            return cached

        with _pause_malloc_graph():
            self._spec_scale_bufs = self._alloc_scale_bufs(device, dtype)
            gpu_groups = []
            for mod, spec_entries in self.combined_hook_groups:
                gpu_entries = []
                for spec_idx, entry in spec_entries:
                    if entry["kind"] == "diff":
                        gpu_entries.append(
                            {
                                "spec_idx": spec_idx,
                                "kind": "diff",
                                "w_t": entry["weight"].to(device=device, dtype=dtype).t().contiguous(),
                                "offset": entry["offset"],
                            }
                        )
                    else:
                        is_conv = _conv_dim_for_module(mod, entry["down"]) > 0
                        d_scaled = (entry["down"].float() * entry["base_scale"]).to(device=device, dtype=dtype).contiguous()
                        if not is_conv and entry["mid"] is None:
                            u_t = entry["up"].to(device=device, dtype=dtype).t().contiguous()
                            gpu_entries.append(
                                {
                                    "spec_idx": spec_idx,
                                    "kind": "lora_linear",
                                    "d": d_scaled,
                                    "u_t": u_t,
                                    "offset": entry["offset"],
                                }
                            )
                        else:
                            gpu_entries.append(
                                {
                                    "spec_idx": spec_idx,
                                    "kind": "lora_general",
                                    "d": d_scaled,
                                    "u": entry["up"].to(device=device, dtype=dtype).contiguous(),
                                    "mid": entry["mid"].to(device=device, dtype=dtype).contiguous() if entry["mid"] is not None else None,
                                    "offset": entry["offset"],
                                }
                            )
                gpu_groups.append((mod, gpu_entries))
        self._gpu_cache[key] = gpu_groups
        return gpu_groups

    def _attach_hooks(self, device, dtype):
        if self._hooks_attached and self._hook_device_dtype == (device, dtype):
            return
        if self._hooks_attached:
            self._detach_hooks(cleanup_graphs=True)

        gpu_groups = self._get_gpu_entries(device, dtype)
        spec_scale_bufs = self._spec_scale_bufs
        dropped_combined = False
        for mod, entries_gpu in gpu_groups:
            def _hook(_mod, inputs, output, _entries=entries_gpu, _sbufs=spec_scale_bufs):
                return _apply_hook_entries_inplace(_mod, inputs[0], output, _entries, _sbufs)

            had_attr = "comfy_force_forward" in mod.__dict__
            prev_val = getattr(mod, "comfy_force_forward", False)
            self._saved_force_flags.append((mod, had_attr, prev_val))
            mod.comfy_force_forward = True
            grp = getattr(mod, "_combined_linear", None)
            if grp is not None and getattr(grp, "_v_weight", None) is not None:
                grp._v_weight = None
                for peer in getattr(grp, "linears", ()):
                    peer._v_signature = None
                    if hasattr(peer, "_v_relayout"):
                        peer._v_relayout = False
                dropped_combined = True
            self._hook_handles.append(mod.register_forward_hook(_hook))

        if dropped_combined:
            _cleanup_prefetch_queues()

        self._hooks_attached = True
        self._hook_device_dtype = (device, dtype)

    def _detach_hooks(self, cleanup_graphs=True):
        if not self._hooks_attached:
            return
        if cleanup_graphs:
            _cleanup_prefetch_queues()
        for h in self._hook_handles:
            h.remove()
        for mod, had_attr, prev_val in self._saved_force_flags:
            if had_attr:
                mod.comfy_force_forward = prev_val
            else:
                mod.__dict__.pop("comfy_force_forward", None)
        self._hook_handles = []
        self._saved_force_flags = []
        self._hooks_attached = False
        self._hook_device_dtype = None

    def _update_scale_bufs(self, hook_tuple):
        for s_hook, buf_dict in zip(hook_tuple, self._spec_scale_bufs):
            val = float(s_hook)
            for buf in buf_dict.values():
                buf.fill_(val)

    def _clear_run_state(self, guider=None):
        self._detach_hooks(cleanup_graphs=True)
        self._run_state = None
        self._active_mp = None
        self._step_hook_tuple = None
        self._forced_hook_tuple = None
        self._step_use_hooks = False
        self._forced_use_hooks = None
        self._gpu_cache.clear()
        self._spec_scale_bufs.clear()

    def wrap_prepare_sampling(self, executor, model, noise_shape, conds, model_options=None, force_full_load=False, force_offload=False):
        has_vision = _conds_have_vision_tokens(conds)
        baked_0 = []
        for spec in self.specs:
            if spec.skip_with_vision and has_vision:
                baked_0.append(0.0)
            else:
                plan0 = evaluate_dual_schedule(spec.schedule_str, max(1, spec.ui_steps), spec.strength_scale)
                baked_0.append(plan0[0][0] if plan0 else 0.0)
        baked_0 = tuple(baked_0)

        target_mp = self.get_or_build_patcher(baked_0, model)
        base_model = target_mp.model
        is_dynamic_fn = getattr(target_mp, "is_dynamic", None)
        is_dyn = callable(is_dynamic_fn) and is_dynamic_fn()
        if is_dyn:
            dynamic_pins = getattr(base_model, "dynamic_pins", None)
            pin_state = dynamic_pins.get(target_mp.load_device) if dynamic_pins else None
            prev_mp = _find_loaded_patcher_for_model(base_model, fallback=model)
            _seed_existing_lowvram_patches(base_model, prev_mp, pin_state)
            if prev_mp is not None and getattr(base_model, "current_weight_patches_uuid", None) != target_mp.patches_uuid:
                self._try_surgical_switch_dynamic(prev_mp, target_mp, guider=None)

        result = executor(target_mp, noise_shape, conds, model_options=model_options, force_full_load=force_full_load, force_offload=force_offload)
        if is_dyn:
            _reattach_cached_lowvram_patches(base_model, target_mp)
        base_model._dsl_last_patcher = target_mp
        return result

    def _evaluate_plans(self, sigmas, n_steps, conds):
        has_vision = _conds_have_vision_tokens(conds)
        per_spec = []
        for spec in self.specs:
            if spec.skip_with_vision and has_vision:
                per_spec.append([(0.0, 0.0)] * n_steps)
            else:
                per_spec.append(
                    evaluate_dual_schedule(
                        spec.schedule_str,
                        n_steps,
                        spec.strength_scale,
                        sigmas=sigmas,
                        diffusion_model=self.diffusion_model,
                        ui_steps=spec.ui_steps,
                    )
                )
        baked_plan = [tuple(per_spec[j][step][0] for j in range(len(self.specs))) for step in range(n_steps)]
        hook_plan = [tuple(per_spec[j][step][1] for j in range(len(self.specs))) for step in range(n_steps)]
        return baked_plan, hook_plan

    def wrap_sampler_sample(self, executor, guider, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        n_steps = int(sigmas.shape[0]) - 1
        if n_steps <= 0:
            return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)

        baked_plan, hook_plan = self._evaluate_plans(sigmas, n_steps, getattr(guider, "conds", None))
        use_hooks_plan = _compute_hook_span_flags(baked_plan, hook_plan)
        segments = _build_plan_segments(baked_plan, hook_plan)

        if self.preserve_sampler_state or len(segments) == 1:
            try:
                self.switch_baked(baked_plan[0], guider)
                if len(segments) == 1:
                    self._forced_hook_tuple = hook_plan[0]
                    self._forced_use_hooks = use_hooks_plan[0]
                self._run_state = {
                    "sigmas": sigmas,
                    "baked_plan": baked_plan,
                    "hook_plan": hook_plan,
                    "use_hooks": use_hooks_plan,
                    "guider": guider,
                }
                return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
            finally:
                self._clear_run_state(guider)

        try:
            samples = None
            for seg_idx, (a, b, baked_tuple, hook_tuple) in enumerate(segments):
                self.switch_baked(baked_tuple, guider)
                self._forced_hook_tuple = hook_tuple
                self._forced_use_hooks = use_hooks_plan[a]
                seg_sigmas = sigmas[a : b + 1]
                seg_extra_args = dict(extra_args)
                if callback is not None:
                    def _seg_cb(step, x0, x, _seg_total, _cb=callback, _offset=a, _total=n_steps):
                        return _cb(step + _offset, x0, x, _total)
                    seg_callback = _seg_cb
                else:
                    seg_callback = None
                seg_noise = noise if seg_idx == 0 else _zeros_like_noise(noise)
                seg_latent = latent_image if seg_idx == 0 else samples
                samples = executor(guider, seg_sigmas, seg_extra_args, seg_callback, seg_noise, seg_latent, denoise_mask, disable_pbar)
            return samples
        finally:
            self._clear_run_state(guider)

    def wrap_predict_noise(self, executor, x, timestep, model_options={}, seed=None):
        if self._run_state is not None:
            sigma_val = float(timestep.flatten()[0])
            k = _resolve_sigma_step_pos(sigma_val, self._run_state["sigmas"])
            baked_tuple = self._run_state["baked_plan"][k]
            hook_tuple = self._run_state["hook_plan"][k]
            want_hooks = self._run_state["use_hooks"][k]
            self.switch_baked(baked_tuple, self._run_state["guider"])
            prev_h = self._step_hook_tuple
            prev_flag = self._step_use_hooks
            self._step_hook_tuple = hook_tuple
            self._step_use_hooks = want_hooks
            try:
                return executor(x, timestep, model_options, seed)
            finally:
                self._step_hook_tuple = prev_h
                self._step_use_hooks = prev_flag
        return executor(x, timestep, model_options, seed)

    def wrap_apply_model(self, executor, x, *args, **kwargs):
        if self._forced_use_hooks is not None:
            want_hooks = self._forced_use_hooks
            hook_tuple = self._forced_hook_tuple or tuple(0.0 for _ in self.specs)
        else:
            want_hooks = self._step_use_hooks
            hook_tuple = self._step_hook_tuple or tuple(0.0 for _ in self.specs)

        if not want_hooks or not self.combined_hook_groups:
            if self._hooks_attached:
                self._detach_hooks(cleanup_graphs=True)
            return executor(x, *args, **kwargs)

        target = getattr(executor, "__self__", None)
        compute_dtype = target.get_dtype_inference() if callable(getattr(target, "get_dtype_inference", None)) else None
        if compute_dtype is None:
            compute_dtype = x.dtype

        self._attach_hooks(x.device, compute_dtype)
        self._update_scale_bufs(hook_tuple)
        return executor(x, *args, **kwargs)


class DualScheduledLora(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="DualScheduledLora",
            display_name="Dual Scheduled LoRA",
            category="loaders/lora",
            description=(
                "Schedules a diffusion LoRA per denoising step with interactive per-step Hook (BF16 runtime hook) vs "
                "Bake (native ModelPatcher) mode toggles inside a single sampler."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("lora_name", options=folder_paths.get_filename_list("loras")),
                io.Int.Input(
                    "steps",
                    default=6,
                    min=1,
                    max=200,
                    step=1,
                    tooltip="Number of steps shown in the interactive schedule editor (runtime adapts automatically if actual sampler steps differ).",
                ),
                io.Float.Input(
                    "strength_scale",
                    default=1.0,
                    min=-5.0,
                    max=5.0,
                    step=0.05,
                    round=False,
                    tooltip="Maximum LoRA strength represented by the top of the chart (curve Y in [0, 1] is multiplied by this scale; negative values invert the LoRA).",
                ),
                io.String.Input(
                    "schedule_json",
                    default=DEFAULT_SCHEDULE_JSON,
                    multiline=False,
                    tooltip="JSON schedule managed by the interactive editor (strengths curve + per-step hook/bake modes).",
                ),
                io.Boolean.Input(
                    "preserve_sampler_state",
                    default=True,
                    tooltip="True: single continuous sampler run preserving multi-step velocity/history (dpmpp_2m, uni_pc, res_multistep, etc.) across LoRA changes. False: splits sigmas into separate sampler passes at each strength/mode boundary, resetting sampler state like chaining multiple samplers.",
                ),
                io.Boolean.Input(
                    "skip_with_vision",
                    default=False,
                    tooltip="Optional (MiniMax-H3): skip LoRA automatically when image/vision conditioning tokens (tag==0) are present.",
                ),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(
        cls,
        model,
        lora_name,
        steps,
        strength_scale,
        schedule_json,
        preserve_sampler_state,
        skip_with_vision,
    ) -> io.NodeOutput:
        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora_sd = _load_lora_sd(lora_path)
        key_map = comfy.lora.model_lora_keys_unet(model.model, {})
        loaded = comfy.lora.load_lora(lora_sd, key_map)
        if not loaded:
            raise ValueError(f"No matching LoRA keys found in {lora_path}")

        hook_groups = extract_hook_groups(model.model, loaded)
        spec = _DualLoraSpec(
            lora_name=lora_name,
            loaded=loaded,
            hook_groups=hook_groups,
            schedule_str=schedule_json,
            strength_scale=float(strength_scale),
            ui_steps=max(1, int(steps)),
            skip_with_vision=bool(skip_with_vision),
            preserve_sampler_state=bool(preserve_sampler_state),
        )

        out_model = model.clone()
        prev_specs = list(model.get_attachment(SPECS_ATTACHMENT_KEY) or ())
        specs = prev_specs + [spec]
        out_model.set_attachments(SPECS_ATTACHMENT_KEY, specs)

        for wt in _WRAPPER_TYPES:
            out_model.remove_wrappers_with_key(wt, WRAPPER_KEY)

        diffusion_model = out_model.get_model_object("diffusion_model")
        coordinator = _DualScheduledLoraCoordinator(diffusion_model=diffusion_model, specs=specs)
        out_model.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.PREPARE_SAMPLING,
            WRAPPER_KEY,
            coordinator.wrap_prepare_sampling,
        )
        out_model.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE,
            WRAPPER_KEY,
            coordinator.wrap_sampler_sample,
        )
        out_model.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.PREDICT_NOISE,
            WRAPPER_KEY,
            coordinator.wrap_predict_noise,
        )
        out_model.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.APPLY_MODEL,
            WRAPPER_KEY,
            coordinator.wrap_apply_model,
        )
        return io.NodeOutput(out_model)
