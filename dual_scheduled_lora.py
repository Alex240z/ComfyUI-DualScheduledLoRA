import contextlib
import json
import logging
import math

import torch
import torch.nn.functional as F

import comfy.lora
import comfy.lora_convert
import comfy.model_management
import comfy.utils
import comfy.weight_adapter.lora
import folder_paths
from comfy_api.latest import io

DEFAULT_SCHEDULE_JSON = json.dumps(
    {
        "strengths": [[0.0, 1.0], [1.0, 1.0]],
        "modes": [[0.0, "hook"], [1.0, "hook"]],
    }
)

_DUAL_LORA_CACHE = {}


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
        return cached

    sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
    sd = comfy.lora_convert.convert_lora(sd)
    _DUAL_LORA_CACHE.clear()
    _DUAL_LORA_CACHE[cache_key] = sd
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


def _collect_touched_modules(base_model, loaded):
    """Collect modules (and CombinedLinear peers) whose weights or biases are patched by `loaded`."""
    touched = set()
    for k in loaded:
        param_key = k[0] if isinstance(k, tuple) else k
        if not isinstance(param_key, str):
            continue
        if param_key.endswith(".weight"):
            mod_path = param_key[: -len(".weight")]
        elif param_key.endswith(".bias"):
            mod_path = param_key[: -len(".bias")]
        else:
            continue
        try:
            mod = comfy.utils.get_attr(base_model, mod_path)
        except Exception:
            continue
        touched.add(mod)
        group = getattr(mod, "_combined_linear", None)
        if group is not None:
            for peer in getattr(group, "linears", ()):
                touched.add(peer)
    return touched


def _compute_hook_span_flags(plan):
    """Enable persistent hooks across contiguous baked==0 spans whenever any step in the span uses hooks."""
    n = len(plan)
    flags = [False] * n
    i = 0
    while i < n:
        if abs(plan[i][0]) >= 1e-8:
            i += 1
            continue
        j = i
        has_hook = False
        while j < n and abs(plan[j][0]) < 1e-8:
            if abs(plan[j][1]) >= 1e-8:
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


def _apply_hook_entries_inplace(mod, inp, output, entries_gpu, scale_bufs):
    out = output
    for entry in entries_gpu:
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


def _build_plan_segments(plan):
    segments = []
    start = 0
    cur = plan[0]
    for i in range(1, len(plan)):
        if plan[i] != cur:
            segments.append((start, i, cur[0], cur[1]))
            start = i
            cur = plan[i]
    segments.append((start, len(plan), cur[0], cur[1]))
    return segments


def _zeros_like_noise(noise):
    if getattr(noise, "is_nested", False):
        import comfy.nested_tensor

        return comfy.nested_tensor.NestedTensor([torch.zeros_like(t) for t in noise.unbind()])
    return torch.zeros_like(noise)


class _DualScheduledLoraController:
    """Hybrid per-step controller combining native baked ModelPatcher swaps and persistent CUDA-Graph-safe hooks."""

    def __init__(
        self,
        diffusion_model,
        base_mp,
        loaded,
        patchers_by_baked,
        hook_groups,
        touched_modules,
        schedule_str,
        strength_scale,
        ui_steps,
        skip_with_vision,
        preserve_sampler_state,
    ):
        self.diffusion_model = diffusion_model
        self.base_mp = base_mp
        self.loaded = loaded
        self.patchers_by_baked = patchers_by_baked
        self.hook_groups = hook_groups
        self.touched_modules = touched_modules
        self.schedule_str = schedule_str
        self.strength_scale = float(strength_scale)
        self.ui_steps = int(ui_steps)
        self.skip_with_vision = bool(skip_with_vision)
        self.preserve_sampler_state = bool(preserve_sampler_state)
        self._gpu_cache = {}
        self._scale_bufs = {}
        self._run_state = None
        self._active_mp = None
        self._step_hook_strength = None
        self._forced_hook_strength = None
        self._step_use_hooks = False
        self._forced_use_hooks = None
        self._hooks_attached = False
        self._hook_handles = []
        self._saved_force_flags = []
        self._hook_device_dtype = None

    def get_or_build_patcher(self, baked_s):
        if baked_s in self.patchers_by_baked:
            return self.patchers_by_baked[baked_s]
        mp = self.base_mp.clone()
        if abs(baked_s) >= 1e-8:
            mp.add_patches(self.loaded, baked_s)
        self.patchers_by_baked[baked_s] = mp
        return mp

    def switch_baked(self, baked_s, guider):
        target_mp = self.get_or_build_patcher(baked_s)
        if getattr(target_mp.model, "current_weight_patches_uuid", None) == target_mp.patches_uuid:
            self._active_mp = target_mp
            return

        if self._hooks_attached:
            self._detach_hooks(cleanup_graphs=False)

        preserved_sigs = {}
        is_dynamic_fn = getattr(target_mp, "is_dynamic", None)
        if callable(is_dynamic_fn) and is_dynamic_fn() and getattr(target_mp.model, "current_weight_patches_uuid", None) is not None:
            for m in target_mp.model.modules():
                if m in self.touched_modules:
                    continue
                sig = getattr(m, "_v_signature", None)
                if sig is not None and hasattr(m, "_v"):
                    grp = getattr(m, "_combined_linear", None)
                    if grp is not None and any(lm in self.touched_modules for lm in getattr(grp, "linears", ())):
                        continue
                    preserved_sigs[m] = (m._v, sig)

        _cleanup_prefetch_queues()
        prev_mp = self._active_mp if self._active_mp is not None else (getattr(guider, "model_patcher", None) if guider is not None else None)
        if prev_mp is not None and prev_mp is not target_mp and hasattr(prev_mp, "restore_loaded_backups"):
            prev_mp.restore_loaded_backups()

        extra_models = list(getattr(guider, "loaded_models", None) or [])
        comfy.model_management.load_models_gpu([target_mp] + extra_models)

        for m, (old_v, sig) in preserved_sigs.items():
            if getattr(m, "_v", None) == old_v and getattr(m, "_v_signature", None) is None:
                m._v_signature = sig

        if guider is not None and hasattr(target_mp.model, "current_patcher"):
            target_mp.model.current_patcher = guider.model_patcher
        self._active_mp = target_mp

    def _get_gpu_entries(self, device, dtype):
        key = (device, dtype)
        cached = self._gpu_cache.get(key)
        if cached is not None:
            if not self._scale_bufs or any(b.device != device for b in self._scale_bufs.values()):
                with _pause_malloc_graph():
                    self._scale_bufs = {dtype: torch.zeros((), device=device, dtype=dtype)}
                    if dtype != torch.float32:
                        self._scale_bufs[torch.float32] = torch.zeros((), device=device, dtype=torch.float32)
            return cached

        with _pause_malloc_graph():
            self._scale_bufs = {dtype: torch.zeros((), device=device, dtype=dtype)}
            if dtype != torch.float32:
                self._scale_bufs[torch.float32] = torch.zeros((), device=device, dtype=torch.float32)

            gpu_groups = []
            for mod, entries in self.hook_groups:
                gpu_entries = []
                for entry in entries:
                    if entry["kind"] == "diff":
                        gpu_entries.append(
                            {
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
                                    "kind": "lora_linear",
                                    "d": d_scaled,
                                    "u_t": u_t,
                                    "offset": entry["offset"],
                                }
                            )
                        else:
                            gpu_entries.append(
                                {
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
        scale_bufs = self._scale_bufs
        for mod, entries_gpu in gpu_groups:
            def _hook(_mod, inputs, output, _entries=entries_gpu, _sbufs=scale_bufs):
                return _apply_hook_entries_inplace(_mod, inputs[0], output, _entries, _sbufs)

            had_attr = "comfy_force_forward" in mod.__dict__
            prev_val = getattr(mod, "comfy_force_forward", False)
            self._saved_force_flags.append((mod, had_attr, prev_val))
            mod.comfy_force_forward = True
            self._hook_handles.append(mod.register_forward_hook(_hook))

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

    def _update_scale_bufs(self, s_hook):
        val = float(s_hook)
        for buf in self._scale_bufs.values():
            buf.fill_(val)

    def _clear_run_state(self):
        self._detach_hooks(cleanup_graphs=True)
        self._run_state = None
        self._active_mp = None
        self._step_hook_strength = None
        self._forced_hook_strength = None
        self._step_use_hooks = False
        self._forced_use_hooks = None
        self._gpu_cache.clear()
        self._scale_bufs.clear()

    def wrap_sampler_sample(self, executor, guider, sigmas, extra_args, callback, noise, latent_image=None, denoise_mask=None, disable_pbar=False):
        n_steps = int(sigmas.shape[0]) - 1
        if n_steps <= 0:
            return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)

        if self.skip_with_vision and _conds_have_vision_tokens(getattr(guider, "conds", None)):
            plan = [(0.0, 0.0)] * n_steps
        else:
            plan = evaluate_dual_schedule(
                self.schedule_str,
                n_steps,
                self.strength_scale,
                sigmas=sigmas,
                diffusion_model=self.diffusion_model,
                ui_steps=self.ui_steps,
            )

        use_hooks_plan = _compute_hook_span_flags(plan)
        segments = _build_plan_segments(plan)
        if self.preserve_sampler_state or len(segments) == 1:
            try:
                self.switch_baked(plan[0][0], guider)
                if len(segments) == 1:
                    self._forced_hook_strength = plan[0][1]
                    self._forced_use_hooks = use_hooks_plan[0]
                self._run_state = {"sigmas": sigmas, "plan": plan, "use_hooks": use_hooks_plan, "guider": guider}
                return executor(guider, sigmas, extra_args, callback, noise, latent_image, denoise_mask, disable_pbar)
            finally:
                self._clear_run_state()

        try:
            samples = None
            for seg_idx, (a, b, baked_s, hook_s) in enumerate(segments):
                self.switch_baked(baked_s, guider)
                self._forced_hook_strength = hook_s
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
            self._clear_run_state()

    def wrap_predict_noise(self, executor, x, timestep, model_options={}, seed=None):
        if self._run_state is not None:
            sigma_val = float(timestep.flatten()[0])
            k = _resolve_sigma_step_pos(sigma_val, self._run_state["sigmas"])
            baked_s, hook_s = self._run_state["plan"][k]
            want_hooks = self._run_state["use_hooks"][k]
            self.switch_baked(baked_s, self._run_state["guider"])
            prev_s = self._step_hook_strength
            prev_h = self._step_use_hooks
            self._step_hook_strength = hook_s
            self._step_use_hooks = want_hooks
            try:
                return executor(x, timestep, model_options, seed)
            finally:
                self._step_hook_strength = prev_s
                self._step_use_hooks = prev_h
        return executor(x, timestep, model_options, seed)

    def wrap_diffusion_model(self, executor, x, timestep, context, transformer_options={}, minimax_payload=None, **kwargs):
        if self._forced_use_hooks is not None:
            want_hooks = self._forced_use_hooks
            s_hook = self._forced_hook_strength or 0.0
        else:
            want_hooks = self._step_use_hooks
            s_hook = self._step_hook_strength or 0.0

        if not want_hooks or not self.hook_groups:
            if self._hooks_attached:
                self._detach_hooks(cleanup_graphs=True)
            return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)

        self._attach_hooks(x.device, x.dtype)
        self._update_scale_bufs(s_hook)
        return executor(x, timestep, context, transformer_options, minimax_payload=minimax_payload, **kwargs)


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

        ui_steps = max(1, int(steps))
        scale = float(strength_scale)
        ui_plan = evaluate_dual_schedule(schedule_json, ui_steps, scale)
        needed_baked = {b for b, _ in ui_plan}
        needed_baked.add(0.0)

        base_mp = model.clone()
        patchers_by_baked = {}
        for s in needed_baked:
            mp = base_mp.clone()
            if abs(s) >= 1e-8:
                patched_keys = mp.add_patches(loaded, s)
                if not patched_keys:
                    logging.warning("DualScheduledLora: 0 patches applied for %s at strength=%s", lora_name, s)
            patchers_by_baked[s] = mp

        hook_groups = extract_hook_groups(model.model, loaded)
        touched_modules = _collect_touched_modules(model.model, loaded)

        init_baked = ui_plan[0][0] if ui_plan else 0.0
        out_model = patchers_by_baked[init_baked].clone()
        diffusion_model = out_model.get_model_object("diffusion_model")
        controller = _DualScheduledLoraController(
            diffusion_model=diffusion_model,
            base_mp=base_mp,
            loaded=loaded,
            patchers_by_baked=patchers_by_baked,
            hook_groups=hook_groups,
            touched_modules=touched_modules,
            schedule_str=schedule_json,
            strength_scale=scale,
            ui_steps=ui_steps,
            skip_with_vision=skip_with_vision,
            preserve_sampler_state=preserve_sampler_state,
        )
        out_model.add_wrapper(comfy.patcher_extension.WrappersMP.SAMPLER_SAMPLE, controller.wrap_sampler_sample)
        out_model.add_wrapper(comfy.patcher_extension.WrappersMP.PREDICT_NOISE, controller.wrap_predict_noise)
        out_model.add_wrapper(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, controller.wrap_diffusion_model)
        return io.NodeOutput(out_model)
