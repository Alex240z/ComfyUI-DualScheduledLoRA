# ComfyUI-DualScheduledLoRA

A per-step LoRA strength scheduler for ComfyUI featuring an interactive step editor and per-step **Hook** vs **Bake** mode toggles inside a single sampler.

## Why Hook + Bake?

- **Hook (`H`)** applies the LoRA delta via persistent BF16 runtime forward hooks (using pre-transposed/pre-scaled weights, in-place `addmm_` accumulation, and CUDA-Graph-safe `scale_buf` updates). Changing strengths every step during a ramp incurs **zero VBAR re-baking swaps** and works on quantized base models without hitting ComfyUI Hook LoRA `inplace_update` errors.
- **Bake (`B`)** switches to ComfyUI's native baked `ModelPatcher` / `ModelPatcherDynamic` weights with targeted `_v_signature` preservation, keeping full fused kernel speed across long constant plateaus.

Mixing both in one node lets you use **Hook** on rapid ramps and **Bake** on multi-step plateaus—even within a single continuous sampler pass.

## Installation

Clone into your `ComfyUI/custom_nodes/` folder and restart ComfyUI:

```bash
git clone https://github.com/Alex240z/ComfyUI-DualScheduledLoRA.git
```

## Node: `Dual Scheduled LoRA` (`loaders/lora`)

### Inputs
- **`model` / `lora_name`**: Standard diffusion `MODEL` and `.safetensors`/`.pt` LoRA selector (supports `Linear`, `Conv1d/2d/3d`, and fused offset slices such as QKV projections).
- **`steps`** *(default `6`, `1–200`)*: Step count displayed in the editor (supports linked `INT` inputs and subgraph-promoted widgets; runtime adapts automatically if the sampler uses a different sigma count).
- **`strength_scale`** *(default `1.0`, `-5.0–5.0`)*: Multiplier for the chart Y-axis (`1.0` = top of chart; negative values invert the LoRA).
- **`preserve_sampler_state`** *(default `True`)*:
  - `True`: Single continuous sampler call preserving multi-step velocity/history (`dpmpp_2m`, `uni_pc`, `res_multistep`, etc.) across strength and mode transitions.
  - `False`: Splits `sigmas` into separate sampler segments at strength/mode boundaries, resetting sampler history like chained samplers.
- **`skip_with_vision`** *(default `False`)*: Optional MiniMax-H3 helper that bypasses the LoRA when vision/image conditioning tokens (`tag == 0`) are present (no-op on other architectures).

### Interactive Editor
- **Strength Bars**: Click/drag across bars to paint a per-step schedule; right-click a bar to zero it; double-click or use the bottom numeric `Step` input (`Enter` advances to the next step); apply presets (`Full`, `Late`, `Ramp`, `Decay`, `Zero`).
- **Per-Step Mode Strip (`Hook` / `Bake`)**: Integrated buttons directly below every timestep column (live-synced to ComfyUI's `CONDITIONING` and `MODEL` wire colors). Click to flip or drag across columns to paint; use `All Hook`, `All Bake`, or `Auto` (bakes constant non-zero runs of `>= 2` from step 0 or `>= 3` mid-run; hooks shorter/varying steps) alongside a live bake-swap counter.
