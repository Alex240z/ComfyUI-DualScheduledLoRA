const { app } = window.comfyAPI.app;

const STRENGTH_PRESETS = {
    Full: [
        [0.0, 1.0],
        [1.0, 1.0],
    ],
    Late: [
        [0.0, 0.0],
        [0.2, 0.0],
        [0.4, 0.5],
        [0.6, 0.9],
        [0.8, 1.0],
        [1.0, 1.0],
    ],
    Ramp: [
        [0.0, 0.0],
        [1.0, 1.0],
    ],
    Decay: [
        [0.0, 1.0],
        [0.4, 0.8],
        [0.8, 0.3],
        [1.0, 0.0],
    ],
    Zero: [
        [0.0, 0.0],
        [1.0, 0.0],
    ],
};

const MIN_STEPS = 1;
const MAX_STEPS = 200;
const MIN_SCALE = -5.0;
const MAX_SCALE = 5.0;

const DEFAULT_HOOK_COLOR = "#FFA931"; // ComfyUI CONDITIONING wire/pin color
const DEFAULT_BAKE_COLOR = "#B39DDB"; // ComfyUI MODEL wire/pin color

function getWireColor(typeName, fallback) {
    const c =
        app.canvas?.default_connection_color_byType?.[typeName] ||
        window.LGraphCanvas?.link_type_colors?.[typeName] ||
        window.LiteGraph?.LGraphCanvas?.link_type_colors?.[typeName];
    return typeof c === "string" && c.trim() ? c.trim() : fallback;
}

function parseRgb(colorStr) {
    if (typeof colorStr !== "string") return null;
    const c = colorStr.trim();
    if (c.startsWith("#")) {
        let hex = c.slice(1);
        if (hex.length === 3 || hex.length === 4) {
            hex = hex.slice(0, 3).split("").map((ch) => ch + ch).join("");
        } else if (hex.length >= 6) {
            hex = hex.slice(0, 6);
        } else {
            return null;
        }
        const n = parseInt(hex, 16);
        if (!Number.isFinite(n)) return null;
        return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
    }
    const m = c.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)/i);
    if (m) {
        return [Number(m[1]), Number(m[2]), Number(m[3])];
    }
    return null;
}

function withAlpha(colorStr, alpha, fallbackHex) {
    const rgb = parseRgb(colorStr) || parseRgb(fallbackHex) || [200, 200, 200];
    return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`;
}

function getModeColors() {
    const hook = getWireColor("CONDITIONING", DEFAULT_HOOK_COLOR);
    const bake = getWireColor("MODEL", DEFAULT_BAKE_COLOR);
    return {
        hook,
        bake,
        hookBar: withAlpha(hook, 0.38, DEFAULT_HOOK_COLOR),
        hookBarHover: withAlpha(hook, 0.72, DEFAULT_HOOK_COLOR),
        bakeBar: withAlpha(bake, 0.42, DEFAULT_BAKE_COLOR),
        bakeBarHover: withAlpha(bake, 0.75, DEFAULT_BAKE_COLOR),
    };
}

function clampSteps(numSteps, fallback = 6) {
    const num = Number(numSteps);
    if (!Number.isFinite(num)) return fallback;
    return Math.max(MIN_STEPS, Math.min(MAX_STEPS, Math.round(num)));
}

function clampScale(val, fallback = 1.0) {
    const num = Number(val);
    if (!Number.isFinite(num)) return fallback;
    return Math.max(MIN_SCALE, Math.min(MAX_SCALE, num));
}

function normalizeMode(m) {
    return typeof m === "string" && m.trim().toLowerCase().startsWith("b") ? "bake" : "hook";
}

function parseScheduleJson(str) {
    const fallbackStrengths = STRENGTH_PRESETS.Full.map((p) => [...p]);
    const fallbackModes = [
        [0.0, "hook"],
        [1.0, "hook"],
    ];

    const parseStrengthArr = (arr) => {
        if (!Array.isArray(arr) || arr.length === 0) return null;
        if (typeof arr[0] === "number") {
            const n = arr.length;
            return arr.map((y, i) => [
                n > 1 ? i / (n - 1) : 0,
                Math.max(0, Math.min(1, Number(y) || 0)),
            ]);
        }
        const pts = arr
            .filter((p) => Array.isArray(p) && p.length >= 2)
            .map((p) => [
                Math.max(0, Math.min(1, Number(p[0]) || 0)),
                Math.max(0, Math.min(1, Number(p[1]) || 0)),
            ])
            .sort((a, b) => a[0] - b[0]);
        return pts.length ? pts : null;
    };

    const parseModeArr = (arr) => {
        if (!Array.isArray(arr) || arr.length === 0) return null;
        if (typeof arr[0] === "string") {
            const n = arr.length;
            return arr.map((m, i) => [n > 1 ? i / (n - 1) : 0, normalizeMode(m)]);
        }
        const pts = arr
            .filter((p) => Array.isArray(p) && p.length >= 2)
            .map((p) => [Math.max(0, Math.min(1, Number(p[0]) || 0)), normalizeMode(p[1])])
            .sort((a, b) => a[0] - b[0]);
        return pts.length ? pts : null;
    };

    try {
        const parsed = JSON.parse(str);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            return {
                strengths: parseStrengthArr(parsed.strengths) || fallbackStrengths,
                modes: parseModeArr(parsed.modes) || fallbackModes,
            };
        }
        if (Array.isArray(parsed)) {
            return {
                strengths: parseStrengthArr(parsed) || fallbackStrengths,
                modes: fallbackModes,
            };
        }
    } catch {
        // fall through to defaults
    }
    return { strengths: fallbackStrengths, modes: fallbackModes };
}

function evalLinear(pts, t) {
    if (pts.length === 1) return pts[0][1];
    if (t <= pts[0][0]) return pts[0][1];
    if (t >= pts[pts.length - 1][0]) return pts[pts.length - 1][1];
    for (let i = 0; i < pts.length - 1; i++) {
        const [x0, y0] = pts[i];
        const [x1, y1] = pts[i + 1];
        if (x0 <= t && t <= x1) {
            const dx = x1 - x0;
            if (dx <= 1e-9) return y1;
            return y0 + ((t - x0) / dx) * (y1 - y0);
        }
    }
    return pts[pts.length - 1][1];
}

function evalNearestMode(modePts, t) {
    if (!modePts || modePts.length === 0) return "hook";
    let best = modePts[0];
    let bestDist = Math.abs(best[0] - t);
    for (let i = 1; i < modePts.length; i++) {
        const d = Math.abs(modePts[i][0] - t);
        if (d < bestDist) {
            bestDist = d;
            best = modePts[i];
        }
    }
    return best[1];
}

function resampleStrengths(pts, numSteps) {
    const n = clampSteps(numSteps, 6);
    const denom = Math.max(1, n - 1);
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
        const t = n > 1 ? i / denom : 0;
        out[i] = Math.max(0, Math.min(1, evalLinear(pts, t)));
    }
    return out;
}

function resampleModes(modePts, numSteps) {
    const n = clampSteps(numSteps, 6);
    const denom = Math.max(1, n - 1);
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
        const t = n > 1 ? i / denom : 0;
        out[i] = evalNearestMode(modePts, t);
    }
    return out;
}

function serializeSchedule(values, modes) {
    const n = values.length;
    const denom = Math.max(1, n - 1);
    const strengths = values.map((y, i) => [
        Math.round((n > 1 ? i / denom : 0) * 10000) / 10000,
        Math.round(Math.max(0, Math.min(1, y)) * 10000) / 10000,
    ]);
    const modePts = modes.map((m, i) => [
        Math.round((n > 1 ? i / denom : 0) * 10000) / 10000,
        normalizeMode(m),
    ]);
    return JSON.stringify({ strengths, modes: modePts });
}

function countBakeSwaps(values, modes, scale) {
    if (!values.length) return 0;
    const bakedAt = (i) => {
        const s = Math.round(values[i] * scale * 1e6) / 1e6;
        if (Math.abs(s) < 1e-7) return 0;
        return modes[i] === "bake" ? s : 0;
    };
    let swaps = 0;
    let cur = bakedAt(0);
    for (let i = 1; i < values.length; i++) {
        const nxt = bakedAt(i);
        if (Math.abs(nxt - cur) > 1e-7) {
            swaps += 1;
            cur = nxt;
        }
    }
    return swaps;
}

function hideBackingWidget(widget) {
    if (!widget) return;
    widget.hidden = true;
    widget.computeSize = () => [0, -4];
    widget.draw = () => {};
    if (widget.inputEl) {
        widget.inputEl.style.display = "none";
    }
}

function getGraphLink(graph, linkId) {
    if (!graph || linkId == null) return null;
    if (typeof graph.getLink === "function") return graph.getLink(linkId) ?? null;
    if (!graph.links) return null;
    if (typeof graph.links.get === "function") return graph.links.get(linkId) ?? null;
    return graph.links[linkId] ?? null;
}

const _hookedUpstreamWidgets = new WeakMap();

function registerUpstreamListener(widget, listener) {
    if (!widget) return;
    let listeners = _hookedUpstreamWidgets.get(widget);
    if (!listeners) {
        listeners = new Set();
        _hookedUpstreamWidgets.set(widget, listeners);
        try {
            const origCb = widget.callback;
            widget.callback = function (...args) {
                const res = origCb ? origCb.apply(this, args) : undefined;
                for (const fn of listeners) fn();
                return res;
            };
        } catch {
            // PromotedWidgetView may have read-only callback getter; poll handles updates.
        }
    }
    listeners.add(listener);
}

function findEnclosingSubgraphNode(targetGraph) {
    if (!targetGraph || targetGraph.isRootGraph !== false) return null;
    const root = targetGraph.rootGraph || app.graph;
    if (!root) return null;

    const stack = [root];
    const seen = new Set();
    while (stack.length > 0) {
        const g = stack.pop();
        if (!g || seen.has(g)) continue;
        seen.add(g);
        const nodes = g.nodes || g._nodes || [];
        for (const n of nodes) {
            if (!n) continue;
            const sub = n.subgraph;
            if (sub === targetGraph || (sub && targetGraph.id && sub.id === targetGraph.id)) {
                return { parentGraph: g, subgraphNode: n };
            }
            if (sub) stack.push(sub);
        }
    }
    return null;
}

function isNumericWidget(w) {
    return (
        w &&
        w.value !== undefined &&
        w.value !== null &&
        w.value !== "" &&
        typeof w.value !== "boolean" &&
        Number.isFinite(Number(w.value))
    );
}

function resolveUpstreamNumeric(node, inputName, fallback, onUpstreamChange) {
    const nodeGraph = node.graph || app.graph;
    let currentGraph = nodeGraph;
    const inp = node.inputs?.find((i) => i.name === inputName);
    const isSeedLike = (w) => typeof w?.name === "string" && /seed/i.test(w.name);

    if (inp && inp.link != null && currentGraph) {
        let link = getGraphLink(currentGraph, inp.link);
        const visited = new Set();
        for (let depth = 0; depth < 24 && link && currentGraph; depth++) {
            if (currentGraph.inputNode && link.origin_id === currentGraph.inputNode.id) {
                const enclosing = findEnclosingSubgraphNode(currentGraph);
                if (!enclosing) break;
                const { parentGraph, subgraphNode } = enclosing;
                const innerSlot =
                    currentGraph.inputNode.slots?.[link.origin_slot] ||
                    currentGraph.inputs?.[link.origin_slot];
                const outerInput =
                    (innerSlot && subgraphNode.inputs?.find((i) => i._subgraphSlot === innerSlot)) ||
                    (innerSlot && subgraphNode.inputs?.find((i) => i.name === innerSlot.name)) ||
                    subgraphNode.inputs?.[link.origin_slot];

                if (outerInput && outerInput.link != null) {
                    currentGraph = parentGraph;
                    link = getGraphLink(parentGraph, outerInput.link);
                    continue;
                }

                const boundW = outerInput?._widget || outerInput?.widget;
                if (isNumericWidget(boundW)) {
                    if (onUpstreamChange) registerUpstreamListener(boundW, onUpstreamChange);
                    return Number(boundW.value);
                }

                if (Array.isArray(subgraphNode.widgets)) {
                    const candidateNames = [
                        outerInput?.widget?.name,
                        outerInput?.name,
                        innerSlot?.name,
                        inputName,
                    ].filter(Boolean);
                    const outerW =
                        subgraphNode.widgets.find(
                            (w) =>
                                w &&
                                String(w.sourceNodeId) === String(node.id) &&
                                w.sourceWidgetName === inputName &&
                                isNumericWidget(w)
                        ) ||
                        subgraphNode.widgets.find((w) => candidateNames.includes(w.name) && isNumericWidget(w));
                    if (outerW) {
                        if (onUpstreamChange) registerUpstreamListener(outerW, onUpstreamChange);
                        return Number(outerW.value);
                    }
                }
                break;
            }

            const origin = currentGraph.getNodeById?.(link.origin_id);
            if (!origin || visited.has(origin)) break;
            visited.add(origin);

            const hasWidgets = Array.isArray(origin.widgets) && origin.widgets.length > 0;
            if (
                origin.type === "Reroute" ||
                (!hasWidgets && origin.inputs?.length === 1 && origin.inputs[0].link != null)
            ) {
                link = getGraphLink(currentGraph, origin.inputs[0].link);
                continue;
            }

            if (origin.isSubgraphNode?.() && origin.subgraph) {
                const resolved = origin.resolveSubgraphOutputLink?.(link.origin_slot);
                if (resolved?.link) {
                    currentGraph = origin.subgraph;
                    link = resolved.link;
                    continue;
                }
            }

            if (hasWidgets) {
                let targetW =
                    origin.widgets.find((w) => w.name === inputName && isNumericWidget(w)) ||
                    origin.widgets.find(
                        (w) => ["value", "int", "float", "number", "Value", "Xi"].includes(w.name) && isNumericWidget(w)
                    );
                if (!targetW) {
                    const slotWidget = origin.widgets[link.origin_slot];
                    if (isNumericWidget(slotWidget) && !isSeedLike(slotWidget)) targetW = slotWidget;
                }
                if (!targetW) {
                    const numericWidgets = origin.widgets.filter((w) => isNumericWidget(w) && !isSeedLike(w));
                    if (numericWidgets.length === 1) targetW = numericWidgets[0];
                }
                if (targetW) {
                    if (onUpstreamChange) registerUpstreamListener(targetW, onUpstreamChange);
                    return Number(targetW.value);
                }
            }
            break;
        }
    }

    if (nodeGraph && nodeGraph.isRootGraph === false) {
        let g = nodeGraph;
        for (let depth = 0; depth < 12; depth++) {
            const enclosing = findEnclosingSubgraphNode(g);
            if (!enclosing) break;
            const { parentGraph, subgraphNode } = enclosing;
            if (Array.isArray(subgraphNode.widgets)) {
                const promotedW = subgraphNode.widgets.find(
                    (w) =>
                        w &&
                        String(w.sourceNodeId) === String(node.id) &&
                        w.sourceWidgetName === inputName &&
                        isNumericWidget(w)
                );
                if (promotedW) {
                    if (onUpstreamChange) registerUpstreamListener(promotedW, onUpstreamChange);
                    return Number(promotedW.value);
                }
            }
            g = parentGraph;
        }
    }

    const localW = node.widgets?.find((x) => x.name === inputName);
    if (isNumericWidget(localW)) {
        return Number(localW.value);
    }
    return fallback;
}

function attachDualScheduleEditor(node, getSteps, getScale) {
    const backingWidget = node.widgets?.find((w) => w.name === "schedule_json");
    if (!backingWidget) return null;

    hideBackingWidget(backingWidget);

    let currentSteps = clampSteps(getSteps(), 6);
    let lastSyncedJson = backingWidget.value;
    let isCommitting = false;
    const parsed0 = parseScheduleJson(lastSyncedJson);
    let values = resampleStrengths(parsed0.strengths, currentSteps);
    let modes = resampleModes(parsed0.modes, currentSteps);
    let selectedStep = 0;
    let hoverStep = -1;
    let hoverZone = "none"; // "bars" | "modes" | "none"
    let dragZone = "none"; // "bars" | "modes" | "none"
    let lastPaintStep = -1;
    let lastPaintVal = 0;
    let paintModeVal = "hook";
    let ySnapInterval = 0.05;

    const container = document.createElement("div");
    container.style.cssText = [
        "display: flex",
        "flex-direction: column",
        "width: 100%",
        "height: 100%",
        "min-height: 214px",
        "box-sizing: border-box",
        "overflow: hidden",
        "background: #1a1d24",
        "border: 1px solid #2e3440",
        "border-radius: 6px",
        "padding: 5px 6px",
        "user-select: none",
        "font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
    ].join(";");

    // Row 1: Title + Strength Presets
    const header1 = document.createElement("div");
    header1.style.cssText = [
        "display: flex",
        "align-items: center",
        "justify-content: space-between",
        "gap: 4px",
        "margin-bottom: 3px",
        "font-size: 11px",
        "color: #d8dee9",
        "min-width: 0",
        "flex-shrink: 0",
    ].join(";");

    const titleEl = document.createElement("span");
    titleEl.textContent = "LoRA Schedule";
    titleEl.style.cssText = "font-weight: 600; color: #4ea8de; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;";

    const presetWrap = document.createElement("div");
    presetWrap.style.cssText = "display: flex; gap: 3px; flex-wrap: nowrap; margin-left: auto; flex-shrink: 0;";

    const presetSelect = document.createElement("select");
    presetSelect.style.cssText = [
        "display: none",
        "margin-left: auto",
        "flex-shrink: 0",
        "background: #272c36",
        "color: #cfd6e0",
        "border: 1px solid #3b4252",
        "border-radius: 3px",
        "padding: 1px 3px",
        "font-size: 10px",
        "font-family: inherit",
        "cursor: pointer",
    ].join(";");
    const presetPlaceholder = document.createElement("option");
    presetPlaceholder.value = "";
    presetPlaceholder.textContent = "Preset...";
    presetSelect.appendChild(presetPlaceholder);

    const makeActionBtn = (label, borderCol = "#3b4252", textCol = "#cfd6e0") => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = label;
        btn.style.cssText = [
            "background: #272c36",
            `color: ${textCol}`,
            `border: 1px solid ${borderCol}`,
            "border-radius: 3px",
            "padding: 1px 5px",
            "font-size: 10px",
            "font-family: inherit",
            "cursor: pointer",
            "line-height: 1.3",
            "white-space: nowrap",
        ].join(";");
        btn.addEventListener("pointerdown", (e) => e.stopPropagation());
        btn.addEventListener("mouseenter", () => { btn.style.background = "#353c4a"; });
        btn.addEventListener("mouseleave", () => { btn.style.background = "#272c36"; });
        return btn;
    };

    const applyPreset = (pts) => {
        values = resampleStrengths(pts, currentSteps);
        commit();
        syncInspector();
        draw();
    };

    for (const [label, pts] of Object.entries(STRENGTH_PRESETS)) {
        const btn = makeActionBtn(label);
        btn.addEventListener("click", (e) => {
            e.stopPropagation();
            applyPreset(pts);
        });
        presetWrap.appendChild(btn);

        const opt = document.createElement("option");
        opt.value = label;
        opt.textContent = label;
        presetSelect.appendChild(opt);
    }

    presetSelect.addEventListener("pointerdown", (e) => e.stopPropagation());
    presetSelect.addEventListener("change", (e) => {
        e.stopPropagation();
        const chosen = STRENGTH_PRESETS[presetSelect.value];
        if (chosen) applyPreset(chosen);
        presetSelect.value = "";
    });

    header1.appendChild(titleEl);
    header1.appendChild(presetWrap);
    header1.appendChild(presetSelect);

    // Row 2: Mode controls (All Hook | All Bake | Auto) + live bake-swap counter
    const header2 = document.createElement("div");
    header2.style.cssText = [
        "display: flex",
        "align-items: center",
        "gap: 4px",
        "margin-bottom: 4px",
        "font-size: 10px",
        "color: #aeb7c4",
        "min-width: 0",
        "flex-shrink: 0",
    ].join(";");

    const modeLbl = document.createElement("span");
    modeLbl.textContent = "Mode:";
    modeLbl.style.cssText = "color: #8b95a5; white-space: nowrap; flex-shrink: 0;";

    const initColors = getModeColors();
    const btnAllHook = makeActionBtn("All Hook", withAlpha(initColors.hook, 0.55, DEFAULT_HOOK_COLOR), initColors.hook);
    btnAllHook.title = "Set every step to Hook (BF16 runtime delta, zero VBAR re-bake swaps)";
    btnAllHook.addEventListener("click", (e) => {
        e.stopPropagation();
        modes = modes.map(() => "hook");
        commit();
        syncInspector();
        draw();
    });

    const btnAllBake = makeActionBtn("All Bake", withAlpha(initColors.bake, 0.55, DEFAULT_BAKE_COLOR), initColors.bake);
    btnAllBake.title = "Set every step to Bake (native fused weights)";
    btnAllBake.addEventListener("click", (e) => {
        e.stopPropagation();
        modes = modes.map(() => "bake");
        commit();
        syncInspector();
        draw();
    });

    const btnAutoMode = makeActionBtn("Auto", "#4c566a", "#eceff4");
    btnAutoMode.title = "Auto: Bake constant non-zero runs (>=2 from step 0, >=3 mid-run); Hook varying/short steps";
    btnAutoMode.addEventListener("click", (e) => {
        e.stopPropagation();
        const n = values.length;
        const scale = clampScale(getScale(), 1.0);
        const qVal = (i) => Math.round(values[i] * scale * 1e4);
        const nextModes = new Array(n).fill("hook");
        let i = 0;
        while (i < n) {
            const v = qVal(i);
            let j = i + 1;
            while (j < n && qVal(j) === v) j++;
            const minRun = i === 0 ? 2 : 3;
            if (v !== 0 && j - i >= minRun) {
                for (let k = i; k < j; k++) nextModes[k] = "bake";
            }
            i = j;
        }
        modes = nextModes;
        commit();
        syncInspector();
        draw();
    });

    const swapBadge = document.createElement("span");
    swapBadge.style.cssText = [
        "margin-left: auto",
        "font-size: 9px",
        "color: #8b95a5",
        "white-space: nowrap",
        "overflow: hidden",
        "text-overflow: ellipsis",
    ].join(";");

    header2.appendChild(modeLbl);
    header2.appendChild(btnAllHook);
    header2.appendChild(btnAllBake);
    header2.appendChild(btnAutoMode);
    header2.appendChild(swapBadge);

    // Unified Canvas (Bars + X-axis step indices + Integrated per-step Hook/Bake button strip)
    const canvasWrap = document.createElement("div");
    canvasWrap.style.cssText = [
        "position: relative",
        "flex: 1 1 142px",
        "min-height: 142px",
        "width: 100%",
        "overflow: hidden",
        "border-radius: 4px",
        "background: #12151a",
    ].join(";");

    const canvas = document.createElement("canvas");
    canvas.style.cssText = [
        "position: absolute",
        "inset: 0",
        "width: 100%",
        "height: 100%",
        "display: block",
        "cursor: pointer",
        "touch-action: none",
    ].join(";");
    canvasWrap.appendChild(canvas);

    // Footer: Step inspector + numeric value + per-step quick Hook/Bake toggle + Snap
    const footer = document.createElement("div");
    footer.style.cssText = [
        "display: flex",
        "align-items: center",
        "gap: 4px",
        "margin-top: 4px",
        "font-size: 10px",
        "color: #aeb7c4",
        "min-width: 0",
        "flex-shrink: 0",
    ].join(";");

    const stepLabel = document.createElement("span");
    stepLabel.style.cssText = "white-space: nowrap; flex-shrink: 0;";

    const valInput = document.createElement("input");
    valInput.type = "number";
    valInput.style.cssText = [
        "width: 48px",
        "flex-shrink: 0",
        "background: #12151a",
        "color: #eceff4",
        "border: 1px solid #3b4252",
        "border-radius: 3px",
        "padding: 1px 3px",
        "font-size: 10px",
        "font-family: inherit",
    ].join(";");

    const selModeBtn = makeActionBtn("Hook");
    selModeBtn.style.minWidth = "40px";
    selModeBtn.style.textAlign = "center";
    selModeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        if (selectedStep >= 0 && selectedStep < modes.length) {
            modes[selectedStep] = modes[selectedStep] === "bake" ? "hook" : "bake";
            commit();
            syncInspector();
            draw();
        }
    });

    const snapLbl = document.createElement("span");
    snapLbl.textContent = "Snap:";
    snapLbl.style.cssText = "color: #8b95a5; margin-left: auto; white-space: nowrap; flex-shrink: 0;";

    const snapSelect = document.createElement("select");
    snapSelect.style.cssText = [
        "flex-shrink: 0",
        "background: #272c36",
        "color: #cfd6e0",
        "border: 1px solid #3b4252",
        "border-radius: 3px",
        "padding: 1px 2px",
        "font-size: 10px",
        "font-family: inherit",
        "cursor: pointer",
    ].join(";");
    for (const [lbl, val] of [["Off", "0"], ["0.05", "0.05"], ["0.1", "0.1"], ["0.25", "0.25"]]) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = lbl;
        if (Number(val) === ySnapInterval) opt.selected = true;
        snapSelect.appendChild(opt);
    }
    snapSelect.addEventListener("pointerdown", (e) => e.stopPropagation());
    snapSelect.addEventListener("change", (e) => {
        e.stopPropagation();
        ySnapInterval = Number(snapSelect.value) || 0;
        syncInspector();
        draw();
    });

    footer.appendChild(stepLabel);
    footer.appendChild(valInput);
    footer.appendChild(selModeBtn);
    footer.appendChild(snapLbl);
    footer.appendChild(snapSelect);

    container.appendChild(header1);
    container.appendChild(header2);
    container.appendChild(canvasWrap);
    container.appendChild(footer);

    // Geometry: top plot area + X-axis step indices + bottom integrated Hook/Bake toggle strip
    const PAD = { left: 34, right: 8, top: 8, bottom: 39 };

    function getCssSize() {
        return [
            canvasWrap.clientWidth || canvas.clientWidth || 300,
            canvasWrap.clientHeight || canvas.clientHeight || 142,
        ];
    }

    function getRects(w, h) {
        const plotW = Math.max(10, w - PAD.left - PAD.right);
        const plotH = Math.max(24, h - PAD.top - PAD.bottom);
        const barRect = { x: PAD.left, y: PAD.top, w: plotW, h: plotH };
        const modeRect = { x: PAD.left, y: PAD.top + plotH + 17, w: plotW, h: 19 };
        return { barRect, modeRect };
    }

    function getLocalMouse(e) {
        const bounds = canvas.getBoundingClientRect();
        const [cssW, cssH] = getCssSize();
        const scaleX = bounds.width > 0 ? cssW / bounds.width : 1;
        const scaleY = bounds.height > 0 ? cssH / bounds.height : 1;
        return [(e.clientX - bounds.left) * scaleX, (e.clientY - bounds.top) * scaleY];
    }

    function quantizeNormY(rawNormY) {
        const clamped = Math.max(0, Math.min(1, rawNormY));
        const absScale = Math.abs(clampScale(getScale(), 1.0));
        if (absScale <= 1e-8) return clamped;
        if (ySnapInterval > 0) {
            const snapped = Math.round((clamped * absScale) / ySnapInterval) * ySnapInterval;
            return Math.max(0, Math.min(1, snapped / absScale));
        }
        return clamped;
    }

    function formatValue(normY) {
        const scale = clampScale(getScale(), 1.0);
        const scaled = normY * scale;
        return (Math.round(scaled * 100) / 100).toFixed(2);
    }

    function syncInspector() {
        selectedStep = Math.max(0, Math.min(values.length - 1, selectedStep));
        const scale = clampScale(getScale(), 1.0);
        const compact = (container.clientWidth || 320) < 300;
        stepLabel.textContent = compact
            ? `s${selectedStep}/${Math.max(0, values.length - 1)}:`
            : `Step ${selectedStep}/${Math.max(0, values.length - 1)}:`;

        if (scale >= 0) {
            valInput.min = "0";
            valInput.max = scale.toFixed(2);
        } else {
            valInput.min = scale.toFixed(2);
            valInput.max = "0";
        }
        valInput.step = ySnapInterval > 0 ? String(ySnapInterval) : "0.01";
        if (document.activeElement !== valInput) {
            valInput.value = formatValue(values[selectedStep] ?? 0);
        }

        const colors = getModeColors();
        btnAllHook.style.color = colors.hook;
        btnAllHook.style.borderColor = withAlpha(colors.hook, 0.55, DEFAULT_HOOK_COLOR);
        btnAllBake.style.color = colors.bake;
        btnAllBake.style.borderColor = withAlpha(colors.bake, 0.55, DEFAULT_BAKE_COLOR);

        const isBake = modes[selectedStep] === "bake";
        selModeBtn.textContent = isBake ? "Bake" : "Hook";
        selModeBtn.style.color = isBake ? colors.bake : colors.hook;
        selModeBtn.style.borderColor = isBake
            ? withAlpha(colors.bake, 0.6, DEFAULT_BAKE_COLOR)
            : withAlpha(colors.hook, 0.6, DEFAULT_HOOK_COLOR);

        const swaps = countBakeSwaps(values, modes, scale);
        swapBadge.textContent = `${swaps} bake ${swaps === 1 ? "swap" : "swaps"}`;
        swapBadge.style.color = swaps <= 1 ? "#8fbcbb" : swaps <= 2 ? "#ebcb8b" : "#bf616a";
    }

    function applyTypedValue(advanceNext) {
        const scale = clampScale(getScale(), 1.0);
        const num = Number(valInput.value);
        if (!Number.isFinite(num)) return;
        if (Math.abs(scale) <= 1e-8) {
            values[selectedStep] = 0;
        } else if (scale > 0) {
            const clamped = Math.max(0, Math.min(scale, num));
            values[selectedStep] = clamped / scale;
        } else {
            const clamped = Math.min(0, Math.max(scale, num));
            values[selectedStep] = clamped / scale;
        }
        commit();
        if (advanceNext && selectedStep < values.length - 1) {
            selectedStep += 1;
        }
        valInput.value = formatValue(values[selectedStep] ?? 0);
        syncInspector();
        draw();
    }

    valInput.addEventListener("pointerdown", (e) => e.stopPropagation());
    valInput.addEventListener("change", (e) => {
        e.stopPropagation();
        applyTypedValue(false);
    });
    valInput.addEventListener("keydown", (e) => {
        e.stopPropagation();
        if (e.key === "Enter") {
            e.preventDefault();
            applyTypedValue(true);
            valInput.select();
        }
    });

    function commit() {
        const serialized = serializeSchedule(values, modes);
        lastSyncedJson = serialized;
        backingWidget.value = serialized;
        if (backingWidget.callback) {
            isCommitting = true;
            try {
                backingWidget.callback(backingWidget.value);
            } finally {
                isCommitting = false;
            }
        }
        app.graph?.setDirtyCanvas(true, false);
    }

    function drawRoundRect(ctx, x, y, w, h, r) {
        const rad = Math.max(0, Math.min(r, w * 0.5, h * 0.5));
        ctx.beginPath();
        ctx.moveTo(x + rad, y);
        ctx.lineTo(x + w - rad, y);
        ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
        ctx.lineTo(x + w, y + h - rad);
        ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
        ctx.lineTo(x + rad, y + h);
        ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
        ctx.lineTo(x, y + rad);
        ctx.quadraticCurveTo(x, y, x + rad, y);
        ctx.closePath();
    }

    function draw() {
        const dpr = window.devicePixelRatio || 1;
        const [cssW, cssH] = getCssSize();
        if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
            canvas.width = Math.round(cssW * dpr);
            canvas.height = Math.round(cssH * dpr);
        }

        const ctx = canvas.getContext("2d");
        ctx.save();
        ctx.scale(dpr, dpr);
        ctx.clearRect(0, 0, cssW, cssH);

        const { barRect, modeRect } = getRects(cssW, cssH);
        const n = values.length;
        const scale = clampScale(getScale(), 1.0);
        const colW = barRect.w / Math.max(1, n);
        const colors = getModeColors();

        // Horizontal Y grid lines
        ctx.strokeStyle = "#222731";
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g++) {
            const gy = barRect.y + (g / 4) * barRect.h;
            ctx.beginPath();
            ctx.moveTo(barRect.x, gy);
            ctx.lineTo(barRect.x + barRect.w, gy);
            ctx.stroke();
        }

        // Subtle vertical column dividers
        if (n <= 40) {
            ctx.strokeStyle = "#1b2029";
            for (let s = 0; s <= n; s++) {
                const gx = barRect.x + s * colW;
                ctx.beginPath();
                ctx.moveTo(gx, barRect.y);
                ctx.lineTo(gx, barRect.y + barRect.h);
                ctx.stroke();
            }
        }

        // Per-step strength bars (color-coded by Hook vs Bake)
        const gap = colW > 8 ? 2 : colW > 3 ? 0.8 : 0;
        for (let s = 0; s < n; s++) {
            const normY = Math.max(0, Math.min(1, values[s]));
            const barH = normY * barRect.h;
            const bx = barRect.x + s * colW + gap * 0.5;
            const bw = Math.max(1, colW - gap);
            const by = barRect.y + barRect.h - barH;

            const isSel = s === selectedStep;
            const isHov = s === hoverStep;
            const isBake = modes[s] === "bake";
            const accent = isBake ? colors.bake : colors.hook;
            const fill = isHov || isSel
                ? (isBake ? colors.bakeBarHover : colors.hookBarHover)
                : (isBake ? colors.bakeBar : colors.hookBar);

            if (isHov || isSel) {
                ctx.fillStyle = isSel ? "rgba(255, 255, 255, 0.055)" : "rgba(255, 255, 255, 0.03)";
                ctx.fillRect(barRect.x + s * colW, barRect.y, colW, barRect.h);
            }

            if (barH > 0.5) {
                ctx.fillStyle = fill;
                ctx.fillRect(bx, by, bw, barH);
                ctx.fillStyle = isSel ? "#ffffff" : accent;
                ctx.fillRect(bx, by, bw, Math.min(2.5, barH));
            } else if (isSel) {
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(bx, barRect.y + barRect.h - 2, bw, 2);
            }

            if (isSel) {
                ctx.strokeStyle = "rgba(255, 255, 255, 0.45)";
                ctx.lineWidth = 1;
                ctx.strokeRect(bx + 0.5, barRect.y + 0.5, Math.max(1, bw - 1), barRect.h - 1);
            }
        }

        // Connecting polyline across bars
        if (n > 1) {
            ctx.beginPath();
            for (let s = 0; s < n; s++) {
                const cx = barRect.x + (s + 0.5) * colW;
                const cy = barRect.y + (1 - Math.max(0, Math.min(1, values[s]))) * barRect.h;
                if (s === 0) ctx.moveTo(cx, cy);
                else ctx.lineTo(cx, cy);
            }
            ctx.strokeStyle = "rgba(216, 222, 233, 0.45)";
            ctx.lineWidth = 1.25;
            ctx.stroke();
        }

        // Dashed 1.0 reference line when |strength_scale| > 1.0
        const absScale = Math.abs(scale);
        if (absScale > 1.0 + 1e-4) {
            const refNorm = 1.0 / absScale;
            const refY = barRect.y + (1 - refNorm) * barRect.h;
            ctx.strokeStyle = "rgba(231, 111, 81, 0.65)";
            ctx.lineWidth = 1;
            ctx.setLineDash([4, 3]);
            ctx.beginPath();
            ctx.moveTo(barRect.x, refY);
            ctx.lineTo(barRect.x + barRect.w, refY);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.fillStyle = "#e76f51";
            ctx.font = "8px ui-monospace, monospace";
            ctx.textAlign = "right";
            ctx.textBaseline = "bottom";
            ctx.fillText(scale >= 0 ? "1.0" : "-1.0", barRect.x + barRect.w - 2, refY - 2);
        }

        // Y-axis labels
        ctx.fillStyle = "#7a8494";
        ctx.font = "9px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(scale.toFixed(2), barRect.x - 4, barRect.y + 3);
        ctx.fillText((scale * 0.5).toFixed(2), barRect.x - 4, barRect.y + barRect.h * 0.5);
        ctx.fillText("0", barRect.x - 4, barRect.y + barRect.h);

        // X-axis step indices
        ctx.textAlign = "center";
        ctx.textBaseline = "top";
        const labelStride = n <= 12 ? 1 : n <= 24 ? 2 : n <= 50 ? 5 : Math.ceil(n / 10);
        for (let s = 0; s < n; s += labelStride) {
            const lx = barRect.x + (s + 0.5) * colW;
            ctx.fillStyle = s === selectedStep ? "#eceff4" : "#7a8494";
            ctx.fillText(String(s), lx, barRect.y + barRect.h + 3);
        }
        if (n > 1 && (n - 1) % labelStride !== 0 && colW * ((n - 1) % labelStride) >= 14) {
            const lx = barRect.x + (n - 0.5) * colW;
            ctx.fillStyle = n - 1 === selectedStep ? "#eceff4" : "#7a8494";
            ctx.fillText(String(n - 1), lx, barRect.y + barRect.h + 3);
        }

        // Integrated per-step Hook / Bake toggle buttons aligned below every column
        ctx.fillStyle = "#7a8494";
        ctx.font = "9px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText("Mode", modeRect.x - 4, modeRect.y + modeRect.h * 0.5);

        const btnGap = colW > 10 ? 2 : colW > 4 ? 1 : 0;
        for (let s = 0; s < n; s++) {
            const bx = modeRect.x + s * colW + btnGap * 0.5;
            const bw = Math.max(1, colW - btnGap);
            const by = modeRect.y + 1;
            const bh = modeRect.h - 2;
            const isBake = modes[s] === "bake";
            const isZero = Math.abs(values[s] * scale) < 1e-7;
            const isHovBtn = hoverZone === "modes" && hoverStep === s;
            const isSelBtn = s === selectedStep;

            const fillAlpha = isZero ? 0.12 : isHovBtn ? 0.40 : 0.24;
            const strokeAlpha = isZero ? 0.35 : isSelBtn || isHovBtn ? 0.95 : 0.6;

            ctx.fillStyle = isBake
                ? withAlpha(colors.bake, fillAlpha, DEFAULT_BAKE_COLOR)
                : withAlpha(colors.hook, fillAlpha, DEFAULT_HOOK_COLOR);
            ctx.strokeStyle = isBake
                ? withAlpha(colors.bake, strokeAlpha, DEFAULT_BAKE_COLOR)
                : withAlpha(colors.hook, strokeAlpha, DEFAULT_HOOK_COLOR);
            ctx.lineWidth = isSelBtn ? 1.4 : 1;

            if (bw >= 4) {
                drawRoundRect(ctx, bx + 0.5, by + 0.5, bw - 1, bh - 1, 3);
                ctx.fill();
                ctx.stroke();
            } else {
                ctx.fillRect(bx, by, bw, bh);
            }

            if (bw >= 10) {
                ctx.fillStyle = isZero ? "#7a8494" : isBake ? colors.bake : colors.hook;
                ctx.font = bw >= 34 ? "9px ui-monospace, monospace" : "bold 9px ui-monospace, monospace";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                const text = bw >= 34 ? (isBake ? "Bake" : "Hook") : (isBake ? "B" : "H");
                ctx.fillText(text, bx + bw * 0.5, by + bh * 0.5 + 0.5);
            }
        }

        // Top-right value/mode badge inside plot
        const displayStep = hoverStep !== -1 ? hoverStep : selectedStep;
        if (displayStep >= 0 && displayStep < n) {
            const mTxt = modes[displayStep] === "bake" ? "Bake" : "Hook";
            const badge = `s${displayStep}: ${formatValue(values[displayStep])} [${mTxt}]`;
            ctx.font = "9px ui-monospace, monospace";
            const tw = ctx.measureText(badge).width + 8;
            ctx.fillStyle = "rgba(18, 21, 26, 0.88)";
            ctx.fillRect(barRect.x + barRect.w - tw - 2, barRect.y + 2, tw, 13);
            ctx.fillStyle = modes[displayStep] === "bake" ? colors.bake : colors.hook;
            ctx.textAlign = "right";
            ctx.textBaseline = "top";
            ctx.fillText(badge, barRect.x + barRect.w - 6, barRect.y + 4);
        }

        ctx.restore();
    }

    function hitTest(e) {
        const [mx, my] = getLocalMouse(e);
        const [cssW, cssH] = getCssSize();
        const { barRect, modeRect } = getRects(cssW, cssH);
        const n = values.length;
        const colW = barRect.w / Math.max(1, n);
        const stepIdx = Math.max(0, Math.min(n - 1, Math.floor((mx - barRect.x) / colW)));
        const zone = my >= modeRect.y - 4 ? "modes" : "bars";
        const rawNormY = 1 - (my - barRect.y) / barRect.h;
        return { zone, stepIdx, normY: quantizeNormY(rawNormY) };
    }

    function paintBarsTo(stepIdx, normY) {
        if (lastPaintStep !== -1 && Math.abs(stepIdx - lastPaintStep) > 1) {
            const dir = stepIdx > lastPaintStep ? 1 : -1;
            const dist = Math.abs(stepIdx - lastPaintStep);
            for (let k = 1; k <= dist; k++) {
                const s = lastPaintStep + dir * k;
                const interp = lastPaintVal + (normY - lastPaintVal) * (k / dist);
                values[s] = quantizeNormY(interp);
            }
        } else {
            values[stepIdx] = normY;
        }
        lastPaintStep = stepIdx;
        lastPaintVal = normY;
        selectedStep = stepIdx;
        hoverStep = stepIdx;
        commit();
        syncInspector();
        draw();
    }

    function paintModesTo(stepIdx) {
        if (lastPaintStep !== -1 && Math.abs(stepIdx - lastPaintStep) > 1) {
            const dir = stepIdx > lastPaintStep ? 1 : -1;
            const dist = Math.abs(stepIdx - lastPaintStep);
            for (let k = 1; k <= dist; k++) {
                modes[lastPaintStep + dir * k] = paintModeVal;
            }
        } else {
            modes[stepIdx] = paintModeVal;
        }
        lastPaintStep = stepIdx;
        selectedStep = stepIdx;
        hoverStep = stepIdx;
        commit();
        syncInspector();
        draw();
    }

    canvas.addEventListener("pointerdown", (e) => {
        if (e.button === 2) return;
        e.stopPropagation();
        canvas.setPointerCapture(e.pointerId);
        const { zone, stepIdx, normY } = hitTest(e);
        dragZone = zone;
        lastPaintStep = -1;
        if (zone === "modes") {
            paintModeVal = modes[stepIdx] === "bake" ? "hook" : "bake";
            paintModesTo(stepIdx);
        } else {
            paintBarsTo(stepIdx, normY);
        }
    });

    canvas.addEventListener("pointermove", (e) => {
        const { zone, stepIdx, normY } = hitTest(e);
        if (dragZone === "modes") {
            e.stopPropagation();
            paintModesTo(stepIdx);
        } else if (dragZone === "bars") {
            e.stopPropagation();
            paintBarsTo(stepIdx, normY);
        } else if (hoverStep !== stepIdx || hoverZone !== zone) {
            hoverStep = stepIdx;
            hoverZone = zone;
            draw();
        }
    });

    canvas.addEventListener("pointerup", (e) => {
        if (dragZone !== "none") {
            e.stopPropagation();
            dragZone = "none";
            lastPaintStep = -1;
            draw();
        }
    });

    canvas.addEventListener("pointerleave", () => {
        if (dragZone === "none") {
            hoverStep = -1;
            hoverZone = "none";
            draw();
        }
    });

    // Right-click a bar or mode button: zero bar or flip mode
    canvas.addEventListener("contextmenu", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const { zone, stepIdx } = hitTest(e);
        selectedStep = stepIdx;
        if (zone === "modes") {
            modes[stepIdx] = modes[stepIdx] === "bake" ? "hook" : "bake";
        } else {
            values[stepIdx] = 0;
        }
        commit();
        syncInspector();
        draw();
    });

    const domWidget = node.addDOMWidget("schedule_json_editor", "div", container, {
        serialize: false,
        hideOnZoom: false,
        getMinHeight: () => 232,
    });
    domWidget.serialize = false;
    domWidget.computeSize = (width) => [Math.max(260, width || 260), 232];

    const backingIdx = node.widgets.indexOf(backingWidget);
    const domIdx = node.widgets.indexOf(domWidget);
    if (backingIdx !== -1 && domIdx !== -1 && domIdx !== backingIdx + 1) {
        node.widgets.splice(domIdx, 1);
        node.widgets.splice(backingIdx + 1, 0, domWidget);
    }

    function updateResponsiveLayout() {
        const w = container.clientWidth || 320;
        const narrowPresets = w < 325;
        presetWrap.style.display = narrowPresets ? "none" : "flex";
        presetSelect.style.display = narrowPresets ? "inline-block" : "none";
        snapLbl.style.display = w < 285 ? "none" : "inline";
        syncInspector();
    }

    const resizeObserver = new ResizeObserver(() => {
        updateResponsiveLayout();
        draw();
    });
    resizeObserver.observe(container);
    resizeObserver.observe(canvasWrap);
    updateResponsiveLayout();
    requestAnimationFrame(draw);

    function syncFromWidget() {
        currentSteps = clampSteps(getSteps(), 6);
        lastSyncedJson = backingWidget.value;
        const parsed = parseScheduleJson(lastSyncedJson);
        values = resampleStrengths(parsed.strengths, currentSteps);
        modes = resampleModes(parsed.modes, currentSteps);
        if (hoverStep >= values.length) hoverStep = -1;
        syncInspector();
        draw();
    }

    return {
        syncFromWidget,
        hasExternalChange() {
            return backingWidget.value !== lastSyncedJson;
        },
        isCommitting() {
            return isCommitting;
        },
        onParamsChanged() {
            if (backingWidget.value !== lastSyncedJson) {
                syncFromWidget();
                return;
            }
            const nextSteps = clampSteps(getSteps(), 6);
            if (nextSteps !== currentSteps) {
                const parsed = parseScheduleJson(backingWidget.value);
                currentSteps = nextSteps;
                values = resampleStrengths(parsed.strengths, currentSteps);
                modes = resampleModes(parsed.modes, currentSteps);
                commit();
            }
            syncInspector();
            draw();
        },
        refreshTheme() {
            syncInspector();
            draw();
        },
        destroy() {
            resizeObserver.disconnect();
        },
    };
}

app.registerExtension({
    name: "DualScheduledLora.Editor",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "DualScheduledLora") return;

        const origOnNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origOnNodeCreated ? origOnNodeCreated.apply(this, arguments) : undefined;

            const notifyUpstream = () => this._dslSyncUpstream?.();
            const getSteps = () => clampSteps(resolveUpstreamNumeric(this, "steps", 6, notifyUpstream), 6);
            const getScale = () => clampScale(resolveUpstreamNumeric(this, "strength_scale", 1.0, notifyUpstream), 1.0);

            const editor = attachDualScheduleEditor(this, getSteps, getScale);
            this._dslEditor = editor;
            const initColors = getModeColors();
            this._dslLastResolved = {
                steps: getSteps(),
                scale: getScale(),
                hookColor: initColors.hook,
                bakeColor: initColors.bake,
            };

            this._dslSyncUpstream = () => {
                const s = getSteps();
                const sc = getScale();
                const colors = getModeColors();
                const prev = this._dslLastResolved;
                const scheduleChanged = Boolean(this._dslEditor?.hasExternalChange?.());
                const paramsChanged = s !== prev.steps || Math.abs(sc - prev.scale) > 1e-6;
                const themeChanged = colors.hook !== prev.hookColor || colors.bake !== prev.bakeColor;
                if (scheduleChanged) {
                    prev.steps = s;
                    prev.scale = sc;
                    prev.hookColor = colors.hook;
                    prev.bakeColor = colors.bake;
                    this._dslEditor?.syncFromWidget();
                } else if (paramsChanged) {
                    prev.steps = s;
                    prev.scale = sc;
                    prev.hookColor = colors.hook;
                    prev.bakeColor = colors.bake;
                    this._dslEditor?.onParamsChanged();
                } else if (themeChanged) {
                    prev.hookColor = colors.hook;
                    prev.bakeColor = colors.bake;
                    this._dslEditor?.refreshTheme();
                }
            };

            for (const watchName of ["steps", "strength_scale", "schedule_json"]) {
                const w = this.widgets?.find((x) => x.name === watchName);
                if (w) {
                    try {
                        const origCb = w.callback;
                        w.callback = (...args) => {
                            const res = origCb ? origCb.apply(w, args) : undefined;
                            if (!(watchName === "schedule_json" && this._dslEditor?.isCommitting?.())) {
                                this._dslSyncUpstream();
                            }
                            return res;
                        };
                    } catch {
                        // Read-only callback view; polling and onDrawForeground handle updates.
                    }
                }
            }

            this.setSize([Math.max(this.size[0], 390), Math.max(this.size[1], 420)]);

            if (this._dslPollTimer) clearInterval(this._dslPollTimer);
            this._dslPollTimer = setInterval(() => {
                if (!this.graph) return;
                try {
                    this._dslSyncUpstream?.();
                } catch {
                    // ignore transient graph edits
                }
            }, 250);

            return r;
        };

        const origOnRemoved = nodeType.prototype.onRemoved;
        nodeType.prototype.onRemoved = function () {
            if (this._dslPollTimer) {
                clearInterval(this._dslPollTimer);
                this._dslPollTimer = null;
            }
            this._dslEditor?.destroy?.();
            return origOnRemoved ? origOnRemoved.apply(this, arguments) : undefined;
        };

        const origOnConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onConfigure = function () {
            const r = origOnConfigure ? origOnConfigure.apply(this, arguments) : undefined;
            try {
                this._dslEditor?.syncFromWidget();
                this._dslSyncUpstream?.();
            } catch (err) {
                console.warn("[DualScheduledLora] Failed to sync editor on configure:", err);
            }
            return r;
        };

        const origOnConnectionsChange = nodeType.prototype.onConnectionsChange;
        nodeType.prototype.onConnectionsChange = function () {
            const r = origOnConnectionsChange ? origOnConnectionsChange.apply(this, arguments) : undefined;
            this._dslSyncUpstream?.();
            return r;
        };

        const origOnDrawForeground = nodeType.prototype.onDrawForeground;
        nodeType.prototype.onDrawForeground = function () {
            this._dslSyncUpstream?.();
            return origOnDrawForeground ? origOnDrawForeground.apply(this, arguments) : undefined;
        };
    },
});
