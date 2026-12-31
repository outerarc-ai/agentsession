#!/usr/bin/env python3
"""Generate the paper's vector figures from measured results summarized in paper/main.tex."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "pdf.fonttype": 42, "ps.fonttype": 42})
C = {"py": "#2b6cb0", "rs": "#2f855a", "py2": "#90cdf4", "rs2": "#9ae6b4", "orange": "#c05621",
     "gray": "#718096", "red": "#c53030"}


def save(fig, name):
    audit_figure(fig, name)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def audit_figure(fig, name):
    """Flag text overflowing its enclosing box or overlapping other text."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for ax in fig.axes:
        texts = [t for t in ax.texts if t.get_text().strip()]
        boxes = [p for p in ax.patches if isinstance(p, FancyBboxPatch)]
        for t in texts:
            tb = t.get_window_extent(r)
            cx, cy = (tb.x0 + tb.x1) / 2, (tb.y0 + tb.y1) / 2
            for p in boxes:
                pb = p.get_window_extent(r)
                if pb.x0 - 3 <= cx <= pb.x1 + 3 and pb.y0 - 3 <= cy <= pb.y1 + 3:
                    if tb.x0 < pb.x0 - 1.5 or tb.x1 > pb.x1 + 1.5 or tb.y0 < pb.y0 - 1.5 or tb.y1 > pb.y1 + 1.5:
                        print(f"[audit:{name}] overflow: {t.get_text()[:52]!r} "
                              f"dx0={pb.x0-tb.x0:.1f} dx1={tb.x1-pb.x1:.1f} "
                              f"dy0={pb.y0-tb.y0:.1f} dy1={tb.y1-pb.y1:.1f}")
                    break
                ix = min(tb.x1, pb.x1) - max(tb.x0, pb.x0)
                iy = min(tb.y1, pb.y1) - max(tb.y0, pb.y0)
                if ix > 1.5 and iy > 1.5:
                    print(f"[audit:{name}] text crosses box border: {t.get_text()[:52]!r} "
                          f"ix={ix:.1f} iy={iy:.1f}")
        for i, a in enumerate(texts):
            ab = a.get_window_extent(r)
            for b in texts[i + 1:]:
                bb = b.get_window_extent(r)
                ix = min(ab.x1, bb.x1) - max(ab.x0, bb.x0)
                iy = min(ab.y1, bb.y1) - max(ab.y0, bb.y0)
                if ix > 2 and iy > 2:
                    print(f"[audit:{name}] text overlap: {a.get_text()[:28]!r} <-> {b.get_text()[:28]!r}")
        if ax.get_xlim() == (0.0, 1.0) and ax.get_ylim() == (0.0, 1.0):
            inv = ax.transData.inverted()
            for t in texts:
                tb = t.get_window_extent(r)
                p0, p1 = inv.transform((tb.x0, tb.y0)), inv.transform((tb.x1, tb.y1))
                if p0[0] < -0.004 or p1[0] > 1.004 or p0[1] < -0.004 or p1[1] > 1.004:
                    print(f"[audit:{name}] outside canvas: {t.get_text()[:48]!r} x=({p0[0]:.3f},{p1[0]:.3f}) y=({p0[1]:.3f},{p1[1]:.3f})")


def textbox(ax, x, y, w, h, title, body, color, title_fs=8.0, body_fs=6.9,
            title_pad=0.018, body_pad=0.056, body_align="left", lw=1.1, fill_alpha="18"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.012",
                       linewidth=lw, edgecolor=color, facecolor=color + fill_alpha)
    ax.add_patch(p)
    ax.text(x + 0.012, y + h - title_pad, title, ha="left", va="top", fontsize=title_fs,
            fontweight="bold", color="#1a202c")
    if body:
        ax.text(x + 0.012, y + h - body_pad, body, ha=body_align, va="top", fontsize=body_fs,
                color="#2d3748", linespacing=1.38)


def mini_box(ax, x, y, w, h, text, color, fs=6.8):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.005,rounding_size=0.010",
                       linewidth=1.0, edgecolor=color, facecolor=color + "22")
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color="#1a202c")


def arrow(ax, x1, y1, x2, y2, color="#2d3748", ls="-", lw=1.0, text="", text_dx=0.0, text_dy=0.0, fs=6.6):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, linewidth=lw,
                        color=color, linestyle=ls, shrinkA=2, shrinkB=2)
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2 + text_dx, (y1 + y2) / 2 + text_dy, text, ha="center", va="center",
                fontsize=fs, color=color)


def fig_architecture():
    """System architecture and implementation boundaries."""
    fig, ax = plt.subplots(figsize=(8.9, 4.35))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # top row: harness -> client bridge -> gateway
    textbox(ax, 0.015, 0.745, 0.155, 0.205, "agent harness",
            "pi 1.12.0\nOpenAI chat API\nmulti-turn loops",
            "#4a5568", 8.0, 7.0, body_pad=0.062)
    arrow(ax, 0.172, 0.848, 0.203, 0.848)
    textbox(ax, 0.205, 0.745, 0.235, 0.205, "client bridge",
            "prefix diff → delta/full\nlease state · SSE meta\n409/412 → full retry",
            "#2b6cb0", 8.0, 7.0, body_pad=0.062)

    gw = FancyBboxPatch((0.470, 0.690), 0.515, 0.275, boxstyle="round,pad=0.008,rounding_size=0.014",
                        linewidth=1.2, edgecolor="#2b6cb0", facecolor="#2b6cb018")
    ax.add_patch(gw)
    ax.text(0.484, 0.942, "AgentSession gateway  —  protocol control plane", ha="left", va="top",
            fontsize=8.2, fontweight="bold", color="#1a202c")
    ax.text(0.484, 0.900,
            "Lease & lifecycle   closed ids · SHA-256 · TTL · budget · priority · fork\n"
            "Delta intake   role/base rules · tool-call JSON · harness S · strict echo\n"
            "Amortization   template warm-up + pin · prefix token cache · fused encode\n"
            "State control   tombstone ring · close journal · deterministic admission",
            ha="left", va="top", fontsize=6.4, color="#2d3748", linespacing=1.42)
    ax.text(0.484, 0.722, "ags_gateway.py · ags_protocol.py · ags_harness.py · /v1/agent/schema",
            ha="left", va="bottom", fontsize=6.3, color="#4a5568")
    arrow(ax, 0.441, 0.848, 0.469, 0.848)

    # gateway -> engine arrow
    arrow(ax, 0.700, 0.690, 0.700, 0.585)
    ax.text(0.712, 0.640, "gateway–engine leg (Figure 3)\nnative · messages/full · legacy · passthrough",
            ha="left", va="center", fontsize=6.4, color="#2d3748", linespacing=1.35)

    # engine box
    textbox(ax, 0.015, 0.295, 0.970, 0.285,
            "SGLang engine + radix KV cache  ·  one NVIDIA A100 80GB  ·  Qwen4-35B-A3B BF16",
            "Default lossless path: engine-native suffix splice sends only tokens after lcp (suffix input_ids + session_params{id,rid,offset})\n"
            "or canonical messages/full  ·  radix prefix-tree sharing  ·  prefill  ·  decode  ·  batching  ·  priority scheduling\n"
            "One-line chat-entry patch forwards session_params; the radix tree stays the source of truth for cold starts,\n"
            "shared prefixes, forks, and full resyncs.",
            "#4a5568", 8.4, 7.0, body_pad=0.060)

    # plugin boundary
    pb = FancyBboxPatch((0.015, 0.045), 0.970, 0.195, boxstyle="round,pad=0.008,rounding_size=0.014",
                        linewidth=1.1, linestyle="--", edgecolor="#c05621", facecolor="#c0562112")
    ax.add_patch(pb)
    ax.text(0.029, 0.222, "Opt-in out-of-tree SGLang plugin  (sglang.srt.plugins / HookRegistry; default path unchanged)",
            ha="left", va="top", fontsize=7.8, fontweight="bold", color="#9c4221")
    ax.text(0.029, 0.179,
            "positive-offset streaming direct-slot rewrite (session_id → SessionSlot, 1024-turn epoch) · share_history publication\n"
            "hooks: Session.create_req / StreamingSession.try_match_prefix (AROUND) · Session.finish_req (AFTER)",
            ha="left", va="top", fontsize=6.9, color="#744210", linespacing=1.45)
    arrow(ax, 0.700, 0.295, 0.700, 0.243, color="#c05621", ls="--", lw=0.9)
    save(fig, "fig1_architecture")


def fig_protocol():
    """Protocol mechanics: intake/canonical stream, lifecycle/admission, verification, purpose."""
    fig, ax = plt.subplots(figsize=(8.9, 5.35))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.015, 0.988, "(a) Delta intake & canonical stream", ha="left", va="top",
            fontsize=9.0, fontweight="bold", color="#1a202c")
    ax.text(0.565, 0.988, "(b) Lifecycle, admission & verification", ha="left", va="top",
            fontsize=9.0, fontweight="bold", color="#1a202c")

    # ---------------- (a) left column ----------------
    intake = FancyBboxPatch((0.015, 0.725), 0.520, 0.225, boxstyle="round,pad=0.008,rounding_size=0.012",
                            linewidth=1.1, edgecolor="#2b6cb0", facecolor="#2b6cb018")
    ax.add_patch(intake)
    ax.text(0.028, 0.935, "delta request intake  (appended messages only)", ha="left", va="top",
            fontsize=7.5, fontweight="bold", color="#1a202c")
    ax.text(0.028, 0.892,
            "• non-empty; first role ∈ {assistant, user}; last ∈ {user, tool}\n"
            "• no system/developer, no leading tool; base len/SHA check\n"
            "• canonicalize tool-call args: json.dumps(obj, ensure_ascii=False)\n"
            "• full request accepted anytime → resync from any state\n"
            "• reject → 400/409/412 {state, reason, action: fix_request/full_resend}",
            ha="left", va="top", fontsize=6.3, color="#2d3748", linespacing=1.42)

    arrow(ax, 0.470, 0.725, 0.470, 0.697, color="#2f855a")
    ax.text(0.480, 0.704, "accept", ha="left", va="center", fontsize=6.0, color="#2f855a")

    ax.text(0.015, 0.691, "canonical closed token ids in lease  (+ len, SHA-256)",
            ha="left", va="bottom", fontsize=6.9, fontweight="bold", color="#1a202c")
    segs = [
        (0.015, 0.140, "system + tools\n(template pinned)", "#4a5568"),
        (0.162, 0.150, "closed tokens\n≤ turn t−1", "#2b6cb0"),
        (0.319, 0.105, "new delta", "#2f855a"),
        (0.431, 0.104, "gen. suffix", "#c05621"),
    ]
    for sx, sw, label, col in segs:
        p = FancyBboxPatch((sx, 0.575), sw, 0.085, boxstyle="round,pad=0.004,rounding_size=0.008",
                           linewidth=1.0, edgecolor=col, facecolor=col + "22")
        ax.add_patch(p)
        ax.text(sx + sw / 2, 0.6175, label, ha="center", va="center", fontsize=6.4, color="#1a202c",
                linespacing=1.2)
    ax.annotate("", xy=(0.319, 0.555), xytext=(0.431, 0.555),
                arrowprops=dict(arrowstyle="<->", lw=0.9, color="#2f855a"))
    ax.text(0.375, 0.541, "only tokens after lcp\nsent to engine (native splice)",
            ha="center", va="top", fontsize=6.2, color="#2f855a", linespacing=1.2)

    textbox(ax, 0.015, 0.335, 0.230, 0.145, "reject → actionable error",
            "400/409/412: state · reason · action\nfix_request / full_resend / retry /\nreduce_context_or_increase_budget",
            "#c53030", 7.0, 5.8, title_pad=0.015, body_pad=0.052)
    textbox(ax, 0.258, 0.335, 0.277, 0.145, "accept → stitch + commit lease",
            "lease ← delta + canonical JSON\ntoken_len, input_ids_sha256,\nappended_tokens, usage, gw timing",
            "#2f855a", 7.0, 5.9, title_pad=0.015, body_pad=0.052)

    textbox(ax, 0.015, 0.055, 0.520, 0.245, "why store closed token ids (design purpose)",
            "• reuse checked against cached token prefix, not re-rendered text\n"
            "• append-only / lcp offset / strict equality → O(1) hash checks\n"
            "• template, tool, tokenizer drift caught by fingerprint\n"
            "• engine continues from known offset even if client rendering differs",
            "#2b6cb0", 7.2, 6.2, title_pad=0.017, body_pad=0.058)

    # ---------------- (b) right column ----------------
    life = FancyBboxPatch((0.565, 0.720), 0.420, 0.230, boxstyle="round,pad=0.008,rounding_size=0.012",
                          linewidth=1.1, edgecolor="#2b6cb0", facecolor="#2b6cb018")
    ax.add_patch(life)
    ax.text(0.578, 0.935, "session / lease lifecycle", ha="left", va="top", fontsize=7.5,
            fontweight="bold", color="#1a202c")
    ax.text(0.578, 0.875, "Session", ha="left", va="center", fontsize=6.4, fontweight="bold", color="#1a202c")
    mini_box(ax, 0.648, 0.848, 0.095, 0.054, "active", "#2f855a", 6.4)
    mini_box(ax, 0.770, 0.848, 0.102, 0.054, "reclaiming", "#c05621", 6.4)
    mini_box(ax, 0.899, 0.848, 0.078, 0.054, "closed", "#4a5568", 6.4)
    arrow(ax, 0.745, 0.875, 0.769, 0.875); arrow(ax, 0.874, 0.875, 0.898, 0.875)
    ax.text(0.578, 0.808, "Lease", ha="left", va="center", fontsize=6.4, fontweight="bold", color="#1a202c")
    mini_box(ax, 0.648, 0.782, 0.095, 0.050, "active", "#2f855a", 6.4)
    mini_box(ax, 0.770, 0.782, 0.102, 0.050, "released", "#4a5568", 6.4)
    mini_box(ax, 0.899, 0.782, 0.078, 0.050, "expired", "#4a5568", 6.4)
    arrow(ax, 0.745, 0.807, 0.769, 0.807); arrow(ax, 0.874, 0.807, 0.898, 0.807)
    ax.text(0.578, 0.768,
            "TTL + sliding hints; keepalive = max(idle, active leases) + grace\n"
            "tombstone: ttl_expired / budget_evicted / session_closed → 409",
            ha="left", va="top", fontsize=6.0, color="#2d3748", linespacing=1.35)

    textbox(ax, 0.565, 0.515, 0.420, 0.185, "deterministic admission (protected token budget)",
            "no active leases → lower priority → stale next hint\n"
            "→ least recent use → creation time → id\n"
            "victims commit atomically before close;\n"
            "failed close retried via pending-close journal",
            "#c05621", 7.0, 6.1, title_pad=0.016, body_pad=0.052)

    textbox(ax, 0.565, 0.305, 0.420, 0.185, "verification and safe fallback",
            "• strict: stitch(delta) == full render (len + SHA-256)\n"
            "• echo: engine input_ids hash/len == expected\n"
            "• non-append-only / rewound offset → full resync\n"
            "• mismatch / stale lease → 409/412, never native",
            "#2f855a", 7.0, 6.1, title_pad=0.016, body_pad=0.052)

    textbox(ax, 0.565, 0.055, 0.420, 0.225, "path defaults and opt-in extensions",
            "default: non-streaming native splice + strict echo\n"
            "opt-in streaming: direct-slot rewrite (1024-turn epoch)\n"
            "opt-in share_history: publish rewritten history\n"
            "full chat requests stay compatible for vanilla clients",
            "#4a5568", 7.0, 6.1, title_pad=0.016, body_pad=0.052)

    save(fig, "fig2_protocol")


def fig_modes():
    """Gateway-to-engine protocol modes, drawn as lanes."""
    fig, ax = plt.subplots(figsize=(8.9, 3.05))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    textbox(ax, 0.015, 0.310, 0.145, 0.430, "client / bridge",
            "full first / resync\ndelta turns only\nfor appended msgs\n409/412 →\nfull retry",
            "#4a5568", 7.8, 6.8, title_pad=0.020, body_pad=0.064)
    arrow(ax, 0.162, 0.525, 0.193, 0.525)
    textbox(ax, 0.195, 0.250, 0.205, 0.550, "gateway",
            "canonical S + lease\n\ndelta rules\nstrict verify / echo\nsplice planner\nvalidation / token cache\n\nonly this leg\nchanges by mode",
            "#2b6cb0", 7.8, 6.8, title_pad=0.020, body_pad=0.064)

    lanes = [
        (0.760, "native  (default lossless)", "suffix input_ids + session_params{id,rid,offset}\nonly tokens after lcp sent", "#2f855a", "default lossless path"),
        (0.545, "messages / full", "canonical messages; frontend renders\nprompt-token accounting", "#2b6cb0", "no echo; full fallback"),
        (0.330, "legacy  (baseline only)", "full token ids sent to engine\n38k engine-body baseline", "#c05621", "measurement baseline"),
        (0.115, "passthrough  (ablation)", "raw OpenAI endpoints, no delta\nvanilla clients / control", "#4a5568", "compatibility / ablation"),
    ]
    for y, name, desc, col, tag in lanes:
        b = FancyBboxPatch((0.455, y), 0.360, 0.155, boxstyle="round,pad=0.006,rounding_size=0.010",
                           linewidth=1.0, edgecolor=col, facecolor=col + "18")
        ax.add_patch(b)
        ax.text(0.468, y + 0.128, name, ha="left", va="top", fontsize=7.2, fontweight="bold", color="#1a202c")
        ax.text(0.468, y + 0.083, desc, ha="left", va="top", fontsize=6.4, color="#2d3748", linespacing=1.35)
        ax.text(0.830, y + 0.078, tag, ha="left", va="center", fontsize=6.5, color=col)
        arrow(ax, 0.401, 0.525, 0.454, y + 0.078, color="#718096", lw=0.8)

    ax.text(0.455, 0.985, "gateway → engine leg  (client → gateway stays delta/full)",
            ha="left", va="top", fontsize=7.8, fontweight="bold", color="#1a202c")
    save(fig, "fig3_modes")


def fig_session_kv():
    """Default radix traversal vs opt-in streaming direct-slot session binding."""
    fig, ax = plt.subplots(figsize=(8.9, 3.15))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.015, 0.985, "(a) Default non-streaming session_params path",
            ha="left", va="top", fontsize=9.0, fontweight="bold", color="#1a202c")
    ax.text(0.515, 0.985, "(b) Opt-in streaming direct-slot path",
            ha="left", va="top", fontsize=9.0, fontweight="bold", color="#1a202c")

    # left panel flow
    left_boxes = [
        (0.015, 0.745, "gateway delta planner", "offset = lcp(parent closed ids + gen suffix, new prompt)\nsend suffix input_ids + session_params{id, rid, offset}", "#2b6cb0"),
        (0.015, 0.500, "SGLang SessionController", "recover previous turn by rid\nrebuild full token array", "#4a5568"),
        (0.015, 0.255, "radix tree traversal", "_match_tree prefix lookup → reuse KV blocks\nsession_ref = eviction priority soft-pin only", "#c05621"),
    ]
    for x, y, title, body, col in left_boxes:
        textbox(ax, x, y, 0.465, 0.145, title, body, col, 7.4, 6.4, title_pad=0.016, body_pad=0.052)
    arrow(ax, 0.247, 0.745, 0.247, 0.648); arrow(ax, 0.247, 0.500, 0.247, 0.403)
    ax.text(0.015, 0.205,
            "radix remains source of truth for cold starts, shared prefixes,\nforks, full resyncs, and streaming fallbacks; traversal is O(prompt)",
            ha="left", va="top", fontsize=6.4, color="#4a5568", linespacing=1.35)

    # right panel flow
    right_boxes = [
        (0.515, 0.745, "gateway --engine-streaming-session", "session_id → StreamingSession (open_session streaming)\npositive-offset rewrite lifted by opt-in plugin", "#2b6cb0"),
        (0.515, 0.500, "SessionSlot direct binding", "session_id → SessionSlot.kv\nsame-session continuation skips radix traversal", "#2f855a"),
        (0.515, 0.255, "plugin hooks (out-of-tree)", "Session.create_req / StreamingSession.try_match_prefix\nSession.finish_req  ·  1024-turn epoch", "#c05621"),
    ]
    for x, y, title, body, col in right_boxes:
        textbox(ax, x, y, 0.470, 0.145, title, body, col, 7.4, 6.4, title_pad=0.016, body_pad=0.052)
    arrow(ax, 0.750, 0.745, 0.750, 0.648); arrow(ax, 0.750, 0.500, 0.750, 0.403)
    ax.text(0.515, 0.205,
            "benefit grows with radix fragmentation: traversal +2.5/+7.1/+15.8 ms\n"
            "at 128/256/512 splits; plugin splice −22%/−34% at 256/512.\n"
            "Opt-in: 282/284 vs 284/284 default.",
            ha="left", va="top", fontsize=6.4, color="#4a5568", linespacing=1.35)
    save(fig, "fig4_session_kv")


def fig_fleet():
    # Qwen4-35B-A3B C=1..4 / 12k shared-prefix fleet (2 repeats, unique salt per round)
    cs = [1, 2, 3, 4]
    cold_wall = [1.719, 3.017, 3.955, 4.054]
    warm_wall = [1.014, 1.534, 1.568, 1.627]
    ratio_wall = [1.70, 1.97, 2.52, 2.49]
    cold_ttft = [961.4, 1857.5, 2896.8, 2410.6]
    warm_ttft = [274.2, 513.7, 522.0, 544.8]
    ratio_ttft = [3.51, 3.62, 5.55, 4.42]
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.05))
    ax = axes[0]
    x = list(range(len(cs)))
    ax.bar([i - width / 2 for i in x], cold_wall, width, color=C["red"], label="cold (B1, no prefix seed)")
    ax.bar([i + width / 2 for i in x], warm_wall, width, color=C["rs"], label="template warm + prefix cache")
    for i, (cv, wv, rt) in enumerate(zip(cold_wall, warm_wall, ratio_wall)):
        ax.text(i - width / 2, cv + 0.08, f"{cv:.2f}s", ha="center", fontsize=7.2)
        ax.text(i + width / 2, wv + 0.08, f"{wv:.2f}s", ha="center", fontsize=7.2)
        ax.text(i, max(cv, wv) + 0.48, f"{rt:.2f}×", ha="center", fontsize=8.0, fontweight="bold", color="#1a202c")
    ax.set_xticks(x); ax.set_xticklabels([f"C={c}\n(12k shared)" for c in cs], fontsize=8)
    ax.set_ylim(0, 5.1)
    ax.set_ylabel("mean batch wall (s)")
    ax.set_title("(a) Shared-prefix fleet batch wall", fontsize=9.2)
    ax.legend(fontsize=7.2, loc="upper left", frameon=False)
    ax = axes[1]
    ax.bar([i - width / 2 for i in x], cold_ttft, width, color=C["red"])
    ax.bar([i + width / 2 for i in x], warm_ttft, width, color=C["rs"])
    for i, (cv, wv, rt) in enumerate(zip(cold_ttft, warm_ttft, ratio_ttft)):
        ax.text(i - width / 2, cv + 55, f"{cv:.0f}", ha="center", fontsize=7.2)
        ax.text(i + width / 2, wv + 55, f"{wv:.0f}", ha="center", fontsize=7.2)
        ax.text(i, max(cv, wv) + 330, f"{rt:.2f}×", ha="center", fontsize=8.0, fontweight="bold", color="#1a202c")
    ax.set_xticks(x); ax.set_xticklabels([f"C={c}\n(12k shared)" for c in cs], fontsize=8)
    ax.set_ylim(0, 3650)
    ax.set_ylabel("median full-turn TTFT (ms)")
    ax.set_title("(b) Full-turn TTFT", fontsize=9.2)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    save(fig, "fig7_fleet")


def fig_perf_comparison():
    """Discussion performance comparison: 38k staging arms and burden reduction across workloads."""
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.25), gridspec_kw={"width_ratios": [1.05, 1.0]})

    ax = axes[0]
    arms = ["A\ndirect full", "B\ngateway full", "C\ndelta + native", "D\nfull + ids", "E\ndelta + full"]
    vals = [390.0, 442.9, 253.2, 324.6, 383.1]
    colors = [C["red"], C["orange"], C["rs"], C["py"], C["gray"]]
    ypos = list(range(len(arms)))[::-1]
    ax.barh(ypos, vals, color=colors, height=0.58, alpha=0.88)
    for y, v in zip(ypos, vals):
        ax.text(v + 7, y, f"{v:.1f}", va="center", ha="left", fontsize=7.2)
    ax.set_yticks(ypos); ax.set_yticklabels(arms, fontsize=7.4)
    ax.set_xlim(0, 500)
    ax.set_xlabel("median TTFT at 38k (ms)")
    ax.set_title("(a) Per-turn staging cost at 38k", fontsize=9.2)
    ax.grid(axis="x", color="#cbd5e0", lw=0.5, alpha=0.8); ax.set_axisbelow(True)
    ax.set_ylim(-0.55, 4.80)
    ax.annotate("", xy=(253.2, 4.44), xytext=(390.0, 4.44),
                arrowprops=dict(arrowstyle="->", color=C["rs"], lw=1.0))
    ax.text(321.6, 4.50, "−35.1%", ha="center", va="bottom", fontsize=7.0, color=C["rs"], fontweight="bold")

    ax = axes[1]
    rows = [
        ("38k client wire", 72.2, 72.2, "bytes", "72.2×"),
        ("38k engine body", 34.1, 34.1, "bytes", "34.1×"),
        ("BFCL protocol wire", 35.5, 35.5, "bytes", "35.5×"),
        ("pi delta wire (1.4–23k)", 3.1, 101.6, "bytes", "3.1–101.6×"),
        ("Fleet C=4 full TTFT", 4.42, 4.42, "time", "4.42×"),
        ("Fleet C=4 batch wall", 2.49, 2.49, "time", "2.49×"),
        ("38k TTFT (A→C)", 1.54, 1.54, "time", "1.54×"),
    ]
    y = list(range(len(rows)))[::-1]
    for yi, (label, lo, hi, kind, txt) in zip(y, rows):
        col = C["py"] if kind == "bytes" else C["rs"]
        if hi > lo:
            ax.hlines(yi, lo, hi, color=col, lw=4.0, alpha=0.85)
            ax.scatter([lo], [yi], color=col, s=26, zorder=5)
            ax.text(hi * 1.15, yi, txt, va="center", ha="left", fontsize=7.0)
        else:
            ax.hlines(yi, 1.0, lo, color=col, lw=2.2, alpha=0.85)
            ax.scatter([lo], [yi], color=col, s=30, zorder=5)
            ax.text(lo * 1.15, yi, txt, va="center", ha="left", fontsize=7.0)
    ax.axvline(1.0, color=C["red"], ls="--", lw=0.9)
    ax.set_xscale("log"); ax.set_xlim(0.85, 220)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×", "200×"], fontsize=7.0)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7.4)
    ax.set_ylim(-0.6, len(rows) - 0.15)
    ax.set_title("(b) Burden reduction across workloads", fontsize=9.2)
    ax.grid(axis="x", which="major", color="#cbd5e0", lw=0.5, alpha=0.8); ax.set_axisbelow(True)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([0], [0], color=C["py"], lw=3, label="bytes"),
                       Line2D([0], [0], color=C["rs"], lw=3, label="latency / wall")],
              fontsize=6.8, loc="lower right", frameon=False)
    fig.text(0.5, 0.012, "Qwen4-35B-A3B; ratios vs tagged per-row baselines (A direct full for 38k TTFT, B2 for BFCL, B1 for fleet); bytes and time are different quantities and not additive.",
             ha="center", va="bottom", fontsize=6.6, color="#4a5568")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    save(fig, "fig11_scenario_summary")


if __name__ == "__main__":
    fig_architecture()
    fig_protocol()
    fig_modes()
    fig_session_kv()
    fig_fleet()
    fig_perf_comparison()
