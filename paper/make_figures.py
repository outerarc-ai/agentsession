#!/usr/bin/env python3
"""Generate the paper's vector figures from values transcribed from task profiles/results (see docs/)."""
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
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=200)
    plt.close(fig)


def box(ax, x, y, w, h, title, sub, color, title_fs=9.2, sub_fs=7.6, title_y=0.68, sub_y=0.32):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015", linewidth=1.1,
                       edgecolor=color, facecolor=color + "22")
    ax.add_patch(p)
    ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=title_fs,
            fontweight="bold", color="#1a202c")
    ax.text(x + w / 2, y + h * sub_y, sub, ha="center", va="center", fontsize=sub_fs,
            color="#2d3748", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2, text="", style="-|>", ls="-", color="#2d3748", **kw):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=10, linewidth=1.0,
                        color=color, linestyle=ls, shrinkA=2, shrinkB=2, **kw)
    ax.add_patch(a)
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.035, text, ha="center", va="bottom", fontsize=6.8, color=color)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.985, "AgentSession architecture and optimization points",
            ha="center", va="top", fontsize=10.2, fontweight="bold")
    box(ax, 0.02, 0.65, 0.17, 0.25, "LLM agent harness", "pi 1.12.0 / OpenAI SSE\nmulti-turn trajectories", "#4a5568",
        8.8, 7.8)
    box(ax, 0.24, 0.65, 0.21, 0.25, "client delta bridge ①", "prefix diff → delta/full\ncompaction → full resync",
        "#2b6cb0", 9.4, 7.6)
    box(ax, 0.50, 0.61, 0.48, 0.31, "AgentSession gateway",
        "lease + sha256 · TTL/budget/priority · strict echo\n"
        "② template warm + soft pin (session ref + TTL)\n"
        "③ prefix token cache + fused encode\n"
        "canonical tool-call JSON · schema · health",
        "#2b6cb0", 9.5, 7.5, title_y=0.82, sub_y=0.36)
    box(ax, 0.02, 0.29, 0.96, 0.25, "SGLang engine + radix KV cache + GPU",
        "④ native suffix splice (input_ids + session_params) or canonical messages/full · strict echo\n"
        "radix prefix tree · prefill · decode · batching · priority\n"
        "Qwen4-35B-A3B BF16 · NVIDIA A100 80GB",
        "#4a5568", 9.5, 7.6, title_y=0.80, sub_y=0.36)
    b = FancyBboxPatch((0.02, 0.04), 0.96, 0.18, boxstyle="round,pad=0.010,rounding_size=0.012",
                       linewidth=1.0, linestyle="--", edgecolor="#c05621", facecolor="#c0562112")
    ax.add_patch(b)
    ax.text(0.50, 0.175, "⑤ opt-in out-of-tree plugin: streaming direct-slot rewrite + 1024-turn epoch",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color="#9c4221")
    ax.text(0.50, 0.085, "⑥ opt-in share_history publish; plugin hooks scheduler Session classes (no core path change)",
            ha="center", va="center", fontsize=7.3, color="#744210")
    arrow(ax, 0.19, 0.775, 0.24, 0.775)
    arrow(ax, 0.45, 0.775, 0.50, 0.775)
    arrow(ax, 0.74, 0.61, 0.74, 0.54)
    ax.text(0.75, 0.57, "suffix ids / messages", ha="left", va="center", fontsize=7.2, color="#4a5568")
    save(fig, "fig1_architecture")


def fig_optimization_logic():
    fig, ax = plt.subplots(figsize=(9.4, 4.9))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    cards = [
        ("1", "Delta / suffix transport", "append-only delta + valid lease",
         ["delta/suffix only; 38k body 157.4→3.5 KB", "TTFT −4.1% (173.4→166.3 ms)"], "#2b6cb0"),
        ("2", "Template warm + soft pin", "shared system prompt prewarmed (explicit call)",
         ["compute prefix once; session + TTL holds KV", "C4 wall 0.906 s (2.61×); TTFT 5.9×"], "#2b6cb0"),
        ("3", "Token prefix cache + fused encode", "shared leading system + generation suffix",
         ["tokenize prefix once; delta 2→1, strict 4→2", "resolve 207→1–5 ms; +template 3.01×/10.1×"], "#2b6cb0"),
        ("4", "Native session splice", "native open, delta, valid offset/epoch",
         ["session_params {id,rid,offset} reuses KV", "rewind/compaction → full resync (new epoch)"], "#2b6cb0"),
        ("5", "Streaming direct slot + rewrite", "opt-in streaming; fragmented radix",
         ["128–512 splits add +2.5–15.8 ms radix cost", "splice −22%/−34%; epoch 16→1024 turns"], "#c05621"),
        ("6", "share_history publish", "opt-in share_history on streaming owner",
         ["publish each turn to radix; new session sees suffix", "cached 8000→10064/10072 tok; 413→216 ms"], "#c05621"),
    ]
    x0s = [0.012, 0.506]
    y_top = 0.87
    ch = 0.25
    gap = 0.022
    for i, (num, title, trig, effs, col) in enumerate(cards):
        col_i = i // 3
        row_i = i % 3
        x = x0s[col_i]
        y = y_top - row_i * (ch + gap) - ch
        p = FancyBboxPatch((x, y), 0.482, ch, boxstyle="round,pad=0.008,rounding_size=0.012",
                           linewidth=1.0, edgecolor=col, facecolor=col + "11")
        ax.add_patch(p)
        ax.text(x + 0.024, y + ch * 0.72, num, ha="center", va="center", fontsize=8.2,
                color="#fff", fontweight="bold", bbox=dict(boxstyle="circle,pad=0.30", fc=col, ec="none"))
        ax.text(x + 0.048, y + ch * 0.75, title, ha="left", va="center", fontsize=8.8,
                fontweight="bold", color="#1a202c")
        ax.text(x + 0.048, y + ch * 0.52, "when: " + trig, ha="left", va="center",
                fontsize=7.5, color="#4a5568")
        ax.text(x + 0.048, y + ch * 0.30, "effect: " + effs[0], ha="left", va="center",
                fontsize=7.5, color="#2d3748")
        ax.text(x + 0.048, y + ch * 0.13, effs[1], ha="left", va="center",
                fontsize=7.5, color="#2d3748")
    ax.text(0.50, 0.985, "Optimization activation logic: default path (blue) vs opt-in extensions (orange)",
            ha="center", va="top", fontsize=9.8, fontweight="bold")
    save(fig, "fig9_optimization_logic")


def fig_prefix_priority():
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.8))
    ax = axes[0]
    ax.bar([0], [250.66], 0.45, color=C["red"], label="first session")
    ax.bar([1], [46.10], 0.45, color=C["rs"], label="second session (99.5% prefix cached)")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["cold session", "shared 3k system prompt"])
    ax.set_ylabel("TTFT (ms)"); ax.set_title("(a) Engine radix baseline (not an AgentSession gain)")
    ax.set_ylim(0, 290)
    ax.text(0, 255, "251 ms", ha="center", fontsize=7.5); ax.text(1, 51, "46 ms", ha="center", fontsize=7.5)
    ax = axes[1]
    ax.bar([0], [1303.97], 0.45, color=C["gray"], label="priority off")
    ax.bar([1], [951.10], 0.45, color=C["rs"], label="priority forwarding on")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["off", "gateway priority\n+ engine scheduler"])
    ax.set_ylabel("interactive delta TTFT p50 (ms)"); ax.set_title("(b) Mixed prefill/decode contention")
    ax.set_ylim(0, 1520)
    ax.text(0, 1310, "1304 ms", ha="center", fontsize=7.5)
    ax.text(1, 957, "951 ms (-27%)", ha="center", fontsize=7.5)
    save(fig, "fig6_prefix_priority")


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


def fig_scenario_summary():
    """Qwen4-35B-A3B cross-scenario summary, split by quantity and baseline tags."""
    import os as _os
    bfcl_wire = float(_os.environ.get("BFCL_WIRE_RATIO", "35.54") or 0)
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.0))
    ax = axes[0]
    pi_lo = float(_os.environ.get("PI_WIRE_LO_RATIO", "28.8") or 28.8)
    pi_hi = float(_os.environ.get("PI_WIRE_HI_RATIO", "101.6") or 101.6)
    rows_a = [
        ("38k client wire", 121.716 / 1.6865, "121.7→1.69 KB"),
        ("38k engine body", 121.716 / 3.565, "121.7→3.56 KB"),
    ]
    if bfcl_wire > 0:
        rows_a.append(("BFCL protocol wire/req", bfcl_wire, "25.4K→0.71K"))
    rows_a.append(("pi 14–23k delta wire", pi_hi, f"{pi_lo:.1f}–{pi_hi:.1f}×"))
    y = list(range(len(rows_a)))[::-1]
    for yi, (label, val, raw) in zip(y, rows_a):
        if label.startswith("pi"):
            ax.hlines(yi, pi_lo, pi_hi, color=C["rs"], lw=4.0, alpha=0.85)
            ax.scatter([pi_lo], [yi], color=C["rs"], s=30, zorder=5)
            ax.text(val * 1.12, yi, raw, va="center", ha="left", fontsize=7.8)
        else:
            ax.hlines(yi, 1.0, val, color=C["py"], lw=2.4, alpha=0.85)
            ax.scatter([val], [yi], color=C["py"], s=34, zorder=5)
            ax.text(val * 1.12, yi, f"{val:.1f}× ({raw})", va="center", ha="left", fontsize=7.8)
    ax.axvline(1.0, color=C["red"], ls="--", lw=1.0)
    ax.set_xscale("log"); ax.set_xlim(0.85, 320)
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["1×", "2×", "5×", "10×", "20×", "50×", "100×", "200×"], fontsize=7.2)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows_a], fontsize=8.0)
    ax.set_ylim(-0.6, len(rows_a) - 0.15)
    ax.set_title("(a) Protocol data-path reduction (bytes)", fontsize=9.2)
    ax.grid(axis="x", which="major", color="#cbd5e0", lw=0.5, alpha=0.8); ax.set_axisbelow(True)
    ax = axes[1]
    rows_b = [
        ("38k TTFT (direct-full→delta)", 390.04 / 253.24, "1.54× (B2)", "B2"),
        ("Fleet batch wall (C=4,12k)", 4.054 / 1.627, "2.49× (B1)", "B1"),
        ("Fleet full TTFT (C=4,12k)", 2410.6 / 544.8, "4.42× (B1)", "B1"),
    ]
    y = list(range(len(rows_b)))[::-1]
    for yi, (label, val, raw, base) in zip(y, rows_b):
        col = C["red"] if base == "B1" else C["rs"]
        ax.hlines(yi, 1.0, val, color=col, lw=2.4, alpha=0.85)
        ax.scatter([val], [yi], color=col, s=34, marker="s" if base == "B1" else "o", zorder=5)
        ax.text(val * 1.12, yi, raw, va="center", ha="left", fontsize=7.8)
    ax.axvline(1.0, color=C["red"], ls="--", lw=1.0)
    ax.set_xscale("log"); ax.set_xlim(0.9, 12)
    ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1×", "2×", "5×", "10×"], fontsize=7.5)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows_b], fontsize=8.0)
    ax.set_ylim(-0.6, len(rows_b) - 0.1)
    ax.set_title("(b) Serving gain vs. tagged baseline", fontsize=9.2)
    ax.grid(axis="x", which="major", color="#cbd5e0", lw=0.5, alpha=0.8); ax.set_axisbelow(True)
    fig.text(0.5, 0.015, "Qwen4-35B-A3B; per-row baseline = 1×; B1 = cold unique no prefix seed (fleet), B2 = full resend with engine prefix cache; panels use different quantities",
             ha="center", va="bottom", fontsize=6.9, color="#4a5568")
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    save(fig, "fig11_scenario_summary")


if __name__ == "__main__":
    fig_architecture()
    fig_fleet()
    fig_scenario_summary()
