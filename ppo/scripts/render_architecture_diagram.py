#!/usr/bin/env python3
"""Render the Joker-Zero v10 model architecture as PNG, PDF, and SVG."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "assets"

BG = "#F5F2EA"
INK = "#282722"
MUTED = "#6F6C64"
LINE = "#D9D3C8"
CORAL = "#C86445"
CORAL_LIGHT = "#F4DED4"
SAGE = "#73856B"
SAGE_LIGHT = "#E1E8DB"
OCHRE = "#A47A3E"
OCHRE_LIGHT = "#F2E6D1"
BLUE = "#55758A"
BLUE_LIGHT = "#DDE8ED"
PANEL = "#FFFDF8"

IS_ZH = False
TEXT_FONT: tuple[str, ...] = ("DejaVu Sans",)
TITLE_FONT = "DejaVu Serif"

ZH_TRANSLATIONS = {
    "Six Transformer Representation  ·  lossless public-state encoding  ·  two-timescale PPO": (
        "六层 Transformer 表征  ·  公开状态无损编码  ·  双时间尺度 PPO"
    ),
    "7,962,712 parameters": "7,962,712 个参数",
    "255 entity tokens  ·  3,451 actions  ·  observation schema v9": (
        "255 个实体 Token  ·  3,451 个动作  ·  观测模式 v9"
    ),
    "OBSERVATION": "观测输入",
    "Global public context": "全局公开上下文",
    "1,315 values · 387 core features\n128 public deck records · 32 ordered Tags": (
        "1,315 个值 · 387 个核心特征\n128 条公开牌组记录 · 32 个有序 Tag"
    ),
    "Entity token stream": "实体 Token 序列",
    "255 entity slots + 1 global = 256 max\n"
    "active tokens compacted into fixed buckets": (
        "255 个实体槽 + 1 个全局 Token，最大 256\n"
        "有效 Token 压缩到固定长度桶"
    ),
    "Exact play previews": "精确出牌预览",
    "637 × 16 legal hand subsets\nlow/high roll bounds, clear chance": (
        "637 × 16 个合法手牌子集\n低/高随机边界 · 清牌概率"
    ),
    "Action mask": "动作掩码",
    "3,451 binary legal-action flags\napplied before policy sampling": (
        "3,451 个二值合法动作标记\n在策略采样前应用"
    ),
    "STRUCTURED ENCODING": "结构化编码",
    "Global token": "全局 Token",
    "387 core context → MLP\n128 × 7 public deck set → masked pooled encoder\n"
    "set summary + core context → RMSNorm": (
        "387 维核心上下文 → MLP\n128 × 7 公开牌组集合 → 掩码池化编码器\n"
        "集合摘要 + 核心上下文 → RMSNorm"
    ),
    "Entity embeddings": "实体嵌入",
    "kind + center + content + slot + dynamic features\n"
    "Hand unordered · Joker ordered\n"
    "active tokens → buckets 12/16/24/32/48/64/80/96/116/128/160/192/224/256": (
        "类型 + 中心 + 内容 + 槽位 + 动态特征\n"
        "手牌无序 · Joker 有序\n"
        "有效 Token → 12/16/24/32/48/64/80/96/116/128/160/192/224/256 长度桶"
    ),
    "Semantic effect vector": "语义效果向量",
    "28 public effects: scoring, economy, copy,\n"
    "modification, randomness, synergy, perishable urgency": (
        "28 个公开效果：计分、经济、复制、\n"
        "改造、随机、协同与易腐紧迫度"
    ),
    "Run-condition vector": "运行条件向量",
    "Stake + Deck + Boss + target/center context\n"
    "3 blind choices + states + Tags + Orbital hands\n"
    "32 held Tags in trigger order": (
        "Stake + Deck + Boss + 目标/中心上下文\n"
        "3 个盲注选择 + 状态 + Tag + Orbital 手牌\n"
        "32 个持有 Tag 按触发顺序编码"
    ),
    "Sequence  ·  G global · H hand · J joker · C consumable\n"
    "S shop · V voucher · B booster · P pack": (
        "序列 · G 全局 · H 手牌 · J Joker · C 消耗牌\n"
        "S 商店 · V 优惠券 · B 补充包 · P 卡包选项"
    ),
    "LOOPED SIX-BLOCK TRUNK": "循环六块 Transformer 主干",
    "Prelude": "前置块",
    "shared block\nschema": "共享块\n结构",
    "Shared recurrent core  ·  repeat ×2": "共享循环核心 · 重复 ×2",
    "FiLM\nType / Joker\nEffect bias\nSwiGLU": (
        "FiLM\n类型 / Joker\n效果偏置\nSwiGLU"
    ),
    "second pass: x ← x + 0.5 · prelude_state": (
        "第二轮：x ← x + 0.5 · 前置状态"
    ),
    "Coda": "收尾块",
    "final global\nrepresentation": "最终全局\n表征",
    "FiLM condition to every block": "FiLM 条件注入每个 Block",
    "DECISION HEADS": "决策头",
    "Masked policy": "掩码策略头",
    "Play 637 · Discard 637\n"
    "Meta 9 · Unified entity pointer 2,040\n"
    "Joker swaps 31 · Hand swaps 47\n"
    "Target cards 48 + confirm/cancel 2": (
        "出牌 637 · 弃牌 637\n"
        "元动作 9 · 统一实体指针 2,040\n"
        "Joker 交换 31 · 手牌交换 47\n"
        "目标牌 48 + 确认/取消 2"
    ),
    "3,451\nlogits": "3,451\n个 logits",
    "Tactical critic": "战术价值头",
    "64-bin HL-Gauss distribution\n"
    "in-round Play / Discard / Swap decisions": (
        "64 桶 HL-Gauss 分布\n局内出牌 / 弃牌 / 交换决策"
    ),
    "Macro critic": "宏观价值头",
    "64-bin HL-Gauss distribution\n"
    "shop / blind / pack / boundary decisions": (
        "64 桶 HL-Gauss 分布\n商店 / 盲注 / 卡包 / 边界决策"
    ),
    "illegal logits replaced with -1e9\nbefore sampling and PPO": (
        "非法 logits 替换为 -1e9\n在采样和 PPO 前应用"
    ),
    "Entity block detail": "实体 Block 细节",
    "RMSNorm → Q/K/V → per-head RMSNorm → SDPA with additive bias → "
    "head-wise gate → residual": (
        "RMSNorm → Q/K/V → 每头 RMSNorm → 带加性偏置的 SDPA → "
        "分头门控 → 残差"
    ),
    "RMSNorm → SwiGLU (gate_up → SiLU ⊙ value → down) → residual": (
        "RMSNorm → SwiGLU（gate_up → SiLU ⊙ value → down）→ 残差"
    ),
    "Type relation bias": "类型关系偏置",
    "9 source × 9 target × 4 heads": "9 类源 × 9 类目标 × 4 头",
    "Joker relative bias": "Joker 相对位置偏置",
    "63 offsets · ordered Joker zone": "63 个偏移 · 有序 Joker 区域",
    "Semantic Q/K interaction": "语义 Q/K 交互",
    "28 effects → 8 latent dims per head": "28 个效果 → 每头 8 个潜在维度",
    "Optimization split": "优化器划分",
    "Muon  ·  hidden 2D block matrices\n"
    "AdamW  ·  embeddings, norms, FiLM, semantic projections,\n"
    "          attention priors, policy and value heads\n"
    "PRNT LR decay: Muon 1e-3→1.25e-4 / AdamW 5e-4→6.25e-5": (
        "Muon · 隐藏层二维 Block 矩阵\n"
        "AdamW · 嵌入、归一化、FiLM、语义投影、\n"
        "          注意力先验、策略头与价值头\n"
        "PRNT 学习率衰减：Muon 1e-3→1.25e-4 / AdamW 5e-4→6.25e-5"
    ),
    "PPO: 2 epochs · minibatch 8192 · per-bucket microbatch 896→80 · target KL 0.025": (
        "PPO：2 个 epoch · minibatch 8192 · 按桶 microbatch 896→80 · 目标 KL 0.025"
    ),
    "All observations are public player-view information. "
    "Face-down identities and hidden RNG stay masked.": (
        "所有观测均来自公开的 player_view 信息；"
        "背面牌身份与隐藏 RNG 保持掩码。"
    ),
}


def localized(text: str) -> str:
    if not IS_ZH:
        return text
    if text in ZH_TRANSLATIONS:
        return ZH_TRANSLATIONS[text]
    if text.startswith("Block "):
        return f"块 {text.removeprefix('Block ')}"
    return text


def configure_fonts(language: str) -> None:
    global TEXT_FONT, TITLE_FONT
    if language == "zh":
        regular = ROOT / ".cache" / "fonts" / "NotoSansCJKsc-Regular.otf"
        bold = ROOT / ".cache" / "fonts" / "NotoSansCJKsc-Bold.otf"
        missing = [str(path) for path in (regular, bold) if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "Chinese fonts are required for the Chinese diagram: " + ", ".join(missing)
            )
        font_manager.fontManager.addfont(regular)
        font_manager.fontManager.addfont(bold)
        family = font_manager.FontProperties(fname=regular).get_name()
        TEXT_FONT = (family, "DejaVu Sans")
        TITLE_FONT = family
    else:
        TEXT_FONT = ("DejaVu Sans",)
        TITLE_FONT = "DejaVu Serif"

    plt.rcParams.update(
        {
            "font.family": list(TEXT_FONT),
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def rounded(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = PANEL,
    ec: str = LINE,
    lw: float = 1.2,
    radius: float = 0.12,
    alpha: float = 1.0,
    linestyle: str = "solid",
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.025,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        alpha=alpha,
        linestyle=linestyle,
        zorder=2,
    )
    ax.add_patch(patch)
    return patch


def label(
    ax,
    x: float,
    y: float,
    text: str,
    *,
    size: float = 10,
    color: str = INK,
    weight: str = "normal",
    ha: str = "left",
    va: str = "top",
    family: str | tuple[str, ...] | None = None,
    zorder: int = 5,
    rotation: float = 0,
):
    return ax.text(
        x,
        y,
        localized(text),
        fontsize=size,
        color=color,
        fontweight=weight,
        ha=ha,
        va=va,
        family=family or TEXT_FONT,
        zorder=zorder,
        rotation=rotation,
    )


def arrow(ax, x1: float, y1: float, x2: float, y2: float, *, color: str = MUTED, width=1.4):
    patch = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=width,
        color=color,
        shrinkA=2,
        shrinkB=2,
        zorder=3,
    )
    ax.add_patch(patch)
    return patch


def section_tag(ax, x: float, y: float, text: str, color: str):
    rounded(ax, x, y, 0.28, 0.28, fc=color, ec=color, radius=0.14)
    label(
        ax,
        x + 0.14,
        y + 0.14,
        text,
        size=8,
        color=BG,
        weight="bold",
        ha="center",
        va="center",
    )


def input_card(ax, y: float, title: str, detail: str, color: str):
    rounded(ax, 0.42, y, 3.35, 1.08, fc=PANEL)
    rounded(ax, 0.42, y, 0.10, 1.08, fc=color, ec=color, radius=0.05)
    label(ax, 0.66, y + 0.78, title, size=12, weight="bold")
    label(ax, 0.66, y + 0.40, detail, size=8.8, color=MUTED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", choices=("en", "zh"), default="en")
    args = parser.parse_args()
    global IS_ZH
    IS_ZH = args.lang == "zh"
    configure_fonts(args.lang)

    fig, ax = plt.subplots(figsize=(20, 12), facecolor=BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 12)
    ax.axis("off")

    label(ax, 0.42, 11.68, "Joker-Zero v10", size=27, weight="bold", family=TITLE_FONT)
    label(
        ax,
        0.42,
        11.15,
        "Six Transformer Representation  ·  lossless public-state encoding  ·  two-timescale PPO",
        size=11,
        color=MUTED,
    )
    label(
        ax,
        19.58,
        11.58,
        "7,962,712 parameters",
        size=11,
        color=CORAL,
        weight="bold",
        ha="right",
    )
    label(
        ax,
        19.58,
        11.27,
        "255 entity tokens  ·  3,451 actions  ·  observation schema v9",
        size=9.3,
        color=MUTED,
        ha="right",
    )

    section_tag(ax, 0.42, 10.50, "1", CORAL)
    label(ax, 0.80, 10.70, "OBSERVATION", size=10, weight="bold", color=CORAL)
    input_card(
        ax,
        9.20,
        "Global public context",
        "1,315 values · 387 core features\n128 public deck records · 32 ordered Tags",
        CORAL,
    )
    input_card(
        ax,
        7.92,
        "Entity token stream",
        "255 entity slots + 1 global = 256 max\n"
        "active tokens compacted into fixed buckets",
        CORAL,
    )
    input_card(
        ax,
        6.64,
        "Exact play previews",
        "637 × 16 legal hand subsets\nlow/high roll bounds, clear chance",
        CORAL,
    )
    input_card(
        ax,
        5.36,
        "Action mask",
        "3,451 binary legal-action flags\napplied before policy sampling",
        CORAL,
    )

    section_tag(ax, 4.10, 10.50, "2", SAGE)
    label(ax, 4.48, 10.70, "STRUCTURED ENCODING", size=10, weight="bold", color=SAGE)
    rounded(ax, 4.12, 8.52, 3.45, 1.72, fc=SAGE_LIGHT, ec="#CAD6C4")
    label(ax, 4.35, 9.98, "Global token", size=12, weight="bold")
    label(
        ax,
        4.35,
        9.63,
        "387 core context → MLP\n128 × 7 public deck set → masked pooled encoder\n"
        "set summary + core context → RMSNorm",
        size=8.7,
        color=INK,
    )

    rounded(ax, 4.12, 6.52, 3.45, 1.76, fc=SAGE_LIGHT, ec="#CAD6C4")
    label(ax, 4.35, 7.98, "Entity embeddings", size=12, weight="bold")
    label(
        ax,
        4.35,
        7.64,
        "kind + center + content + slot + dynamic features\n"
        "Hand unordered · Joker ordered\n"
        "active tokens → buckets 12/16/24/32/48/64/80/96/116/128/160/192/224/256",
        size=8.5,
        color=INK,
    )

    rounded(ax, 4.12, 5.25, 3.45, 1.04, fc=PANEL)
    label(ax, 4.35, 6.03, "Semantic effect vector", size=11, weight="bold")
    label(
        ax,
        4.35,
        5.68,
        "28 public effects: scoring, economy, copy,\n"
        "modification, randomness, synergy, perishable urgency",
        size=8.2,
        color=MUTED,
    )

    rounded(ax, 4.12, 3.58, 3.45, 1.40, fc=OCHRE_LIGHT, ec="#E4CFA9")
    label(ax, 4.35, 4.73, "Run-condition vector", size=11, weight="bold")
    label(
        ax,
        4.35,
        4.38,
        "Stake + Deck + Boss + target/center context\n"
        "3 blind choices + states + Tags + Orbital hands\n"
        "32 held Tags in trigger order",
        size=8.0,
        color=INK,
    )

    # Sequence strip. Keep it fully inside the lower-left column, clear of both insets.
    seq_y = 3.34
    seq_h = 0.22
    x = 4.12
    segments = [
        ("G", 0.20, OCHRE),
        ("H48", 0.64, CORAL),
        ("J32", 0.38, SAGE),
        ("C126", 0.30, BLUE),
        ("S6", 0.24, "#9B7B93"),
        ("V33", 0.62, "#8A7657"),
        ("B4", 0.21, "#7B8FA1"),
        ("P6", 0.25, "#8F8A70"),
    ]
    for text, width, color in segments:
        rounded(ax, x, seq_y, width, seq_h, fc=color, ec=color, radius=0.06)
        label(
            ax,
            x + width / 2,
            seq_y + seq_h / 2,
            text,
            size=6.2,
            color=BG,
            weight="bold",
            ha="center",
            va="center",
        )
        x += width + 0.02
    label(
        ax,
        4.12,
        3.18,
        "Sequence  ·  G global · H hand · J joker · C consumable\n"
        "S shop · V voucher · B booster · P pack",
        size=6.7,
        color=MUTED,
    )

    # Arrows into trunk.
    arrow(ax, 3.79, 9.74, 4.12, 9.74, color=CORAL)
    arrow(ax, 3.79, 8.46, 4.12, 7.95, color=CORAL)
    arrow(ax, 7.57, 9.38, 8.05, 9.38, color=SAGE)
    arrow(ax, 7.57, 7.42, 8.05, 7.96, color=SAGE)
    arrow(ax, 7.57, 4.22, 8.05, 7.80, color=OCHRE)

    section_tag(ax, 7.95, 10.50, "3", OCHRE)
    label(ax, 8.33, 10.70, "LOOPED SIX-BLOCK TRUNK", size=10, weight="bold", color=OCHRE)

    block_y = 7.82
    block_h = 2.28
    rounded(ax, 8.02, block_y, 1.12, block_h, fc=OCHRE_LIGHT, ec="#DEC59B")
    label(ax, 8.58, block_y + 1.74, "Prelude", size=10, weight="bold", ha="center")
    label(ax, 8.58, block_y + 1.30, "Block 0", size=8.8, color=MUTED, ha="center")
    label(ax, 8.58, block_y + 0.70, "shared block\nschema", size=8.2, color=INK, ha="center")

    arrow(ax, 9.14, 8.96, 9.46, 8.96, color=OCHRE)
    rounded(ax, 9.43, 7.34, 5.05, 3.12, fc="#FAF8F2", ec=OCHRE, lw=1.4, linestyle="dashed")
    label(
        ax,
        9.62,
        10.22,
        "Shared recurrent core  ·  repeat ×2",
        size=9.3,
        weight="bold",
        color=OCHRE,
    )

    core_xs = [9.60, 10.82, 12.04, 13.26]
    for index, bx in enumerate(core_xs, start=1):
        rounded(ax, bx, 8.00, 1.04, 1.62, fc=OCHRE_LIGHT, ec="#DEC59B")
        label(ax, bx + 0.52, 9.25, f"Block {index}", size=9.4, weight="bold", ha="center")
        label(
            ax,
            bx + 0.52,
            8.69,
            "FiLM\nType / Joker\nEffect bias\nSwiGLU",
            size=7.4,
            color=MUTED,
            ha="center",
        )
        if index < 4:
            arrow(ax, bx + 1.04, 8.80, bx + 1.18, 8.80, color=OCHRE, width=1.0)

    # Loop-back arrow and injection note.
    loop = FancyArrowPatch(
        (14.20, 7.64),
        (9.70, 7.64),
        connectionstyle="arc3,rad=-0.30",
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.35,
        color=SAGE,
        zorder=3,
    )
    ax.add_patch(loop)
    label(
        ax,
        11.95,
        7.00,
        "second pass: x ← x + 0.5 · prelude_state",
        size=8.2,
        color=SAGE,
        weight="bold",
        ha="center",
    )

    arrow(ax, 14.48, 8.96, 14.86, 8.96, color=OCHRE)
    rounded(ax, 14.83, block_y, 1.15, block_h, fc=OCHRE_LIGHT, ec="#DEC59B")
    label(ax, 15.40, block_y + 1.74, "Coda", size=10, weight="bold", ha="center")
    label(ax, 15.40, block_y + 1.30, "Block 5", size=8.8, color=MUTED, ha="center")
    label(ax, 15.40, block_y + 0.70, "final global\nrepresentation", size=8.2, ha="center")

    # Conditioning feed to every block.
    cond_arrow = FancyArrowPatch(
        (7.57, 4.28),
        (9.45, 7.55),
        arrowstyle="-|>",
        mutation_scale=12,
        linewidth=1.45,
        color=SAGE,
        connectionstyle="arc3,rad=-0.08",
        zorder=3,
    )
    ax.add_patch(cond_arrow)
    label(
        ax,
        8.36,
        5.55,
        "FiLM condition to every block",
        size=8.5,
        color=SAGE,
        weight="bold",
        rotation=38,
    )

    section_tag(ax, 16.12, 10.50, "4", BLUE)
    label(ax, 16.50, 10.70, "DECISION HEADS", size=10, weight="bold", color=BLUE)
    arrow(ax, 15.98, 8.96, 16.42, 8.96, color=BLUE)

    rounded(ax, 16.42, 8.22, 3.15, 1.94, fc=BLUE_LIGHT, ec="#BDD0D9")
    label(ax, 16.68, 9.85, "Masked policy", size=12.5, weight="bold")
    label(
        ax,
        16.68,
        9.48,
        "Play 637 · Discard 637\n"
        "Meta 9 · Unified entity pointer 2,040\n"
        "Joker swaps 31 · Hand swaps 47\n"
        "Target cards 48 + confirm/cancel 2",
        size=8.2,
    )
    label(
        ax,
        19.34,
        8.55,
        "3,451\nlogits",
        size=10.2,
        color=BLUE,
        weight="bold",
        ha="right",
    )

    rounded(ax, 16.42, 6.25, 3.15, 1.52, fc=CORAL_LIGHT, ec="#E8C6BA")
    label(ax, 16.68, 7.45, "Tactical critic", size=11.5, weight="bold")
    label(
        ax,
        16.68,
        7.11,
        "64-bin HL-Gauss distribution\nin-round Play / Discard / Swap decisions",
        size=8.1,
        color=MUTED,
    )
    label(ax, 19.34, 6.54, "V_tac", size=9.3, color=CORAL, weight="bold", ha="right")

    rounded(ax, 16.42, 4.45, 3.15, 1.52, fc=SAGE_LIGHT, ec="#C9D7C2")
    label(ax, 16.68, 5.65, "Macro critic", size=11.5, weight="bold")
    label(
        ax,
        16.68,
        5.31,
        "64-bin HL-Gauss distribution\nshop / blind / pack / boundary decisions",
        size=8.1,
        color=MUTED,
    )
    label(ax, 19.34, 4.74, "V_mac", size=9.3, color=SAGE, weight="bold", ha="right")

    rounded(ax, 16.42, 3.08, 3.15, 1.05, fc=PANEL)
    label(ax, 16.68, 3.84, "Action mask", size=10.5, weight="bold")
    label(
        ax,
        16.68,
        3.47,
        "illegal logits replaced with -1e9\nbefore sampling and PPO",
        size=8.0,
        color=MUTED,
    )

    # Block details inset.
    rounded(ax, 8.02, 0.74, 7.96, 3.00, fc="#FBFAF5", ec=LINE)
    label(ax, 8.30, 3.43, "Entity block detail", size=11.5, weight="bold")
    label(
        ax,
        8.30,
        3.08,
        "RMSNorm → Q/K/V → per-head RMSNorm → SDPA with additive bias → head-wise gate → residual",
        size=8.0,
        color=MUTED,
    )
    label(
        ax,
        8.30,
        2.68,
        "RMSNorm → SwiGLU (gate_up → SiLU ⊙ value → down) → residual",
        size=8.0,
        color=MUTED,
    )
    rounded(ax, 8.30, 1.53, 2.22, 0.76, fc=OCHRE_LIGHT, ec="#DEC59B")
    label(ax, 9.41, 1.99, "Type relation bias", size=8.2, weight="bold", ha="center")
    label(ax, 9.41, 1.70, "9 source × 9 target × 4 heads", size=7.4, color=MUTED, ha="center")
    rounded(ax, 10.72, 1.53, 2.22, 0.76, fc=OCHRE_LIGHT, ec="#DEC59B")
    label(ax, 11.83, 1.99, "Joker relative bias", size=8.2, weight="bold", ha="center")
    label(ax, 11.83, 1.70, "63 offsets · ordered Joker zone", size=7.4, color=MUTED, ha="center")
    rounded(ax, 13.14, 1.53, 2.45, 0.76, fc=OCHRE_LIGHT, ec="#DEC59B")
    label(ax, 14.36, 1.99, "Semantic Q/K interaction", size=8.2, weight="bold", ha="center")
    label(
        ax,
        14.36,
        1.70,
        "28 effects → 8 latent dims per head",
        size=7.4,
        color=MUTED,
        ha="center",
    )

    # Optimization and summary strip.
    rounded(ax, 0.42, 0.74, 7.15, 2.05, fc="#FBFAF5", ec=LINE)
    label(ax, 0.72, 2.52, "Optimization split", size=11.5, weight="bold")
    label(
        ax,
        0.72,
        2.16,
        "Muon  ·  hidden 2D block matrices\n"
        "AdamW  ·  embeddings, norms, FiLM, semantic projections,\n"
        "          attention priors, policy and value heads\n"
        "PRNT LR decay: Muon 1e-3→1.25e-4 / AdamW 5e-4→6.25e-5",
        size=8.6,
        color=INK,
    )
    label(
        ax,
        0.72,
        1.02,
        "PPO: 2 epochs · minibatch 8192 · per-bucket microbatch 896→80 · target KL 0.025",
        size=8.1,
        color=MUTED,
    )

    label(
        ax,
        19.58,
        0.42,
        "All observations are public player-view information. "
        "Face-down identities and hidden RNG stay masked.",
        size=7.6,
        color=MUTED,
        ha="right",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_zh" if IS_ZH else ""
    stem = OUT_DIR / f"six_transformer_v10_architecture{suffix}"
    fig.savefig(
        stem.with_suffix(".png"),
        dpi=220,
        bbox_inches="tight",
        pad_inches=0.18,
        facecolor=fig.get_facecolor(),
    )
    fig.savefig(
        stem.with_suffix(".pdf"),
        bbox_inches="tight",
        pad_inches=0.18,
        facecolor=fig.get_facecolor(),
    )
    fig.savefig(
        stem.with_suffix(".svg"),
        bbox_inches="tight",
        pad_inches=0.18,
        facecolor=fig.get_facecolor(),
    )
    plt.close(fig)
    print(stem.with_suffix(".png"))
    print(stem.with_suffix(".pdf"))
    print(stem.with_suffix(".svg"))


if __name__ == "__main__":
    main()
