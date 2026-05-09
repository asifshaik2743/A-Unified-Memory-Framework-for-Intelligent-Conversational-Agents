import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
from datetime import datetime
import io


PURPLE = "#7F77DD"
TEAL   = "#1D9E75"
AMBER  = "#BA7517"
GRAY   = "#888780"


def _fig_to_pil(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                dpi=120, facecolor="white")
    buf.seek(0)
    plt.close(fig)
    from PIL import Image
    return Image.open(buf).copy()


def plot_daily_activity(exec_logger):
    rows = exec_logger.get_timeline()
    if not rows:
        return _empty_fig("No activity yet")
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(df["date"], df["count"], color=PURPLE, alpha=0.85, width=0.6)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    plt.xticks(rotation=30, fontsize=9)
    ax.set_ylabel("Messages", fontsize=9)
    ax.set_title("Daily learning activity", fontsize=11, fontweight="500")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return _fig_to_pil(fig)


def plot_memory_layer_usage(usage: dict):
    labels = list(usage.keys())
    values = list(usage.values())
    has_data = any(values)
    if not has_data:
        values = [1] * len(labels)
        
    colors = [PURPLE, AMBER, TEAL, GRAY]
    fig, ax = plt.subplots(figsize=(4, 4))
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, colors=colors[:len(labels)],
        autopct="%1.0f%%" if has_data else lambda p: "0%", startangle=140,
        textprops={"fontsize": 10}
    )
    ax.set_title("Memory layer usage", fontsize=11, fontweight="500")
    plt.tight_layout()
    return _fig_to_pil(fig)


def plot_confidence_over_time(episodic_mem):
    sessions = episodic_mem.get_all()
    if not sessions:
        return _empty_fig("No sessions yet")
    times = [s["time"][:10] for s in reversed(sessions)]
    confs = [s["confidence"] for s in reversed(sessions)]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.plot(times, confs, color=TEAL, marker="o",
            linewidth=2, markersize=6)
    ax.fill_between(range(len(confs)), confs,
                    alpha=0.15, color=TEAL)
    ax.set_ylim(0, 5.5)
    ax.set_yticks([1, 2, 3, 4, 5])
    ax.set_ylabel("Confidence (1–5)", fontsize=9)
    ax.set_title("Confidence over sessions", fontsize=11, fontweight="500")
    plt.xticks(rotation=30, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return _fig_to_pil(fig)


def _empty_fig(msg: str):
    fig, ax = plt.subplots(figsize=(5, 2))
    ax.text(0.5, 0.5, msg, ha="center", va="center",
            fontsize=11, color=GRAY, transform=ax.transAxes)
    ax.axis("off")
    plt.tight_layout()
    return _fig_to_pil(fig)
