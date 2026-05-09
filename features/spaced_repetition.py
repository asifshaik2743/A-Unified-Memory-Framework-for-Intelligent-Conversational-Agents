from datetime import datetime
from config import FORGETTING_THRESHOLD_DAYS


def get_due_topics(exec_logger) -> list[dict]:
    rows = exec_logger.get_all_user_messages()
    if not rows:
        return []

    # Group by content prefix to deduplicate topics
    topic_last_seen: dict[str, str] = {}
    for row in rows:
        key = row["content"][:50].lower().strip()
        topic_last_seen[key] = row["time"]

    now = datetime.now()
    due = []
    for topic_key, last_time in topic_last_seen.items():
        try:
            last_dt = datetime.fromisoformat(last_time)
            days_ago = (now - last_dt).days
            if days_ago >= FORGETTING_THRESHOLD_DAYS:
                due.append({
                    "topic": topic_key[:60],
                    "days_ago": days_ago,
                    "urgency": "high" if days_ago > 7 else "medium"
                })
        except Exception:
            continue

    return sorted(due, key=lambda x: x["days_ago"], reverse=True)[:5]


def format_due_alert(due_topics: list[dict]) -> str:
    if not due_topics:
        return ""
    lines = ["Topics due for review (spaced repetition):"]
    for t in due_topics:
        urgency_marker = "!" if t["urgency"] == "high" else "-"
        lines.append(
            f"  {urgency_marker} '{t['topic']}' "
            f"— last seen {t['days_ago']} day(s) ago"
        )
    return "\n".join(lines)
