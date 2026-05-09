import sqlite3, json
from datetime import datetime
from config import EXEC_LOG_DB

class ExecLogger:
    def __init__(self):
        self.conn = sqlite3.connect(EXEC_LOG_DB, check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS logs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT, session TEXT, role TEXT,
            content TEXT, metadata TEXT DEFAULT '{}')""")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_s ON logs(session)")
        self.conn.commit()

    def log(self, role, content, session="", meta=None):
        self.conn.execute(
            "INSERT INTO logs(timestamp,session,role,content,metadata) VALUES(?,?,?,?,?)",
            (datetime.now().isoformat(), session, role, content,
             json.dumps(meta or {})))
        self.conn.commit()

    def get_recent(self, n=8):
        rows = self.conn.execute(
            "SELECT timestamp,role,content FROM logs ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
        return [{"time":r[0],"role":r[1],"content":r[2]} for r in reversed(rows)]

    def get_history_for_llm(self, n=6):
        rows = self.conn.execute(
            "SELECT role,content FROM logs ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
        return [{"role":r[0],"content":r[1]} for r in reversed(rows)]

    def search_keyword(self, kw, limit=5):
        rows = self.conn.execute(
            "SELECT timestamp,role,content FROM logs WHERE content LIKE ? "
            "ORDER BY id DESC LIMIT ?", (f"%{kw}%", limit)).fetchall()
        return [{"time":r[0],"role":r[1],"content":r[2]} for r in rows]

    def get_timeline(self):
        rows = self.conn.execute(
            "SELECT DATE(timestamp) day, GROUP_CONCAT(content,'|') topics, COUNT(*) n "
            "FROM logs WHERE role='user' GROUP BY DATE(timestamp) ORDER BY day"
        ).fetchall()
        return [{"date":r[0],"topics":(r[1] or "")[:160],"count":r[2]} for r in rows]

    def get_stats(self):
        total = self.conn.execute("SELECT COUNT(*) FROM logs").fetchone()[0]
        user  = self.conn.execute("SELECT COUNT(*) FROM logs WHERE role='user'").fetchone()[0]
        days  = self.conn.execute("SELECT COUNT(DISTINCT DATE(timestamp)) FROM logs").fetchone()[0]
        return {"total":total,"user_messages":user,"active_days":days}
    def get_all_user_messages(self):
        rows = self.conn.execute(
            "SELECT timestamp, content FROM logs WHERE role='user' ORDER BY id"
        ).fetchall()
        return [{"time": r[0], "content": r[1]} for r in rows]

    def get_all_history(self, limit=100):
        """Return ALL messages across all sessions, newest first then reversed."""
        rows = self.conn.execute(
            "SELECT timestamp,role,content,session FROM logs "
            "ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [{"time": r[0], "role": r[1], "content": r[2], "session": r[3]}
                for r in reversed(rows)]

