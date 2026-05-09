import sqlite3, numpy as np, json
try:
    import faiss
except ImportError:
    import sys, subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "faiss-cpu", "--quiet"])
    import faiss
from datetime import datetime
from utils.embedder import embed_np
from config import EPISODIC_DB

class EpisodicMemory:
    def __init__(self):
        self.conn = sqlite3.connect(EPISODIC_DB, check_same_thread=False)
        self.conn.execute("""CREATE TABLE IF NOT EXISTS episodes(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT, summary TEXT, content TEXT,
            timestamp TEXT, confidence INTEGER DEFAULT 3,
            topics TEXT DEFAULT '[]', embedding BLOB)""")
        self.conn.commit()

    def upsert(self, session_id, summary, dialogue, topics):
        emb = embed_np(summary).tobytes()
        ex  = self.conn.execute(
            "SELECT id FROM episodes WHERE session_id=?", (session_id,)).fetchone()
        if ex:
            self.conn.execute(
                "UPDATE episodes SET summary=?,content=?,timestamp=?,topics=?,embedding=? "
                "WHERE session_id=?",
                (summary, dialogue, datetime.now().isoformat(),
                 json.dumps(topics), emb, session_id))
        else:
            self.conn.execute(
                "INSERT INTO episodes(session_id,summary,content,timestamp,confidence,topics,embedding) "
                "VALUES(?,?,?,?,3,?,?)",
                (session_id, summary, dialogue,
                 datetime.now().isoformat(), json.dumps(topics), emb))
        self.conn.commit()

    def search_similar(self, query, top_k=3):
        rows = self.conn.execute(
            "SELECT summary,content,embedding,timestamp FROM episodes "
            "ORDER BY id DESC LIMIT 20").fetchall()
        if not rows: return []
        q   = embed_np(query)
        emb = np.stack([np.frombuffer(r[2], np.float32) for r in rows])
        idx = faiss.IndexFlatL2(emb.shape[1])
        idx.add(emb)
        _, ii = idx.search(q.reshape(1,-1), min(top_k, len(rows)))
        out = []
        for i in ii[0]:
            if i < len(rows):
                ts = rows[i][3][:10] if rows[i][3] else ""
                out.append(f"[Session {ts}] {rows[i][0][:80]}\n{rows[i][1][:300]}")
        return out

    def get_last(self):
        r = self.conn.execute(
            "SELECT session_id,summary,content,timestamp,confidence "
            "FROM episodes ORDER BY id DESC LIMIT 1").fetchone()
        return {"session":r[0],"summary":r[1],"content":r[2],
                "time":r[3],"confidence":r[4]} if r else {}

    def get_all(self):
        rows = self.conn.execute(
            "SELECT session_id,summary,timestamp,confidence,topics "
            "FROM episodes ORDER BY id DESC").fetchall()
        return [{"session":r[0],"summary":r[1],"time":r[2],
                 "confidence":r[3],"topics":json.loads(r[4] or "[]")}
                for r in rows]

    def update_confidence(self, sid, score):
        self.conn.execute(
            "UPDATE episodes SET confidence=? WHERE session_id=?", (score, sid))
        self.conn.commit()

    def get_stats(self):
        total = self.conn.execute("SELECT COUNT(*) FROM episodes").fetchone()[0]
        avg   = self.conn.execute("SELECT AVG(confidence) FROM episodes").fetchone()[0]
        return {"total_sessions":total,"avg_confidence":round(avg or 0,1)}
