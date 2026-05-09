import uuid
from datetime import datetime
from utils.embedder import embed_batch
import numpy as np

RESUME_KEYWORDS = [
    "continue", "resume", "where did i stop", "pick up",
    "carry on", "where were we", "last time", "yesterday",
    "do you remember", "what did i", "we discussed", "previous",
    "remember", "last conversation", "last chat", "past chat",
    "recall", "history", "before", "earlier", "last session",
    "what did we", "what was", "first question", "last question",
    "asked", "question", "discussed", "talked about",
]

def route(query: str) -> list:
    q = query.lower()
    layers = ["vector", "logs", "episodic"]
    if any(k in q for k in RESUME_KEYWORDS):
        layers.append("episodic_resume")
    if any(k in q for k in ["how does", "relation", "connect", "between",
                              "difference", "compare", "related"]):
        layers.append("graph")
    return list(dict.fromkeys(layers))

def retrieve(query, vm, ep, gm, lg):
    layers = route(query)

    # Always get the last session
    retrieval = {}
    last = ep.get_last()
    if last:
        retrieval["episodic_resume"] = last

    # Semantic search across past sessions
    similar = ep.search_similar(query, top_k=3)
    if similar:
        retrieval["episodic"] = similar

    # Vector store search
    vecs = vm.search(query, top_k=5)
    if vecs:
        retrieval["vector"] = vecs

    if "graph" in layers:
        g = gm.query(query)
        if g:
            retrieval["graph"] = g

    return build_context(retrieval, query)

def build_context(retrieval, query=""):
    parts = []
    sources = []

    # Last session — most important for cross-session recall
    if retrieval.get("episodic_resume"):
        ep_data = retrieval["episodic_resume"]
        ts      = ep_data.get("time", "")[:16]
        summary = ep_data.get("summary", "")[:400]
        dialogue = ep_data.get("content", "")[:800]
        parts.append(
            f"LAST SESSION ({ts}):\n"
            f"  Summary: {summary}\n"
            f"  Dialogue:\n{dialogue}"
        )
        sources.append("episodic")

    # Other past sessions
    if retrieval.get("episodic"):
        joined = "\n---\n".join(e[:400] for e in retrieval["episodic"][:2])
        parts.append(f"OTHER PAST SESSIONS:\n{joined}")
        if "episodic" not in sources:
            sources.append("episodic")

    # Vector memory
    if retrieval.get("vector"):
        vecs = retrieval["vector"]
        if query and len(vecs) > 1:
            vecs = rerank(query, vecs)
        joined = "\n".join(v[:250] for v in vecs[:3])
        parts.append(f"RELATED MEMORY:\n{joined}")
        sources.append("vector-rag")

    if retrieval.get("graph"):
        g = "\n".join(retrieval["graph"][:2])
        parts.append(f"KNOWLEDGE LINKS:\n{g}")
        sources.append("graph-rag")

    context_str = "\n\n".join(parts)[:3000]
    return context_str, sources

def rerank(query, docs):
    try:
        embs = embed_batch([query] + docs)
        q, ds = embs[0], embs[1:]
        scores = [
            float(np.dot(q, d) / (np.linalg.norm(q) * np.linalg.norm(d) + 1e-8))
            for d in ds
        ]
        return [d for _, d in sorted(zip(scores, docs), reverse=True)]
    except:
        return docs

def auto_save(session_id, messages, ep, vm, invoke_fn):
    """Save session after every exchange."""
    if len(messages) < 2:
        return
    dialogue = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in messages)
    last_user = next(
        (m["content"][:120] for m in reversed(messages) if m["role"] == "user"),
        "general"
    )
    summary = (
        f"Session {datetime.now():%Y-%m-%d %H:%M} | "
        f"{len(messages)} msgs | Last topic: {last_user}"
    )
    # LLM summary when we have enough messages
    if len(messages) >= 4:
        try:
            s = invoke_fn(
                f"Summarize this conversation in 2-3 sentences, listing every topic and question asked:\n{dialogue[:1000]}\nSummary:",
                "List ALL topics discussed. Be specific. Include any code, questions, or subjects mentioned."
            )
            if s and len(s) > 20:
                summary = s
        except:
            pass

    from utils.entity_extractor import extract_entities
    topics = extract_entities(dialogue)[:8]
    ep.upsert(session_id, summary, dialogue, topics)

    # Also store full dialogue in vector store
    try:
        vm.add(
            dialogue[-800:],
            {"id": str(uuid.uuid4()), "session": session_id, "type": "session_save"}
        )
    except:
        pass
