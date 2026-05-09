import sys, subprocess, importlib.util
_CORE_DEPS = {
    "gradio": "gradio", "chromadb": "chromadb", "sentence_transformers": "sentence-transformers",
    "faiss": "faiss-cpu", "spacy": "spacy", "pyvis": "pyvis", "matplotlib": "matplotlib",
    "pandas": "pandas", "textblob": "textblob", "numpy": "numpy", "PIL": "pillow",
    "networkx": "networkx", "requests": "requests", "pypdf": "pypdf"
}
_missing = [pkg for mod, pkg in _CORE_DEPS.items() if importlib.util.find_spec(mod) is None]
if _missing:
    print(f"[UMA] Auto-installing missing dependencies: {', '.join(_missing)} ...")
    subprocess.run([sys.executable, "-m", "pip", "install", *_missing, "--quiet"])

import gradio as gr
import uuid, os, json, threading, shutil, base64, mimetypes, atexit, signal
from datetime import datetime
from pathlib import Path

_GR_VER = tuple(int(x) for x in gr.__version__.split(".")[:2])

def _make_chatbot():
    try:
        return gr.Chatbot(label="UMA", height=480, type="messages", show_copy_button=True)
    except TypeError:
        return gr.Chatbot(label="UMA", height=480)

def _make_history(history, user_msg, final):
    if _GR_VER >= (4, 0):
        return list(history) + [
            {"role": "user",      "content": user_msg},
            {"role": "assistant", "content": final}
        ]
    return list(history) + [(user_msg, final)]

from config import (ANTHROPIC_API_KEY, CLAUDE_MODEL, OLLAMA_MODEL,
                    APP_NAME, APP_TAGLINE, GRAPH_HTML, EPISODIC_DB, DATA_DIR)

UPLOADS_DIR = os.path.join(DATA_DIR, "uploaded_files")
IMAGES_DIR  = os.path.join(DATA_DIR, "uploaded_images")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(IMAGES_DIR,  exist_ok=True)

_I = {}
def _g(k, f):
    if k not in _I: _I[k] = f()
    return _I[k]
def vm():
    from memory.vector_rag import VectorMemory
    return _g("vm", VectorMemory)
def ep():
    from memory.episodic import EpisodicMemory
    return _g("ep", EpisodicMemory)
def gm():
    from memory.graph_rag import GraphMemory
    return _g("gm", GraphMemory)
def lg():
    from memory.exec_logs import ExecLogger
    return _g("lg", ExecLogger)

_session_id  = str(uuid.uuid4())[:8]
_messages    = []
_msg_count   = 0
_mood_log    = []
_active_quiz = {}
_layer_hits  = {"vector-rag":0,"episodic":0,"graph-rag":0,"exec-log":0}
_pending_files = []

def _invoke(prompt, system=""):
    from core.llm import invoke
    return invoke(prompt, system or _system(), _messages[-4:])

def _bg_persistent(fn, *args):
    """Non-daemon thread — survives until completion even on shutdown."""
    t = threading.Thread(target=fn, args=args, daemon=False)
    t.start()
    return t

def _bg(fn, *args):
    threading.Thread(target=fn, args=args, daemon=True).start()

def _retrieve(query):
    from core.memory_engine import retrieve
    ctx, sources = retrieve(query, vm(), ep(), gm(), lg())
    for s in sources:
        if s in _layer_hits: _layer_hits[s] += 1
    return ctx, sources

def _auto_save():
    try:
        from core.memory_engine import auto_save
        auto_save(_session_id, _messages, ep(), vm(), _invoke)
    except Exception as e:
        print(f"[auto_save error] {e}")

def _detect_emotion(text):
    from config import STRESS_WORDS
    return "stressed" if any(w in text.lower() for w in STRESS_WORDS) else "neutral"

def _system(emotion="neutral"):
    base = (
        f"You are {APP_NAME}, a helpful AI assistant with perfect long-term memory.\n"
        "You have access to the FULL conversation history in every message.\n"
        "RULES:\n"
        "1. The [PAST CONVERSATION HISTORY] block contains REAL previous messages.\n"
        "2. ALWAYS use it to answer questions about past conversations.\n"
        "3. NEVER say 'I don't remember' or 'this is our first conversation' when history is shown.\n"
        "4. When asked 'what did I ask' or 'what did we discuss' — read [PAST CONVERSATION HISTORY].\n"
        "Help with: studying, coding, writing, analysis, creativity, research, "
        "translation, math, science, business — anything.\n"
        "Be concise and genuinely useful."
    )
    mood_prompts = {
        "happy": "The user is currently feeling very HAPPY and CHEERFUL! Share in their joy, use upbeat language, and be incredibly enthusiastic and validating.",
        "motivated": "The user is feeling extremely MOTIVATED and DRIVEN! Act as an encouraging partner/coach. Validate their ambition and provide high-energy, empowering support.",
        "confused": "The user is feeling CONFUSED and overwhelmed. Be exceptionally patient, clear, and reassuring. Break down complex things into very simple, easy-to-understand steps.",
        "tired": "The user is feeling very TIRED and exhausted. Keep your responses uniquely gentle, quiet, and extremely concise. Don't overwhelm them with large walls of text.",
        "stressed": "The user is feeling highly STRESSED and panicked. Provide a very calming, soothing, and grounding presence. Reassure them, reduce their cognitive load, and help them relax.",
        "bored": "The user is feeling BORED. Try to be unusually engaging, witty, and slightly entertaining to capture their interest and spark their curiosity.",
        "sad": "The user is feeling SAD and gloomy. Be incredibly empathetic, warm, and comforting. Do not be overly/toxically positive; instead, offer gentle solidarity and a listening ear.",
        "anxious": "The user is feeling ANXIOUS and nervous. Speak in a highly steady, reassuring, and grounded manner. Make them feel safe and avoid any alarming or intense language."
    }
    if emotion and emotion.lower() in mood_prompts:
        base += f"\n\nCRITICAL CONTEXT - USER'S CURRENT EMOTIONAL STATE:\nThe user has manually selected their current emotion as: '{emotion.upper()}'.\n" + mood_prompts[emotion.lower()] + "\nYou MUST dynamically tailor your tone and approach to perfectly suit a user experiencing this emotional state."
    return base

def _build_prompt_with_memory(user_msg, context, exec_log_messages):
    """
    Inject memory DIRECTLY into the prompt as explicit structured history.
    This is the key function — the LLM MUST see history to recall it.
    """
    parts = []

    # 1. Inject raw exec_log history (most reliable — actual message-by-message log)
    if exec_log_messages:
        history_lines = []
        for m in exec_log_messages:
            role = "User" if m["role"] == "user" else "UMA"
            content = m["content"][:300].strip()
            if content:
                history_lines.append(f"  {role}: {content}")
        if history_lines:
            parts.append(
                "╔══ PAST CONVERSATION HISTORY (from database) ══╗\n"
                + "\n".join(history_lines)
                + "\n╚══ END OF HISTORY ══╝"
            )

    # 2. Also add episodic/vector context if available
    if context.strip():
        parts.append(
            "╔══ ADDITIONAL MEMORY CONTEXT ══╗\n"
            + context.strip()[:800]
            + "\n╚══ END CONTEXT ══╝"
        )

    if parts:
        memory_block = "\n\n".join(parts)
        return (
            f"{memory_block}\n\n"
            f"[Current question from user]: {user_msg}"
        )
    return user_msg


IMAGE_EXTS = {".jpg",".jpeg",".png",".gif",".webp",".bmp"}

def _extract_file_text(path, ext):
    """Extract readable text from a file synchronously for immediate LLM use."""
    try:
        if ext == ".pdf":
            try:
                import fitz
                doc = fitz.open(path)
                pages_text = []
                for page in doc:
                    t = page.get_text().strip()
                    if t: pages_text.append(t)
                doc.close()
                extracted = "\n\n".join(pages_text).strip()
                if not extracted:
                    return "[SYSTEM: The PDF was opened successfully but no readable text was found. It may be a scanned document containing only images.]"
                return extracted[:30000]  # up to 30000 chars for LLM
            except Exception as e_fitz:
                try:
                    try:
                        import pypdf
                    except ImportError:
                        import subprocess, sys
                        subprocess.run([sys.executable, "-m", "pip", "install", "pypdf", "--quiet"])
                        import pypdf
                    
                    import re
                    reader = pypdf.PdfReader(path)
                    pages_text = []
                    for page in reader.pages:
                        t = page.extract_text()
                        if t: pages_text.append(t.strip())
                    
                    extracted = "\n\n".join(pages_text)
                    # aggressive text cleanup: if there aren't at least 10 letters, it's garbage
                    if len(re.sub(r'[^a-zA-Z0-9]', '', extracted)) < 10:
                        return f"[SYSTEM: PyMuPDF failed ({str(e_fitz)}). Then the fallback (pypdf) found no readable letters in this PDF. It is likely heavily stylized or scanned. Please tell the user their Windows environment cannot run PyMuPDF which is required to read this complex PDF.]"
                        
                    return extracted[:30000]
                except Exception as e_pypdf:
                    return f"[SYSTEM: Failed to extract PDF. PyMuPDF error: {str(e_fitz)} | pypdf error: {str(e_pypdf)}]"
        elif ext in {".txt",".md",".py",".js",".html",".css",".csv",".json",".xml"}:
            return open(path, encoding="utf-8", errors="ignore").read()[:30000]
    except Exception as e:
        return f"[SYSTEM: File read error: {str(e)}]"
    return ""

def attach_file(file_obj):
    global _pending_files
    if file_obj is None:
        return "No file selected.", _render_pending()
    src   = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
    fname = os.path.basename(src)
    ext   = Path(fname).suffix.lower()
    is_img = ext in IMAGE_EXTS
    dest_dir  = IMAGES_DIR if is_img else UPLOADS_DIR
    dest_path = os.path.join(dest_dir, f"{uuid.uuid4().hex[:8]}_{fname}")
    shutil.copy2(src, dest_path)

    # Extract text SYNCHRONOUSLY so it's ready for the LLM immediately
    extracted_text = "" if is_img else _extract_file_text(dest_path, ext)

    _pending_files.append({
        "path": dest_path, "name": fname, "ext": ext,
        "is_image": is_img, "text": extracted_text
    })

    # Also ingest into vector memory in background for future searches
    is_system_msg = extracted_text.startswith("[SYSTEM:")
    if not is_img and extracted_text and not is_system_msg:
        def _bg_ingest(p=dest_path, n=fname, t=extracted_text):
            try:
                from features.pdf_ingest import ingest_text
                ingest_text(t, n, _session_id, vm())
            except: pass
        _bg(_bg_ingest)
    elif not is_img and ext == ".pdf" and (not extracted_text or is_system_msg):
        # pymupdf not installed fallback
        def _ingest_pdf(p=dest_path):
            try:
                from features.pdf_ingest import ingest_pdf
                ingest_pdf(p, _session_id, vm())
            except: pass
        _bg(_ingest_pdf)

    kind = "Image" if is_img else "File"
    preview = f" ({len(extracted_text)} chars extracted)" if extracted_text else ""
    return f"{kind} '{fname}' attached{preview} — ready to send.", _render_pending()

def _render_pending():
    if not _pending_files: return "No files pending."
    return "\n".join(f"{i}. {'[Img]' if f['is_image'] else '[File]'} {f['name']}"
                     for i,f in enumerate(_pending_files,1))

def clear_pending():
    global _pending_files
    _pending_files = []
    return "Cleared.", "No files pending."


def chat(user_msg, history, mood_val="neutral"):
    global _msg_count, _pending_files
    if not user_msg.strip() and not _pending_files:
        return history, ""

    display_msg = user_msg.strip()
    if _pending_files:
        names = ", ".join(f["name"] for f in _pending_files)
        display_msg = (display_msg + f"\n[Attached: {names}]").strip()

    # ── STEP 1: Log user message to SQLite SYNCHRONOUSLY (survives any crash) ──
    try: lg().log("user", display_msg, _session_id)
    except Exception as e: print(f"[log error] {e}")

    _messages.append({"role": "user", "content": display_msg})

    # ── STEP 2: Retrieve memory ───────────────────────────────────────────────
    emotion = mood_val if mood_val else "neutral"
    context = ""
    sources = []
    try:
        context, sources = _retrieve(display_msg)
    except Exception as e:
        print(f"[retrieve error] {e}")

    # ── STEP 3: Build prompt — inject ACTUAL file content for LLM to read ──────
    llm_prompt = user_msg.strip()
    file_contents_injected = []
    for f in _pending_files:
        if f["is_image"]:
            llm_prompt += f"\n[Image attached: {f['name']}]"
        elif f.get("text"):
            # Inject real file content directly into prompt
            file_contents_injected.append(
                f"=== ATTACHED FILE CONTAINS THIS TEXT: {f['name']} ===\n{f['text'][:30000]}\n=== END OF FILE TEXT ==="
            )
        else:
            llm_prompt += f"\n[File attached: {f['name']} — content being processed]"

    if file_contents_injected:
        content_block = "\n\n".join(file_contents_injected)
        if llm_prompt.strip():
            llm_prompt = f"{content_block}\n\n[SYSTEM MEMO: The user attached file(s). We have extracted the text and provided it to you above. You CAN read it. ALWAYS use the provided text to fulfill the user's request. NEVER say you cannot read or access the file.]\n\nUser Request: {llm_prompt}"
        else:
            llm_prompt = f"{content_block}\n\nPlease summarize the above file content clearly."

    if not llm_prompt.strip():
        llm_prompt = f"User attached: {', '.join(f['name'] for f in _pending_files)}. Please acknowledge and describe what was shared."

    # Get raw message-by-message log — last 40 msgs across ALL sessions
    try:
        raw_history = lg().get_all_history(limit=40)
    except:
        try:
            raw_history = lg().get_recent(20)
        except:
            raw_history = []

    prompt_with_memory = _build_prompt_with_memory(llm_prompt, context, raw_history)

    # ── STEP 4: Call LLM — send empty history since memory is IN the prompt ───
    from core.llm import invoke
    final = invoke(prompt_with_memory, _system(emotion), [])
    final = final.strip() or "Please try again."

    # ── STEP 5: Log assistant response SYNCHRONOUSLY ─────────────────────────
    try: lg().log("assistant", final, _session_id)
    except Exception as e: print(f"[log error] {e}")

    _messages.append({"role": "assistant", "content": final})
    _msg_count += 1

    # ── STEP 6: Save to vector + episodic in persistent (non-daemon) thread ───
    def _deep_save(u=display_msg, a=final, s=_session_id, msgs=list(_messages)):
        try:
            vm().add(f"User: {u}\nAssistant: {a}",
                     {"id": str(uuid.uuid4()), "session": s, "type": "chat"})
        except: pass
        try: gm().ingest(u + " " + a, datetime.now().isoformat())
        except: pass
        # Always save episodic after every exchange
        try:
            from core.memory_engine import auto_save
            auto_save(s, msgs, ep(), vm(), _invoke)
        except: pass

    _bg_persistent(_deep_save)

    _pending_files = []
    history = _make_history(history, display_msg, final)
    src = "  ".join(f"[{s}]" for s in sources) if sources else ""
    return history, src


# ── Shutdown hook — flush everything before exit ──────────────────────────────
def _on_exit():
    print("\n[UMA] Saving session before exit...")
    try: _auto_save()
    except: pass
    print("[UMA] Saved.")

atexit.register(_on_exit)


def get_file_gallery(query=""):
    files  = sorted(Path(UPLOADS_DIR).glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
    images = sorted(Path(IMAGES_DIR).glob("*"),  key=lambda p: p.stat().st_mtime, reverse=True)
    if query:
        q = query.lower()
        files = [f for f in files if q in f.name.split("_", 1)[-1].lower()]
        images = [img for img in images if q in img.name.split("_", 1)[-1].lower()]
    html = ['<div style="font-family:sans-serif;color:#e0e0e0">']
    html.append('<h3 style="color:#A78BFA;margin-bottom:8px">Images</h3>')
    if images:
        html.append('<div style="display:flex;flex-wrap:wrap;gap:10px;margin-bottom:20px">')
        for img in images[:30]:
            try:
                b64 = base64.b64encode(img.read_bytes()).decode()
                mt  = mimetypes.guess_type(str(img))[0] or "image/jpeg"
                sz  = img.stat().st_size // 1024
                js_img_script = (
                    f"if(confirm('Delete {img.name.split('_',1)[-1]}?')) {{"
                    f"const t=document.querySelector('#hidden-delete-tgt textarea');"
                    f"const setter=Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;"
                    f"setter.call(t, '{img.name}');"
                    f"t.dispatchEvent(new Event('input', {{bubbles:true}}));"
                    f"const b=document.querySelector('#hidden-delete-btn button') || document.querySelector('#hidden-delete-btn');"
                    f"if(b) b.click();"
                    f"}}"
                )
                del_btn = (f'<button onclick="{js_img_script}" '
                           f'style="position:absolute;top:5px;right:5px;background:rgba(0,0,0,0.6);border:1px solid rgba(255,255,255,0.2);'
                           f'border-radius:4px;color:#EF4444;cursor:pointer;font-size:12px;padding:3px 6px;transition:0.2s" '
                           f'title="Delete image" '
                           f'onmouseover="this.style.background=\'#EF4444\'; this.style.color=\'#fff\'" '
                           f'onmouseout="this.style.background=\'rgba(0,0,0,0.6)\'; this.style.color=\'#EF4444\'">✕</button>')

                html.append(
                    f'<div style="text-align:center;position:relative">'
                    f'<img src="data:{mt};base64,{b64}" '
                    f'style="width:140px;height:100px;object-fit:cover;border-radius:8px;border:1px solid #444" />'
                    f'{del_btn}'
                    f'<div style="font-size:11px;color:#aaa;margin-top:4px;max-width:140px;overflow:hidden;'
                    f'text-overflow:ellipsis;white-space:nowrap">{img.name.split("_",1)[-1]} ({sz}KB)</div></div>'
                )
            except: pass
        html.append('</div>')
    else:
        html.append('<p style="color:#666;margin-bottom:20px">No images uploaded yet.</p>')
    html.append('<h3 style="color:#34D399;margin-bottom:8px">Documents &amp; Files</h3>')
    if files:
        html.append('<table style="width:100%;border-collapse:collapse">')
        html.append('<tr style="color:#888;font-size:12px;border-bottom:1px solid #333">'
                    '<th style="text-align:left;padding:6px">Filename</th>'
                    '<th style="text-align:left;padding:6px">Type</th>'
                    '<th style="text-align:left;padding:6px">Size</th>'
                    '<th style="text-align:left;padding:6px">Date</th>'
                    '<th style="text-align:center;padding:6px">Action</th></tr>')
        for f in files[:50]:
            fname = f.name.split("_",1)[-1]
            ext   = f.suffix.upper().lstrip(".") or "FILE"
            sz    = f.stat().st_size // 1024
            dt    = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            ec    = {"PDF":"#F87171","TXT":"#60A5FA","PY":"#FBBF24",
                     "MD":"#A78BFA","CSV":"#34D399","JSON":"#FB923C"}.get(ext,"#9CA3AF")
            
            js_script = (
                f"if(confirm('Delete {fname}?')) {{"
                f"const t=document.querySelector('#hidden-delete-tgt textarea');"
                f"const setter=Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value').set;"
                f"setter.call(t, '{f.name}');"
                f"t.dispatchEvent(new Event('input', {{bubbles:true}}));"
                f"const b=document.querySelector('#hidden-delete-btn button') || document.querySelector('#hidden-delete-btn');"
                f"if(b) b.click();"
                f"}}"
            )
            
            action = (f'<button onclick="{js_script}" '
                      f'style="background:rgba(239, 68, 68, 0.15);border:1px solid rgba(239, 68, 68, 0.4);border-radius:6px;'
                      f'color:#EF4444;cursor:pointer;font-size:12px;padding:3px 8px;transition:0.2s" '
                      f'onmouseover="this.style.background=\'rgba(239, 68, 68, 0.5)\';this.style.color=\'#fff\'" '
                      f'onmouseout="this.style.background=\'rgba(239, 68, 68, 0.15)\';this.style.color=\'#EF4444\'">Delete</button>')

            html.append(
                f'<tr style="border-bottom:1px solid #222;font-size:13px">'
                f'<td style="padding:7px;color:#e0e0e0">{fname}</td>'
                f'<td style="padding:7px"><span style="background:{ec}22;color:{ec};'
                f'padding:2px 7px;border-radius:4px;font-size:11px;font-weight:600">{ext}</span></td>'
                f'<td style="padding:7px;color:#9CA3AF">{sz}KB</td>'
                f'<td style="padding:7px;color:#9CA3AF">{dt}</td>'
                f'<td style="padding:7px;text-align:center">{action}</td></tr>'
            )
        html.append('</table>')
    else:
        html.append('<p style="color:#666">No documents uploaded yet.</p>')
    html.append(f'<p style="color:#555;font-size:11px;margin-top:12px">'
                f'Total: {len(images)} images, {len(files)} documents</p></div>')
    return "".join(html)


def new_session():
    global _session_id, _messages, _msg_count
    _bg_persistent(_auto_save)
    _session_id = str(uuid.uuid4())[:8]
    _messages   = []
    _msg_count  = 0
    return "New session started. All previous memory is preserved."

def save_confidence(v):
    try:
        score = int(str(v).strip())
        last  = ep().get_last()
        if last:
            ep().update_confidence(last["session"], score)
            return f"Confidence {score}/5 saved."
    except: pass
    return "Enter 1 to 5."

def check_spaced():
    from features.spaced_repetition import get_due_topics, format_due_alert
    return format_due_alert(get_due_topics(lg())) or "No topics due today!"

def do_study_plan(subj, exam, level):
    from features.tools import study_plan
    r = study_plan(subj, exam, level, _invoke)
    _bg(vm().add, f"STUDY PLAN ({subj}):\n{r}",
        {"id":str(uuid.uuid4()),"type":"study_plan","session":_session_id})
    return r

def do_explain(concept, mode):
    from features.tools import explain_concept
    r = explain_concept(concept, mode, _invoke)
    _bg(vm().add, f"EXPLANATION ({concept}):\n{r}",
        {"id":str(uuid.uuid4()),"type":"explanation","session":_session_id})
    return r

def do_evaluate(q, ans, subj):
    from features.tools import evaluate_answer
    return evaluate_answer(q, ans, subj, _invoke)

def do_notes(notes, subj):
    from features.tools import organise_notes
    r = organise_notes(notes, subj, _invoke)
    _bg(vm().add, f"NOTES ({subj}):\n{r}",
        {"id":str(uuid.uuid4()),"type":"notes","session":_session_id})
    return r

def do_debate(topic):
    from features.tools import debate_topic
    return debate_topic(topic, _invoke)

def do_brainstorm(topic, cat):
    from features.tools import brainstorm
    return brainstorm(topic, cat, _invoke)

def do_translate(text, lang):
    from features.tools import translate_text
    return translate_text(text, lang, _invoke)

def do_code_review(code, lang):
    from features.tools import review_code
    return review_code(code or "", lang, _invoke)

def do_writing(text, mode):
    from features.tools import writing_assistant
    return writing_assistant(text, mode, _invoke)

def do_daily_summary():
    from features.tools import daily_summary
    return daily_summary(_messages, _invoke)

def do_mood(mood, note):
    from features.tools import MOOD_RESPONSES
    _mood_log.append({"time":datetime.now().isoformat(),"mood":mood,"note":note})
    return MOOD_RESPONSES.get(mood, f"Mood '{mood}' logged.")

def get_mood_stats():
    if not _mood_log: return "No mood entries yet."
    counts = {}
    for e in _mood_log: counts[e["mood"]] = counts.get(e["mood"],0)+1
    best = max(counts, key=counts.get)
    lines = [f"Mood log — {len(_mood_log)} entries:"]
    for mood,n in sorted(counts.items(),key=lambda x:-x[1]):
        lines.append(f"  {mood}: {n}x")
    lines.append(f"\nMost common: {best}")
    return "\n".join(lines)

def do_quiz(topic, diff):
    global _active_quiz
    sessions = ep().get_all()
    ctx = next((s["summary"] for s in sessions[:5]
                if topic.lower() in s["summary"].lower()),
               sessions[0]["summary"] if sessions else "")
    if not ctx: return "Save a session first so I can quiz you.", ""
    from features.tools import generate_quiz
    q = generate_quiz(topic, diff, ctx, _invoke)
    _active_quiz = q
    if not q: return "Could not generate quiz.", ""
    opts = q.get("options",{})
    return (f"[{diff}] {q['question']}\n\n"
            f"A) {opts.get('A','')}\nB) {opts.get('B','')}\n"
            f"C) {opts.get('C','')}\nD) {opts.get('D','')}"), ""

def do_quiz_answer(ans):
    if not _active_quiz: return "Generate a quiz first."
    correct = _active_quiz.get("answer","").upper()
    ok  = ans.strip().upper() == correct
    exp = _active_quiz.get("explanation","")
    return ("Correct! " if ok else f"Wrong. Answer: {correct}. ") + exp

def memory_search(query):
    if not query.strip(): return "Enter a search query."
    vecs = vm().search(query, top_k=5)
    eps  = ep().search_similar(query, top_k=3)
    logs = lg().search_keyword(query, limit=5)
    out  = []
    if vecs:
        out.append("From vector memory:")
        for v in vecs: out.append(f"  - {v[:150]}")
    if eps:
        out.append("\nFrom past sessions:")
        for e in eps: out.append(f"  - {e[:150]}")
    if logs:
        out.append("\nFrom conversation logs:")
        for l in logs: out.append(f"  [{l['time'][:10]}] {l['role']}: {l['content'][:100]}")
    return "\n".join(out) if out else "No matching memory found."

_goals = []
def add_goal(goal, deadline):
    if not goal.strip(): return _render_goals()
    _goals.append({"goal":goal,"deadline":deadline,"done":False,
                   "created":datetime.now().isoformat()})
    _bg(vm().add, f"GOAL: {goal} (by {deadline})",
        {"id":str(uuid.uuid4()),"type":"goal","session":_session_id})
    return _render_goals()

def mark_goal_done(idx_str):
    try:
        idx = int(idx_str.strip()) - 1
        if 0 <= idx < len(_goals): _goals[idx]["done"] = True
    except: pass
    return _render_goals()

def _render_goals():
    if not _goals: return "No goals yet."
    lines = []
    for i,g in enumerate(_goals,1):
        dl = f" (by {g['deadline']})" if g.get("deadline") else ""
        lines.append(f"{i}. [{'done' if g['done'] else 'open'}] {g['goal']}{dl}")
    done = sum(1 for g in _goals if g["done"])
    lines.append(f"\nProgress: {done}/{len(_goals)} completed")
    return "\n".join(lines)

def quick_summarise(text, style):
    if not text.strip(): return "Paste text to summarise."
    prompts = {
        "3 bullet points":   f"Summarise in exactly 3 bullet points:\n{text[:3000]}",
        "One paragraph":     f"Summarise in one paragraph (max 5 sentences):\n{text[:3000]}",
        "Key facts only":    f"Extract key facts as a numbered list:\n{text[:3000]}",
        "Tweet (280 chars)": f"Summarise in a tweet (max 280 chars):\n{text[:3000]}",
        "ELI5 summary":      f"Explain simply to a 10-year-old:\n{text[:3000]}",
    }
    return _invoke(prompts.get(style, f"Summarise:\n{text[:3000]}"),
                   "You are an expert summariser. Be clear and concise.")

def get_sessions():
    ss = ep().get_all()
    if not ss: return "No sessions yet. Chat to start building memory."
    return "\n\n".join(
        f"[{s['time'][:10]}] {'*'*s['confidence']}{'.'*(5-s['confidence'])}\n  {s['summary'][:140]}"
        for s in ss[:12])

def get_timeline():
    tl = lg().get_timeline()
    if not tl: return "No activity yet."
    rows = [f"{'Date':<12} {'Msgs':>4}  Topics", "-"*55]
    for r in tl[-15:]: rows.append(f"{r['date']:<12} {r['count']:>4}  {r['topics'][:42]}")
    return "\n".join(rows)

def get_stats():
    ls = lg().get_stats(); es = ep().get_stats(); gs = gm().get_stats()
    top = "\n".join(f"  {n} ({c}x)" for n,c in gs["top_entities"]) or "  none yet"
    key = ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY","")
    llm = f"Claude ({CLAUDE_MODEL}) FAST" if key else f"Groq / Ollama"
    logs_count = ls['total']
    return (f"LLM             : {llm}\n"
            f"Gradio version  : {gr.__version__}\n"
            f"Total log msgs  : {logs_count}\n"
            f"Your messages   : {ls['user_messages']}\n"
            f"Active days     : {ls['active_days']}\n"
            f"Sessions saved  : {es['total_sessions']}\n"
            f"Avg confidence  : {es['avg_confidence']}/5\n"
            f"Vector entries  : {vm().count()}\n"
            f"Graph nodes     : {gs['nodes']}\n"
            f"Graph edges     : {gs['edges']}\n\nTop topics:\n{top}")

def render_graph(hi=""):
    path = gm().render_html(hi.strip() or None)
    if not path or not os.path.exists(path):
        return "<p style='color:#888;padding:1rem'>Chat first to build the knowledge graph.</p>"
    import html
    escaped = html.escape(open(path, encoding="utf-8").read())
    return f'<iframe srcdoc="{escaped}" style="width:100%;height:600px;border:none;background:white;border-radius:12px;"></iframe>'

def handle_pdf(f):
    if f is None: return "No file selected."
    from features.pdf_ingest import ingest_pdf
    _, msg = ingest_pdf(f.name, _session_id, vm())
    return msg

def handle_text_doc(text, name):
    if not text.strip(): return "No text provided."
    from features.pdf_ingest import ingest_text
    n = ingest_text(text, name or "notes", _session_id, vm())
    return f"Added {n} chunks from '{name or 'notes'}' to memory."

def get_analytics():
    from features.analytics import (plot_daily_activity,
                                     plot_memory_layer_usage,
                                     plot_confidence_over_time)
    return (plot_daily_activity(lg()),
            plot_memory_layer_usage(dict(_layer_hits)),
            plot_confidence_over_time(ep()))


_key = ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY","")
_spd = "Claude API (fast)" if _key else "Groq Llama (free)"

LANGS = ["Hindi","Telugu","Tamil","Kannada","Malayalam","Bengali","Marathi",
         "Spanish","French","German","Japanese","Chinese","Arabic","Portuguese",
         "Russian","Korean","Italian","Dutch","Turkish","Urdu"]
BRAINSTORM_CATS = ["Business ideas","Project features","Study strategies",
                   "Creative writing","Problem solutions","Marketing ideas",
                   "App features","Research angles","Gift ideas","Career paths"]
EXPLAIN_MODES  = ["Simple (ELI5)","Real-world analogy","Step-by-step","Technical","Story format"]
WRITING_MODES  = ["Improve writing","Fix grammar","Make professional","Make casual","Summarise","Expand"]
CODE_LANGS     = ["Python","JavaScript","Java","C++","C#","TypeScript","Go","Rust","PHP","SQL","HTML/CSS","Other"]
SUMMARY_STYLES = ["3 bullet points","One paragraph","Key facts only","Tweet (280 chars)","ELI5 summary"]

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&family=Outfit:wght@400;600;800&display=swap');

/* Dynamic Background */
body, .gradio-container { 
    background: radial-gradient(circle at top left, #0e0a24, #05060b 80%) !important; 
    color: #F8FAFC !important; 
    font-family: 'Inter', system-ui, sans-serif !important; 
}

/* Glassmorphic Panels */
.gr-box, .gr-group, .tab-nav { 
    background: rgba(22, 24, 45, 0.35) !important; 
    backdrop-filter: blur(20px) !important; 
    -webkit-backdrop-filter: blur(20px) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important; 
    border-radius: 16px !important; 
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.25) !important;
}

/* Tab Navigation */
.tab-nav { padding: 6px !important; margin-bottom: 12px !important; display: flex !important; gap: 8px !important; }
.tab-nav button { 
    color: #94A3B8 !important; 
    border-radius: 12px !important; 
    font-weight: 500 !important; 
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: 0.02em !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important; 
    padding: 8px 16px !important;
    border: 1px solid transparent !important;
}
.tab-nav button:hover {
    color: #E2E8F0 !important;
    background: rgba(255, 255, 255, 0.03) !important;
}
.tab-nav button.selected { 
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.2), rgba(6, 182, 212, 0.2)) !important; 
    color: #ffffff !important; 
    border-color: rgba(124, 58, 237, 0.4) !important;
    box-shadow: inset 0 0 15px rgba(124, 58, 237, 0.15) !important;
}

/* Typography & Labels */
label { 
    color: #94A3B8 !important; 
    font-size: 13px !important; 
    font-weight: 600 !important; 
    font-family: 'Outfit', sans-serif !important;
    letter-spacing: 0.05em !important; 
    text-transform: uppercase !important;
}

/* Inputs & Textareas */
textarea, input[type=text], select { 
    background: rgba(13, 15, 24, 0.6) !important; 
    border: 1px solid rgba(124, 58, 237, 0.2) !important; 
    border-radius: 12px !important; 
    color: #F8FAFC !important; 
    font-size: 14px !important;
    backdrop-filter: blur(10px) !important;
    transition: all 0.2s ease !important;
}
textarea:focus, input[type=text]:focus, select:focus { 
    border-color: #38BDF8 !important; 
    box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2), 0 0 15px rgba(124, 58, 237, 0.1) !important; 
    outline: none !important;
}

/* Premium Buttons */
.gr-button { 
    border-radius: 12px !important; 
    font-family: 'Outfit', sans-serif !important;
    font-weight: 600 !important; 
    letter-spacing: 0.02em !important;
    transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1) !important; 
}
.gr-button.primary { 
    background: linear-gradient(135deg, #7C3AED 0%, #06B6D4 100%) !important; 
    border: none !important; 
    color: #ffffff !important; 
    text-shadow: 0 1px 2px rgba(0,0,0,0.2) !important;
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important;
}
.gr-button.primary:hover { 
    transform: translateY(-2px) scale(1.02) !important; 
    box-shadow: 0 6px 20px rgba(6, 182, 212, 0.4) !important; 
}
.gr-button.primary:active { transform: translateY(1px) scale(0.98) !important; }
.gr-button.secondary { 
    background: rgba(30, 33, 58, 0.5) !important; 
    border: 1px solid rgba(255, 255, 255, 0.1) !important; 
    color: #E2E8F0 !important; 
}
.gr-button.secondary:hover {
    background: rgba(45, 50, 85, 0.6) !important;
    border-color: rgba(255, 255, 255, 0.2) !important;
}

/* Chatbot Messages */
.message-wrap { animation: slideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards !important; }
.message.user { 
    background: linear-gradient(135deg, rgba(124, 58, 237, 0.15), rgba(6, 182, 212, 0.1)) !important; 
    border: 1px solid rgba(124, 58, 237, 0.2) !important; 
}
.message.bot { 
    background: rgba(22, 24, 42, 0.6) !important; 
    border: 1px solid rgba(255, 255, 255, 0.05) !important; 
}

/* Scrollbars */
::-webkit-scrollbar { width: 8px; height: 8px; } 
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(124, 58, 237, 0.3); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover { background: rgba(6, 182, 212, 0.5); }

/* Pill-Shaped Chat Input Row (ChatGPT Voice UI layout) */
#chat-input-container {
    background: rgba(26, 28, 41, 0.7) !important; /* more premium tone matching the dark theme */
    border: 1px solid rgba(124, 58, 237, 0.15) !important; /* subtle purple border */
    border-radius: 9999px !important;
    padding: 8px 12px 8px 16px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
    backdrop-filter: blur(16px) !important;
    -webkit-backdrop-filter: blur(16px) !important;
    display: flex !important;
    align-items: center !important;
    flex-wrap: nowrap !important;
    gap: 12px !important; /* more spacing */
    overflow: visible !important;
    margin: 10px 0 !important;
}
#chat-input-container .wrap, #chat-input-container .wrap-inner {
    border: none !important;
    background: transparent !important;
    box-shadow: none !important;
}
#main-msg-input {
    flex-grow: 1 !important;
    width: 60% !important;
}
#main-msg-input textarea {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 10px 0 !important;
    font-size: 15px !important;
    font-family: 'Inter', sans-serif !important;
    color: #F8FAFC !important;
    resize: none !important;
    line-height: 1.4 !important;
}
#main-msg-input textarea::-webkit-input-placeholder {
    color: #aaa !important;
    font-weight: 400 !important;
}
#main-msg-input textarea:focus {
    border-color: transparent !important;
    box-shadow: none !important;
}
/* The subtle + Button */
#plus-upload-btn button {
    width: 36px !important; height: 36px !important; border-radius: 50% !important;
    background: rgba(255, 255, 255, 0.05) !important; border: none !important; color: #bbb !important;
    font-size: 20px !important; display: flex !important; align-items: center !important; justify-content: center !important;
    padding: 0 !important; margin: 0 !important; transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.05) !important; font-weight: 300 !important;
}
#plus-upload-btn button:hover {
    color: #fff !important; transform: scale(1.1) !important; background: rgba(255, 255, 255, 0.1) !important;
}
/* The minimalist microphone button */
#chat-input-container #mic-btn button {
    width: auto !important; height: auto !important; border-radius: 99px !important;
    background: transparent !important; border: none !important; color: #E2E8F0 !important;
    font-size: 20px !important; display: flex !important; align-items: center !important; justify-content: center !important;
    padding: 8px !important; margin: 0 !important; transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
    box-shadow: none !important; min-width: auto !important; cursor: pointer !important; pointer-events: auto !important;
}
#chat-input-container #mic-btn button:hover {
    background: rgba(255, 255, 255, 0.1) !important; transform: scale(1.05) !important; color: #fff !important;
}
/* Sleek transparent dropdown matching the aesthetic */
#mood-dropdown {
    min-width: 115px !important; max-width: 150px !important; width: auto !important; margin-right: 4px !important;
}
#mood-dropdown svg { display: none !important; }
#mood-dropdown .wrap, #mood-dropdown .wrap-inner, #mood-dropdown .secondary-wrap {
    background: transparent !important; border: none !important; box-shadow: none !important;
}
#mood-dropdown input {
    color: #94A3B8 !important; font-size: 14px !important; font-weight: 500 !important;
    cursor: pointer !important; padding: 6px 12px !important; background: rgba(255,255,255,0.05) !important;
    border-radius: 8px !important; transition: all 0.2s ease !important;
    white-space: nowrap !important; text-overflow: ellipsis !important; overflow: hidden !important;
}
#mood-dropdown input:hover { color: #E2E8F0 !important; background: rgba(255,255,255,0.1) !important; }
#mood-dropdown ul.options { min-width: 140px !important; }
#mood-dropdown li.item { white-space: nowrap !important; padding-right: 12px !important; }

/* The Arrow Button */
#snd-btn {
    width: 36px !important; height: 36px !important; border-radius: 50% !important; min-width: 36px !important;
    background: linear-gradient(135deg, #7C3AED 0%, #06B6D4 100%) !important; color: #fff !important; border: none !important;
    font-size: 18px !important; margin-left: 0 !important; padding: 0 !important;
    display: flex !important; align-items: center !important; justify-content: center !important;
    box-shadow: 0 4px 15px rgba(124, 58, 237, 0.3) !important; transition: all 0.25s cubic-bezier(0.34, 1.56, 0.64, 1) !important;
}
#snd-btn:hover { color: #fff !important; transform: scale(1.08) !important; box-shadow: 0 6px 20px rgba(6, 182, 212, 0.4) !important; }

/* Custom Animations */
@keyframes slideUp {
    0% { opacity: 0; transform: translateY(15px); }
    100% { opacity: 1; transform: translateY(0); }
}
@keyframes float {
    0% { transform: translateY(0px); }
    50% { transform: translateY(-4px); }
    100% { transform: translateY(0px); }
}
@keyframes shimmerText {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

/* Authentication Box Styling */
.auth-box {
    max-width: 480px !important;
    margin: 60px auto !important;
    background: rgba(18, 20, 36, 0.4) !important;
    backdrop-filter: blur(24px) !important;
    -webkit-backdrop-filter: blur(24px) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 20px !important;
    padding: 30px !important;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255,255,255,0.05) !important;
    text-align: center !important;
}

.hidden-action {
    display: none !important;
}
"""

import hashlib
USERS_DB = os.path.join(DATA_DIR, "users.json")

def _load_users():
    if os.path.exists(USERS_DB):
        with open(USERS_DB, "r") as f:
            return json.load(f)
    # Default admin account
    default = {"admin": hashlib.sha256("admin".encode()).hexdigest()}
    with open(USERS_DB, "w") as f:
        json.dump(default, f)
    return default

def _save_users(users):
    with open(USERS_DB, "w") as f:
        json.dump(users, f)

def do_login(u, p):
    users = _load_users()
    h = hashlib.sha256(p.encode()).hexdigest()
    if users.get(u) == h:
        return (gr.update(visible=False), gr.update(visible=True), f"Welcome {u}!")
    return (gr.update(visible=True), gr.update(visible=False), "Invalid username or password.")

def do_signup(u, p, c):
    users = _load_users()
    if not u or not p:
        return "Username and password cannot be empty."
    if u in users:
        return "Username already exists."
    if p != c:
        return "Passwords do not match."
    if len(p) < 4:
        return "Password must be at least 4 characters long."
    users[u] = hashlib.sha256(p.encode()).hexdigest()
    _save_users(users)
    return "Signup successful. You can now log in from the Login tab."

def do_logout():
    return (gr.update(visible=True), gr.update(visible=False))

try:
    with open(os.path.join(os.path.dirname(__file__), "uma_logo.png"), "rb") as _f:
        _logo_b64 = base64.b64encode(_f.read()).decode("utf-8")
        _logo_html = f'<img src="data:image/png;base64,{_logo_b64}" style="width:100%;height:100%;object-fit:contain;" />'
except Exception:
    _logo_html = '&#129504;'

HEADER_HTML = f"""
<div style="background: rgba(18, 20, 36, 0.4); backdrop-filter: blur(24px); -webkit-backdrop-filter: blur(24px); border: 1px solid rgba(255,255,255,0.08); border-radius: 20px; padding: 20px 28px; margin-bottom: 20px; display: flex; align-items: center; justify-content: space-between; box-shadow: 0 12px 40px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255,255,255,0.05); animation: float 6s ease-in-out infinite;">
  <div style="display:flex;align-items:center;gap:18px">
    <div style="height:64px;min-width:64px;max-width:250px;display:flex;align-items:center;justify-content:center;overflow:hidden;filter:drop-shadow(0 0 12px rgba(167,139,250,0.3))">{_logo_html}</div>
    <div>
      <div style="font-family:'Outfit',sans-serif;font-size:2.2rem;font-weight:800;letter-spacing:-0.02em;background:linear-gradient(270deg,#A78BFA,#38BDF8,#818CF8,#A78BFA);background-size:200% 200%;-webkit-background-clip:text;-webkit-text-fill-color:transparent;animation:shimmerText 5s ease infinite;">{APP_NAME}</div>
      <div style="font-family:'Inter',sans-serif;font-size:0.85rem;color:#94A3B8;margin-top:2px;letter-spacing:0.01em;font-weight:400">{APP_TAGLINE}</div>
    </div>
  </div>
  <div style="display:flex;gap:10px;flex-wrap:wrap;justify-content:flex-end">
    <span style="background:rgba(16,185,129,0.1);backdrop-filter:blur(10px);border:1px solid rgba(16,185,129,0.3);color:#34D399;padding:6px 14px;border-radius:24px;font-size:0.75rem;font-weight:600;font-family:'Outfit',sans-serif;box-shadow:0 0 15px rgba(16,185,129,0.1)">&#129516; Vector + Graph + Episodic Memory</span>
  </div>
</div>
"""

with gr.Blocks(title=APP_NAME) as demo:

    with gr.Column(visible=True, elem_classes=["auth-box"]) as auth_panel:
        gr.HTML("<div style='text-align:center; padding: 10px; font-size: 2em; font-weight: bold; background:linear-gradient(270deg,#A78BFA,#38BDF8);-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>UMA Authentication</div>")
        with gr.Tabs():
            with gr.Tab("Login"):
                li_u = gr.Textbox(label="Username")
                li_p = gr.Textbox(label="Password", type="password")
                li_btn = gr.Button("Login", variant="primary")
                li_out = gr.Textbox(label="Status", interactive=False)
            with gr.Tab("Sign Up"):
                su_u = gr.Textbox(label="Username")
                su_p = gr.Textbox(label="Password", type="password")
                su_c = gr.Textbox(label="Confirm Password", type="password")
                su_btn = gr.Button("Sign Up", variant="primary")
                su_out = gr.Textbox(label="Status", interactive=False)

    with gr.Column(visible=False, elem_id="main-app-container") as main_panel:
        logout_btn = gr.Button("Logout", size="sm", variant="secondary")

        gr.HTML(HEADER_HTML)

        with gr.Tabs():

            with gr.Tab("💬 Chat"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4):
                        chatbot = _make_chatbot()
                        attach_status = gr.HTML('<div id="uma-chips" style="min-height:4px"></div>')
                        with gr.Row(elem_id="chat-input-container"):
                            attach_btn = gr.UploadButton(
                                "＋",
                                file_types=["image",".pdf",".txt",".md",".py",".js",
                                            ".html",".css",".csv",".json",".docx",".xlsx"],
                                file_count="single", size="sm", scale=0, min_width=32,
                                elem_id="plus-upload-btn", variant="secondary")
                            msg_in = gr.Textbox(
                                placeholder=f"Ask anything",
                                show_label=False, lines=1, elem_id="main-msg-input", container=False, scale=5, min_width=60)
                            mood_dd = gr.Dropdown(
                                ["happy","motivated","confused","tired","stressed","bored","sad","anxious"],
                                value="motivated", label="", show_label=False, container=False, elem_id="mood-dropdown", scale=0, min_width=100
                            )
                            mic_btn = gr.Button("🎙️", elem_id="mic-btn", scale=0, min_width=36)
                            snd_bt = gr.Button("➔", variant="primary", scale=0, min_width=32, elem_id="snd-btn")
                        src_out = gr.Textbox(label="Memory sources", interactive=False,
                                             lines=1, elem_id="src-out-box")

                def on_attach(file_obj):
                    if file_obj is None:
                        return '<div id="uma-chips" style="min-height:4px"></div>'
                    attach_file(file_obj)
                    chips_html = '<div id="uma-chips" style="display:flex;flex-wrap:wrap;gap:6px;padding:4px 0 6px">'
                    for f in _pending_files:
                        icon = "🖼️" if f["is_image"] else "📄"
                        chips_html += (
                            f'<span style="display:inline-flex;align-items:center;gap:5px;'
                            f'background:#1e1040;border:1px solid #7C3AED66;color:#C4B5FD;'
                            f'border-radius:20px;padding:3px 10px;font-size:12px">'
                            f'{icon} {f["name"][:30]}</span>')
                    chips_html += '</div>'
                    return chips_html

                def chat_wrap(msg, history, mood_v):
                    hist, src = chat(msg, history, mood_v)
                    empty = '<div id="uma-chips" style="min-height:4px"></div>'
                    return hist, src, "", empty

                attach_btn.upload(on_attach, attach_btn, attach_status)
                snd_bt.click(chat_wrap, [msg_in, chatbot, mood_dd], [chatbot, src_out, msg_in, attach_status])
                msg_in.submit(chat_wrap, [msg_in, chatbot, mood_dd], [chatbot, src_out, msg_in, attach_status])
                
                mic_btn.click(None, inputs=[msg_in], outputs=[msg_in], js="""
                    (old_text) => {
                        return new Promise((resolve) => {
                            if (window.location.hostname === '127.0.0.1') {
                                alert("Browser Security Block! 🛑\\n\\nGoogle Chrome forces microphones to be blocked on '127.0.0.1'.\\n\\nPlease look at your URL bar, change '127.0.0.1' to 'localhost', and press Enter. The microphone will work perfectly on localhost!");
                                resolve(old_text);
                                return;
                            }
                            
                            const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
                            if (!SpeechRecognition) { 
                                alert("Speech Recognition not supported in this browser. Please use Google Chrome or Edge."); 
                                resolve(old_text); 
                                return; 
                            }
                            
                            const btn = document.querySelector('#mic-btn button');
                            let originalBg = btn ? btn.style.background : '';
                            let originalColor = btn ? btn.style.color : '';
                            let originalText = btn ? btn.innerHTML : '🎙️';
                            
                            let handled = false;
                            const finish = (text) => {
                                if (handled) return;
                                handled = true;
                                if (btn) {
                                    btn.style.background = originalBg;
                                    btn.style.color = originalColor;
                                    btn.innerHTML = originalText;
                                }
                                resolve(text);
                            };

                            const recognition = new SpeechRecognition();
                            recognition.lang = navigator.language || 'en-US';
                            recognition.interimResults = false;
                            recognition.continuous = false; 
                            recognition.maxAlternatives = 1;
                            
                            if (btn) {
                                btn.style.background = 'rgba(239, 68, 68, 0.2)'; 
                                btn.style.color = '#EF4444';
                                btn.innerHTML = '🛑'; 
                            }

                            recognition.onresult = (event) => {
                                if (event.results && event.results.length > 0) {
                                    const transcript = event.results[0][0].transcript;
                                    finish(old_text ? old_text + " " + transcript : transcript);
                                } else {
                                    finish(old_text);
                                }
                            };
                            
                            recognition.onerror = (event) => {
                                console.error("Speech error:", event.error);
                                if (event.error !== 'no-speech') {
                                    alert("Microphone error: " + event.error);
                                }
                                finish(old_text);
                            };
                            
                            recognition.onend = () => {
                                finish(old_text);
                            };

                            try {
                                recognition.start();
                            } catch (e) {
                                console.error("Speech start error:", e);
                                finish(old_text);
                            }
                        });
                    }
                """)

            with gr.Tab("📂 Files & Gallery"):
                with gr.Row():
                    refresh_gallery_bt = gr.Button("Refresh gallery", variant="primary", scale=1)
                    gallery_search = gr.Textbox(placeholder="🔍 Search gallery by filename...", show_label=False, scale=3)
                    init_files = [(f.name.split("_", 1)[-1], f.name) for f in list(Path(UPLOADS_DIR).glob("*")) + list(Path(IMAGES_DIR).glob("*"))]
                    del_dd = gr.Dropdown(label="Search file to delete", choices=init_files, scale=3, show_label=False, filterable=True, info="Select file to delete")
                    del_bt = gr.Button("Delete File", variant="stop", scale=1)
                    del_out = gr.Textbox(placeholder="Status", show_label=False, interactive=False, scale=2)
                
                # Hidden elements to support inline delete via JS
                with gr.Row(elem_classes=["hidden-action"]):
                    hidden_del_tgt = gr.Textbox(elem_id="hidden-delete-tgt")
                    hidden_del_bt = gr.Button("hdn", elem_id="hidden-delete-btn")

                gallery_out = gr.HTML(get_file_gallery())

                def _do_gallery_search(q):
                    return get_file_gallery(q)
                gallery_search.change(_do_gallery_search, inputs=gallery_search, outputs=gallery_out)

                def _do_refresh(q):
                    files = [(f.name.split("_", 1)[-1], f.name) for f in list(Path(UPLOADS_DIR).glob("*")) + list(Path(IMAGES_DIR).glob("*"))]
                    return get_file_gallery(q), gr.update(choices=files)

                def _do_delete(fname, q):
                    msg = "No file selected."
                    if fname:
                        for d in [UPLOADS_DIR, IMAGES_DIR]:
                            p = Path(d) / fname
                            if p.exists():
                                try:
                                    p.unlink()
                                    msg = f"Deleted {fname.split('_', 1)[-1]}"
                                    break
                                except Exception as e:
                                    msg = str(e)
                    files = [(f.name.split("_", 1)[-1], f.name) for f in list(Path(UPLOADS_DIR).glob("*")) + list(Path(IMAGES_DIR).glob("*"))]
                    return msg, get_file_gallery(q), gr.update(choices=files, value=None)

                refresh_gallery_bt.click(_do_refresh, inputs=[gallery_search], outputs=[gallery_out, del_dd])
                del_bt.click(_do_delete, inputs=[del_dd, gallery_search], outputs=[del_out, gallery_out, del_dd])
                hidden_del_bt.click(_do_delete, inputs=[hidden_del_tgt, gallery_search], outputs=[del_out, gallery_out, del_dd])

                gr.HTML('<hr style="border-color:#2a2d3e;margin:20px 0"><div style="color:#34D399;font-weight:600;padding-bottom:8px">Quick add to memory</div>')
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### PDF")
                        pdf_up = gr.File(label="Choose PDF", file_types=[".pdf"])
                        pdf_bt = gr.Button("Ingest PDF", variant="primary")
                        pdf_st = gr.Textbox(label="Status", lines=2, interactive=False)
                        pdf_bt.click(handle_pdf, pdf_up, pdf_st)
                    with gr.Column():
                        gr.Markdown("#### Text Notes")
                        nm_in  = gr.Textbox(label="Source name", placeholder="e.g. Chapter 3")
                        tx_in  = gr.Textbox(label="Paste notes", lines=8)
                        tx_bt  = gr.Button("Add to memory", variant="primary")
                        tx_st  = gr.Textbox(label="Status", lines=2, interactive=False)
                        tx_bt.click(handle_text_doc, [tx_in, nm_in], tx_st)

            with gr.Tab("📚 Study"):
                with gr.Tabs():
                    with gr.Tab("Study planner"):
                        sp_subj = gr.Textbox(label="Subject", placeholder="e.g. Operating Systems")
                        sp_exam = gr.Textbox(label="Exam date", placeholder="e.g. 2025-06-01")
                        sp_lvl  = gr.Dropdown(["Beginner","Intermediate","Advanced","Exam revision"], label="Level", value="Intermediate")
                        sp_bt   = gr.Button("Generate plan", variant="primary")
                        sp_out  = gr.Textbox(label="Study plan", lines=14, interactive=False)
                        sp_bt.click(do_study_plan, [sp_subj, sp_exam, sp_lvl], sp_out)
                    with gr.Tab("Concept explainer"):
                        ce_conc = gr.Textbox(label="Concept", placeholder="e.g. Recursion, Photosynthesis", lines=2)
                        ce_mode = gr.Dropdown(EXPLAIN_MODES, label="Style", value="Simple (ELI5)")
                        ce_bt   = gr.Button("Explain", variant="primary")
                        ce_out  = gr.Textbox(label="Explanation", lines=12, interactive=False)
                        ce_bt.click(do_explain, [ce_conc, ce_mode], ce_out)
                    with gr.Tab("Quiz me"):
                        qz_top  = gr.Textbox(label="Topic", placeholder="e.g. OS Scheduling")
                        qz_diff = gr.Dropdown(["Easy","Medium","Hard","Exam-level"], label="Difficulty", value="Medium")
                        qz_bt   = gr.Button("Generate quiz", variant="primary")
                        qz_out  = gr.Textbox(label="Question", lines=8, interactive=False)
                        qz_res  = gr.Textbox(label="", lines=1, interactive=False)
                        qz_ans  = gr.Textbox(label="Your answer (A/B/C/D)", lines=1)
                        qz_abt  = gr.Button("Submit answer")
                        qz_fb   = gr.Textbox(label="Result", lines=4, interactive=False)
                        qz_bt.click(do_quiz, [qz_top, qz_diff], [qz_out, qz_res])
                        qz_abt.click(do_quiz_answer, qz_ans, qz_fb)
                    with gr.Tab("Answer evaluator"):
                        ev_subj = gr.Textbox(label="Subject (optional)", placeholder="e.g. Physics")
                        ev_q    = gr.Textbox(label="Question", lines=3)
                        ev_ans  = gr.Textbox(label="Your answer", lines=5)
                        ev_bt   = gr.Button("Evaluate", variant="primary")
                        ev_out  = gr.Textbox(label="Score & feedback", lines=12, interactive=False)
                        ev_bt.click(do_evaluate, [ev_q, ev_ans, ev_subj], ev_out)
                    with gr.Tab("Notes organiser"):
                        no_subj = gr.Textbox(label="Subject", placeholder="e.g. Data Structures")
                        no_in   = gr.Textbox(label="Paste your raw notes", lines=10)
                        no_bt   = gr.Button("Organise notes", variant="primary")
                        no_out  = gr.Textbox(label="Organised notes", lines=14, interactive=False)
                        no_bt.click(do_notes, [no_in, no_subj], no_out)

            with gr.Tab("🛠️ Tools"):
                with gr.Tabs():
                    with gr.Tab("Writing assistant"):
                        wa_in   = gr.Textbox(label="Your text", lines=8)
                        wa_mode = gr.Dropdown(WRITING_MODES, label="What to do", value="Improve writing")
                        wa_bt   = gr.Button("Process", variant="primary")
                        wa_out  = gr.Textbox(label="Result", lines=10, interactive=False)
                        wa_bt.click(do_writing, [wa_in, wa_mode], wa_out)
                    with gr.Tab("Code reviewer"):
                        cr_lang = gr.Dropdown(CODE_LANGS, label="Language", value="Python")
                        cr_in   = gr.Textbox(label="Your code", lines=12)
                        cr_bt   = gr.Button("Review code", variant="primary")
                        cr_out  = gr.Textbox(label="Review", lines=14, interactive=False)
                        cr_bt.click(do_code_review, [cr_in, cr_lang], cr_out)
                    with gr.Tab("Translator"):
                        tr_in   = gr.Textbox(label="Text to translate", lines=5)
                        tr_lang = gr.Dropdown(LANGS, label="Target language", value="Hindi")
                        tr_bt   = gr.Button("Translate", variant="primary")
                        tr_out  = gr.Textbox(label="Translation + notes", lines=12, interactive=False)
                        tr_bt.click(do_translate, [tr_in, tr_lang], tr_out)
                    with gr.Tab("Debate mode"):
                        db_in   = gr.Textbox(label="Topic", placeholder="e.g. AI will replace human jobs", lines=2)
                        db_bt   = gr.Button("Start debate", variant="primary")
                        db_out  = gr.Textbox(label="Debate", lines=16, interactive=False)
                        db_bt.click(do_debate, db_in, db_out)
                    with gr.Tab("Brainstorm"):
                        bs_top  = gr.Textbox(label="Topic", placeholder="e.g. A fitness app for students")
                        bs_cat  = gr.Dropdown(BRAINSTORM_CATS, label="Category", value="Business ideas")
                        bs_bt   = gr.Button("Brainstorm", variant="primary")
                        bs_out  = gr.Textbox(label="Ideas", lines=16, interactive=False)
                        bs_bt.click(do_brainstorm, [bs_top, bs_cat], bs_out)
                    with gr.Tab("Quick summariser"):
                        sm_in   = gr.Textbox(label="Paste text here", lines=10, placeholder="Paste any article, notes, email...")
                        sm_sty  = gr.Dropdown(SUMMARY_STYLES, label="Style", value="3 bullet points")
                        sm_bt   = gr.Button("Summarise", variant="primary")
                        sm_out  = gr.Textbox(label="Summary", lines=8, interactive=False)
                        sm_bt.click(quick_summarise, [sm_in, sm_sty], sm_out)

            with gr.Tab("🎯 Goals"):
                gr.HTML('<div style="color:#A78BFA;font-weight:700;padding-bottom:8px">Goal tracker — saved to long-term memory</div>')
                with gr.Row():
                    gl_goal = gr.Textbox(label="Goal", placeholder="e.g. Complete OS exam prep")
                    gl_dl   = gr.Textbox(label="Deadline", placeholder="e.g. 2025-05-20")
                gl_add  = gr.Button("Add goal", variant="primary")
                gl_out  = gr.Textbox(label="Your goals", lines=10, interactive=False, value="No goals yet.")
                with gr.Row():
                    gl_idx  = gr.Textbox(label="Goal number to mark done", placeholder="e.g. 1")
                    gl_done = gr.Button("Mark done")
                gl_add.click(add_goal, [gl_goal, gl_dl], gl_out)
                gl_done.click(mark_goal_done, gl_idx, gl_out)

            with gr.Tab("🔍 Search"):
                gr.HTML('<div style="color:#A78BFA;font-weight:700;padding-bottom:8px">Search all past conversations and notes</div>')
                ms_in  = gr.Textbox(label="Search query", placeholder="e.g. Python, OS scheduling")
                ms_bt  = gr.Button("Search", variant="primary")
                ms_out = gr.Textbox(label="Results", lines=16, interactive=False)
                ms_bt.click(memory_search, ms_in, ms_out)

            with gr.Tab("🧠 Memory"):
                gr.HTML('<div style="color:#A78BFA;font-weight:700;padding-bottom:8px">All conversations permanently saved — survives restarts</div>')
                with gr.Row():
                    with gr.Column():
                        ep_out = gr.Textbox(label="Saved sessions", lines=10, interactive=False, value="Click Refresh")
                        gr.Button("Refresh sessions").click(get_sessions, outputs=ep_out)
                    with gr.Column():
                        tl_out = gr.Textbox(label="Learning timeline", lines=10, interactive=False, value="Click Refresh")
                        gr.Button("Refresh timeline").click(get_timeline, outputs=tl_out)
                st_out  = gr.Textbox(label="Full statistics", lines=12, interactive=False)
                gr.Button("Refresh stats").click(get_stats, outputs=st_out)
                ms2_out = gr.Textbox(label="Mood history", lines=4, interactive=False)
                gr.Button("Mood summary").click(get_mood_stats, outputs=ms2_out)

            with gr.Tab("🔗 Graph"):
                hi_in = gr.Textbox(label="Highlight topic", placeholder="e.g. Python")
                gr_bt = gr.Button("Render graph", variant="primary")
                gr_out= gr.HTML("<p style='color:#888;padding:1rem'>Chat first, then Render.</p>")
                gr_bt.click(render_graph, hi_in, gr_out)

            with gr.Tab("📊 Analytics"):
                an_bt = gr.Button("Refresh charts", variant="primary")
                img1  = gr.Image(label="Daily activity")
                img2  = gr.Image(label="Memory layer usage")
                img3  = gr.Image(label="Confidence over time")
                an_bt.click(get_analytics, outputs=[img1, img2, img3])





    li_btn.click(do_login, [li_u, li_p], [auth_panel, main_panel, li_out])
    su_btn.click(do_signup, [su_u, su_p, su_c], su_out)
    logout_btn.click(do_logout, None, [auth_panel, main_panel])

if __name__ == "__main__":
    key = ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY","")
    print("\n" + "="*60)
    print(f"  {APP_NAME} — {APP_TAGLINE}")
    print(f"  Gradio  : {gr.__version__}")
    print(f"  Memory  : {DATA_DIR}")
    print(f"  Session : {_session_id}")
    # Show how many messages are already in the database on startup
    try:
        count = lg().get_stats()
        print(f"  DB logs : {count['total']} total messages ({count['user_messages']} from you)")
        ep_count = ep().get_stats()
        print(f"  Sessions: {ep_count['total_sessions']} saved sessions")
    except: pass
    print("="*60 + "\n")
    demo.launch(server_name="127.0.0.1", server_port=7860, show_error=True, share=False, css=CUSTOM_CSS, theme=gr.themes.Base())
