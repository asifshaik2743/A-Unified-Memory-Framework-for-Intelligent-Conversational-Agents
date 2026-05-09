import requests, json, os, time, ssl

def _get_keys():
    from config import (GROQ_API_KEY, GROQ_MODEL, GROQ_BASE_URL,
                        ANTHROPIC_API_KEY, CLAUDE_MODEL, LLM_BASE_URL,
                        OLLAMA_MODEL, OLLAMA_BASE_URL)
    groq = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
    ant  = ANTHROPIC_API_KEY or os.environ.get("ANTHROPIC_API_KEY", "")
    return {
        "groq_key": groq, "groq_model": GROQ_MODEL, "groq_url": GROQ_BASE_URL,
        "ant_key":  ant,  "ant_model":  CLAUDE_MODEL, "ant_url": LLM_BASE_URL,
        "ollama_model": OLLAMA_MODEL, "ollama_url": OLLAMA_BASE_URL,
        "active": "groq" if groq else ("anthropic" if ant else "ollama")
    }

def _is_ssl_or_network_error(e):
    msg = str(e).lower()
    return any(w in msg for w in ["ssl", "eof", "connection", "network", "timeout", "reset"])

def _groq_post(k, msgs, timeout=30):
    """POST to Groq with SSL retry logic."""
    for attempt in range(3):
        try:
            r = requests.post(
                k["groq_url"],
                headers={"Authorization": f"Bearer {k['groq_key']}",
                         "Content-Type": "application/json"},
                json={"model": k["groq_model"], "max_tokens": 512, "messages": msgs},
                timeout=timeout,
                verify=True)
            return r
        except Exception as e:
            if attempt < 2 and _is_ssl_or_network_error(e):
                print(f"[GROQ SSL/Net retry {attempt+1}]: {e}")
                time.sleep(1.5 * (attempt + 1))
                continue
            raise
    return None

def invoke(prompt: str, system: str = "", history: list = None) -> str:
    k = _get_keys()
    if k["active"] == "groq":
        return _groq_invoke(prompt, system, history or [], k)
    elif k["active"] == "anthropic":
        return _claude_invoke(prompt, system, history or [], k)
    return _ollama_invoke(prompt, system, history or [], k)

def stream(prompt: str, system: str = "", history: list = None):
    k = _get_keys()
    if k["active"] == "groq":
        yield from _groq_stream(prompt, system, history or [], k)
    elif k["active"] == "anthropic":
        yield from _claude_stream(prompt, system, history or [], k)
    else:
        yield from _ollama_stream(
            _build_ollama_prompt(system, history or [], prompt), k)

def _clean_history(history):
    msgs = []
    for m in history[-6:]:
        try:
            if isinstance(m, dict):
                role    = m.get("role", "")
                content = str(m.get("content", "")).strip()
                if role in ("user", "assistant") and content:
                    msgs.append({"role": role, "content": content[:300]})
            elif isinstance(m, (list, tuple)) and len(m) == 2:
                if m[0]: msgs.append({"role": "user",      "content": str(m[0])[:300]})
                if m[1]: msgs.append({"role": "assistant", "content": str(m[1])[:300]})
        except: continue
    clean = []
    for m in msgs:
        if clean and clean[-1]["role"] == m["role"]:
            clean[-1] = m
        else:
            clean.append(m)
    while clean and clean[0]["role"] != "user":
        clean.pop(0)
    return clean

# ── GROQ ─────────────────────────────────────────────────────────────────────
def _groq_invoke(prompt, system, history, k):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system[:1500]})
    msgs.extend(_clean_history(history))
    msgs.append({"role": "user", "content": prompt})
    for attempt in range(3):
        try:
            r = requests.post(
                k["groq_url"],
                headers={"Authorization": f"Bearer {k['groq_key']}",
                         "Content-Type": "application/json"},
                json={"model": k["groq_model"], "max_tokens": 512, "messages": msgs},
                timeout=30)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"].strip()
            err = r.json().get("error", {}).get("message", r.text[:200])
            print(f"[GROQ ERROR] {r.status_code}: {err}")
            return f"Groq error {r.status_code}: {err}"
        except requests.exceptions.Timeout:
            if attempt < 2:
                time.sleep(1)
                continue
            return "Request timed out after 3 attempts. Check your internet connection."
        except Exception as e:
            if attempt < 2 and _is_ssl_or_network_error(e):
                print(f"[GROQ SSL retry {attempt+1}]: {e}")
                time.sleep(2)
                continue
            # SSL failed 3 times — try Anthropic or Ollama as fallback
            ant = k.get("ant_key","")
            if ant:
                print("[GROQ SSL failed] Falling back to Anthropic Claude...")
                return _claude_invoke(prompt, system, history, k)
            print("[GROQ SSL failed] Falling back to Ollama...")
            return _ollama_invoke(prompt, system, history, k)
    return "Connection failed. Check internet or try again."

def _groq_stream(prompt, system, history, k):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system[:1500]})
    msgs.extend(_clean_history(history))
    msgs.append({"role": "user", "content": prompt})
    for attempt in range(2):
        try:
            r = requests.post(
                k["groq_url"],
                headers={"Authorization": f"Bearer {k['groq_key']}",
                         "Content-Type": "application/json"},
                json={"model": k["groq_model"], "max_tokens": 512,
                      "stream": True, "messages": msgs},
                stream=True, timeout=(5, 30))
            if r.status_code == 200:
                for line in r.iter_lines():
                    if not line: continue
                    line = line.decode("utf-8")
                    if line.startswith("data: "):
                        chunk = line[6:].strip()
                        if chunk == "[DONE]": break
                        try:
                            t = json.loads(chunk)["choices"][0]["delta"].get("content","")
                            if t: yield t
                        except: continue
                return
            else:
                err = r.json().get("error", {}).get("message", r.text[:200])
                yield f"Groq error {r.status_code}: {err}"
                return
        except Exception as e:
            if attempt == 0 and _is_ssl_or_network_error(e):
                time.sleep(2)
                continue
            yield f"Connection error: {str(e)[:120]}. Check your internet and try again."
            return

# ── ANTHROPIC ─────────────────────────────────────────────────────────────────
def _claude_invoke(prompt, system, history, k):
    msgs = _clean_history(history)
    msgs.append({"role": "user", "content": prompt})
    for attempt in range(2):
        try:
            r = requests.post(
                k["ant_url"],
                headers={"x-api-key": k["ant_key"],
                         "anthropic-version": "2023-06-01",
                         "content-type": "application/json"},
                json={"model": k["ant_model"], "max_tokens": 512,
                      "system": (system or "You are UMA.")[:1500],
                      "messages": msgs},
                timeout=30)
            if r.status_code == 200:
                return r.json()["content"][0]["text"].strip()
            err = r.json().get("error", {}).get("message", r.text[:200])
            return f"API error {r.status_code}: {err}"
        except Exception as e:
            if attempt == 0 and _is_ssl_or_network_error(e):
                time.sleep(2)
                continue
            return f"Connection error: {str(e)[:100]}"

def _claude_stream(prompt, system, history, k):
    msgs = _clean_history(history)
    msgs.append({"role": "user", "content": prompt})
    try:
        r = requests.post(
            k["ant_url"],
            headers={"x-api-key": k["ant_key"],
                     "anthropic-version": "2023-06-01",
                     "content-type": "application/json"},
            json={"model": k["ant_model"], "max_tokens": 512, "stream": True,
                  "system": (system or "You are UMA.")[:1500],
                  "messages": msgs},
            stream=True, timeout=(5, 30))
        if r.status_code == 200:
            for line in r.iter_lines():
                if not line: continue
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    try:
                        c = json.loads(line[6:])
                        if c.get("type") == "content_block_delta":
                            t = c["delta"].get("text", "")
                            if t: yield t
                    except: continue
        else:
            err = r.json().get("error", {}).get("message", r.text[:200])
            yield f"API error {r.status_code}: {err}"
    except Exception as e:
        yield f"Error: {str(e)}"

# ── OLLAMA ────────────────────────────────────────────────────────────────────
def _build_ollama_prompt(system, history, prompt):
    parts = [system] if system else []
    for m in _clean_history(history):
        role = "User" if m["role"] == "user" else "Assistant"
        parts.append(f"{role}: {m['content'][:200]}")
    parts.append(f"User: {prompt}\nAssistant:")
    return "\n".join(parts)

def _ollama_stream(prompt, k):
    try:
        with requests.post(
            f"{k['ollama_url']}/api/generate",
            json={"model": k["ollama_model"], "prompt": prompt, "stream": True,
                  "options": {"num_predict": 300, "num_ctx": 1024,
                               "num_thread": 8, "temperature": 0.7}},
            stream=True, timeout=(8, 180)) as r:
            if r.status_code == 200:
                for line in r.iter_lines():
                    if not line: continue
                    try:
                        c = json.loads(line.decode("utf-8"))
                        t = c.get("response", "")
                        if t: yield t
                        if c.get("done"): break
                    except: continue
            else:
                yield f"Ollama error {r.status_code}"
    except requests.exceptions.ConnectionError:
        yield ("No LLM available.\n\nGet FREE Groq key:\n"
               "1. https://console.groq.com\n"
               "2. Sign up free -> API Keys -> Create Key\n"
               "3. Paste in config.py as GROQ_API_KEY")
    except:
        yield "Timeout. Try again."

def _ollama_invoke(prompt, system, history, k):
    full_prompt = _build_ollama_prompt(system, history, prompt)
    try:
        r = requests.post(
            f"{k['ollama_url']}/api/generate",
            json={"model": k["ollama_model"], "prompt": full_prompt,
                  "stream": False, "options": {"num_predict": 300}},
            timeout=90)
        if r.status_code == 200:
            return r.json().get("response", "").strip()
    except: pass
    return "No LLM available. Set GROQ_API_KEY in config.py (free at console.groq.com)"
