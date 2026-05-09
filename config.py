import os

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATA_DIR    = os.path.join(BASE_DIR, "data")
CHROMA_DIR  = os.path.join(DATA_DIR, "chroma_db")
EPISODIC_DB = os.path.join(DATA_DIR, "episodic.db")
EXEC_LOG_DB = os.path.join(DATA_DIR, "exec_logs.db")
GRAPH_PATH  = os.path.join(DATA_DIR, "graph.pkl")
GRAPH_HTML  = os.path.join(DATA_DIR, "graph_output.html")
os.makedirs(DATA_DIR, exist_ok=True)

# ── LLM — Using Groq (FREE forever, no credit card) ──────────────────────────
# Step 1: Go to https://console.groq.com
# Step 2: Sign up free → API Keys → Create Key
# Step 3: Paste your key below
GROQ_API_KEY  = "Your API Key"  # ← PASTE YOUR GROQ KEY HERE  e.g. "gsk_abc123..."
GROQ_MODEL    = "llama-3.3-70b-versatile"  # fast, free, current model
GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"

# Anthropic (kept for fallback, leave empty if no credits)
ANTHROPIC_API_KEY = "Your API Key"
CLAUDE_MODEL      = "claude-3-5-haiku-20241022"
LLM_BASE_URL      = "https://api.anthropic.com/v1/messages"

# Ollama (local fallback)
OLLAMA_MODEL    = "gemma2:2b"
OLLAMA_BASE_URL = "http://localhost:11434"

# ── Embeddings ────────────────────────────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"
TOP_K       = 4

# ── Memory ────────────────────────────────────────────────────────────────────
RECENT_LOGS               = 8
MAX_CONTEXT_CHARS         = 1000
FORGETTING_THRESHOLD_DAYS = 3
REVIEW_INTERVALS          = [1, 3, 7, 14, 30]

RESUME_KEYWORDS = [
    "continue","resume","where did i stop","where did i leave",
    "pick up","carry on","where were we","last time","yesterday",
    "previous session","do you remember","what did i","we discussed",
]
STRESS_WORDS = [
    "confused","don't understand","stuck","lost","failed",
    "can't understand","please help","i give up","too hard","anxious",
]

# ── App identity ──────────────────────────────────────────────────────────────
APP_NAME    = "UMA"
APP_VERSION = "1.0"
APP_TAGLINE = "Your personal AI — remembers everything, helps with anything"