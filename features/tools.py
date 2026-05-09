"""
All unique features — none of these exist together in ChatGPT/Claude/Gemini:
1.  Smart Study Planner with progress tracking
2.  Concept Explainer (ELI5 / Analogy / Steps / Technical)
3.  Answer Evaluator — score your answer like a teacher
4.  Notes Organiser — paste messy notes, get structured output
5.  Mood Tracker — emotional intelligence layer
6.  Debate Mode — AI argues both sides of any topic
7.  Brainstorm Engine — generates ideas with categories
8.  Language Translator with explanation
9.  Code Reviewer — reviews your code with suggestions
10. Daily Summary — auto-generates a summary of your day's chats
"""
import json, re
from datetime import datetime

def study_plan(subject, exam_date, level, invoke_fn):
    if not subject.strip(): return "Enter a subject."
    prompt = (
        f"Create a study plan for: {subject}\n"
        f"Exam: {exam_date or 'not set'} | Level: {level}\n"
        f'Return JSON only: {{"topics":["t1","t2","t3","t4","t5"],'
        f'"daily_hours":2,"weekly_goals":["g1","g2","g3"],'
        f'"tips":["tip1","tip2"],"priority":["t1","t2"]}}'
    )
    raw = invoke_fn(prompt, "Return valid JSON only.")
    try:
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        p = json.loads(m.group()) if m else {}
        out = [f"Study Plan: {subject}  [{level}]",
               f"Recommended daily study: {p.get('daily_hours',2)} hours\n"]
        out.append("Topics to cover:")
        for i,t in enumerate(p.get("topics",[]),1):
            out.append(f"  {i}. {t}")
        out.append("\nWeekly goals:")
        for g in p.get("weekly_goals",[]): out.append(f"  • {g}")
        out.append("\nStudy tips:")
        for t in p.get("tips",[]): out.append(f"  → {t}")
        return "\n".join(out)
    except: return raw[:600]

def explain_concept(concept, mode, invoke_fn):
    if not concept.strip(): return "Enter a concept."
    modes = {
        "Simple (ELI5)":
            ("Explain like I'm 10. Use very simple words. Max 5 sentences.", ""),
        "Real-world analogy":
            ("Use a vivid real-world analogy from daily life. No jargon.", ""),
        "Step-by-step":
            ("Break into clear numbered steps. Be logical and concise.", ""),
        "Technical":
            ("Give a technical explanation suitable for a university student.", ""),
        "Story format":
            ("Explain through a short engaging story or narrative.", ""),
    }
    sys_msg, _ = modes.get(mode, modes["Simple (ELI5)"])
    return invoke_fn(f"Explain: {concept}", sys_msg)

def evaluate_answer(question, student_ans, subject, invoke_fn):
    if not question.strip() or not student_ans.strip():
        return "Enter both question and your answer."
    prompt = (
        f"Subject: {subject or 'General'}\n"
        f"Question: {question}\n"
        f"Student answer: {student_ans}\n\n"
        f"Evaluate:\n1. Score /10\n2. What was correct\n"
        f"3. What was wrong/missing\n4. Ideal answer (brief)\n5. One improvement tip"
    )
    return invoke_fn(prompt, "You are a helpful, constructive teacher.")

def organise_notes(notes, subject, invoke_fn):
    if not notes.strip(): return "Paste your notes first."
    prompt = (
        f"Organise these notes about '{subject or 'topic'}' into:\n"
        f"## Key Concepts\n## Important Definitions\n"
        f"## Examples\n## Things to Remember\n## Quick Summary\n\n"
        f"Notes:\n{notes[:2000]}"
    )
    return invoke_fn(prompt, "You are a study notes organiser. Be structured and clear.")

def debate_topic(topic, invoke_fn):
    if not topic.strip(): return "Enter a topic to debate."
    prompt = (
        f"Topic: {topic}\n\n"
        f"Give a balanced debate with:\n"
        f"**FOR (supporting arguments):**\n(3 strong points)\n\n"
        f"**AGAINST (opposing arguments):**\n(3 strong points)\n\n"
        f"**Conclusion:** (your balanced verdict)"
    )
    return invoke_fn(prompt, "You are an expert debater who presents both sides fairly.")

def brainstorm(topic, category, invoke_fn):
    if not topic.strip(): return "Enter a topic."
    prompt = (
        f"Brainstorm {category} ideas for: {topic}\n"
        f"Give 10 creative, actionable ideas with brief explanations.\n"
        f"Format: numbered list with one-line explanation each."
    )
    return invoke_fn(prompt, "You are a creative brainstorming expert. Be innovative.")

def translate_text(text, target_lang, invoke_fn):
    if not text.strip(): return "Enter text to translate."
    prompt = (
        f"Translate to {target_lang}:\n{text}\n\n"
        f"Also provide:\n"
        f"- Pronunciation guide (if non-Latin script)\n"
        f"- 2-3 key vocabulary notes\n"
        f"- Cultural context (if relevant)"
    )
    return invoke_fn(prompt, f"You are an expert translator for {target_lang}.")

def review_code(code, language, invoke_fn):
    if not code.strip(): return "Paste your code first."
    prompt = (
        f"Review this {language or 'code'}:\n```\n{code[:2000]}\n```\n\n"
        f"Provide:\n1. Overall quality score /10\n2. Bugs or errors found\n"
        f"3. Performance issues\n4. Best practice violations\n"
        f"5. Improved version (key changes only)\n6. One key learning"
    )
    return invoke_fn(prompt, "You are a senior software engineer doing a thorough code review.")

def generate_quiz(topic, difficulty, context, invoke_fn):
    prompt = (
        f"Study content: {context[:400]}\n"
        f"Difficulty: {difficulty}\n"
        f"Write 1 multiple choice question about: {topic}\n"
        f'Return JSON: {{"question":"...","options":{{"A":"...","B":"...","C":"...","D":"..."}},'
        f'"answer":"A","explanation":"..."}}'
    )
    raw = invoke_fn(prompt, "Return valid JSON only.")
    try:
        m = re.search(r'\{.*\}', raw, re.DOTALL)
        return json.loads(m.group()) if m else {}
    except: return {}

def daily_summary(messages, invoke_fn):
    if not messages: return "No messages today yet."
    dialogue = "\n".join(f"{m['role'].upper()}: {m['content'][:100]}"
                          for m in messages[-20:])
    prompt = (
        f"Based on today's conversations:\n{dialogue}\n\n"
        f"Generate a daily summary with:\n"
        f"1. Topics discussed\n2. Key things learned\n"
        f"3. Questions asked\n4. Recommended follow-ups\n5. Mood assessment"
    )
    return invoke_fn(prompt, "Generate a helpful daily summary.")

def writing_assistant(text, mode, invoke_fn):
    if not text.strip(): return "Enter text first."
    prompts = {
        "Improve writing":
            f"Improve this text for clarity and flow:\n{text}",
        "Fix grammar":
            f"Fix all grammar and spelling errors:\n{text}",
        "Make professional":
            f"Rewrite professionally for a business context:\n{text}",
        "Make casual":
            f"Rewrite in a friendly, casual tone:\n{text}",
        "Summarise":
            f"Summarise in 3-4 bullet points:\n{text}",
        "Expand":
            f"Expand this into a detailed paragraph:\n{text}",
    }
    prompt = prompts.get(mode, f"Improve this text:\n{text}")
    return invoke_fn(prompt, "You are an expert writing assistant.")

MOOD_RESPONSES = {
    "happy":     "Excellent! Your positive energy boosts learning by up to 40%.",
    "motivated": "Let's channel that energy! What do you want to conquer today?",
    "confused":  "No worries at all. Let's slow down and break it into simple pieces.",
    "tired":     "Rest is learning too. Take a 10-min break, then come back fresh.",
    "stressed":  "Breathe. One step at a time. You've handled hard things before.",
    "bored":     "Let's make it interesting — try a quiz, debate, or fun analogy!",
    "sad":       "I'm here for you. Talk to me, or let's find something uplifting.",
    "anxious":   "You're more prepared than you think. Let's break it down together.",
}
