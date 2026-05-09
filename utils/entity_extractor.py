_nlp = None
def get_nlp():
    global _nlp
    if _nlp is None:
        try:
            import spacy
            _nlp = spacy.load("en_core_web_sm")
        except: _nlp = None
    return _nlp
def extract_entities(text):
    nlp = get_nlp()
    if not nlp: return []
    doc = nlp(text)
    ents = [e.text.strip() for e in doc.ents if len(e.text.strip()) > 2]
    chunks = [c.text.strip() for c in doc.noun_chunks
              if len(c.text.strip()) > 3 and c.text.strip() not in ents]
    return list(set(ents + chunks[:5]))
