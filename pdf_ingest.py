
def extract_pdf_text(pdf_path: str, max_chars: int = 8000) -> str:
    """
    Extract all text from a PDF and return as a single string.
    Used for direct injection into LLM prompt.
    """
    try:
        import fitz
        doc = fitz.open(pdf_path)
        pages = []
        for page in doc:
            t = page.get_text().strip()
            if t:
                pages.append(t)
        doc.close()
        full_text = "\n\n".join(pages)
        return full_text[:max_chars]
    except Exception as e_fitz:
        try:
            try:
                import pypdf
            except ImportError:
                import sys, subprocess
                subprocess.run([sys.executable, "-m", "pip", "install", "pypdf", "--quiet"])
                import pypdf
                
            reader = pypdf.PdfReader(pdf_path)
            pages = []
            for page in reader.pages:
                t = (page.extract_text() or "").strip()
                if t: pages.append(t)
            full_text = "\n\n".join(pages)
            return full_text[:max_chars]
        except Exception:
            return ""

import uuid


def ingest_pdf(pdf_path: str, session_id: str,
               vector_mem) -> tuple[int, str]:
    """
    Returns (chunk_count, status_message)
    """
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        chunks_added = 0

        for page_num, page in enumerate(doc):
            text = page.get_text().strip()
            if not text: continue
            
            words = text.split()
            for i in range(0, len(words), 250):
                chunk = " ".join(words[i: i + 300])
                if len(chunk) < 40: continue
                vector_mem.add(chunk, {
                    "id": f"{session_id}_pdf_{page_num}_{i}",
                    "source": pdf_path,
                    "page": str(page_num + 1),
                    "type": "pdf",
                    "session": session_id,
                })
                chunks_added += 1

        doc.close()
        return chunks_added, f"PDF ingested successfully: {chunks_added} chunks added to memory."
        
    except Exception as e_fitz:
        try:
            try:
                import pypdf
            except ImportError:
                import subprocess, sys
                subprocess.run([sys.executable, "-m", "pip", "install", "pypdf", "--quiet"])
                import pypdf
                
            reader = pypdf.PdfReader(pdf_path)
            chunks_added = 0
            
            for page_num, page in enumerate(reader.pages):
                text = (page.extract_text() or "").strip()
                if not text: continue
                
                words = text.split()
                for i in range(0, len(words), 250):
                    chunk = " ".join(words[i: i + 300])
                    if len(chunk) < 40: continue
                    vector_mem.add(chunk, {
                        "id": f"{session_id}_pdf_{page_num}_{i}",
                        "source": pdf_path,
                        "page": str(page_num + 1),
                        "type": "pdf",
                        "session": session_id,
                    })
                    chunks_added += 1
                    
            return chunks_added, f"PDF ingested successfully: {chunks_added} chunks added to memory."
            
        except Exception as e_pypdf:
            return 0, f"Error reading PDF: PyMuPDF ({e_fitz}) | pypdf ({e_pypdf})"


def ingest_text(text: str, source_name: str,
                session_id: str, vector_mem) -> int:
    words = text.split()
    chunks_added = 0
    for i in range(0, len(words), 250):
        chunk = " ".join(words[i: i + 300])
        if len(chunk) < 40:
            continue
        vector_mem.add(chunk, {
            "id":     f"{session_id}_txt_{i}_{uuid.uuid4().hex[:6]}",
            "source": source_name,
            "type":   "text_upload",
            "session": session_id,
        })
        chunks_added += 1
    return chunks_added
