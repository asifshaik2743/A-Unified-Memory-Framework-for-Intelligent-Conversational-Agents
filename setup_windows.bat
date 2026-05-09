@echo off
echo ============================================
echo   UMA — Windows Setup
echo ============================================
python -m pip install --upgrade pip
pip install requests chromadb sentence-transformers faiss-cpu networkx spacy gradio pyvis matplotlib pandas pymupdf textblob numpy pillow
python -m spacy download en_core_web_sm
pip install sentence-transformers faiss-cpu
echo.
echo Setup complete! 
echo.
echo For INSTANT responses (1-3 sec instead of 60-180 sec):
echo   1. Get FREE key: https://console.anthropic.com
echo   2. Run: set GROK_API_KEY=your_key_here
echo   3. Run: python app.py
echo.
pause
