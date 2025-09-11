@echo off
echo Starting LLM-NCDM Student Assessment System...
echo.

echo [1/4] Activating virtual environment...
call .venv\Scripts\activate.bat

echo [2/4] Starting Ollama server...
start /B ollama serve
timeout /t 5 /nobreak >nul

echo [3/4] Running assessment pipeline...
python src\run_pipeline.py

echo [4/4] Launching dashboard...
echo Dashboard will open at: http://localhost:8501
streamlit run src\app_streamlit.py

pause
