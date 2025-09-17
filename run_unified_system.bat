@echo off
echo ========================================
echo Unified Student Assessment System
echo ========================================
echo.

echo Checking Python installation...
python3 --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.9+ from https://python.org
    pause
    exit /b 1
)

echo Python found!
echo.

echo Installing/updating required packages...
python3 -m pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install packages
    pause
    exit /b 1
)

echo.
echo Starting Unified Student Assessment System...
echo.
echo Features available:
echo - AI-powered chat interface for student assessment
echo - Comprehensive analytics dashboard with LLM-NCDM modeling
echo - Image analysis of student work
echo - Concept extraction and mastery evaluation
echo.
echo The system will open in your browser at: http://localhost:8501
echo.
echo Press Ctrl+C to stop the application
echo.
python3 -m streamlit run src/unified_assessment_app.py --server.port 8501
pause