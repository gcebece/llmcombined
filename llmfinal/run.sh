#!/bin/bash

echo "Starting Question Analyzer - AI Chat Assistant..."
echo ""
echo "Installing dependencies..."
pip install -r requirements.txt
echo ""
echo "Starting the application..."
echo ""
echo "The app will open in your browser at: http://localhost:8502"
echo ""
echo "Press Ctrl+C to stop the application"
echo ""
streamlit run src/question_analyzer.py --server.port 8502
