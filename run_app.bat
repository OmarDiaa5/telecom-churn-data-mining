@echo off
cd /d "%~dp0"
echo Starting Telecom Churn Data Mining Studio on http://localhost:8501 ...
start "" http://localhost:8501
python -m streamlit run app.py --server.port 8501 --server.headless true
pause
