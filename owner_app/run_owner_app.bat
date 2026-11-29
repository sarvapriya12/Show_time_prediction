@echo off
rem Starts the Cinema Owner Studio with the project's own virtual environment (nothing is activated or installed).
rem Needs Streamlit once:  ..\.venv\Scripts\python -m pip install -r requirements-app.txt
set MLFLOW_DISABLE_AGENT_HINT=1
cd /d "%~dp0"
start "" http://localhost:8501
"..\.venv\Scripts\python" -m streamlit run studio.py --server.headless true
