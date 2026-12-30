@echo off
setlocal
cd /d "%~dp0"
title IT Support Recommender
if not exist ".venv\Scripts\python.exe" (
  echo Creating the project Python environment...
  py -3.12 -m venv .venv 2>nul
  if not exist ".venv\Scripts\python.exe" py -3.13 -m venv .venv 2>nul
  if not exist ".venv\Scripts\python.exe" python -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
  echo Could not find Python. Install Python 3.12 or 3.13, then reopen this file.
  goto failed
)
if not exist ".venv\showcase-ready-v1" (
  echo Installing packages. Internet is needed the first time.
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 goto failed
  type nul > ".venv\showcase-ready-v1"
)
echo Open http://localhost:8501 if the browser does not open automatically.
".venv\Scripts\python.exe" -m streamlit run app.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup stopped. Take a screenshot of the error above.
pause
exit /b 1
