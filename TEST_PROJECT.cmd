@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Open START_DEMO.cmd first to install the project.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m pytest -q
if errorlevel 1 goto failed
".venv\Scripts\python.exe" evaluate.py
if errorlevel 1 goto failed
echo Take a screenshot of the results above. For semantic results, use Testing and limitations in the app.
pause
exit /b 0
:failed
echo Testing stopped. Take a screenshot of the error above.
pause
exit /b 1
