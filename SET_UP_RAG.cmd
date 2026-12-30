@echo off
setlocal
title IT Support Recommender - RAG models
set "OLLAMA=ollama"
where ollama >nul 2>&1
if errorlevel 1 if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
"%OLLAMA%" list
if errorlevel 1 (
  echo Install or open the Ollama Windows app from https://ollama.com/download/windows
  echo Then reopen this file. Keep Ollama running during the demo.
  goto failed
)
echo Downloading the local embedding model and generator. Internet is needed now.
"%OLLAMA%" pull all-minilm
if errorlevel 1 goto failed
"%OLLAMA%" pull qwen2.5:1.5b
if errorlevel 1 goto failed
"%OLLAMA%" list
echo If both models are listed above, you can now try Generate RAG answer.
pause
exit /b 0
:failed
echo Model setup stopped. Take a screenshot of the message above.
pause
exit /b 1
