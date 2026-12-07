@echo off
chcp 65001 >nul
cd /d D:\smolvla_work
title SmolVLA eval progress
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe watch_eval.py %*
echo.
echo Dashboard exited. Evaluation is unaffected.
pause
