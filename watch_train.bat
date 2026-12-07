@echo off
chcp 65001 >nul
cd /d D:\smolvla_work
title SmolVLA training progress
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe watch_train.py %*
echo.
echo Dashboard exited. Training is unaffected.
pause
