@echo off
chcp 65001 >nul
cd /d D:\smolvla_work
title SmolVLA live demo
set HF_HOME=D:\smolvla_work\cache\hf
set HF_HUB_OFFLINE=1
set PYTHONIOENCODING=utf-8
.venv\Scripts\python.exe sim_so101.py
echo.
echo Demo exited.
pause
