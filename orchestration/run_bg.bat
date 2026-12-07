@echo off
setlocal
cd /d D:\smolvla_work
set "HF_HOME=D:\smolvla_work\cache\hf"
set "HF_HUB_OFFLINE=1"
set "PATH=D:\smolvla_work\.venv\Scripts;%PATH%"

if "%~1"=="" (
  echo usage: run_bg.bat ^<task-id^>
  exit /b 1
)
set "TASK=orchestration\tasks\%~1.md"
if not exist "%TASK%" (
  echo task not found: %TASK%
  exit /b 1
)

claude --bg --settings "%CD%\orchestration\worker-settings.json" "Execute %TASK%. Follow the task card strictly. Do NOT commit or push. When finished, write the structured JSON report to orchestration\reports\%~1.json. Actually run every acceptance command and record exit codes plus raw output tails."

echo.
echo list  : claude agents --json --all
echo output: claude logs ^<id^>
echo stop  : claude stop ^<id^>
