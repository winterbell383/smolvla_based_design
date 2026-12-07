@echo off
setlocal
cd /d D:\smolvla_work
set "HF_HOME=D:\smolvla_work\cache\hf"
set "HF_HUB_OFFLINE=1"
set "PATH=D:\smolvla_work\.venv\Scripts;%PATH%"

if "%~1"=="" (
  echo usage: run_sync.bat ^<task-id^>
  exit /b 1
)
set "TASK=orchestration\tasks\%~1.md"
if not exist "%TASK%" (
  echo task not found: %TASK%
  exit /b 1
)

claude -p --settings "%CD%\orchestration\worker-settings.json" --permission-prompts none --output-format json --max-budget-usd 3 "Execute %TASK%. Follow the task card strictly. Do NOT commit or push. When finished, write the structured JSON report to orchestration\reports\%~1.json. Actually run every acceptance command and record exit codes plus raw output tails." > "orchestration\reports\%~1.cli.json" 2>&1

echo.
echo done. task report : orchestration\reports\%~1.json
echo cli envelope  : orchestration\reports\%~1.cli.json
