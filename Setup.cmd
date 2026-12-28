@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.13 -m venv .venv || python -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto fail
".venv\Scripts\python.exe" -X utf8 verify.py || goto fail
echo OK. Run Play_Nova_HD.cmd
pause
exit /b 0
:fail
echo Setup failed. See README.md
pause
exit /b 1
