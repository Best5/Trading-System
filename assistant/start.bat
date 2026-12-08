@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0\.."
if not exist .venv\Scripts\python.exe (
  echo First run: creating Python environment and installing packages...
  py -3.12 -m venv .venv 2>nul || python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r assistant\requirements.txt
)
.venv\Scripts\python assistant\run.py
pause
