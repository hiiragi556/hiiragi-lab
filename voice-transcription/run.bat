@echo off
REM ===== 精神科クリニック 音声文字起こしツール 起動 =====
cd /d "%~dp0"

if not exist venv (
  echo  まだセットアップが終わっていません。
  echo  先に setup.bat をダブルクリックしてください。
  pause
  exit /b 1
)

call venv\Scripts\activate.bat
python app.py
if errorlevel 1 pause
