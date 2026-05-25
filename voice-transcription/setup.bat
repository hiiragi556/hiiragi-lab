@echo off
REM ===== 精神科クリニック 音声文字起こしツール セットアップ =====
REM このファイルをダブルクリックすると、必要なものを自動でインストールします。

cd /d "%~dp0"

echo.
echo  Python の仮想環境を作成します...
python -m venv venv
if errorlevel 1 (
  echo.
  echo  [エラー] Python が見つかりませんでした。
  echo  README.md の「1. Python をインストール」を先に行ってください。
  pause
  exit /b 1
)

echo.
echo  必要なライブラリをインストールします（数分かかります）...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo.
echo  セットアップが完了しました。
echo  これからは run.bat をダブルクリックすると起動できます。
echo.
pause
