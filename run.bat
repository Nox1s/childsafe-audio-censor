@echo off
chcp 65001 >nul
setlocal

echo ============================================
echo   ChildSafe Audio Censor - Windows 11
echo ============================================

if not exist ".venv" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate.bat

echo [2/3] Installing dependencies...
pip install --upgrade pip >nul
pip install -r requirements.txt

echo [3/3] Launching ChildSafe Audio Censor...
python main.py
endlocal
