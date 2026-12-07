@echo off
chcp 65001 >nul
setlocal

if not exist ".venv" (
    python -m venv .venv
)

call .venv\Scripts\activate.bat
pip install -r requirements.txt
pip install pyinstaller

pyinstaller --clean --noconfirm build.spec

echo.
echo Build complete! Executable: dist\ChildSafeAudioCensor\ChildSafeAudioCensor.exe
pause
endlocal
