@echo off
setlocal
cd /d "%~dp0"
if errorlevel 1 goto failed
set "PYTHONUTF8=1"

if exist ".venv\Scripts\python.exe" goto check_environment

where py.exe >nul 2>&1
if errorlevel 1 goto try_python
for %%V in (3.12 3.13 3.14 3.11 3.10) do (
    py -%%V -c "import struct, sys; sys.exit(struct.calcsize('P') != 8)" >nul 2>&1
    if not errorlevel 1 (
        echo Creating a new environment with Python %%V...
        py -%%V -m venv .venv
        if errorlevel 1 goto failed
        goto check_environment
    )
)

:try_python
python -c "import struct, sys; sys.exit(not (sys.version_info[:2] in [(3, 10), (3, 11), (3, 12), (3, 13), (3, 14)] and struct.calcsize('P') == 8))" >nul 2>&1
if errorlevel 1 (
    echo Install 64-bit Python 3.12 or 3.13 from python.org and try again.
    echo See START_HERE.md for instructions.
    goto failed
)
echo Creating a new Python environment...
python -m venv .venv
if errorlevel 1 goto failed

:check_environment
set "APP_PYTHON=.venv\Scripts\python.exe"
"%APP_PYTHON%" --version
if errorlevel 1 (
    echo This .venv does not open. Rename it to .venv-old and run this file again.
    goto failed
)
"%APP_PYTHON%" -c "import streamlit, rdkit, pandas, openpyxl, docx, openai, dotenv, reportlab, xlrd, matplotlib" >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies. The first run needs Internet access...
    "%APP_PYTHON%" -m pip install --only-binary=lxml -r requirements.txt
    if errorlevel 1 goto failed
)

if not exist ".env" (
    copy ".env.example" ".env" >nul
    if errorlevel 1 goto failed
    echo Created a blank .env template. Fill it in before generating a draft.
)

echo Open http://127.0.0.1:8501/ if the browser does not open automatically.
echo Leave this window open while using the app. Press Ctrl+C to stop.
"%APP_PYTHON%" -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0

:failed
echo.
echo Setup or startup failed. See the message above and START_HERE.md.
pause
exit /b 1
