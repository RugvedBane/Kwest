@echo off
cd /d "%~dp0"

python -c "import sys; exit(0 if sys.version_info[:2] == (3, 11) else 1)"
if errorlevel 1 (
    echo Python 3.11 is required.
    pause
    exit /b 1
)

if not exist venv (
    python -m venv venv || exit /b 1
)

call venv\Scripts\activate

python -m pip install -r requirements.txt || exit /b 1

if not exist .env (
    copy .env.example .env || exit /b 1
    echo Add your keys, save the file, then close Notepad.
    notepad .env
)

python -m streamlit run streamlit_app.py