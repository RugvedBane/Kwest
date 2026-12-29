@echo off
cd /d "%~dp0"
if not exist venv python -m venv venv || exit /b 1
call venv\Scripts\activate
pip install -q -r requirements.txt || exit /b 1
if not exist .env (
    copy .env.example .env
    echo Add your keys, save the file, then close Notepad.
    notepad .env
)
streamlit run streamlit_app.py