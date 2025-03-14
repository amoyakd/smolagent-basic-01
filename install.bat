@echo off
echo Creating virtual environment...
if not exist venv (
    python -m venv venv
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Installing dependencies...
pip install -r requirements.txt

echo Installation complete!
echo To activate the environment, run: venv\Scripts\activate.bat
echo To run the examples, make sure LM Studio is running with a model loaded.
echo Then run: python test_lm_studio_connection.py
pause 