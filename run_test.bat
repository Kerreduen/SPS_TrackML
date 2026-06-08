cd %CD%
chcp 65001
rd /s /q __pycache__
del /q /s *.pyc
del /q /s *.pyo
.venv\Scripts\pip.exe --version
.venv\Scripts\python.exe --version
.venv\Scripts\python.exe "TrackML PT&MB.py"
pause