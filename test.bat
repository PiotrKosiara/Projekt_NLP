@echo off
setlocal
cd /d "%~dp0"
python -m unittest discover -s tests -t . -v
set result=%errorlevel%
echo.
if not "%result%"=="0" echo Testy wykryly bledy. Sprawdz wynik powyzej.
if "%result%"=="0" echo Wszystkie testy przeszly.
pause
exit /b %result%
