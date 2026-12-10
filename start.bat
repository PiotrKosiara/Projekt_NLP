@echo off
setlocal
cd /d "%~dp0"
py -3.11 -c "import tkinter as tk; r=tk.Tk(); r.withdraw(); r.destroy()" >nul 2>nul
if not errorlevel 1 goto run_python311
python -c "import tkinter as tk; r=tk.Tk(); r.withdraw(); r.destroy()" >nul 2>nul
if not errorlevel 1 goto run_python
echo Nie znaleziono Pythona z dzialajacym Tcl/Tk.
echo Zainstaluj oficjalnego Pythona 3.11 z komponentami Tcl/Tk i uruchom start.bat ponownie.
pause
exit /b 1

:run_python311
py -3.11 run.py
goto finish

:run_python
python run.py

:finish
if errorlevel 1 (
  echo.
  echo Nie udalo sie uruchomic aplikacji. Szczegoly sa powyzej.
  pause
)
endlocal
