@echo off
setlocal
set "KITE3_ROOT=%~dp0"
if defined KITE3_PYTHON goto :run_custom_py
where python >nul 2>nul
if %ERRORLEVEL% EQU 0 goto :run_python
goto :run_pylauncher

:run_custom_py
"%KITE3_PYTHON%" "%KITE3_ROOT%launcher\kite3_cli.py" %*
exit /b %ERRORLEVEL%

:run_python
python "%KITE3_ROOT%launcher\kite3_cli.py" %*
exit /b %ERRORLEVEL%

:run_pylauncher
py -3 "%KITE3_ROOT%launcher\kite3_cli.py" %*
exit /b %ERRORLEVEL%
