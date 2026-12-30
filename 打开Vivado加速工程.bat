@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if defined VIVADO_BIN (set "VIVADO=%VIVADO_BIN%\vivado.bat") else (set "VIVADO=E:\Vivado\2018.3\bin\vivado.bat")
if not exist "%VIVADO%" exit /b 1
call "%VIVADO%" -mode gui "%~dp0fpga\vivado\parallel_fast\line_fast.xpr"
if errorlevel 1 pause
