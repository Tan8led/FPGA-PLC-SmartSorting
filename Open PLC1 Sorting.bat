@echo off
setlocal
set "app=%ProgramFiles(x86)%\Siemens\STEP 7-MicroWIN SMART\MWSmart.exe"
set "project=%~dp0plc\twin\cell1.smart"
if not exist "%app%" (
    echo STEP 7-MicroWIN SMART V2.8 was not found at "%app%".
    pause
    exit /b 1
)
if not exist "%project%" (
    echo Project not found at "%project%".
    pause
    exit /b 1
)
start "" /D "%ProgramFiles(x86)%\Siemens\STEP 7-MicroWIN SMART" "%app%" "%project%"
