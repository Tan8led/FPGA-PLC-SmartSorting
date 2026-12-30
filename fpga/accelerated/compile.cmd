@echo off
setlocal
cd /d "%~dp0..\.."
set "VERILATOR_ROOT=%CD%\tools\verilator\verilator"
call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" || exit /b 1
if not exist runtime\build_stream mkdir runtime\build_stream
"%VERILATOR_ROOT%\bin\verilator_bin.exe" --cc -O3 --compiler msvc -Wno-fatal -Wno-WIDTHTRUNC -Wno-WIDTHEXPAND --top-module stream_sort -GHOLD=16 -GGAP=10 --Mdir runtime/build_stream fpga/rtl/fpga_plc_bridge.v fpga/rtl/stream/cnn_stage.sv fpga/rtl/stream/stream_sort.sv || exit /b 1
cd runtime\build_stream
set "INC=%VERILATOR_ROOT%\include"
cl /DVL_TIME_CONTEXT /nologo /std:c++20 /Zc:__cplusplus /EHsc /bigobj /O2 /MT /MP6 /utf-8 /I. /I"%INC%" /I"%INC%\vltstd" ..\..\fpga\accelerated\driver.cpp Vstream_sort*.cpp "%INC%\verilated.cpp" "%INC%\verilated_threads.cpp" /Fe:sorter.exe /link /OPT:REF || exit /b 1
