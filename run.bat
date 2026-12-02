@echo off
rem Runs a Python script from this repository with the MSVC compiler on PATH (needed by PyCUDA).
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -W ignore::UserWarning %*
