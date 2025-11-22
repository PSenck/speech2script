@echo off
REM Audio Recorder & Transcriber Pro - Windows Launcher
REM This script activates the conda environment and starts the application

REM ========================================
REM CONFIGURATION
REM ========================================
REM Set to "true" to run in background (no console window)
REM Set to "false" to keep console window open
set PROCESS_IN_BACKGROUND=true
REM ========================================

echo ========================================
echo  Audio Recorder ^& Transcriber Pro
echo ========================================
echo.

REM Get the directory where this script is located
cd /d "%~dp0"

REM Try to find and initialize conda
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" (
    echo Found Anaconda in user profile...
    call "%USERPROFILE%\anaconda3\Scripts\activate.bat" speech
) else if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" (
    echo Found Miniconda in user profile...
    call "%USERPROFILE%\miniconda3\Scripts\activate.bat" speech
) else if exist "C:\ProgramData\Anaconda3\Scripts\activate.bat" (
    echo Found Anaconda in ProgramData...
    call "C:\ProgramData\Anaconda3\Scripts\activate.bat" speech
) else if exist "C:\ProgramData\Miniconda3\Scripts\activate.bat" (
    echo Found Miniconda in ProgramData...
    call "C:\ProgramData\Miniconda3\Scripts\activate.bat" speech
) else if defined CONDA_EXE (
    echo Using conda from environment...
    call conda activate speech
) else (
    echo ERROR: Could not find conda installation!
    echo Please make sure Anaconda or Miniconda is installed.
    echo.
    pause
    exit /b 1
)

echo.
echo Activating conda environment: speech
echo Current directory: %CD%
echo.

REM Check if environment activation was successful
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found! Conda environment might not be activated.
    echo.
    pause
    exit /b 1
)

echo Starting Audio Recorder...
echo.

REM Run the application based on configuration
if /I "%PROCESS_IN_BACKGROUND%"=="true" (
    echo Running in background mode ^(no console^)...
    echo.
    start "" pythonw audio_recorder_modern.py
    exit
) else (
    echo Running with console window...
    echo.
    python audio_recorder_modern.py

    REM Keep window open if there was an error
    if errorlevel 1 (
        echo.
        echo ERROR: Application exited with an error.
        echo.
    )

    pause
)
