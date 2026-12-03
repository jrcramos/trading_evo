@echo off
title Evo Trading Hub
color 0A

echo ========================================================================
echo                        EVO TRADING HUB
echo          Evolved Strategy Signals ^& Trade Journal per Asset
echo ========================================================================
echo.
echo Initializing environment and launching Trading Terminal...
echo.

where python >nul 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python was not found in your PATH. Please install Python 3.10+ and try again.
    pause
    exit /b 1
)

python run_hub.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [NOTICE] Server terminated with error code %ERRORLEVEL%.
    pause
)
