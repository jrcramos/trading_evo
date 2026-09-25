@echo off
title OmniKNN Trading Prediction Hub
color 0A

echo ========================================================================
echo                 OMNIKNN(TM) TRADING PREDICTION HUB
echo         Multi-Asset Analog Forecasting ^& Execution Engine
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
