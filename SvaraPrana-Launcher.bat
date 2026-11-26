@echo off
title SvaraPrana - Voice-First Eldercare Companion
color 0A
echo ======================================================================
echo   SvaraPrana (स्वरप्राण) - Voice-First Eldercare Care Bridge
echo   Scaler x Wispr Flow Hackathon 2026
echo ======================================================================
echo.
echo Launching SvaraPrana FastAPI Backend and Web Application...
start http://localhost:8000
python server.py
pause
