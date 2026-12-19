@echo off
setlocal
cd /d "%~dp0"
call npm run launch:win:build
if errorlevel 1 (
  echo.
  echo Could not package or launch the Windows test build.
  pause
  exit /b 1
)
endlocal
