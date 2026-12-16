@echo off
cd /d "%~dp0"
where python >nul 2>nul
if errorlevel 1 (
  py -m quadro_tatico.inicio
) else (
  python -m quadro_tatico.inicio
)
if errorlevel 1 (
  echo.
  echo Algo correu mal. Se for a primeira vez, faz duplo clique em instalar.bat.
  pause
)
