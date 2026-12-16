@echo off
cd /d "%~dp0"
echo A instalar o Quadro Tatico (so e preciso uma vez).
echo Descarrega cerca de 1 GB: pode demorar alguns minutos.
echo.
set PY=python
where python >nul 2>nul
if errorlevel 1 set PY=py
%PY% -m pip install --upgrade pip
%PY% -m pip install -r requirements-video.txt
if errorlevel 1 (
  echo.
  echo Algo correu mal. Copia o texto acima e envia-o.
  pause
  exit /b 1
)
echo.
echo Pronto! Agora faz duplo clique em "Quadro Tatico.bat".
pause
