@echo off
chcp 65001 >nul
title MN5 kota sayaci
setlocal
set "KOTA="
for /f "delims=" %%i in ('wsl -e wslpath -a "%~dp0tools\mn5\kota.sh"') do set "KOTA=%%i"
if not defined KOTA (
  echo HATA: WSL bulunamadi ya da kota.sh yolu cozulemedi.
  pause
  exit /b 2
)
wsl -e bash "%KOTA%" %*
set "KOTA_RC=%ERRORLEVEL%"
echo.
echo Kapatmak icin bir tusa bas. Ayrinti icin: kota.cmd --detay
pause >nul
exit /b %KOTA_RC%
