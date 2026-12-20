@echo off
call C:\box\bin\boxenv.cmd
set PLAYWRIGHT_BROWSERS_PATH=C:\box\work\usaco-coach-video\pw-browsers
cd /d C:\box\work\neuroai\video
echo START %TIME% > out\render.log
node tools\render.mjs --workers 9 --chunk 120 >> out\render.log 2>&1
echo EXIT %ERRORLEVEL% %TIME% >> out\render.log
