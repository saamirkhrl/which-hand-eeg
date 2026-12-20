@echo off
call C:\box\bin\boxenv.cmd
cd /d C:\box\work\neuroai
if not exist results mkdir results
.venv\Scripts\python -m train.run_all >> results\run_all.log 2>&1
