@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set TORCH_HOME=%CD%\AgenticIR\work\torch_cache
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
if exist ".venv\setup.complete" goto :environment_ready
call :find_python
if errorlevel 1 goto :python_missing
if not exist ".venv\setup.complete" (
  echo Creating Python environment. Python 3.11 and internet are required.
  %PYTHON_CMD% -m venv .venv || goto :error
  .venv\Scripts\python.exe -m pip install --upgrade pip || goto :error
  .venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128 || goto :error
  .venv\Scripts\python.exe -m pip install -r requirements.txt || goto :error
  echo complete> .venv\setup.complete
)
:environment_ready
.venv\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'NVIDIA CUDA GPU is required'; print('GPU:',torch.cuda.get_device_name(0))" || goto :error
if not exist "data.ready" (
  .venv\Scripts\python.exe generate_data.py || goto :error
  .venv\Scripts\python.exe prepare_manifest.py || goto :error
  echo complete> data.ready
)
.venv\Scripts\python.exe run_best.py . || goto :error
echo Done. Results are in the output folder.
if not defined RESTOPILOT_NO_PAUSE pause
exit /b 0

:find_python
py -3.11 -c "import sys; assert sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
  set "PYTHON_CMD=py -3.11"
  exit /b 0
)
python -c "import sys; assert sys.version_info[:2] == (3, 11) and sys.maxsize > 2**32" >nul 2>nul
if not errorlevel 1 (
  set "PYTHON_CMD=python"
  exit /b 0
)
exit /b 1

:python_missing
echo Failed. A 64-bit Python 3.11 interpreter was not found via "py -3.11" or "python". Install Python 3.11 and retry.
if not defined RESTOPILOT_NO_PAUSE pause
exit /b 1

:error
echo Failed. Please copy the error message and send it to the project owner.
if not defined RESTOPILOT_NO_PAUSE pause
exit /b 1
