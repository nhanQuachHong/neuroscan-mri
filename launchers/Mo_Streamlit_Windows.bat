@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0.."

if not exist ".venv312\Scripts\python.exe" (
    where py >nul 2>&1
    if %errorlevel%==0 (
        py -3.12 -m venv .venv312 2>nul || python -m venv .venv312
    ) else (
        python -m venv .venv312
    )
    if errorlevel 1 (
        echo Can cai Python 3.12 tu https://www.python.org/downloads/ va tich "Add python.exe to PATH".
        pause
        exit /b 1
    )
)

set "PY=.venv312\Scripts\python.exe"

"%PY%" -c "import streamlit, pandas, altair, numpy, PIL" >nul 2>&1
if errorlevel 1 (
    echo Dang cai thu vien tu requirements.txt...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

if not exist "models\resnet50\model.pth" if exist "resnet50_best.pth" (
    if not exist "models\resnet50" mkdir "models\resnet50"
    copy /y "resnet50_best.pth" "models\resnet50\model.pth" >nul
)
if not exist "models\efficientnet_b0\model.pth" if exist "efficientnet_b0_best.pth" (
    if not exist "models\efficientnet_b0" mkdir "models\efficientnet_b0"
    copy /y "efficientnet_b0_best.pth" "models\efficientnet_b0\model.pth" >nul
)
if not exist "models\swin\model.pth" if exist "swin_tiny_best.pth" (
    if not exist "models\swin" mkdir "models\swin"
    copy /y "swin_tiny_best.pth" "models\swin\model.pth" >nul
)

if not defined NEUROSCAN_DEVICE set "NEUROSCAN_DEVICE=cpu"

set "HAS_PTH=0"
if exist "models\resnet50\model.pth" set "HAS_PTH=1"
if exist "models\efficientnet_b0\model.pth" set "HAS_PTH=1"
if exist "models\swin\model.pth" set "HAS_PTH=1"

if "%HAS_PTH%"=="1" (
    "%PY%" -c "import torch, torchvision, timm" >nul 2>&1
    if errorlevel 1 (
        echo Dang cai thu vien PyTorch va timm...
        "%PY%" -m pip install -r requirements.txt
        if errorlevel 1 (
            pause
            exit /b 1
        )
    )
    "%PY%" -m src.app --verify-ready
    if errorlevel 1 (
        pause
        exit /b 1
    )
) else (
    echo Chua co file .pth. Ung dung se mo o che do Minh hoa ^(dummy^).
    echo Dat resnet50_best.pth, efficientnet_b0_best.pth, swin_tiny_best.pth vao thu muc goc du an de bat mo hinh that.
)

echo.
echo Dang mo NeuroScan Streamlit tai http://127.0.0.1:8501
"%PY%" -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
pause
