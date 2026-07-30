
@echo off
echo ==========================================================
echo      InfraGuard: System Anomaly Detection & Reporting
echo ==========================================================
echo.
echo [1/3] Checking dependencies...
pip install -r requirements.txt
echo.
echo [2/3] Setting up project data...
python setup_project.py
echo.
echo [3/3] Running Project Pipeline...
python src/project_pipeline.py
echo.
echo ==========================================================
echo                 Execution Completed
echo ==========================================================
pause
