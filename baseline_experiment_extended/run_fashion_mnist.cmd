@echo off
cd /d "%~dp0"
python run_experiments.py --stage e1 --dataset fashion_mnist --methods target --device cuda --output-root runs_extended_fashion_mnist
exit /b %errorlevel%
