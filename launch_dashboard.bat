@echo off
title Tick-Gen Quant Lab Dashboard
echo Checking dependencies and Cython LOB extension...
pip install -r requirements.txt --quiet
python setup.py build_ext --inplace
echo Launching browser dashboard...
streamlit run dashboard.py
pause
