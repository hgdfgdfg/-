@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
cd /d %~dp0

python run_v20_p30_5_latest_fold_mainline.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_5_LATEST_FOLD_MAINLINE_guard_out" ^
  --mode recent ^
  --enable_p25_verybigloss_guard ^
  --verybigloss_guard_quantile 0.80

pause
