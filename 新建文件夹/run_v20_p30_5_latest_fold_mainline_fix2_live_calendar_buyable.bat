@echo off
cd /d %~dp0
python run_v20_p30_5_latest_fold_mainline_fix2_live_calendar_buyable.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_5_LATEST_FOLD_MAINLINE_fix2_live_calendar_buyable_out" ^
  --mode recent ^
  --live_predict
pause
