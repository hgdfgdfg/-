@echo off
chcp 65001 >nul
REM V20_P30_6: P8/P11 live_pool Top15/Top40 三模型评分 + 风险重排
python run_v20_p30_6_live_pool_three_model_rerank.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P30_6_LIVE_POOL_THREE_MODEL_RERANK_out" ^
  --mode recent ^
  --live_predict ^
  --live_decision_date 2026-04-30 ^
  --live_buy_date 2026-05-06 ^
  --live_p11_pool "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out\live_pool\V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv"
pause
