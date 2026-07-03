V20_P30_6_LIVE_POOL_ALL_TOP_THREE_MODEL_RERANK_fix1

Purpose:
- Read the DAILY P8/P11 live_pool latest_unlabeled.csv.
- Score EVERY live_pool candidate with HistGBR / LGBM / RF, not only Top15.
- Keep P8/P11 live_pool as the upstream candidate pool; P30_6 is the downstream scoreboard/rerank layer.

Main outputs:
- V20_P30_6_LIVE_ALL_TOP_THREE_MODEL_SCOREBOARD.csv   <-- primary file; ALL live_pool rows
- V20_P30_6_LIVE_TOPALL_THREE_MODEL_SCOREBOARD.csv    <-- alias; ALL live_pool rows
- V20_P30_6_LIVE_FINAL_RERANK_ALL.csv                 <-- all eligible candidates by final_score
- V20_P30_6_LIVE_FINAL_RERANK_TOPALL.csv              <-- alias when --p30_6_final_top_n <= 0
- V20_P30_6_LIVE_HARD_BANNED.csv
- V20_P30_6_LIVE_SOFT_PENALIZED.csv
- V20_P30_6_LIVE_FINAL_RECOMMENDATION.txt

Notes:
- --p30_6_scoreboard_top_n default is 0, meaning NO top15 cap.
- --p30_6_final_top_n default is 0, meaning save/recommend ALL eligible final rerank rows.
- If you still want a Top15 view, pass --p30_6_scoreboard_top_n 15.
- ST recognition is optional and depends on whether a name/stock_name column exists; manual selection can ignore this if needed.

Example:
python run_v20_p30_6_live_pool_three_model_rerank.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P30_6_LIVE_POOL_ALL_TOP_THREE_MODEL_RERANK_fix1_out_0430" ^
  --mode recent ^
  --live_predict ^
  --live_decision_date 2026-04-30 ^
  --live_buy_date 2026-05-06 ^
  --live_p11_pool "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out\live_pool\V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv"
