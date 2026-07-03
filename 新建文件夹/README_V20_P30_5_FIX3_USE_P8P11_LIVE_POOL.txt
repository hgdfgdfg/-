V20_P30_5_FIX3_USE_P8P11_LIVE_POOL

作用：P30_5 live_predict 优先读取 P8/P11 live_pool 输出，只在最新 30seed 缩池候选上做三模型重排和不可买过滤。
历史回测部分不改变，仍然使用 p11_out_dir 的有标签 P11 pool。

示例：
python run_v20_p30_5_fix3_use_p8p11_live_pool.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P30_5_FIX3_USE_P8P11_LIVE_POOL_out" ^
  --mode recent ^
  --live_predict ^
  --live_decision_date 2026-04-30 ^
  --live_buy_date 2026-05-06 ^
  --live_p11_pool "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out\live_pool\V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv"

主要看：
V20_P30_5_LIVE_NEXT_OPEN_BUY_SIGNALS_THREE_MODELS.txt
V20_P30_5_LIVE_filtered_buyable_topN.csv
V20_P30_5_LIVE_raw_topN_before_buyability_filter.csv

如果不传 --live_p11_pool，会退回旧版 p11_symbols 简化扫描，不推荐作为正式实盘口径。
