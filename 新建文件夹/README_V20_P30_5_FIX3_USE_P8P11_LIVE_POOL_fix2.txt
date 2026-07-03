V20_P30_5 FIX3 fix2

Fixes:
1) Separates historical recent10 P11 pool from one-day live_pool.
2) Adds --history_p11_pool to explicitly pass the labeled historical stage2/top15 pool CSV.
3) --live_p11_pool remains only for live latest_unlabeled prediction.

Typical usage:
python run_v20_p30_5_fix3_use_p8p11_live_pool.py ^
  --p11_out_dir "...\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --history_p11_pool "...\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out\V20_P11_TRUE_stage2_pool_sample.csv" ^
  --duckdb_path "...\data\ashare.duckdb" ^
  --out_dir "...\V20_P30_5_FIX3_fix2_out" ^
  --mode recent ^
  --live_predict ^
  --live_decision_date 2026-04-30 ^
  --live_buy_date 2026-05-06 ^
  --live_p11_pool "...\live_pool\V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv"
