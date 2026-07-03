V20_P30_6 LIVE_POOL ALL-TOP THREE-MODEL RERANK fix3_duckdb_live_features

本版基于 fix2_calendar_feature_date 继续修复：

1. live_pool 里若自带 ret_*/ma*_ratio/pos_*/dist_high_* 等K线派生特征，P30_6 live 阶段会先删除这些同名旧列。
2. P30_6 会重新从 --duckdb_path 读取到的 daily_feat 里，按 --live_decision_date / --live_buy_date 的 T-1 收盘可得口径重新 attach 实时特征。
3. 这样避免 live_pool 或历史池里旧特征覆盖 DuckDB 最新K线特征，解决 603031 这类股票表内 ma20_ratio/ret_* 与股票软件日K不一致的问题。
4. 新增审计文件：
   V20_P30_6_LIVE_DUCKDB_FEATURE_CHECK.csv
   用来核对 feature_date 是否等于 live_decision_date，以及 ret_*/ma*_ratio/pos_60 等实时特征。

运行命令示例：

python run_v20_p30_6_live_pool_three_model_rerank.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹\V20_P30_6_LIVE_POOL_ALL_TOP_THREE_MODEL_RERANK_fix3_out_0508" ^
  --mode recent ^
  --live_predict ^
  --live_decision_date 2026-05-08 ^
  --live_buy_date 2026-05-11 ^
  --live_p11_pool "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out\live_pool\V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv"

如果历史池自动发现失败，额外加：
  --history_p11_pool "...\V20_P11_TRUE_stage2_pool_sample.csv"

重点检查：
1. 日志里 daily panel read 是否读到 live_decision_date。
2. V20_P30_6_LIVE_DUCKDB_FEATURE_CHECK.csv 的 feature_date_matches_decision_date 是否大多为 True。
3. V20_P30_6_LIVE_ALL_TOP_THREE_MODEL_SCOREBOARD.csv 里的 ret_*/ma*_ratio 是否和股票软件大致一致。
