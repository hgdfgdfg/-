V20_P30_6 LIVE_POOL ALL-TOP THREE-MODEL RERANK fix4_exright_safe

修复重点：
1. P30_6 风险重排里的 ret/MA/pos60/high_terminal_acceleration 改成除权安全口径。
2. 如果 DuckDB 有 qfq/adj/复权字段，优先使用显式复权价格。
3. 如果 DuckDB 没有复权字段，自动检测相邻日 close 跳变超过 22% 的疑似除权断层，使用 synthetic front-adjusted 连续价格计算风险特征。
4. 真实交易价格、买入/卖出、零振幅、一字板、成交额/量仍使用 raw OHLC，不改变实盘成交口径。
5. 新增输出 V20_P30_6_LIVE_EXRIGHT_ADJUSTED_RISK_FEATURE_CHECK.csv，用来核对每只 live 候选的 exright_adjust_method、risk_adj_ma20、terminal_ret5/10/20、terminal_close_ma20_dist 等。

运行命令保持不变，例如：
python run_v20_p30_6_live_pool_three_model_rerank.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹\V20_P30_6_LIVE_POOL_ALL_TOP_THREE_MODEL_RERANK_fix4_out_0508" ^
  --mode recent ^
  --live_predict ^
  --live_decision_date 2026-05-08 ^
  --live_buy_date 2026-05-11 ^
  --live_p11_pool "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out\live_pool\V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv"

优先核对：
- V20_P30_6_LIVE_EXRIGHT_ADJUSTED_RISK_FEATURE_CHECK.csv
- V20_P30_6_LIVE_FINAL_RERANK_ALL.csv
- V20_P30_6_LIVE_ALL_TOP_THREE_MODEL_SCOREBOARD.csv
