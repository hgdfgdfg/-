V20_P30_5_LATEST_FOLD_MAINLINE_fix1_live

改动：
1. 增加 live_predict / latest_unlabeled 口径：
   - 回测/训练仍使用 P11 有 future_ret_h 的历史候选池。
   - live 信号用 DuckDB 最新收盘日构造无标签候选，只打分，不参与训练/回测。
   - 输出 V20_P30_5_LIVE_NEXT_OPEN_BUY_SIGNALS_THREE_MODELS.csv/txt。

2. 增加连续涨停/超级缩量/一字板不可买过滤：
   - 默认过滤连续涨停 >=3 天。
   - 默认过滤一字板涨停。
   - 默认过滤连续涨停且 amount_ratio20 <=0.75 的超级缩量。
   - 会输出 raw topN 和 filtered buyable topN，方便核对 sz000609 这类票被过滤原因。

3. 重要输出：
   - V20_P30_5_LIVE_raw_topN_before_buyability_filter.csv
   - V20_P30_5_LIVE_filtered_buyable_topN.csv
   - V20_P30_5_LIVE_NEXT_OPEN_BUY_SIGNALS_THREE_MODELS.csv
   - V20_P30_5_LIVE_NEXT_OPEN_BUY_SIGNALS_THREE_MODELS.txt
   - V20_P30_5_live_latest_unlabeled_candidate_universe_raw.csv

运行：
python run_v20_p30_5_latest_fold_mainline_fix1_live.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_5_LATEST_FOLD_MAINLINE_fix1_live_out" ^
  --mode recent ^
  --live_predict

指定决策日/买入日示例：
python run_v20_p30_5_latest_fold_mainline_fix1_live.py ^
  --p11_out_dir "...\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "...\data\ashare.duckdb" ^
  --out_dir "...\V20_P30_5_LATEST_FOLD_MAINLINE_fix1_live_out_0429" ^
  --mode recent ^
  --live_decision_date 2026-04-29 ^
  --live_buy_date 2026-04-30

如想临时关闭不可买过滤：加 --no_live_filter_unbuyable_limitup。
