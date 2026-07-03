V20_P30_5_LATEST_FOLD_MAINLINE_fix2_live_calendar_buyable

定位：
- 历史回测逻辑不改：仍然是 recent10 P11 pool + 6train/3valid/1test + kline 三模型 + top1。
- 修复 live_predict：训练用有标签历史，最新无标签日只打分；买入日使用 DuckDB 真实交易日或手动 --live_buy_date，不再简单日历 +1。
- 强化不可买过滤：连续涨停、一字板、超级缩量、零振幅缩量、前期高度板/near-limitup 后流动性枯竭。

为什么 P30_5 看起来可能不如 P30_4：
- 如果 P30_4 用的是旧输出或不同日期段，不能直接比较。
- P30_5 recent10 的最新 test fold 会随着数据库更新后移，例如 2026-03-19~2026-04-27；它不等于旧 P30_4 的 2026-02-27~2026-04-07。
- 在同一个 P11 输出、同一个 test fold、同一套参数下，P30_5 与 P30_4 最近单 fold 应该接近；差异主要来自候选池/日期段/live_universe 是否一致。

常规运行：
python run_v20_p30_5_latest_fold_mainline_fix2_live_calendar_buyable.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_5_LATEST_FOLD_MAINLINE_fix2_live_calendar_buyable_out" ^
  --mode recent ^
  --live_predict

如果 DuckDB 只到决策日，尚未包含下一交易日，程序会输出：
V20_P30_5_LIVE_NEXT_TRADING_DAY_REQUIRED.csv
这时请手动指定下一真实A股交易日，例如：
  --live_decision_date 2026-04-30 ^
  --live_buy_date 2026-05-06

重点输出：
- V20_P30_5_LIVE_NEXT_OPEN_BUY_SIGNALS_THREE_MODELS.txt
- V20_P30_5_LIVE_NEXT_OPEN_BUY_SIGNALS_THREE_MODELS.csv
- V20_P30_5_LIVE_raw_topN_before_buyability_filter.csv
- V20_P30_5_LIVE_filtered_buyable_topN.csv
- V20_P30_5_LIVE_NEXT_TRADING_DAY_REQUIRED.csv

新增过滤字段：
- live_filter_reason
- limitup_countN_live
- near_limitup_countN_live
- max_consecutive_limitup_N_live
- amount_ratio20_live
- amp_live
- buy_date_source
