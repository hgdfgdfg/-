V20_P30_5_LATEST_FOLD_MAINLINE

用途：从 V20_P30_4_FORMAL_MAINLINE_fix2 改出的最近一个fold正式预测版。

默认口径：
1. 接 P8/P11 recent10 clean 输出：V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out。
2. 严格要求 10 个唯一时间fold。
3. 默认 6train + 3valid + 1test，只跑最近一个 test fold。
4. 默认 no_open_gap：T-1 收盘决策，T 日开盘买入。
5. 默认只跑三模型 top1：kline_histgbr_ret / kline_lgbm_ret / kline_rf_ret。
6. 额外输出最近交易日三模型推荐：
   - V20_P30_5_LATEST_T_OPEN_BUY_SIGNALS_THREE_MODELS.csv
   - V20_P30_5_LATEST_T_OPEN_BUY_SIGNALS_THREE_MODELS.txt

推荐运行：
python run_v20_p30_5_latest_fold_mainline.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_5_LATEST_FOLD_MAINLINE_out" ^
  --mode recent
