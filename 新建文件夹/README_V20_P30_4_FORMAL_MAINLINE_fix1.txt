V20_P30_4_FORMAL_MAINLINE_fix2
================================

定位：P30_4 正式主线修正版。

核心修复：
1. 不再相信 P11/P30 源文件里的 fold_id 编号顺序。
2. 启动后扫描每个 fold_id 的真实 trade_date 起止日期。
3. 对完全相同日期区间的 fold 自动去重。
   例如 fold_10 和 fold_19 同为 2026-02-27 ~ 2026-04-07 时，只保留一个。
4. 按真实 trade_date 顺序重建 fold_id：tfold_01, tfold_02, ...。
5. 按重建后的时间顺序自动生成 rolling split。
6. 强制审计 train < valid < test；发现倒挂直接报错，不再输出污染结果。

仍然保留的正式主线：
- T-1 收盘决策，T 日开盘买入
- 默认去掉 open_gap / gap
- multi-config ensemble pool
- K线 selector
- 只保留三个模型：
  - kline_histgbr_ret
  - kline_lgbm_ret
  - kline_rf_ret
- 输出收益冠军、稳健冠军、H2 非重叠评估、泄漏扫描

重要说明：
如果你的 P11 源头只有 10 个唯一日期 fold，fix2 严格使用 6 train + 3 valid + 1 test 时，只会产生 1 个 OOF test split。
这是正确行为：宁可少跑，也不能重复 fold 或时间倒挂。
如果 P11 源头有 19 个真实唯一时间 fold，则会自动产生 10 个 rolling OOF split。

推荐运行命令：
python run_v20_p30_4_formal_mainline_fix2.py --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_out" --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_4_FORMAL_MAINLINE_fix2_out" --mode rolling

如果想在 10 个唯一 fold 上做更多滚动测试，可以临时降低窗口，例如：
python run_v20_p30_4_formal_mainline_fix2.py --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_out" --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_4_FORMAL_MAINLINE_fix2_out_w4v2" --mode rolling --train_fold_count 4 --valid_fold_count 2

新增审计文件：
- V20_P30_4_fix2_fold_date_audit.csv
- V20_P30_4_fix2_fold_duplicate_audit.csv
- V20_P30_4_fix2_fold_canonical_map.csv
- V20_P30_4_fix2_fold_dropped_duplicate_ranges.csv
- V20_P30_4_fix2_clean_temporal_folds.csv
- V20_P30_4_fix2_temporal_split_audit.csv

重点看：
1. V20_P30_4_fix2_fold_duplicate_audit.csv
   检查 fold_10/fold_19 等重复日期段是否被识别。
2. V20_P30_4_fix2_fold_canonical_map.csv
   检查原始 fold_id 被映射到哪个 tfold_xx。
3. V20_P30_4_fix2_temporal_split_audit.csv
   检查 temporal_ok 是否全部为 True。

不要使用：
--allow_duplicate_fold_ranges
除非你只是调试源数据；正式结果不应该保留重复日期 fold。
