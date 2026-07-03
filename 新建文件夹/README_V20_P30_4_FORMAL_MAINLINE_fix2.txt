V20_P30_4_FORMAL_MAINLINE_fix2

目的：配合 P8/P11 FIX3 的干净 19fold 输出，恢复 P30_3/P30_4 设计中的 6train + 3valid + 1test 滚动最近 10fold 严格 OOF。

P30_4 接口基本不变：
- --p11_out_dir
- --duckdb_path
- --out_dir
- --mode rolling/recent/both/quick

默认 p11_out_dir 改为：
C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_19FOLD_CLEAN_FIX3_out

核心修复：
1. 不再像 fix1 那样默认去重后继续跑。
2. 默认要求 P11 pool 有 19 个唯一时间 fold。
3. 如果发现 fold_11 = fold_02、fold_19 = fold_10 这种混跑污染，直接报错。
4. 通过审计后，按真实 trade_date 顺序重命名为 tfold_01~tfold_19。
5. --mode rolling 默认产生 10 个严格 split：
   train 6 folds + valid 3 folds + test 1 fold。
6. 继续默认 no_open_gap / kline 三模型 / multi-config ensemble pool。

推荐 CMD：
python run_v20_p30_4_formal_mainline_fix2.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_19FOLD_CLEAN_FIX3_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_4_FORMAL_MAINLINE_fix2_out" ^
  --mode rolling

正常输出审计：
- V20_P30_4_fix2_fold_date_audit.csv
- V20_P30_4_fix2_fold_duplicate_audit.csv   正常应为空
- V20_P30_4_fix2_fold_canonical_map.csv     正常应有 tfold_01~tfold_19
- V20_P30_4_fix2_temporal_split_audit.csv   正常应有 10 个 split 且 temporal_ok=True

调试参数：
--allow_fold_dedup 只用于诊断旧污染 P11，不建议用于正式结果。
