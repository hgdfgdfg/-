V20_P30_4_FORMAL_MAINLINE_codepack
====================================

定位
----
P30_4 不是继续“宽实验”，而是把 P30_2/P30_3 验证通过的主线固定成长期复跑正式版本：

1) T-1 收盘决策，T 日开盘买入；
2) 默认 no_open_gap / no_gap：--drop_feature_regex "(^open_gap$|gap)"；
3) 固定 P11 多配置 ensemble pool：默认 exact_stage2_top_n=15，mc_preselect_n=60，mc_pool_top_n=15；
4) 主 selector 只保留 K线收益回归三模型：
   - p30_4_model_kline_histgbr_ret
   - p30_4_model_kline_lgbm_ret
   - p30_4_model_kline_rf_ret
5) 默认不跑 agent-only / full wide / 低价值宽实验；
6) 输出两个正式 champion：收益冠军 + 稳健冠军；
7) 保留可选 P25/P30 verybigloss / risk guard 防守层；
8) 内置 H2 非重叠评估、fold-by-fold 复核、特征泄漏扫描。

一键运行
--------
双击：run_v20_p30_4_formal_mainline.bat

或命令行：
python run_v20_p30_4_formal_mainline.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_4_FORMAL_MAINLINE_out" ^
  --daily_table stock_daily_mainboard ^
  --mode rolling ^
  --hold_days 2 ^
  --exact_stage2_top_n 15 ^
  --mc_preselect_n 60 ^
  --mc_pool_top_n 15

可选防守版
----------
双击：run_v20_p30_4_formal_mainline_with_p25_guard.bat

或额外加参数：
  --enable_p25_verybigloss_guard --verybigloss_guard_quantile 0.80

核心默认参数
------------
--ablation kline
--score_regex "kline_(histgbr|lgbm|rf)_ret"
--policy_names "top1,risk_veto_top3_cash,emotion_guard_top3_cash,disagreement_guard_top5_cash"
--drop_feature_regex "(^open_gap$|gap)"

主要输出
--------
输出目录默认：V20_P30_4_FORMAL_MAINLINE_out

重点看这些文件：
1) V20_P30_4_RETURN_CHAMPION_top20.csv
   - 收益冠军候选，优先 avg_daily_ret。
2) V20_P30_4_STABLE_CHAMPION_top20.csv
   - 稳健冠军候选，优先 positive_fold_count / worst_fold / H2 稳定性。
3) V20_P30_4_champion_shortlist_top120.csv
   - 总候选池。
4) V20_P30_4_by_fold.csv
   - fold-by-fold 复核。
5) V20_P30_4_nonoverlap_H2_summary.csv
   - H2 非重叠汇总。
6) V20_P30_4_nonoverlap_H2_by_fold.csv
   - H2 非重叠 fold 复核。
7) V20_P30_4_feature_leak_scan.csv
   - 特征泄漏扫描。
8) V20_P30_4_dropped_features_no_open_gap.csv
   - 被 no_open_gap 口径删除的特征。
9) V20_P30_4_FORMAL_AUDIT_VERDICT.txt
   - 一页式审计结论。

和 P30_2/P30_3 的差异
---------------------
- P30_2：实验主程序，默认还保留多组 ablation/model/policy 的宽试验能力。
- P30_3：审计/复核包，用来验证 no_open_gap、pool_top_n、特征泄漏等敏感性。
- P30_4：正式主线包，默认就采用 no_open_gap + multi-config ensemble pool + K线 selector 三模型，不再默认跑宽实验。

注意
----
1) 仍然需要你本地已有 P11 输出目录和 DuckDB 日线库。
2) 如果 LightGBM 未安装，lgbm_ret 会自动缺席，但 histgbr_ret / rf_ret 仍可跑。
3) 如果想极简只看纯 top1，可加：--policy_names top1
4) 如果想临时复核 P30_2 式宽口径，可以手动改 --ablation / --score_regex，但这不属于 P30_4 默认正式主线。
