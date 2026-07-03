# V20_P30_6_LIVE_POOL_THREE_MODEL_RERANK

P30_6 是在 P30_5 fix3 基础上的实盘决策层增强版：

1. 不改 P30_5 的历史训练/回测三模型逻辑。
2. 继续读取 P8/P11 live_pool latest_unlabeled 候选池。
3. 不再只输出 HistGBR/LGBM/RF 各自 top1。
4. 对 live_pool 全部候选（通常 40 只）都输出三模型评分。
5. 单独输出 live_pool Top15 三模型评分表，方便人工看盘。
6. 增加 ST hard ban、原不可买 hard ban；post_board_liquidity_exhaust 改为软降权。
7. 增加 high_terminal_acceleration_risk 高位末端加速风险软降权。
8. 增加 final_score：LGBM + RF + HistGBR + P8/P11 共识 - 风险惩罚。

## 常用命令

python run_v20_p30_6_live_pool_three_model_rerank.py ^
  --p11_out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out" ^
  --duckdb_path "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\data\ashare.duckdb" ^
  --out_dir "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P30_6_LIVE_POOL_THREE_MODEL_RERANK_out_0430" ^
  --mode recent ^
  --live_predict ^
  --live_decision_date 2026-04-30 ^
  --live_buy_date 2026-05-06 ^
  --live_p11_pool "C:\Users\魏儒翌\Desktop\新建文件夹 (4)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out\live_pool\V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv"

如果历史池自动发现失败，可加：

  --history_p11_pool "C:\...\V20_P11_TRUE_stage2_pool_sample.csv"

## 重点输出

- V20_P30_6_LIVE_TOP15_THREE_MODEL_SCOREBOARD.csv
  - live_pool Top15 的三模型评分表，最适合人工选股。

- V20_P30_6_LIVE_ALL40_THREE_MODEL_SCOREBOARD.csv
  - live_pool 全部候选评分表。

- V20_P30_6_LIVE_FINAL_RERANK_TOP10.csv
  - final_score 风险重排后的 Top10。

- V20_P30_6_LIVE_HARD_BANNED.csv
  - ST、零振幅/超级缩量/一字等硬过滤票。

- V20_P30_6_LIVE_SOFT_PENALIZED.csv
  - post_board、高位末端加速等软降权票。

- V20_P30_6_LIVE_FINAL_RECOMMENDATION.txt
  - 最终简要推荐。

## final_score 默认权重

final_score =
  0.35 * LGBM_rank_score
+ 0.30 * RF_rank_score
+ 0.20 * HistGBR_rank_score
+ 0.15 * P8/P11_consensus_rank_score
- risk_penalty

可通过以下参数调整：

--p30_6_lgbm_weight
--p30_6_rf_weight
--p30_6_histgbr_weight
--p30_6_p8p11_weight
--p30_6_post_board_soft_penalty
--p30_6_terminal_accel_penalty

