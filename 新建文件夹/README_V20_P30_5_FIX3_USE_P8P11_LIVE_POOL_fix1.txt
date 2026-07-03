V20_P30_5_FIX3_USE_P8P11_LIVE_POOL_fix1

修复内容：
1. 历史 recent10 P11 pool 自动发现会跳过 p11_out_dir/live_pool/*.csv。
2. V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv 只在 --live_p11_pool 指定后用于 live_predict，不再参与历史 fold 审计。
3. 解决报错：unique date ranges=1, expected=10; fold_id count=1, expected=10。

日常正确流程：
先跑 P8/P11 --mode live_pool 生成 live_pool/latest_unlabeled.csv；
再跑本包 P30_5 fix1，--p11_out_dir 指向历史 recent10 P11 目录，--live_p11_pool 指向 live_pool CSV。
