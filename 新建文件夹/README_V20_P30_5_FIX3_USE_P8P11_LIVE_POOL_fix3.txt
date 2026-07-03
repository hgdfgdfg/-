# V20_P30_5_FIX3_USE_P8P11_LIVE_POOL_fix3

修复：
- 历史 recent10 pool 继续用于训练/回测。
- --live_p11_pool 只用于 live 最新日预测。
- 修复 live_pool 与风险过滤表合并时的 duplicate date_x/date_y MergeError。

运行命令与 fix2 相同。
