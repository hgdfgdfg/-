V20_P30_6 LIVE_POOL ALL_TOP THREE_MODEL RERANK fix2_calendar_feature_date

Fixes:
1. When --live_predict is enabled, daily panel read range now extends to --live_decision_date / --live_buy_date, not just historical pool max date + buffer.
2. Daily panel symbol universe now includes symbols from --live_p11_pool, so live candidates outside the historical P11 pool can still receive latest risk/K-line diagnostics.
3. This prevents false no_bar_on_decision_date / missing_live_risk_bar when DuckDB already contains the decision_date bar.
