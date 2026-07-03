# -*- coding: utf-8 -*-
"""
V20_P30_5_LATEST_FOLD_MAINLINE

P30_5 正式主线版：
1) 不再把 full stage2 pool 粗暴混选后直接评估；
2) 把 P11 的多个固定 stage2_top_n=15 配置视为多个“专家推荐源”；
3) 每日按 symbol 聚合多配置共识，形成 Multi-Config Ensemble Candidate Universe；
4) 用事前 multi-config 共识特征 + P30 多 agent + DuckDB 事前 K线/市场特征，做 OOF oracle proxy；
5) 用向量化 selection/evaluation，避免 P30_1 旧版 1650 策略逐组慢循环。
"""

import argparse, json, gc, math, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore', category=UserWarning, message='X does not have valid feature names.*')
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

from v20_p30_1_multi_config_oracle_proxy.utils import Logger, ensure_dir, save_json, cleanup
from v20_p30_1_multi_config_oracle_proxy.data import load_stage2_pool, read_daily_panel, load_config
from v20_p30_1_multi_config_oracle_proxy.features import build_daily_features
from v20_p30_1_multi_config_oracle_proxy.run import (
    to_dt64ns, make_splits, attach_future_labels_from_daily, attach_pretrade_features,
    add_agent_scores, assign_splits, safe_feature_columns,
)
from v20_p30_1_multi_config_oracle_proxy.eval import summarize_daily, by_fold, nonoverlap_h2

PKG_NAME='V20_P30_6_LIVE_POOL_THREE_MODEL_RERANK'
FORBIDDEN_KEYWORDS=['future','oracle','label','target','ret_h','avg_daily_ret','hit16','hit20','big_loss','very_big_loss','source_label','rank_future','daily_best','is_best','answer','leak']
CONFIG_COLS=['source_label','shrink_rule','shrink_top_k','stage2_method','stage2_top_n']


def parse_args():
    ap=argparse.ArgumentParser(description='V20_P30_6: P8/P11 live_pool Top15/Top40 three-model scoreboard + risk rerank')
    ap.add_argument('--p11_out_dir', default=r'C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_RECENT10_CLEAN_FIX1_out')
    ap.add_argument('--history_p11_pool', default='', help='Optional explicit historical recent10 P11 stage2/top15 pool CSV. Use this when p11_out_dir also contains live_pool or autodiscovery cannot find the history pool. This file is used only for training/backtest; --live_p11_pool is used only for live prediction.')
    ap.add_argument('--duckdb_path', default=r'C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb')
    ap.add_argument('--out_dir', default=r'C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_5_LATEST_FOLD_MAINLINE_out')
    ap.add_argument('--daily_table', default='stock_daily_mainboard')
    ap.add_argument('--config', default='conf/v20_p30_5_formal_mainline.json')
    ap.add_argument('--mode', default='recent', choices=['rolling','recent','both','quick'], help='P30_5 default recent: only latest test fold')
    ap.add_argument('--hold_days', type=int, default=2)
    ap.add_argument('--random_state', type=int, default=202605)
    ap.add_argument('--exact_stage2_top_n', type=int, default=15)
    ap.add_argument('--config_limit', type=int, default=0, help='debug: use first N P11 configs; 0=all')
    ap.add_argument('--mc_preselect_n', type=int, default=60, help='preselect top N symbols per day by multi-config heuristic before K-line attach; 0=keep all')
    ap.add_argument('--mc_pool_top_n', type=int, default=15, help='formal ensemble pool topN used by score/policy selection')
    ap.add_argument('--ablation', default='kline', help='P30_5 default kline only; optional comma list: mc,agent,kline,agent_mc,agent_kline_mc,full')
    ap.add_argument('--max_models', type=int, default=0, help='limit learned model count; 0=all selected formal models')
    ap.add_argument('--score_regex', default='kline_(histgbr|lgbm|rf)_ret', help='P30_5 default: only K-line selector ret models')
    ap.add_argument('--policy_names', default='top1', help='formal policies; use top1 only for pure no-guard')
    ap.add_argument('--save_full_scored', action='store_true', help='save OOF scored row-level csv; can be large')
    ap.add_argument('--drop_feature_regex', default='(^open_gap$|gap)', help='formal default removes open_gap/gap-like features to match T-1 close decision -> T open buy')
    ap.add_argument('--enable_p25_verybigloss_guard', action='store_true', help='optional defense layer: veto candidates with high P25/P30 very-big-loss risk proxy when available')
    ap.add_argument('--verybigloss_guard_quantile', type=float, default=0.80, help='used only with --enable_p25_verybigloss_guard')
    # p30_5: do not trust fold_id numbering inherited from P30_2/P11.
    # Build strict chronological folds from actual trade_date ranges, then generate rolling splits.
    ap.add_argument('--train_fold_count', type=int, default=6, help='p30_5 temporal rolling: number of historical folds used for train')
    ap.add_argument('--valid_fold_count', type=int, default=3, help='p30_5 temporal rolling: number of following folds used for validation')
    ap.add_argument('--expected_unique_folds', type=int, default=10, help='P30_5 strict audit: require clean recent10 P11 pool with this many unique chronological fold date ranges')
    ap.add_argument('--allow_fold_dedup', action='store_true', help='debug only: dedupe duplicate date ranges like fix1; default aborts on mixed/stale P11 pool')
    # fix1_live: train/evaluate with labeled P11 pool, but also score latest unlabeled/live universe from DuckDB.
    ap.add_argument('--live_predict', action='store_true', default=True, help='enable latest_unlabeled live scoring: train on labeled pool, score latest DuckDB decision date without future labels')
    ap.add_argument('--no_live_predict', dest='live_predict', action='store_false', help='disable latest_unlabeled live scoring')
    ap.add_argument('--live_decision_date', default='', help='T-1 close decision date for live signal; default=max DuckDB date <= live_buy_date if set, else max DuckDB date')
    ap.add_argument('--live_buy_date', default='', help='T open buy date for live signal; if omitted, use next known A-share trading day from DuckDB; if unavailable, output NEXT_TRADING_DAY_REQUIRED')
    ap.add_argument('--allow_calendar_next_buy_date', action='store_true', help='fallback to calendar weekday +1 when next trading day is not present in DuckDB; default is safer and requires manual --live_buy_date')
    ap.add_argument('--live_universe', default='p11_symbols', choices=['p11_symbols','all_daily_symbols'], help='fallback live symbol universe when --live_p11_pool is not provided')
    ap.add_argument('--live_p11_pool', default='', help='P8/P11 live_pool csv, e.g. V20_P11_TRUE_LIVE_POOL_latest_unlabeled.csv. If provided, P30_5 live_predict ranks only this latest_unlabeled shrink pool.')
    ap.add_argument('--live_min_history_days', type=int, default=180, help='require at least this many historical bars before decision date for live symbols')
    ap.add_argument('--live_top_n_per_model', type=int, default=20, help='save top N filtered live candidates per model')
    ap.add_argument('--live_filter_unbuyable_limitup', action='store_true', default=True, help='filter consecutive/super-shrink/one-word limit-up stocks from live signal')
    ap.add_argument('--no_live_filter_unbuyable_limitup', dest='live_filter_unbuyable_limitup', action='store_false')
    ap.add_argument('--live_ban_consecutive_limitup_days', type=int, default=3, help='ban if consecutive limit-up days ending at decision date >= this')
    ap.add_argument('--live_ban_near_limitup_days', type=int, default=5, help='ban if near-limit-up count in recent window is too high together with shrink/one-word flags')
    ap.add_argument('--live_ban_amount_ratio20_max', type=float, default=0.75, help='super-shrink threshold: latest amount / previous 20-day amount mean')
    ap.add_argument('--live_ban_oneword_amp_max', type=float, default=0.006, help='one-word-board threshold: (high-low)/close <= this on a limit-up day')
    ap.add_argument('--live_ban_zero_amp_max', type=float, default=0.006, help='ban extremely low/zero amplitude + shrink/liquidity exhaustion even if not limit-up today')
    ap.add_argument('--live_ban_post_board_lookback_days', type=int, default=15, help='look back this many bars for prior limit-up/near-limit-up board history')
    ap.add_argument('--live_ban_post_board_near_limitups', type=int, default=4, help='ban if recent near-limit-up count >= this and latest liquidity/amp is abnormal')
    ap.add_argument('--live_ban_post_board_limitups', type=int, default=2, help='ban if recent limit-up count >= this and latest liquidity/amp is abnormal')
    ap.add_argument('--live_ban_post_board_amount_ratio_max', type=float, default=0.85, help='post-board shrink threshold: latest amount / prior 20-day amount mean')
    ap.add_argument('--live_ban_post_board_amp_max', type=float, default=0.012, help='post-board low amplitude threshold used with recent board history')

    # P30_6: live_pool full-scoreboard + risk rerank outputs for manual/production decision.
    ap.add_argument('--p30_6_scoreboard_top_n', type=int, default=0, help='P30_6: save a supplemental Top-N live_pool scoreboard by _stage2_rank; <=0 means all live_pool candidates. The main ALL_TOP scoreboard always scores the full live_pool.')
    ap.add_argument('--p30_6_final_top_n', type=int, default=0, help='P30_6: final risk-rerank top N to save/recommend; <=0 means save/recommend all eligible candidates.')
    ap.add_argument('--p30_6_lgbm_weight', type=float, default=0.35, help='P30_6 final score weight for LGBM rank score')
    ap.add_argument('--p30_6_rf_weight', type=float, default=0.30, help='P30_6 final score weight for RF rank score / risk confirmation')
    ap.add_argument('--p30_6_histgbr_weight', type=float, default=0.20, help='P30_6 final score weight for HistGBR rank score')
    ap.add_argument('--p30_6_p8p11_weight', type=float, default=0.15, help='P30_6 final score weight for P8/P11 live_pool consensus rank score')
    ap.add_argument('--p30_6_post_board_soft_penalty', type=float, default=0.15, help='P30_6: post_board_liquidity_exhaust is soft penalty, not hard ban')
    ap.add_argument('--p30_6_terminal_accel_penalty', type=float, default=0.25, help='P30_6: high terminal acceleration risk soft penalty')
    ap.add_argument('--p30_6_hard_ban_st', action='store_true', default=True, help='P30_6: hard ban ST/*ST names when a name column is available')
    ap.add_argument('--no_p30_6_hard_ban_st', dest='p30_6_hard_ban_st', action='store_false')
    return ap.parse_args()


def norm_pool(df, hold_days):
    d=df.copy()
    if 'trade_date' not in d.columns:
        for c in ['date','dt','pred_date','signal_date']:
            if c in d.columns: d['trade_date']=d[c]; break
    if 'symbol' not in d.columns:
        for c in ['ts_code','code','stock','ticker']:
            if c in d.columns: d['symbol']=d[c]; break
    if 'fold_id' not in d.columns:
        for c in ['fold','test_fold']:
            if c in d.columns: d['fold_id']=d[c]; break
    miss=[c for c in ['fold_id','trade_date','symbol'] if c not in d.columns]
    if miss: raise RuntimeError(f'P11 pool missing required columns: {miss}')
    d['trade_date']=to_dt64ns(d['trade_date']).values
    d['fold_id']=d['fold_id'].astype(str)
    d['symbol']=d['symbol'].astype(str)
    for c in ['source_label','shrink_rule','stage2_method']:
        if c in d.columns: d[c]=d[c].astype(str).str.strip()
    for c in ['shrink_top_k','stage2_top_n','_stage2_rank','stage2_pool_size']:
        if c in d.columns: d[c]=pd.to_numeric(d[c], errors='coerce')
    if 'future_ret_h' in d.columns:
        d['future_ret_h']=pd.to_numeric(d['future_ret_h'], errors='coerce')
        if 'future_avg_daily_ret' not in d.columns:
            d['future_avg_daily_ret']=d['future_ret_h']/float(hold_days)
        else:
            d['future_avg_daily_ret']=pd.to_numeric(d['future_avg_daily_ret'], errors='coerce')
    return d


def choose_pool_score_col(df, cfg):
    for c in cfg.get('pool_score_candidates',[]):
        if c in df.columns and pd.to_numeric(df[c], errors='coerce').notna().sum()>0:
            return c
    nums=[c for c in df.columns if df[c].dtype.kind in 'ifb']
    for c in nums:
        lc=c.lower()
        if any(k in lc for k in ['score','vote','consensus','retained','zscore']) and not any(b in lc for b in FORBIDDEN_KEYWORDS):
            return c
    return None


def make_config_id(df):
    parts=[]
    for c in CONFIG_COLS:
        if c in df.columns:
            parts.append(c + '_' + df[c].astype(str).str.replace(r'\s+','',regex=True))
    if not parts:
        return pd.Series('config_unknown', index=df.index)
    out=parts[0]
    for p in parts[1:]: out=out+'__'+p
    return out


def filter_exact_p11_configs(df, exact_top_n, config_limit, logger, out_dir):
    d=df.copy()
    if 'stage2_top_n' in d.columns:
        d=d[pd.to_numeric(d['stage2_top_n'], errors='coerce')==int(exact_top_n)].copy()
    if len(d)==0:
        raise RuntimeError(f'No rows matched stage2_top_n={exact_top_n}. Check V20_P11_TRUE_stage2_pool_sample.csv')
    d['mc_config_id']=make_config_id(d)
    cfg_tbl=(d.groupby(['mc_config_id']+[c for c in CONFIG_COLS if c in d.columns], dropna=False)
              .agg(rows=('symbol','size'), dates=('trade_date','nunique'), symbols=('symbol','nunique'))
              .reset_index().sort_values(['dates','rows'], ascending=[False,False]))
    if config_limit and config_limit>0:
        keep=set(cfg_tbl.head(config_limit)['mc_config_id'])
        d=d[d['mc_config_id'].isin(keep)].copy()
        cfg_tbl=cfg_tbl[cfg_tbl['mc_config_id'].isin(keep)].copy()
    cfg_tbl.to_csv(Path(out_dir)/'V20_P30_5_selected_p11_configs.csv', index=False, encoding='utf-8-sig')
    logger.log(f'P30_5 exact P11 configs selected | n={cfg_tbl.mc_config_id.nunique()} | rows={len(d):,} | exact_stage2_top_n={exact_top_n}')
    return d, cfg_tbl


def rank_pct_by_group(df, col, group_cols, ascending=True):
    x=pd.to_numeric(df[col], errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.0)
    return x.groupby([df[c] for c in group_cols]).rank(method='average', pct=True, ascending=ascending).fillna(0.5)


def z_by_group(df, col, group_cols):
    x=pd.to_numeric(df[col], errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.0)
    g=[df[c] for c in group_cols]
    mu=x.groupby(g).transform('mean')
    sd=x.groupby(g).transform('std').replace(0,np.nan)
    return ((x-mu)/sd).replace([np.inf,-np.inf],np.nan).fillna(0.0)



def _fold_num(x):
    import re
    m=re.search(r'(\d+)', str(x))
    return int(m.group(1)) if m else 10**9


def p30_5_temporal_fold_audit(df, out_dir, logger, expected_unique_folds=10, allow_fold_dedup=False):
    """P30_5: strict fold schedule audit.

    FIX1 used date-range de-duplication as a safety net. P30_5 is for the corrected P8/P11 source:
    it expects a clean recent10fold pool. If the pool is still mixed/stale, abort by default instead of
    silently reducing it to 10 folds. Use --allow_fold_dedup only for diagnostics.
    """
    out_dir=Path(out_dir)
    d=df.copy()
    if 'orig_fold_id' not in d.columns:
        d['orig_fold_id']=d['fold_id'].astype(str)
    d['trade_date']=pd.to_datetime(d['trade_date'], errors='coerce').dt.normalize()
    fold_tbl=(d.groupby('orig_fold_id', dropna=False)
        .agg(start_date=('trade_date','min'), end_date=('trade_date','max'), n_dates=('trade_date','nunique'), rows=('symbol','size'), symbols=('symbol','nunique'))
        .reset_index())
    fold_tbl['fold_num']=fold_tbl['orig_fold_id'].map(_fold_num)
    fold_tbl=fold_tbl.sort_values(['start_date','end_date','fold_num','orig_fold_id']).reset_index(drop=True)
    fold_tbl['temporal_order_by_date']=np.arange(1, len(fold_tbl)+1)
    fold_tbl['date_range_key']=fold_tbl['start_date'].dt.strftime('%Y-%m-%d')+'__'+fold_tbl['end_date'].dt.strftime('%Y-%m-%d')
    fold_tbl['duplicate_range_count']=fold_tbl.groupby('date_range_key')['orig_fold_id'].transform('nunique')
    fold_tbl['is_duplicate_range']=fold_tbl['duplicate_range_count']>1
    by_num=fold_tbl.sort_values(['fold_num','orig_fold_id']).reset_index(drop=True)
    numeric_order_ok=bool(by_num['start_date'].is_monotonic_increasing and by_num['end_date'].is_monotonic_increasing)
    fold_tbl['numeric_order_ok_global']=numeric_order_ok
    fold_tbl.to_csv(out_dir/'V20_P30_5_fold_date_audit.csv', index=False, encoding='utf-8-sig')

    dup_tbl=fold_tbl[fold_tbl['is_duplicate_range']].sort_values(['start_date','end_date','fold_num','orig_fold_id']).copy()
    dup_tbl.to_csv(out_dir/'V20_P30_5_fold_duplicate_audit.csv', index=False, encoding='utf-8-sig')

    unique_ranges=int(fold_tbl['date_range_key'].nunique())
    fold_count=int(fold_tbl['orig_fold_id'].nunique())
    expected=int(expected_unique_folds or 0)
    errors=[]
    if expected and unique_ranges != expected:
        errors.append(f'unique date ranges={unique_ranges}, expected={expected}')
    if expected and fold_count != expected:
        errors.append(f'fold_id count={fold_count}, expected={expected}')
    if len(dup_tbl):
        errors.append('duplicate fold date ranges found')
    if not numeric_order_ok:
        errors.append('fold_id numeric order is not chronological')

    if errors and not allow_fold_dedup:
        logger.log('P30_5 ERROR | mixed/stale P11 pool: ' + '; '.join(errors))
        raise RuntimeError('P30_5 requires a clean recent10 P11 pool. ' + '; '.join(errors) + '. Rebuild P8/P11 with RECENT10_FIX1 clean output_dir, then rerun P30_5.')

    if errors and allow_fold_dedup:
        logger.log('P30_5 WARNING | --allow_fold_dedup enabled; duplicate/stale ranges will be reduced like fix1. This is diagnostic only.')
        keep_tbl=(fold_tbl.sort_values(['date_range_key','fold_num','orig_fold_id'])
            .groupby('date_range_key', as_index=False).head(1)
            .sort_values(['start_date','end_date','fold_num','orig_fold_id'])
            .reset_index(drop=True))
    else:
        keep_tbl=fold_tbl.sort_values(['start_date','end_date','fold_num','orig_fold_id']).reset_index(drop=True)

    keep_tbl['temporal_order']=np.arange(1, len(keep_tbl)+1)
    keep_tbl['fold_id_clean']=keep_tbl['temporal_order'].map(lambda i: f'tfold_{int(i):02d}')
    keep_tbl['kept_for_p30_5']=True
    keep_tbl.to_csv(out_dir/'V20_P30_5_fold_canonical_map.csv', index=False, encoding='utf-8-sig')
    dropped=fold_tbl[~fold_tbl['orig_fold_id'].isin(set(keep_tbl['orig_fold_id']))].copy()
    dropped.to_csv(out_dir/'V20_P30_5_fold_dropped_duplicate_ranges.csv', index=False, encoding='utf-8-sig')

    before=len(d)
    map_df=keep_tbl[['orig_fold_id','fold_id_clean','temporal_order','start_date','end_date']].copy()
    d=d.merge(map_df,on='orig_fold_id',how='inner')
    d['fold_id']=d['fold_id_clean'].astype(str)
    after=len(d)
    logger.log(f'P30_5 fold schedule audit OK | original_folds={fold_count} unique_ranges={unique_ranges} expected={expected} rows_before={before:,} rows_after={after:,} splits_possible={max(0, len(keep_tbl)-9)}')
    return d

def make_p30_5_temporal_splits(df, mode, train_fold_count=6, valid_fold_count=3, out_dir=None, logger=None):
    """Generate rolling splits from cleaned chronological folds; never from hard-coded fold ids."""
    d=df.copy()
    d['trade_date']=pd.to_datetime(d['trade_date'], errors='coerce').dt.normalize()
    ft=(d.groupby('fold_id', dropna=False)
        .agg(start_date=('trade_date','min'), end_date=('trade_date','max'), n_dates=('trade_date','nunique'), rows=('symbol','size'))
        .reset_index()
        .sort_values(['start_date','end_date','fold_id'])
        .reset_index(drop=True))
    ft['temporal_order']=np.arange(1,len(ft)+1)
    if out_dir is not None:
        ft.to_csv(Path(out_dir)/'V20_P30_5_clean_temporal_folds.csv', index=False, encoding='utf-8-sig')
    n=len(ft); need=int(train_fold_count)+int(valid_fold_count)+1
    if n < need:
        raise RuntimeError(f'p30_5 strict temporal split needs at least {need} unique folds, but only {n} unique date ranges remain. Reduce --train_fold_count/--valid_fold_count or provide a P11 pool with more true chronological folds.')
    splits=[]
    first_test=int(train_fold_count)+int(valid_fold_count)
    test_indices=list(range(first_test,n))
    if mode=='recent':
        test_indices=[n-1]
    elif mode=='quick':
        test_indices=test_indices[-min(2,len(test_indices)):]
    elif mode=='both':
        # rolling already contains the recent split if possible; avoid duplicate test fold.
        test_indices=list(range(first_test,n))
    elif mode!='rolling':
        raise RuntimeError(f'p30_5 unsupported mode={mode}; use rolling/recent/both/quick')
    for ti in test_indices:
        train_ids=ft.iloc[ti-valid_fold_count-train_fold_count:ti-valid_fold_count]['fold_id'].astype(str).tolist()
        valid_ids=ft.iloc[ti-valid_fold_count:ti]['fold_id'].astype(str).tolist()
        test_id=str(ft.iloc[ti]['fold_id'])
        tr_max=ft[ft.fold_id.isin(train_ids)]['end_date'].max()
        va_min=ft[ft.fold_id.isin(valid_ids)]['start_date'].min()
        va_max=ft[ft.fold_id.isin(valid_ids)]['end_date'].max()
        te_min=ft[ft.fold_id==test_id]['start_date'].min()
        ok=bool(pd.notna(tr_max) and pd.notna(va_min) and pd.notna(va_max) and pd.notna(te_min) and tr_max < va_min and va_max < te_min)
        splits.append({'split_name':f'p30_5_rolling_{test_id}', 'train_folds':train_ids, 'valid_folds':valid_ids, 'test_folds':[test_id], 'temporal_ok':ok})
    audit=[]
    for sp in splits:
        row={'split_name':sp['split_name'],'train_folds':'|'.join(sp['train_folds']),'valid_folds':'|'.join(sp['valid_folds']),'test_folds':'|'.join(sp['test_folds']),'temporal_ok':sp['temporal_ok']}
        for part,ids in [('train',sp['train_folds']),('valid',sp['valid_folds']),('test',sp['test_folds'])]:
            sub=ft[ft.fold_id.isin(ids)]
            row[f'{part}_start']=sub['start_date'].min(); row[f'{part}_end']=sub['end_date'].max(); row[f'{part}_n_folds']=len(sub)
        audit.append(row)
    audit_df=pd.DataFrame(audit)
    if out_dir is not None:
        audit_df.to_csv(Path(out_dir)/'V20_P30_5_temporal_split_audit.csv', index=False, encoding='utf-8-sig')
    bad=int((~audit_df['temporal_ok']).sum()) if len(audit_df) else 0
    if logger is not None:
        logger.log(f'P30_5 temporal splits generated | mode={mode} unique_folds={n} splits={len(splits)} train={train_fold_count} valid={valid_fold_count} temporal_violations={bad}')
    if bad:
        raise RuntimeError('p30_5 temporal split audit failed: train/valid/test date order violation found. See V20_P30_5_temporal_split_audit.csv')
    return splits

def build_multi_config_universe(df, cfg, logger, out_dir, exact_stage2_top_n=15, preselect_n=60):
    d=df.copy()
    score_col=choose_pool_score_col(d,cfg)
    if score_col is None:
        d['_mc_raw_pool_score']=0.0
        score_col='_mc_raw_pool_score'
    d['_mc_pool_score']=pd.to_numeric(d[score_col], errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.0)
    if '_stage2_rank' in d.columns:
        d['_mc_rank']=pd.to_numeric(d['_stage2_rank'], errors='coerce')
        before=len(d)
        d=d[(d['_mc_rank'].isna()) | (d['_mc_rank']<=int(exact_stage2_top_n))].copy()
        logger.log(f'P30_5 strict rank filter | _stage2_rank <= {exact_stage2_top_n} | before={before:,} after={len(d):,}')
        d['_mc_rank']=d['_mc_rank'].fillna(999.0)
    else:
        d['_mc_rank']=d.groupby(['mc_config_id','fold_id','trade_date'])['_mc_pool_score'].rank(method='first', ascending=False)
        d=d[d['_mc_rank']<=int(exact_stage2_top_n)].copy()
        logger.log(f'P30_5 generated config-local rank by pool_score | rows={len(d):,}')
    # 每个 config/day/symbol 只保留该配置下最好一行。
    d=d.sort_values(['mc_config_id','fold_id','trade_date','symbol','_mc_rank','_mc_pool_score'], ascending=[True,True,True,True,True,False])
    d=d.drop_duplicates(['mc_config_id','fold_id','trade_date','symbol'], keep='first').reset_index(drop=True)

    gkeys=['fold_id','trade_date','symbol']
    label_aggs={}
    for c in ['future_ret_h','future_avg_daily_ret']:
        if c in d.columns: label_aggs[c]=(c,'first')
    base=(d.groupby(gkeys).agg(
        mc_config_vote_count=('mc_config_id','nunique'),
        mc_config_row_count=('mc_config_id','size'),
        mc_best_rank=('_mc_rank','min'),
        mc_mean_rank=('_mc_rank','mean'),
        mc_rank_std=('_mc_rank','std'),
        mc_max_pool_score=('_mc_pool_score','max'),
        mc_mean_pool_score=('_mc_pool_score','mean'),
        **label_aggs
    ).reset_index())
    base['mc_rank_std']=base['mc_rank_std'].fillna(0.0)

    # 配置族投票：source/shrink/method/topk 的 one-hot count。
    vote_frames=[]
    for c in ['source_label','shrink_rule','stage2_method','shrink_top_k']:
        if c in d.columns:
            tmp=d[gkeys+[c]].copy()
            tmp[c]=tmp[c].astype(str).str.replace(r'[^0-9A-Za-z_\-\u4e00-\u9fff]+','_',regex=True).str.slice(0,50)
            oh=pd.get_dummies(tmp[c], prefix='mc_vote_'+c, dtype=np.int16)
            z=pd.concat([tmp[gkeys],oh],axis=1).groupby(gkeys).sum().reset_index()
            vote_frames.append(z)
    for vf in vote_frames:
        base=base.merge(vf,on=gkeys,how='left')

    # 选择部分 P11 numeric 共识字段做跨配置 max/mean 聚合。
    num_cols=[]
    for c in d.columns:
        lc=c.lower()
        if d[c].dtype.kind not in 'ifb': continue
        if c in ['_mc_rank','_mc_pool_score','future_ret_h','future_avg_daily_ret']: continue
        if any(b in lc for b in FORBIDDEN_KEYWORDS): continue
        if any(k in lc for k in ['score','vote','consensus','retained','seed','zscore','rank_pct','rankpct','champion','safe']):
            num_cols.append(c)
    num_cols=list(dict.fromkeys(num_cols))[:60]
    for c in num_cols:
        z=d.groupby(gkeys)[c].agg(['max','mean']).reset_index().rename(columns={'max':'mc_'+c+'_max','mean':'mc_'+c+'_mean'})
        base=base.merge(z,on=gkeys,how='left')
    base=base.replace([np.inf,-np.inf],np.nan).fillna(0.0)

    day=['fold_id','trade_date']
    base['mc_vote_pct']=rank_pct_by_group(base,'mc_config_vote_count',day,ascending=True)
    base['mc_best_rank_pct']=rank_pct_by_group(base,'mc_best_rank',day,ascending=False)  # rank 小更好
    base['mc_pool_score_pct']=rank_pct_by_group(base,'mc_max_pool_score',day,ascending=True)
    base['mc_diversity_pct']=rank_pct_by_group(base,'mc_rank_std',day,ascending=True)
    base['mc_score_vote_rank']=0.45*base['mc_vote_pct'] + 0.30*base['mc_best_rank_pct'] + 0.25*base['mc_pool_score_pct']
    base['mc_score_consensus_diverse']=0.38*base['mc_vote_pct'] + 0.22*base['mc_pool_score_pct'] + 0.20*base['mc_best_rank_pct'] + 0.20*base['mc_diversity_pct']
    base['mc_score_anti_crowd']=0.35*base['mc_vote_pct'] + 0.35*base['mc_best_rank_pct'] + 0.30*(1.0-base['mc_diversity_pct'])
    base['mc_score_fix3_like']=0.25*base['mc_vote_pct'] + 0.50*base['mc_pool_score_pct'] + 0.25*base['mc_best_rank_pct']
    base['mc_score_mean_pool']=rank_pct_by_group(base,'mc_mean_pool_score',day,ascending=True)
    base['mc_score_ensemble_seed']=base[['mc_score_vote_rank','mc_score_consensus_diverse','mc_score_fix3_like']].mean(axis=1)

    pre=base.copy()
    if preselect_n and preselect_n>0:
        pre['_mc_pre_rank']=pre.groupby(day)['mc_score_ensemble_seed'].rank(method='first', ascending=False)
        before=len(pre)
        pre=pre[pre['_mc_pre_rank']<=int(preselect_n)].drop(columns=['_mc_pre_rank']).copy()
        logger.log(f'P30_5 mc universe preselected | top{preselect_n}/day by mc_score_ensemble_seed | before={before:,} after={len(pre):,}')
    base.to_csv(Path(out_dir)/'V20_P30_5_multi_config_symbol_universe_all.csv', index=False, encoding='utf-8-sig')
    pre.to_csv(Path(out_dir)/'V20_P30_5_multi_config_symbol_universe_preselected.csv', index=False, encoding='utf-8-sig')
    audit=(base.groupby(day).agg(mc_universe_n=('symbol','nunique'), mc_oracle_avg_daily_ret=('future_avg_daily_ret','max') if 'future_avg_daily_ret' in base.columns else ('mc_config_vote_count','size')).reset_index())
    audit.to_csv(Path(out_dir)/'V20_P30_5_mc_universe_daily_audit.csv', index=False, encoding='utf-8-sig')
    logger.log(f'P30_5 multi-config universe built | rows_all={len(base):,} rows_pre={len(pre):,} dates={base.trade_date.nunique()} avg_universe_n={base.groupby(day).symbol.nunique().mean():.2f} score_col={score_col} num_aggs={len(num_cols)}')
    return pre


def build_feature_sets(df, full_cols, ablation_arg, out_dir):
    mc_cols=[c for c in full_cols if c.startswith('mc_') or c.startswith('p30_mc_')]
    agent_cols=[c for c in full_cols if c.startswith('p30_agent_') or c.startswith('p30_rule_')]
    consensus_cols=[c for c in full_cols if any(k in c.lower() for k in ['consensus','vote','retained','seed','zscore','rankpct','rank_pct','champion','pool_score']) and c not in agent_cols]
    kline_cols=[]
    for c in full_cols:
        lc=c.lower()
        if c in mc_cols or c in agent_cols or c in consensus_cols: continue
        if any(k in lc for k in ['ret_','ma','pos_','dist_','volatility','shadow','gap','amount','volume','limitup','market_','amp','oc_ret','slope','accel','close_pos','up_days']):
            kline_cols.append(c)
    sets={
        'mc': mc_cols,
        'agent': agent_cols,
        'kline': kline_cols,
        'agent_mc': list(dict.fromkeys(agent_cols+mc_cols)),
        'agent_kline_mc': list(dict.fromkeys(agent_cols+kline_cols+mc_cols)),
        'full': full_cols,
    }
    if ablation_arg=='all' or not ablation_arg:
        keep=['mc','agent','kline','agent_mc','agent_kline_mc','full']
    else:
        keep=[x.strip() for x in ablation_arg.split(',') if x.strip()]
    rows=[]
    out={}
    for k in keep:
        cols=[c for c in sets.get(k,[]) if c in df.columns and df[c].dtype.kind in 'ifb']
        if cols:
            out[k]=cols
            rows.append({'feature_set':k,'n_features':len(cols)})
    pd.DataFrame(rows).to_csv(Path(out_dir)/'V20_P30_5_ablation_feature_sets.csv', index=False, encoding='utf-8-sig')
    return out


def model_specs(random_state=202605):
    """P30_5 formal selector models only: histgbr_ret, lgbm_ret, rf_ret."""
    specs=[]
    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
        specs.append(('histgbr_ret','reg',make_pipeline(SimpleImputer(strategy='median'),HistGradientBoostingRegressor(max_iter=180,learning_rate=0.035,max_leaf_nodes=23,l2_regularization=0.08,random_state=random_state))))
        specs.append(('rf_ret','reg',make_pipeline(SimpleImputer(strategy='median'),RandomForestRegressor(n_estimators=140,max_depth=6,min_samples_leaf=18,n_jobs=-1,random_state=random_state))))
    except Exception as e:
        print('sklearn import failed',e)
    try:
        from lightgbm import LGBMRegressor
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        specs.append(('lgbm_ret','reg',make_pipeline(SimpleImputer(strategy='median'),LGBMRegressor(n_estimators=220,learning_rate=0.035,num_leaves=23,max_depth=6,min_child_samples=20,subsample=0.85,colsample_bytree=0.85,random_state=random_state,n_jobs=-1,verbose=-1))))
    except Exception:
        pass
    order={'histgbr_ret':0,'lgbm_ret':1,'rf_ret':2}
    return sorted(specs,key=lambda x:order.get(x[0],99))

def fit_oof_scores(df, splits, feature_sets, max_models, random_state, logger, out_dir):
    specs=model_specs(random_state)
    if max_models and max_models>0:
        specs=specs[:max_models]
    logger.log(f'P30_5 learned model candidates | n={len(specs)} | feature_sets={list(feature_sets.keys())}')
    pred_parts=[]; diag=[]; imps=[]
    for sp_i,sp in enumerate(splits,1):
        train_f=set(map(str,sp['train_folds']+sp['valid_folds']))
        test_f=set(map(str,sp['test_folds']))
        tr_idx=df['fold_id'].astype(str).isin(train_f)
        te_idx=df['fold_id'].astype(str).isin(test_f)
        if tr_idx.sum()==0 or te_idx.sum()==0: continue
        base_test=df.loc[te_idx].copy()
        base_test['split_name']=sp['split_name']
        for fs_name,cols in feature_sets.items():
            Xtr=df.loc[tr_idx,cols].replace([np.inf,-np.inf],np.nan)
            Xte=base_test[cols].replace([np.inf,-np.inf],np.nan)
            yret=df.loc[tr_idx,'p30_y_ret_z'].astype(float)
            yclf=df.loc[tr_idx,'p30_y_oracle_top1'].astype(int)
            for mname,mtype,model in specs:
                score_name=f'p30_5_model_{fs_name}_{mname}'
                try:
                    if mtype=='reg':
                        model.fit(Xtr,yret)
                        pred=model.predict(Xte)
                    else:
                        if yclf.nunique()<2:
                            pred=np.zeros(len(Xte),dtype=float)
                        else:
                            model.fit(Xtr,yclf)
                            pred=model.predict_proba(Xte)[:,1] if hasattr(model,'predict_proba') else model.decision_function(Xte)
                    base_test[score_name]=np.asarray(pred,dtype=float)
                    diag.append({'split_name':sp['split_name'],'feature_set':fs_name,'model':mname,'score_col':score_name,'status':'ok','train_rows':int(tr_idx.sum()),'test_rows':int(te_idx.sum()),'n_features':len(cols)})
                    # feature importance for RF/LGBM/ExtraTrees when available.
                    last=model.steps[-1][1] if hasattr(model,'steps') else model
                    if hasattr(last,'feature_importances_'):
                        imp=pd.DataFrame({'split_name':sp['split_name'],'feature_set':fs_name,'model':mname,'feature':cols,'importance':last.feature_importances_})
                        imps.append(imp.sort_values('importance',ascending=False).head(80))
                except Exception as e:
                    diag.append({'split_name':sp['split_name'],'feature_set':fs_name,'model':mname,'score_col':score_name,'status':'error','error':repr(e),'train_rows':int(tr_idx.sum()),'test_rows':int(te_idx.sum()),'n_features':len(cols)})
        pred_parts.append(base_test)
        logger.log(f'P30_5 OOF split done | {sp_i}/{len(splits)} | {sp["split_name"]} | test_rows={len(base_test):,}')
        cleanup()
    out=pd.concat(pred_parts,ignore_index=True) if pred_parts else pd.DataFrame()
    pd.DataFrame(diag).to_csv(Path(out_dir)/'V20_P30_5_model_fit_diagnostics.csv', index=False, encoding='utf-8-sig')
    if imps:
        impall=pd.concat(imps,ignore_index=True)
        impall.to_csv(Path(out_dir)/'V20_P30_5_feature_importance_raw.csv', index=False, encoding='utf-8-sig')
        (impall.groupby(['feature_set','model','feature'])['importance'].mean().reset_index()
            .sort_values(['feature_set','model','importance'],ascending=[True,True,False])
            .groupby(['feature_set','model']).head(80)
            .to_csv(Path(out_dir)/'V20_P30_5_feature_importance_top80.csv', index=False, encoding='utf-8-sig'))
    return out


def candidate_score_columns(df, score_regex=''):
    import re
    cols=[]
    for c in df.columns:
        lc=c.lower()
        if df[c].dtype.kind not in 'ifb': continue
        if c.startswith('p30_5_model_') or c.startswith('p30_2_model_') or c.startswith('mc_score_') or c.startswith('p30_rule_'):
            cols.append(c)
    cols=list(dict.fromkeys(cols))
    if score_regex:
        pat=re.compile(score_regex, re.I)
        cols=[c for c in cols if pat.search(c)]
    return cols


def apply_policy_candidates(d, score_col, policy, group_cols):
    name=policy['name']; max_rank=int(policy.get('max_rank',1)); risk_thr=float(policy.get('risk_thr',1.0))
    x=d.copy()
    x['_score']=pd.to_numeric(x[score_col],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(-1e9)
    x['_score_rank']=x.groupby(group_cols)['_score'].rank(method='first',ascending=False)
    cand=x[x['_score_rank']<=max_rank].copy()
    if name.startswith('risk_veto'):
        risk=cand.get('p30_agent_risk_mean',pd.Series(0,index=cand.index))
        cand=cand[risk.groupby([cand[c] for c in group_cols]).rank(pct=True,method='average')<=risk_thr].copy()
    elif name.startswith('emotion_guard'):
        risk=cand.get('p30_agent_risk_mean',pd.Series(0,index=cand.index))
        emo=cand.get('p30_agent_market_emotion',pd.Series(0,index=cand.index))
        cand=cand[(risk.groupby([cand[c] for c in group_cols]).rank(pct=True,method='average')<=risk_thr) & (emo>=emo.groupby([cand[c] for c in group_cols]).transform('median'))].copy()
    elif name.startswith('vote_guard'):
        vote=cand.get('p30_agent_vote_count',pd.Series(0,index=cand.index))
        cand=cand[vote>=vote.groupby([cand[c] for c in group_cols]).transform('median')].copy()
    elif name.startswith('disagreement_guard'):
        dis=cand.get('p30_agent_disagreement',pd.Series(0,index=cand.index))
        cand=cand[dis<=dis.groupby([cand[c] for c in group_cols]).transform('quantile',0.75)].copy()
    if bool(getattr(apply_policy_candidates,'enable_p25_verybigloss_guard',False)):
        risk_col=None
        for cc in ['p25_verybigloss_risk','p30_p25_verybigloss_risk','p30_agent_verybigloss_risk','p30_agent_risk_mean','p30_agent_risk_exhaust']:
            if cc in cand.columns:
                risk_col=cc; break
        if risk_col is not None and len(cand):
            q=float(getattr(apply_policy_candidates,'verybigloss_guard_quantile',0.80))
            rv=pd.to_numeric(cand[risk_col],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.0)
            thr=rv.groupby([cand[c] for c in group_cols]).transform('quantile',q)
            cand=cand[rv<=thr].copy()
    # 选过滤后分数最高；cash fallback: 没选中的 group 补 0 收益。
    sel=cand.sort_values(group_cols+['_score'],ascending=[True]*len(group_cols)+[False]).groupby(group_cols,as_index=False).head(1).copy()
    all_groups=x[group_cols].drop_duplicates()
    sel_groups=sel[group_cols].drop_duplicates() if len(sel) else pd.DataFrame(columns=group_cols)
    miss=all_groups.merge(sel_groups,on=group_cols,how='left',indicator=True)
    miss=miss[miss['_merge']=='left_only'][group_cols]
    if len(miss) and policy.get('fallback','top1')=='cash':
        cash=miss.copy()
        cash['symbol']='CASH'
        cash['future_ret_h']=0.0; cash['future_avg_daily_ret']=0.0
        cash['big_loss']=0; cash['very_big_loss']=0; cash['hit16']=0; cash['hit20']=0
        for c in ['mc_config_vote_count','mc_best_rank','mc_score_ensemble_seed','p30_agent_risk_mean','p30_agent_market_emotion','p30_agent_vote_count']:
            cash[c]=0.0
        cash['_score']=0.0; cash['_score_rank']=999.0
        sel=pd.concat([sel,cash],ignore_index=True,sort=False)
    elif len(miss):
        top1=x.sort_values(group_cols+['_score'],ascending=[True]*len(group_cols)+[False]).groupby(group_cols,as_index=False).head(1).copy()
        top1=top1.merge(miss,on=group_cols,how='inner')
        sel=pd.concat([sel,top1],ignore_index=True,sort=False)
    return sel


def evaluate_scores(df, score_cols, policies, out_dir, logger):
    group_cols=['split_name','fold_id','trade_date']
    selected=[]
    rows=[]
    for i,sc in enumerate(score_cols,1):
        # formal topN pool: 每个 score 先只允许 topN 内选股，严格模拟“ensemble top15 -> oracle proxy”。
        tmp=df.copy()
        topn=int(getattr(evaluate_scores,'mc_pool_top_n',15))
        tmp['_pool_rank_for_score']=tmp.groupby(group_cols)[sc].rank(method='first',ascending=False)
        tmp=tmp[tmp['_pool_rank_for_score']<=topn].copy()
        for pol in policies:
            sel=apply_policy_candidates(tmp, sc, pol, group_cols)
            strategy=f'{sc}__{pol["name"]}'
            sel['strategy']=strategy
            sel['score_col']=sc; sel['policy']=pol['name']
            selected.append(sel)
        if i%10==0 or i==len(score_cols):
            logger.log(f'P30_5 evaluating selections | {i}/{len(score_cols)} score_cols | selected_parts={len(selected)}')
    allsel=pd.concat(selected,ignore_index=True,sort=False) if selected else pd.DataFrame()
    allsel.to_csv(Path(out_dir)/'V20_P30_5_selected_daily_all_strategies.csv', index=False, encoding='utf-8-sig')
    summ=summarize_daily(allsel,'strategy') if len(allsel) else pd.DataFrame()
    fold=by_fold(allsel,'strategy') if len(allsel) else pd.DataFrame()
    h2_fold,h2_sum,trades=nonoverlap_h2(allsel,'strategy',hold_days=int(getattr(evaluate_scores,'hold_days',2))) if len(allsel) else (pd.DataFrame(),pd.DataFrame(),pd.DataFrame())
    summ.to_csv(Path(out_dir)/'V20_P30_5_summary_daily.csv', index=False, encoding='utf-8-sig')
    fold.to_csv(Path(out_dir)/'V20_P30_5_by_fold.csv', index=False, encoding='utf-8-sig')
    h2_sum.to_csv(Path(out_dir)/'V20_P30_5_nonoverlap_H2_summary.csv', index=False, encoding='utf-8-sig')
    h2_fold.to_csv(Path(out_dir)/'V20_P30_5_nonoverlap_H2_by_fold.csv', index=False, encoding='utf-8-sig')
    trades.to_csv(Path(out_dir)/'V20_P30_5_nonoverlap_H2_trades.csv', index=False, encoding='utf-8-sig')
    # champion merge daily + H2
    if len(summ):
        champ=summ.merge(h2_sum,on='strategy',how='left',suffixes=('','_h2'))
        champ=champ.sort_values(['positive_fold_count','avg_daily_ret','avg_fold_return'],ascending=[False,False,False])
        champ.to_csv(Path(out_dir)/'V20_P30_5_champion_shortlist_top120.csv', index=False, encoding='utf-8-sig')
        return_sort=[c for c in ['avg_daily_ret','positive_fold_count','avg_fold_return'] if c in champ.columns]
        if return_sort:
            champ.sort_values(return_sort,ascending=[False]*len(return_sort)).head(20).to_csv(Path(out_dir)/'V20_P30_5_RETURN_CHAMPION_top20.csv', index=False, encoding='utf-8-sig')
        stable_cols=[c for c in ['positive_fold_count','worst_fold_avg_daily_ret','avg_fold_return','positive_fold_count_h2','avg_daily_ret'] if c in champ.columns]
        if stable_cols:
            champ.sort_values(stable_cols,ascending=[False]*len(stable_cols)).head(20).to_csv(Path(out_dir)/'V20_P30_5_STABLE_CHAMPION_top20.csv', index=False, encoding='utf-8-sig')
        fold[fold['strategy'].isin(champ.head(30)['strategy'])].to_csv(Path(out_dir)/'V20_P30_5_champion_by_fold_top30.csv', index=False, encoding='utf-8-sig')
        h2_sum[h2_sum['strategy'].isin(champ.head(30)['strategy'])].to_csv(Path(out_dir)/'V20_P30_5_champion_H2_top30.csv', index=False, encoding='utf-8-sig')
    return allsel


def load_policies(cfg, policy_names=''):
    pol=cfg.get('selection_policies',[])
    if not pol:
        pol=[{'name':'top1','max_rank':1,'risk_thr':1.0,'fallback':'top1'},
             {'name':'emotion_guard_top5_cash','max_rank':5,'risk_thr':0.90,'fallback':'cash'},
             {'name':'risk_veto_top5_loose_cash','max_rank':5,'risk_thr':0.92,'fallback':'cash'}]
    if policy_names:
        keep=set([x.strip() for x in policy_names.split(',') if x.strip()])
        pol=[p for p in pol if p.get('name') in keep]
    return pol




def write_p30_5_audit(out_dir, args, logger):
    """Built-in formal audit: feature leakage scan, no_open_gap confirmation, champion summary."""
    out_dir=Path(out_dir)
    hard_terms=['future','oracle','target','ret_h','avg_daily_ret','hit16','hit20','big_loss','very_big_loss','rank_future','daily_best','is_best','answer','leak']
    allowed_prefix=('mc_vote_source_label','mc_vote_shrink_rule','mc_vote_stage2_method','mc_vote_shrink_top_k')
    feat_path=out_dir/'V20_P30_5_feature_columns_used_final.csv'
    rows=[]
    if feat_path.exists():
        feat=pd.read_csv(feat_path)
        for f in feat.get('feature',pd.Series(dtype=str)).astype(str):
            lf=f.lower()
            hard=[k for k in hard_terms if k in lf]
            has_gap=('open_gap' in lf) or ('gap' in lf)
            sev='ok'; note=''
            if hard:
                sev='hard_forbidden'; note='contains '+','.join(hard)
            elif has_gap:
                sev='gap_feature_should_be_dropped'; note='P30_5 formal default should remove open_gap/gap'
            elif ('source_label' in lf or 'shrink_rule' in lf or 'stage2_method' in lf) and not f.startswith(allowed_prefix):
                sev='config_metadata_review'; note='config metadata term not in allowed vote-prefix list'
            rows.append({'feature':f,'severity':sev,'note':note})
    scan=pd.DataFrame(rows)
    if len(scan):
        scan.to_csv(out_dir/'V20_P30_5_feature_leak_scan.csv', index=False, encoding='utf-8-sig')

    def read_top(path):
        if not Path(path).exists(): return ''
        df=pd.read_csv(path)
        if len(df)==0: return ''
        r=df.iloc[0]
        return f"{r.get('strategy','')} | avg_daily_ret={r.get('avg_daily_ret','')} | positive_fold={r.get('positive_fold_count','')}/{r.get('fold_count','')} | H2_avg_fold_return={r.get('avg_fold_return','')} | H2_positive={r.get('positive_fold_count_h2','')}/{r.get('fold_count_h2','')}"

    hard_n=int((scan.get('severity',pd.Series(dtype=str))=='hard_forbidden').sum()) if len(scan) else -1
    gap_n=int((scan.get('severity',pd.Series(dtype=str))=='gap_feature_should_be_dropped').sum()) if len(scan) else -1
    lines=[
        'V20_P30_5_LATEST_FOLD_MAINLINE_AUDIT',
        '',
        'Purpose:',
        '- T-1 close decision, T open buy.',
        f'- no_open_gap default: drop_feature_regex={args.drop_feature_regex}',
        f'- formal pool: exact P11 stage2_top_n={args.exact_stage2_top_n}, mc_preselect_n={args.mc_preselect_n}, mc_pool_top_n={args.mc_pool_top_n}',
        '- selector models: kline_histgbr_ret, kline_lgbm_ret, kline_rf_ret',
        '- p30_5: fold_id is rebuilt by true trade_date order; duplicate/stale fold ranges abort by default.',
        f'- fix1_live latest_unlabeled enabled: {args.live_predict}',
        f'- live unbuyable limit-up filter enabled: {args.live_filter_unbuyable_limitup}',
        f'- optional P25/P30 verybigloss guard enabled: {args.enable_p25_verybigloss_guard}',
        '',
        'Return champion:',
        read_top(out_dir/'V20_P30_5_RETURN_CHAMPION_top20.csv'),
        '',
        'Stable champion:',
        read_top(out_dir/'V20_P30_5_STABLE_CHAMPION_top20.csv'),
        '',
        'Leak scan:',
        f'- hard_forbidden feature count: {hard_n}',
        f'- gap/open_gap feature count after drop: {gap_n}',
        '',
        'Key output files:',
        '- V20_P30_5_RETURN_CHAMPION_top20.csv',
        '- V20_P30_5_STABLE_CHAMPION_top20.csv',
        '- V20_P30_5_champion_shortlist_top120.csv',
        '- V20_P30_5_by_fold.csv',
        '- V20_P30_5_nonoverlap_H2_summary.csv',
        '- V20_P30_5_nonoverlap_H2_by_fold.csv',
        '- V20_P30_5_feature_leak_scan.csv',
        '- V20_P30_5_fold_date_audit.csv',
        '- V20_P30_5_fold_duplicate_audit.csv',
        '- V20_P30_5_temporal_split_audit.csv',
    ]
    (out_dir/'V20_P30_5_FORMAL_AUDIT_VERDICT.txt').write_text('\n'.join(lines), encoding='utf-8')
    logger.log('P30_5 formal audit written')

def add_training_labels_mc(df):
    """P30_5 local labels for multi-config symbol-day universe.
    P30_1 labels require split_name because it evaluates each fixed config separately.
    P30_5 builds labels before OOF split assignment, so use the natural pre-test group:
    fold_id + trade_date. This keeps labels within the same day/fold only and does not
    use future columns as features.
    """
    d = df.copy()
    # Prefer fold_id+trade_date; fall back gracefully if a reconstructed source lacks fold_id.
    g = [c for c in ['fold_id', 'trade_date'] if c in d.columns]
    if not g:
        g = ['trade_date']
    if 'future_avg_daily_ret' not in d.columns:
        if 'future_ret_h' in d.columns:
            d['future_avg_daily_ret'] = d['future_ret_h'].astype(float) / 2.0
        else:
            raise KeyError('future_avg_daily_ret/future_ret_h not found for training label construction')
    d['p30_rank_future_avg_ret'] = d.groupby(g, dropna=False)['future_avg_daily_ret'].rank(method='first', ascending=False)
    d['p30_y_oracle_top1'] = (d['p30_rank_future_avg_ret'] == 1).astype(int)
    d['p30_y_oracle_top3'] = (d['p30_rank_future_avg_ret'] <= 3).astype(int)
    mu = d.groupby(g, dropna=False)['future_avg_daily_ret'].transform('mean')
    sd = d.groupby(g, dropna=False)['future_avg_daily_ret'].transform('std').replace(0, np.nan)
    d['p30_y_ret_z'] = ((d['future_avg_daily_ret'] - mu) / sd).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return d



def _next_weekday(d):
    d=pd.to_datetime(d).normalize()+pd.Timedelta(days=1)
    while d.weekday()>=5:
        d=d+pd.Timedelta(days=1)
    return d


def _next_trading_date_from_daily(daily, decision_date):
    """Return the next known A-share trading date after decision_date from DuckDB bars.

    This avoids the fix1_live bug where 2026-04-30 + 1 calendar day became 2026-05-01,
    which is not a valid A-share trading day. If the DB does not contain the next trading
    session yet, return NaT and let the caller require --live_buy_date manually.
    """
    if daily is None or len(daily)==0 or 'date' not in daily.columns:
        return pd.NaT
    decision_date=pd.to_datetime(decision_date).normalize()
    dates=pd.to_datetime(daily['date'], errors='coerce').dt.normalize().dropna().drop_duplicates().sort_values()
    nxt=dates[dates>decision_date]
    if len(nxt):
        return pd.to_datetime(nxt.iloc[0]).normalize()
    return pd.NaT


def _resolve_live_dates_from_daily(daily, args, logger):
    """Resolve live decision/buy dates with trading-calendar safety.

    - Explicit --live_buy_date is always respected.
    - If --live_buy_date is provided but --live_decision_date is not, use the latest DB trading
      day before buy_date as decision_date.
    - If --live_buy_date is omitted, choose the next *known* trading date from DuckDB after
      decision_date. If the DB does not yet contain the next session, do NOT guess by calendar
      unless --allow_calendar_next_buy_date is set.
    """
    dd=daily.copy()
    dd['date']=pd.to_datetime(dd['date'], errors='coerce').dt.normalize()
    dates=dd['date'].dropna().drop_duplicates().sort_values()
    if len(dates)==0:
        return pd.NaT, pd.NaT, 'no_daily_dates'
    if args.live_decision_date:
        decision_date=pd.to_datetime(args.live_decision_date).normalize()
    elif args.live_buy_date:
        bd=pd.to_datetime(args.live_buy_date).normalize()
        prior=dates[dates<bd]
        decision_date=pd.to_datetime(prior.iloc[-1]).normalize() if len(prior) else pd.to_datetime(dates.iloc[-1]).normalize()
    else:
        decision_date=pd.to_datetime(dates.iloc[-1]).normalize()

    if args.live_buy_date:
        buy_date=pd.to_datetime(args.live_buy_date).normalize()
        source='manual_live_buy_date'
    else:
        nd=_next_trading_date_from_daily(dd, decision_date)
        if pd.isna(nd):
            if bool(getattr(args,'allow_calendar_next_buy_date',False)):
                buy_date=_next_weekday(decision_date)
                source='calendar_weekday_fallback_UNVERIFIED'
            else:
                buy_date=pd.NaT
                source='NEXT_TRADING_DAY_REQUIRED'
        else:
            buy_date=pd.to_datetime(nd).normalize()
            source='duckdb_next_trading_date'
    if logger is not None:
        logger.log(f'P30_5 live date resolved | decision_date={decision_date} buy_date={buy_date} source={source}')
    return decision_date, buy_date, source


def _normalize_symbol_code6(sym):
    s=str(sym).lower().strip()
    # supports sh603655 / sz000609 / 603655 / 000609
    import re
    m=re.search(r'(\d{6})', s)
    if not m:
        return s
    return m.group(1)



def _p30_6_drop_stale_live_feature_cols(live, daily_feat, logger=None):
    """Drop same-named K-line/market feature columns inherited from P8/P11 live_pool.

    P8/P11 live_pool may carry stale feature snapshots (ret_*, ma*_ratio, pos_*, etc.)
    from upstream artifacts.  For live rerank, P30_6 should use DuckDB-derived features
    recomputed from the current --duckdb_path and --live_decision_date whenever possible.
    This helper removes columns that attach_pretrade_features() will reattach from daily_feat,
    preventing pandas merge suffixes like ret_5_x/ret_5_y and preventing stale columns from
    being used by add_agent_scores(), model scoring, and risk diagnostics.
    """
    d=live.copy()
    if daily_feat is None or len(getattr(daily_feat, 'columns', [])) == 0:
        return d
    protected={'symbol','trade_date','fold_id','decision_date_Tminus1','buy_date_T_open','buy_date_source'}
    feat_cols=set([c for c in daily_feat.columns if c not in ['date','symbol']])
    # add_market_features() will create these names from daily_feat; they must also be DuckDB-current.
    market_cols={
        'market_positive_ratio','market_ret_median','market_limitup_count',
        'market_near_limitup_count','market_big_up_count','market_big_down_count','market_amount_median'
    }
    # Known stale/merge artefact columns observed in live_pool/P30_6 outputs.
    stale_explicit={'feature_date','date','date_x','date_y','risk_date','risk_ret_1','ret_1_x','ret_1_y'}
    # Suffix artefacts from previous merges.
    suffix_stale=set()
    for c in list(d.columns):
        base=c[:-2] if c.endswith(('_x','_y')) else None
        if base and (base in feat_cols or base in market_cols or base in {'date','ret_1'}):
            suffix_stale.add(c)
    drop=[c for c in d.columns if c not in protected and (c in feat_cols or c in market_cols or c in stale_explicit or c in suffix_stale)]
    if drop:
        d=d.drop(columns=drop, errors='ignore')
    if logger is not None:
        logger.log(f'P30_6 live DuckDB feature refresh | dropped_stale_cols={len(drop)}')
    return d

def _p30_6_write_duckdb_feature_check(live, out_dir, decision_date, logger=None):
    """Write a compact audit table showing live features actually attached from DuckDB."""
    out_dir=Path(out_dir)
    cols=[c for c in [
        'symbol','trade_date','feature_date','decision_date_Tminus1','buy_date_T_open',
        'ret_1','ret_3','ret_5','ret_10','ret_20','ret_60',
        'ma5_ratio','ma20_ratio','ma60_ratio','pos_60','dist_high_60',
        'amount_ratio_1_20','volume_ratio_1_20','amp','upper_shadow','lower_shadow',
        'market_positive_ratio','market_ret_median','market_limitup_count','market_big_down_count'
    ] if c in live.columns]
    if not cols:
        return
    chk=live[cols].copy()
    if 'feature_date' in chk.columns:
        chk['feature_date']=pd.to_datetime(chk['feature_date'], errors='coerce').dt.normalize()
        chk['feature_date_matches_decision_date']=(chk['feature_date']==pd.to_datetime(decision_date).normalize())
    chk.to_csv(out_dir/'V20_P30_6_LIVE_DUCKDB_FEATURE_CHECK.csv', index=False, encoding='utf-8-sig')
    if logger is not None:
        bad=0
        if 'feature_date_matches_decision_date' in chk.columns:
            bad=int((~chk['feature_date_matches_decision_date'].fillna(False)).sum())
        logger.log(f'P30_6 live DuckDB feature check written | rows={len(chk):,} feature_date_mismatch={bad:,}')

def _live_limitup_risk_table(daily, decision_date, args):
    """Compute live-only buyability flags from bars ending at decision_date.

    fix2_live_calendar_buyable:
    - keep the original consecutive-limit-up / one-word-board bans;
    - add post-board liquidity exhaustion rules for stocks that already had a high board history
      but are no longer limit-up on the decision date, e.g. zero/near-zero amplitude + super shrink;
    - output detailed diagnostic columns so the user can audit why a candidate was filtered.
    """
    d=daily.copy()
    d['date']=pd.to_datetime(d['date'], errors='coerce').dt.normalize()
    decision_date=pd.to_datetime(decision_date).normalize()
    d=d[d['date']<=decision_date].copy()
    if len(d)==0:
        return pd.DataFrame(columns=['symbol','live_filter_reason'])
    for c in ['open','high','low','close','amount','volume']:
        if c in d.columns:
            d[c]=pd.to_numeric(d[c], errors='coerce')
    d=d.sort_values(['symbol','date']).copy()
    g=d.groupby('symbol', group_keys=False)
    d['prev_close']=g['close'].shift(1)
    d['ret_1']=d['close']/d['prev_close'].replace(0,np.nan)-1.0
    d['limitup_like_live']=(d['ret_1']>=0.095).astype(int)
    d['near_limitup_like_live']=(d['ret_1']>=0.07).astype(int)
    d['amp_live']=((d['high']-d['low'])/d['close'].replace(0,np.nan)).replace([np.inf,-np.inf],np.nan)
    d['oneword_limitup_like_live']=((d['limitup_like_live']==1)&(d['amp_live']<=float(args.live_ban_oneword_amp_max))).astype(int)
    # Previous 20-day amount mean excludes current day. Use group transform to avoid cross-symbol rolling leakage.
    d['amount_mean20_prev_live']=g['amount'].transform(lambda s: s.shift(1).rolling(20,min_periods=5).mean())
    d['amount_ratio20_live']=(d['amount']/d['amount_mean20_prev_live'].replace(0,np.nan)).replace([np.inf,-np.inf],np.nan)

    def consec_tail(x):
        arr=x.astype(int).to_numpy()
        out=[]; cur=0
        for v in arr:
            cur=cur+1 if v==1 else 0
            out.append(cur)
        return pd.Series(out,index=x.index)
    d['consecutive_limitup_days_live']=g['limitup_like_live'].apply(consec_tail).reset_index(level=0,drop=True)
    d['near_limitup_count5_live']=g['near_limitup_like_live'].transform(lambda s: s.rolling(5,min_periods=1).sum())
    lookback=int(getattr(args,'live_ban_post_board_lookback_days',15) or 15)
    d['limitup_countN_live']=g['limitup_like_live'].transform(lambda s: s.rolling(lookback,min_periods=1).sum())
    d['near_limitup_countN_live']=g['near_limitup_like_live'].transform(lambda s: s.rolling(lookback,min_periods=1).sum())
    d['max_consecutive_limitup_N_live']=g['consecutive_limitup_days_live'].transform(lambda s: s.rolling(lookback,min_periods=1).max())
    d['bar_count_live']=g.cumcount()+1
    last=d.sort_values(['symbol','date']).groupby('symbol').tail(1).copy()
    last['is_latest_bar_on_decision_date']=(last['date']==decision_date)
    reasons=[]
    for _,r in last.iterrows():
        rs=[]
        if not bool(r.get('is_latest_bar_on_decision_date',False)):
            rs.append('no_bar_on_decision_date')
        if int(r.get('bar_count_live',0)) < int(args.live_min_history_days):
            rs.append('insufficient_history')
        clu=int(r.get('consecutive_limitup_days_live',0) or 0)
        near5=float(r.get('near_limitup_count5_live',0) or 0)
        limitN=float(r.get('limitup_countN_live',0) or 0)
        nearN=float(r.get('near_limitup_countN_live',0) or 0)
        maxcluN=float(r.get('max_consecutive_limitup_N_live',0) or 0)
        amt=float(r.get('amount_ratio20_live',np.nan))
        amp=float(r.get('amp_live',np.nan))
        onew=int(r.get('oneword_limitup_like_live',0) or 0)
        shrink = np.isfinite(amt) and amt <= float(getattr(args,'live_ban_post_board_amount_ratio_max',0.85))
        zero_amp = np.isfinite(amp) and amp <= float(getattr(args,'live_ban_zero_amp_max',0.006))
        low_amp = np.isfinite(amp) and amp <= float(getattr(args,'live_ban_post_board_amp_max',0.012))
        if bool(args.live_filter_unbuyable_limitup):
            if clu >= int(args.live_ban_consecutive_limitup_days):
                rs.append(f'ban_consecutive_limitup_{clu}')
            if onew >= 1:
                rs.append('ban_oneword_limitup')
            if clu >= 2 and np.isfinite(amt) and amt <= float(args.live_ban_amount_ratio20_max):
                rs.append(f'ban_super_shrink_limitup_amt_ratio20_{amt:.3f}')
            if near5 >= int(args.live_ban_near_limitup_days) and np.isfinite(amt) and amt <= 1.0:
                rs.append(f'ban_overheated_near_limitup5_{near5:.0f}')
            # New fix2 rules for hard-to-buy post-board / liquidity-exhausted stocks.
            if zero_amp and shrink:
                rs.append(f'ban_zero_amp_shrink_amp_{amp:.4f}_amt_{amt:.3f}')
            if (limitN >= int(getattr(args,'live_ban_post_board_limitups',2)) or maxcluN >= 2) and (low_amp or shrink):
                rs.append(f'ban_post_board_liquidity_exhaust_limitN_{limitN:.0f}_maxclu_{maxcluN:.0f}_amp_{amp:.4f}_amt_{amt:.3f}')
            if nearN >= int(getattr(args,'live_ban_post_board_near_limitups',4)) and (low_amp or shrink):
                rs.append(f'ban_post_board_near_limitupN_{nearN:.0f}_amp_{amp:.4f}_amt_{amt:.3f}')
        reasons.append('|'.join(dict.fromkeys(rs)))
    last['live_filter_reason']=reasons
    last['live_is_buyable']=(last['live_filter_reason'].astype(str)=='')
    keep=['symbol','date','live_is_buyable','live_filter_reason','consecutive_limitup_days_live','near_limitup_count5_live','limitup_countN_live','near_limitup_countN_live','max_consecutive_limitup_N_live','amount_ratio20_live','oneword_limitup_like_live','ret_1','amp_live','bar_count_live']
    return last[[c for c in keep if c in last.columns]].copy()

def fit_live_scores(pool_labeled, live_pool, feature_sets, max_models, random_state, logger, out_dir):
    """Fit final P30_5 models on all labeled historical rows and score latest_unlabeled rows only."""
    specs=model_specs(random_state)
    if max_models and max_models>0:
        specs=specs[:max_models]
    pred=live_pool.copy()
    diag=[]; imps=[]
    train_mask=pd.to_numeric(pool_labeled.get('future_ret_h',np.nan), errors='coerce').notna()
    train=pool_labeled[train_mask].copy()
    if len(train)==0 or len(pred)==0:
        logger.log(f'P30_5 live score skipped | train_rows={len(train):,} live_rows={len(pred):,}')
        return pred
    for fs_name,cols in feature_sets.items():
        cols=[c for c in cols if c in train.columns and c in pred.columns]
        if not cols:
            continue
        Xtr=train[cols].replace([np.inf,-np.inf],np.nan)
        Xte=pred[cols].replace([np.inf,-np.inf],np.nan)
        yret=train['p30_y_ret_z'].astype(float)
        yclf=train['p30_y_oracle_top1'].astype(int)
        for mname,mtype,model in specs:
            score_name=f'p30_5_model_{fs_name}_{mname}'
            try:
                if mtype=='reg':
                    model.fit(Xtr,yret)
                    pv=model.predict(Xte)
                else:
                    if yclf.nunique()<2:
                        pv=np.zeros(len(Xte),dtype=float)
                    else:
                        model.fit(Xtr,yclf)
                        pv=model.predict_proba(Xte)[:,1] if hasattr(model,'predict_proba') else model.decision_function(Xte)
                pred[score_name]=np.asarray(pv,dtype=float)
                diag.append({'live_mode':'latest_unlabeled','feature_set':fs_name,'model':mname,'score_col':score_name,'status':'ok','train_rows':int(len(train)),'live_rows':int(len(pred)),'n_features':len(cols)})
                last=model.steps[-1][1] if hasattr(model,'steps') else model
                if hasattr(last,'feature_importances_'):
                    imps.append(pd.DataFrame({'feature_set':fs_name,'model':mname,'feature':cols,'importance':last.feature_importances_}).sort_values('importance',ascending=False).head(80))
            except Exception as e:
                diag.append({'live_mode':'latest_unlabeled','feature_set':fs_name,'model':mname,'score_col':score_name,'status':'error','error':repr(e),'train_rows':int(len(train)),'live_rows':int(len(pred)),'n_features':len(cols)})
    pd.DataFrame(diag).to_csv(Path(out_dir)/'V20_P30_5_live_model_fit_diagnostics.csv', index=False, encoding='utf-8-sig')
    if imps:
        pd.concat(imps,ignore_index=True).to_csv(Path(out_dir)/'V20_P30_5_live_feature_importance_raw.csv', index=False, encoding='utf-8-sig')
    logger.log(f'P30_5 live latest_unlabeled scored | train_rows={len(train):,} live_rows={len(pred):,}')
    return pred




def _p30_6_find_name_col(df):
    for c in ['name','stock_name','security_name','sec_name','display_name','简称','股票简称']:
        if c in df.columns:
            return c
    return None

def _p30_6_rank_score_from_values(x, higher_better=True):
    s=pd.to_numeric(x, errors='coerce')
    n=int(s.notna().sum())
    if n <= 1:
        return pd.Series(np.where(s.notna(), 1.0, 0.0), index=x.index)
    r=s.rank(ascending=not higher_better, method='average')
    return ((n-r)/(n-1)).clip(0,1).fillna(0.0)



def _p30_6_pick_existing_col(df, candidates):
    """Return the first existing column name from candidates, case-insensitive friendly."""
    if df is None:
        return None
    cols=list(df.columns)
    lower={str(c).lower(): c for c in cols}
    for c in candidates:
        if c in df.columns:
            return c
        lc=str(c).lower()
        if lc in lower:
            return lower[lc]
    return None


def _p30_6_front_adjust_ohlc_for_risk(gg, jump_threshold=0.22):
    """Return live-risk-safe OHLC using adjusted prices when available, otherwise a conservative
    front-adjusted synthetic series that removes obvious ex-right/dividend jumps.

    Why: raw A-share OHLC is correct for execution, but ret_5/MA20/pos60 risk features are
    distorted around ex-right dates.  For P30_6 risk rerank only, prefer qfq/adj fields.  If the
    DuckDB has no adjusted fields, detect abnormal adjacent close jumps (>22%) and rescale all
    earlier bars so the price series is continuous into the current decision date.  This does not
    change actual execution prices or limit-up/zero-amp buyability checks.
    """
    g=gg.sort_values('date').copy()
    for c in ['open','high','low','close']:
        if c in g.columns:
            g[c]=pd.to_numeric(g[c], errors='coerce')
    close_qfq=_p30_6_pick_existing_col(g, [
        'qfq_close','close_qfq','adj_close','close_adj','pre_adj_close','fq_close',
        '前复权收盘','前复权close','qfq收盘'
    ])
    open_qfq=_p30_6_pick_existing_col(g, ['qfq_open','open_qfq','adj_open','open_adj','pre_adj_open','前复权开盘'])
    high_qfq=_p30_6_pick_existing_col(g, ['qfq_high','high_qfq','adj_high','high_adj','pre_adj_high','前复权最高'])
    low_qfq=_p30_6_pick_existing_col(g, ['qfq_low','low_qfq','adj_low','low_adj','pre_adj_low','前复权最低'])
    adj_factor_col=_p30_6_pick_existing_col(g, ['adj_factor','qfq_factor','hfq_factor','复权因子','adjust_factor'])

    n=len(g)
    out=pd.DataFrame(index=g.index)
    out['date']=g['date']
    # Case 1: explicit adjusted close exists.
    if close_qfq is not None:
        out['adj_close_for_risk']=pd.to_numeric(g[close_qfq], errors='coerce').astype(float)
        raw_close=pd.to_numeric(g.get('close'), errors='coerce').astype(float) if 'close' in g.columns else out['adj_close_for_risk']
        ratio=(out['adj_close_for_risk']/raw_close.replace(0,np.nan)).replace([np.inf,-np.inf],np.nan).ffill().bfill().fillna(1.0)
        out['adj_open_for_risk']=pd.to_numeric(g[open_qfq], errors='coerce').astype(float) if open_qfq else pd.to_numeric(g.get('open'), errors='coerce').astype(float)*ratio
        out['adj_high_for_risk']=pd.to_numeric(g[high_qfq], errors='coerce').astype(float) if high_qfq else pd.to_numeric(g.get('high'), errors='coerce').astype(float)*ratio
        out['adj_low_for_risk']=pd.to_numeric(g[low_qfq], errors='coerce').astype(float) if low_qfq else pd.to_numeric(g.get('low'), errors='coerce').astype(float)*ratio
        out['exright_adjust_method']='explicit_adjusted_price'
        out['exright_jump_count']=0
        out['exright_last_jump_date']=pd.NaT
        return out

    # Case 2: adjustment factor exists. Normalize to latest factor to mimic qfq into current date.
    if adj_factor_col is not None and 'close' in g.columns:
        fac=pd.to_numeric(g[adj_factor_col], errors='coerce').astype(float)
        latest=fac.dropna().iloc[-1] if fac.notna().any() else np.nan
        if np.isfinite(latest) and latest!=0:
            ratio=(fac/latest).replace([np.inf,-np.inf],np.nan).ffill().bfill().fillna(1.0)
            for raw,adj in [('close','adj_close_for_risk'),('open','adj_open_for_risk'),('high','adj_high_for_risk'),('low','adj_low_for_risk')]:
                out[adj]=pd.to_numeric(g.get(raw), errors='coerce').astype(float)*ratio
            out['exright_adjust_method']='adj_factor_normalized_to_latest'
            out['exright_jump_count']=0
            out['exright_last_jump_date']=pd.NaT
            return out

    # Case 3: no adjusted data. Synthetic continuity adjustment for obvious ex-right jumps.
    raw_close=pd.to_numeric(g.get('close'), errors='coerce').astype(float) if 'close' in g.columns else pd.Series(np.nan,index=g.index)
    factor=np.ones(n, dtype=float)
    jumps=[]
    close_arr=raw_close.to_numpy(dtype=float)
    for i in range(n-2, -1, -1):
        factor[i]=factor[i+1]
        c0=close_arr[i]
        c1=close_arr[i+1]
        if np.isfinite(c0) and np.isfinite(c1) and c0>0 and c1>0:
            r=c1/c0-1.0
            if abs(r) >= float(jump_threshold):
                # Rescale current and all prior bars so c0 becomes continuous with next day's adjusted price.
                factor[i]=factor[i+1]*(c1/c0)
                jumps.append(pd.to_datetime(g['date'].iloc[i+1]).normalize())
    for raw,adj in [('close','adj_close_for_risk'),('open','adj_open_for_risk'),('high','adj_high_for_risk'),('low','adj_low_for_risk')]:
        if raw in g.columns:
            out[adj]=pd.to_numeric(g[raw], errors='coerce').astype(float).to_numpy()*factor
        else:
            out[adj]=np.nan
    out['exright_adjust_method']='synthetic_jump_continuity' if jumps else 'raw_no_adjustment_needed'
    out['exright_jump_count']=len(jumps)
    out['exright_last_jump_date']=max(jumps) if jumps else pd.NaT
    return out

def _p30_6_terminal_accel_table(daily, decision_date):
    """Compute high-terminal-acceleration diagnostics as of decision_date.

    fix4_exright_safe:
    - use explicit qfq/adj prices if present;
    - otherwise build a synthetic front-adjusted series by removing obvious ex-right jumps;
    - keep raw OHLC for execution/buyability elsewhere.  This table is only for P30_6 live
      risk reranking, so it should not distort real trade prices.
    """
    dd=daily.copy()
    dd['date']=pd.to_datetime(dd['date'], errors='coerce').dt.normalize()
    decision_date=pd.to_datetime(decision_date).normalize()
    dd=dd[dd['date']<=decision_date].copy()
    if 'symbol' not in dd.columns or len(dd)==0:
        return pd.DataFrame(columns=['symbol'])
    rows=[]
    for sym,g in dd.sort_values(['symbol','date']).groupby('symbol', sort=False):
        gg=g.tail(120).copy()
        if len(gg)<25:
            rows.append({'symbol':str(sym),'terminal_accel_score':0.0,'high_terminal_acceleration_risk':False,
                         'exright_adjust_method':'insufficient_history','exright_jump_count':0})
            continue
        adj=_p30_6_front_adjust_ohlc_for_risk(gg, jump_threshold=0.22)
        close=pd.to_numeric(adj['adj_close_for_risk'], errors='coerce').astype(float)
        high=pd.to_numeric(adj.get('adj_high_for_risk'), errors='coerce').astype(float) if 'adj_high_for_risk' in adj.columns else close
        if len(close)<25 or not np.isfinite(close.iloc[-1]) or close.iloc[-1] <= 0:
            rows.append({'symbol':str(sym),'terminal_accel_score':0.0,'high_terminal_acceleration_risk':False,
                         'exright_adjust_method':str(adj.get('exright_adjust_method',pd.Series(['unknown'])).iloc[-1]) if len(adj) else 'unknown',
                         'exright_jump_count':int(adj.get('exright_jump_count',pd.Series([0])).iloc[-1]) if len(adj) else 0})
            continue
        c0=float(close.iloc[-1])
        def ret(n):
            if len(close)<=n or not np.isfinite(close.iloc[-1-n]) or close.iloc[-1-n] <= 0:
                return np.nan
            return c0/float(close.iloc[-1-n])-1.0
        ret3=ret(3); ret5=ret(5); ret10=ret(10); ret20=ret(20); ret30=ret(30); ret60=ret(60)
        ma5=float(close.tail(5).mean()) if len(close)>=5 else np.nan
        ma10=float(close.tail(10).mean()) if len(close)>=10 else np.nan
        ma20=float(close.tail(20).mean()) if len(close)>=20 else np.nan
        ma60=float(close.tail(60).mean()) if len(close)>=60 else np.nan
        close_ma5=c0/ma5-1.0 if np.isfinite(ma5) and ma5>0 else np.nan
        close_ma10=c0/ma10-1.0 if np.isfinite(ma10) and ma10>0 else np.nan
        close_ma20=c0/ma20-1.0 if np.isfinite(ma20) and ma20>0 else np.nan
        close_ma60=c0/ma60-1.0 if np.isfinite(ma60) and ma60>0 else np.nan
        high60=float(high.tail(60).max()) if len(high)>=1 else float(close.tail(60).max())
        pos60=c0/high60 if np.isfinite(high60) and high60>0 else np.nan
        dist_high60=c0/high60-1.0 if np.isfinite(high60) and high60>0 else np.nan
        # A deliberately simple terminal acceleration score.  It now uses ex-right-safe prices.
        score=0.0
        if np.isfinite(ret5): score += max(0.0, (ret5-0.18)/0.20)
        if np.isfinite(ret10): score += max(0.0, (ret10-0.30)/0.35)
        if np.isfinite(ret20): score += max(0.0, (ret20-0.55)/0.55)
        if np.isfinite(close_ma20): score += max(0.0, (close_ma20-0.22)/0.30)
        if np.isfinite(close_ma60): score += max(0.0, (close_ma60-0.45)/0.55)
        if np.isfinite(pos60) and pos60>=0.97: score += 0.35
        score=float(min(score, 2.0))
        risk=bool(score>=0.85 or ((np.isfinite(ret10) and ret10>0.38) and (np.isfinite(close_ma20) and close_ma20>0.25)))
        method=str(adj['exright_adjust_method'].iloc[-1]) if 'exright_adjust_method' in adj.columns and len(adj) else 'unknown'
        jump_count=int(adj['exright_jump_count'].iloc[-1]) if 'exright_jump_count' in adj.columns and len(adj) else 0
        last_jump=adj['exright_last_jump_date'].iloc[-1] if 'exright_last_jump_date' in adj.columns and len(adj) else pd.NaT
        rows.append({
            'symbol':str(sym),
            'terminal_ret3':ret3,
            'terminal_ret5':ret5,
            'terminal_ret10':ret10,
            'terminal_ret20':ret20,
            'terminal_ret30':ret30,
            'terminal_ret60':ret60,
            'terminal_close_ma5_dist':close_ma5,
            'terminal_close_ma10_dist':close_ma10,
            'terminal_close_ma20_dist':close_ma20,
            'terminal_close_ma60_dist':close_ma60,
            'terminal_price_pos60':pos60,
            'terminal_dist_high60':dist_high60,
            'terminal_accel_score':score,
            'high_terminal_acceleration_risk':risk,
            'exright_adjust_method':method,
            'exright_jump_count':jump_count,
            'exright_last_jump_date':last_jump,
            'risk_adj_close':c0,
            'risk_adj_ma5':ma5,
            'risk_adj_ma10':ma10,
            'risk_adj_ma20':ma20,
            'risk_adj_ma60':ma60,
        })
    return pd.DataFrame(rows)

def write_p30_6_live_scoreboards(scored, daily, decision_date, args, out_dir, logger, score_cols):
    """P30_6: score every live_pool candidate with all three models and write Top15/All40/final rerank.

    This keeps P30_5's historical training unchanged, but exposes all live_pool candidates instead
    of only three independent top1 picks.
    """
    out_dir=Path(out_dir)
    d=scored.copy()
    if len(d)==0:
        return None
    # Score columns produced by P30_5 model fitting.
    def first_col(key):
        cols=[c for c in score_cols if key in c.lower()]
        return cols[0] if cols else None
    col_h=first_col('histgbr'); col_l=first_col('lgbm'); col_r=first_col('rf')
    rename={}
    if col_h: rename[col_h]='p30_6_histgbr_score'
    if col_l: rename[col_l]='p30_6_lgbm_score'
    if col_r: rename[col_r]='p30_6_rf_score'
    d=d.rename(columns=rename)
    for c in ['p30_6_histgbr_score','p30_6_lgbm_score','p30_6_rf_score']:
        if c not in d.columns: d[c]=np.nan
        d[c]=pd.to_numeric(d[c], errors='coerce')
    # Model ranks and rank-scores in the live candidate set.
    for c,short in [('p30_6_histgbr_score','histgbr'),('p30_6_lgbm_score','lgbm'),('p30_6_rf_score','rf')]:
        d[f'p30_6_{short}_rank_in_live_pool']=pd.to_numeric(d[c], errors='coerce').rank(ascending=False, method='average')
        d[f'p30_6_{short}_rank_score']=_p30_6_rank_score_from_values(d[c], higher_better=True)
    # P8/P11 consensus score: prefer _stage2_rank; fall back to mc_score_ensemble_seed.
    if '_stage2_rank' in d.columns:
        d['_stage2_rank']=pd.to_numeric(d['_stage2_rank'], errors='coerce')
        d['p30_6_p8p11_rank_score']=_p30_6_rank_score_from_values(-d['_stage2_rank'], higher_better=True)
    elif 'mc_score_ensemble_seed' in d.columns:
        d['p30_6_p8p11_rank_score']=_p30_6_rank_score_from_values(d['mc_score_ensemble_seed'], higher_better=True)
    else:
        d['p30_6_p8p11_rank_score']=0.0
    d['p30_6_three_model_rank_mean']=d[[c for c in ['p30_6_histgbr_rank_in_live_pool','p30_6_lgbm_rank_in_live_pool','p30_6_rf_rank_in_live_pool'] if c in d.columns]].mean(axis=1)
    d['p30_6_three_model_rank_std']=d[[c for c in ['p30_6_histgbr_rank_in_live_pool','p30_6_lgbm_rank_in_live_pool','p30_6_rf_rank_in_live_pool'] if c in d.columns]].std(axis=1)
    d['p30_6_three_model_consensus_score']=d[['p30_6_histgbr_rank_score','p30_6_lgbm_rank_score','p30_6_rf_rank_score']].mean(axis=1)

    # Hard bans / soft penalties.
    reason=d.get('live_filter_reason', pd.Series('', index=d.index)).fillna('').astype(str)
    # post_board is now soft, not hard.
    post_board_mask=reason.str.contains('post_board_liquidity_exhaust|post_board', case=False, regex=True, na=False)
    d['p30_6_post_board_soft_risk']=post_board_mask
    d['p30_6_post_board_penalty']=np.where(post_board_mask, float(getattr(args,'p30_6_post_board_soft_penalty',0.15)), 0.0)

    name_col=_p30_6_find_name_col(d)
    if bool(getattr(args,'p30_6_hard_ban_st',True)) and name_col:
        nm=d[name_col].fillna('').astype(str)
        d['p30_6_is_st']=nm.str.contains('ST|\*ST', case=False, regex=True, na=False)
    else:
        d['p30_6_is_st']=False
    # If original buyable filter says False for non-post-board reasons, keep it as hard ban.
    orig_buy=d.get('live_is_buyable', pd.Series(True, index=d.index)).fillna(False).astype(bool)
    d['p30_6_hard_ban_original_unbuyable']=((~orig_buy) & (~post_board_mask))
    d['p30_6_hard_ban']=d['p30_6_is_st'].astype(bool) | d['p30_6_hard_ban_original_unbuyable'].astype(bool)
    hard_reason=[]
    for _,row in d.iterrows():
        rs=[]
        if bool(row.get('p30_6_is_st',False)): rs.append('hard_ban_ST')
        if bool(row.get('p30_6_hard_ban_original_unbuyable',False)): rs.append(str(row.get('live_filter_reason','hard_ban_unbuyable')))
        hard_reason.append(';'.join([x for x in rs if x]))
    d['p30_6_hard_ban_reason']=hard_reason

    term=_p30_6_terminal_accel_table(daily, decision_date)
    if len(term):
        # Audit ex-right-safe risk features separately so they can be compared with stock software.
        term.to_csv(out_dir/'V20_P30_6_LIVE_EXRIGHT_ADJUSTED_RISK_FEATURE_CHECK.csv', index=False, encoding='utf-8-sig')
        d=d.merge(term,on='symbol',how='left')
    if 'high_terminal_acceleration_risk' not in d.columns:
        d['high_terminal_acceleration_risk']=False
    if 'terminal_accel_score' not in d.columns:
        d['terminal_accel_score']=0.0
    d['p30_6_terminal_accel_penalty']=np.where(d['high_terminal_acceleration_risk'].fillna(False).astype(bool), float(getattr(args,'p30_6_terminal_accel_penalty',0.25))*pd.to_numeric(d['terminal_accel_score'],errors='coerce').fillna(1.0).clip(0.5,1.5), 0.0)
    d['p30_6_risk_penalty']=pd.to_numeric(d['p30_6_post_board_penalty'],errors='coerce').fillna(0)+pd.to_numeric(d['p30_6_terminal_accel_penalty'],errors='coerce').fillna(0)
    soft=[]
    for _,row in d.iterrows():
        rs=[]
        if bool(row.get('p30_6_post_board_soft_risk',False)): rs.append('soft_post_board_liquidity_exhaust')
        if bool(row.get('high_terminal_acceleration_risk',False)): rs.append('soft_high_terminal_acceleration_risk')
        soft.append(';'.join(rs))
    d['p30_6_soft_risk_reason']=soft
    d['p30_6_final_eligible']=(~d['p30_6_hard_ban'].astype(bool))
    d['p30_6_final_score_raw']=(
        float(getattr(args,'p30_6_lgbm_weight',0.35))*d['p30_6_lgbm_rank_score'].fillna(0)+
        float(getattr(args,'p30_6_rf_weight',0.30))*d['p30_6_rf_rank_score'].fillna(0)+
        float(getattr(args,'p30_6_histgbr_weight',0.20))*d['p30_6_histgbr_rank_score'].fillna(0)+
        float(getattr(args,'p30_6_p8p11_weight',0.15))*d['p30_6_p8p11_rank_score'].fillna(0)
    )
    d['p30_6_final_score']=d['p30_6_final_score_raw']-d['p30_6_risk_penalty']
    d.loc[~d['p30_6_final_eligible'].astype(bool),'p30_6_final_score']=-1e9
    d['p30_6_final_rank']=pd.to_numeric(d['p30_6_final_score'],errors='coerce').rank(ascending=False,method='first')
    # Keep useful columns first.
    lead=[c for c in ['p30_6_final_rank','p30_6_final_score','p30_6_final_score_raw','p30_6_risk_penalty','symbol','name','stock_name','_stage2_rank','top10_votes','top5_votes','top3_votes','top1_votes','rank_mean','rank_std','mc_score_ensemble_seed','p30_6_histgbr_score','p30_6_lgbm_score','p30_6_rf_score','p30_6_histgbr_rank_in_live_pool','p30_6_lgbm_rank_in_live_pool','p30_6_rf_rank_in_live_pool','p30_6_three_model_rank_mean','p30_6_three_model_consensus_score','live_is_buyable','live_filter_reason','p30_6_hard_ban','p30_6_hard_ban_reason','p30_6_soft_risk_reason','high_terminal_acceleration_risk','terminal_accel_score','terminal_ret5','terminal_ret10','terminal_ret20','terminal_close_ma20_dist','consecutive_limitup_days_live','limitup_countN_live','near_limitup_countN_live','amount_ratio20_live','amp_live','decision_date_Tminus1','buy_date_T_open','buy_date_source','live_mode'] if c in d.columns]
    rest=[c for c in d.columns if c not in lead]
    d=d[lead+rest]
    sort_stage='_stage2_rank' if '_stage2_rank' in d.columns else 'p30_6_final_rank'
    sorted_stage=d.sort_values(sort_stage).copy()
    # Full live_pool scoreboard: no Top15 cap. This is the primary manual-selection file.
    all_path=out_dir/'V20_P30_6_LIVE_ALL_TOP_THREE_MODEL_SCOREBOARD.csv'
    sorted_stage.to_csv(all_path,index=False,encoding='utf-8-sig')
    # Backward-compatible alias for older notes/tools; it now contains ALL live_pool rows, not only 40 hard-coded rows.
    sorted_stage.to_csv(out_dir/'V20_P30_6_LIVE_ALL40_THREE_MODEL_SCOREBOARD.csv',index=False,encoding='utf-8-sig')
    topn=int(getattr(args,'p30_6_scoreboard_top_n',0))
    if topn>0:
        sorted_stage.head(topn).to_csv(out_dir/f'V20_P30_6_LIVE_TOP{topn}_THREE_MODEL_SCOREBOARD.csv',index=False,encoding='utf-8-sig')
        # Backward-compatible alias only when N=15.
        if topn==15:
            sorted_stage.head(topn).to_csv(out_dir/'V20_P30_6_LIVE_TOP15_THREE_MODEL_SCOREBOARD.csv',index=False,encoding='utf-8-sig')
    else:
        # For users expecting the old TOP15 filename, write all rows and make the no-cap behavior explicit.
        sorted_stage.to_csv(out_dir/'V20_P30_6_LIVE_TOPALL_THREE_MODEL_SCOREBOARD.csv',index=False,encoding='utf-8-sig')
    d[d['p30_6_hard_ban'].astype(bool)].sort_values(sort_stage).to_csv(out_dir/'V20_P30_6_LIVE_HARD_BANNED.csv',index=False,encoding='utf-8-sig')
    d[(~d['p30_6_hard_ban'].astype(bool)) & (d['p30_6_risk_penalty']>0)].sort_values('p30_6_final_rank').to_csv(out_dir/'V20_P30_6_LIVE_SOFT_PENALIZED.csv',index=False,encoding='utf-8-sig')
    final_all=d[d['p30_6_final_eligible'].astype(bool)].sort_values('p30_6_final_score',ascending=False).copy()
    final_all.to_csv(out_dir/'V20_P30_6_LIVE_FINAL_RERANK_ALL.csv',index=False,encoding='utf-8-sig')
    finaln=int(getattr(args,'p30_6_final_top_n',0))
    final=final_all.head(finaln).copy() if finaln>0 else final_all.copy()
    if finaln>0:
        final.to_csv(out_dir/f'V20_P30_6_LIVE_FINAL_RERANK_TOP{finaln}.csv',index=False,encoding='utf-8-sig')
        if finaln==10:
            final.to_csv(out_dir/'V20_P30_6_LIVE_FINAL_RERANK_TOP10.csv',index=False,encoding='utf-8-sig')
    else:
        final.to_csv(out_dir/'V20_P30_6_LIVE_FINAL_RERANK_TOPALL.csv',index=False,encoding='utf-8-sig')
    lines=['V20_P30_6 LIVE_POOL THREE-MODEL RERANK', f'decision_date_Tminus1={pd.to_datetime(decision_date).date()}', f'rows={len(d)}', f'final_rows={len(final)}', 'scoreboard_scope=ALL_LIVE_POOL_CANDIDATES', '', 'Final rerank:']
    if len(final)==0:
        lines.append('No eligible final candidate after hard bans.')
    else:
        for _,r in final.iterrows():
            code=_normalize_symbol_code6(r.get('symbol',''))
            lines.append(f"#{int(r.get('p30_6_final_rank',0))} {r.get('symbol','')} code6={code} final={r.get('p30_6_final_score',np.nan):.4f} raw={r.get('p30_6_final_score_raw',np.nan):.4f} penalty={r.get('p30_6_risk_penalty',0):.4f} soft={r.get('p30_6_soft_risk_reason','')} hard={r.get('p30_6_hard_ban_reason','')}")
    (out_dir/'V20_P30_6_LIVE_FINAL_RECOMMENDATION.txt').write_text('\n'.join(lines),encoding='utf-8')
    logger.log(f'P30_6 live ALL-scoreboard/rerank written | all_live_pool_rows={len(d):,} final_rows={len(final):,} file={all_path.name}')
    return d

def write_p30_5_live_predict_signals(pool_labeled, daily, daily_feat, feature_sets, args, out_dir, logger):
    """Create latest_unlabeled live signal from DuckDB latest close.

    The historical evaluation uses P11 labeled rows. This live path builds a no-label candidate universe
    for the latest decision date, attaches T-1-close-available K-line features, fits final models on
    labeled history, scores live rows, filters unbuyable continuous limit-up stocks, and writes raw/filtered
    top lists plus a compact 3-model signal file.
    """
    out_dir=Path(out_dir)
    if not bool(args.live_predict):
        logger.log('P30_5 live_predict disabled')
        return None
    dd=daily.copy()
    dd['date']=pd.to_datetime(dd['date'], errors='coerce').dt.normalize()
    if len(dd)==0:
        logger.log('P30_5 live_predict skipped | daily empty')
        return None
    decision_date,buy_date,buy_date_source=_resolve_live_dates_from_daily(dd,args,logger)
    if pd.isna(decision_date):
        logger.log('P30_5 live_predict skipped | cannot resolve decision_date')
        return None
    if pd.isna(buy_date):
        # Still write an audit file with the latest available decision date, but do not score, because
        # attach_pretrade_features requires a valid T open date. The user can rerun with --live_buy_date.
        audit=pd.DataFrame([{'decision_date_Tminus1':decision_date,'buy_date_T_open':'NEXT_TRADING_DAY_REQUIRED','buy_date_source':buy_date_source,'message':'DuckDB does not contain a later trading session. Pass --live_buy_date manually after confirming the next A-share trading day.'}])
        audit.to_csv(out_dir/'V20_P30_5_LIVE_NEXT_TRADING_DAY_REQUIRED.csv', index=False, encoding='utf-8-sig')
        logger.log('P30_5 live_predict skipped | NEXT_TRADING_DAY_REQUIRED; pass --live_buy_date manually')
        return None

    # FIX3: Prefer true P8/P11 live_pool if provided. This restores the formal live chain:
    # P8/P11 latest_unlabeled 30seed shrink pool -> P30_5 kline selector rerank.
    live_pool_path=str(getattr(args,'live_p11_pool','') or '').strip()
    if live_pool_path:
        lp=Path(live_pool_path)
        if not lp.exists():
            raise FileNotFoundError(f'--live_p11_pool not found: {lp}')
        live_raw=pd.read_csv(lp)
        live=norm_pool(live_raw, args.hold_days)
        # live_pool may include its own buy/decision dates; command-line dates remain authoritative.
        live['fold_id']='live_latest_unlabeled'
        live['trade_date']=buy_date
        live['symbol']=live['symbol'].astype(str)
        live=live.drop_duplicates(['trade_date','symbol']).copy()
        logger.log(f'P30_5 live uses P8/P11 live_pool | file={lp} rows={len(live):,} symbols={live.symbol.nunique():,}')
    else:
        if args.live_universe=='all_daily_symbols':
            symbols=dd.loc[dd['date']<=decision_date,'symbol'].astype(str).dropna().unique().tolist()
        else:
            symbols=pool_labeled['symbol'].astype(str).dropna().unique().tolist()
        live=pd.DataFrame({'fold_id':'live_latest_unlabeled','trade_date':buy_date,'symbol':symbols})
        logger.log(f'P30_5 live uses fallback universe={args.live_universe} | symbols={len(symbols):,}; recommend --live_p11_pool for formal live')
    # Fill missing mc fields with neutral values so downstream agent helpers do not fail.
    neutral_cols=[c for c in pool_labeled.columns if c.startswith('mc_') and pool_labeled[c].dtype.kind in 'ifb']
    for c in neutral_cols:
        if c not in live.columns:
            live[c]=0.0
    for c in ['mc_config_vote_count','mc_config_row_count','mc_best_rank','mc_mean_rank','mc_rank_std','mc_max_pool_score','mc_mean_pool_score','mc_vote_pct','mc_best_rank_pct','mc_pool_score_pct','mc_diversity_pct','mc_score_vote_rank','mc_score_consensus_diverse','mc_score_anti_crowd','mc_score_fix3_like','mc_score_mean_pool','mc_score_ensemble_seed']:
        if c not in live.columns:
            live[c]=0.0
    # Attach T-1/T-close available features by setting trade_date=buy_date and merge_asof feature_date < buy_date.
    # P30_6 fix3: if live_pool already contains ret_*/ma*/pos*/market_* columns, drop them first.
    # Those columns can be stale snapshots from upstream artifacts; live rerank must prefer DuckDB-current
    # features computed from --duckdb_path as of --live_decision_date whenever the feature is available.
    live=_p30_6_drop_stale_live_feature_cols(live, daily_feat, logger)
    live=attach_pretrade_features(live,daily_feat,logger)
    _p30_6_write_duckdb_feature_check(live,out_dir,decision_date,logger)
    live,_=add_agent_scores(live,{},logger)
    live['p30_5_score_mc_agent_balanced']=0.35*live.get('mc_score_ensemble_seed',0)+0.30*live.get('p30_rule_balanced_score',0)+0.20*live.get('p30_agent_consensus_support',0)-0.15*live.get('p30_agent_risk_mean',0)
    live['p30_5_score_attack_emotion']=0.30*live.get('mc_score_fix3_like',0)+0.30*live.get('p30_agent_attack_follow',0)+0.25*live.get('p30_agent_market_emotion',0)-0.15*live.get('p30_agent_reversal_risk',0)
    live['p30_5_score_defense_quality']=0.30*live.get('mc_score_vote_rank',0)+0.25*live.get('p30_agent_trend_continue',0)+0.25*live.get('p30_agent_room_quality',0)-0.20*live.get('p30_agent_risk_exhaust',0)
    # no future labels in live rows
    for c in ['future_ret_h','future_avg_daily_ret','hit16','hit20','big_loss','very_big_loss','p30_y_ret_z','p30_y_oracle_top1','p30_y_oracle_top3']:
        if c in live.columns:
            live[c]=np.nan
    risk=_live_limitup_risk_table(dd,decision_date,args)
    # FIX3.1: live_pool/feature-merge data may already contain columns named date_x/date_y/date/ret_1.
    # Merging the risk table with pandas' default suffixes can fail when a generated suffix
    # (for example date_x) already exists. Keep modeling features intact, but rename risk-only
    # fields and drop stale live risk diagnostics before the risk merge.
    risk=risk.rename(columns={c:('risk_'+c) for c in ['date','ret_1'] if c in risk.columns})
    risk_diag_cols=[c for c in risk.columns if c!='symbol' and c in live.columns and (c.startswith('live_') or c in ['amp_live','bar_count_live','amount_ratio20_live','consecutive_limitup_days_live','near_limitup_count5_live','limitup_countN_live','near_limitup_countN_live','max_consecutive_limitup_N_live','oneword_limitup_like_live'])]
    if risk_diag_cols:
        live=live.drop(columns=risk_diag_cols, errors='ignore')
    live=live.merge(risk,on='symbol',how='left',suffixes=('', '_riskdup'))
    live['live_is_buyable']=live['live_is_buyable'].fillna(False)
    live['live_filter_reason']=live['live_filter_reason'].fillna('missing_live_risk_bar')
    live['decision_date_Tminus1']=decision_date
    live['buy_date_T_open']=buy_date
    live['buy_date_source']=buy_date_source
    live['live_mode']='p8p11_live_pool' if str(getattr(args,'live_p11_pool','') or '').strip() else 'latest_unlabeled_fallback'
    live.to_csv(out_dir/'V20_P30_5_live_latest_unlabeled_candidate_universe_raw.csv', index=False, encoding='utf-8-sig')

    scored=fit_live_scores(pool_labeled,live,feature_sets,args.max_models,args.random_state,logger,out_dir)
    score_cols=candidate_score_columns(scored,args.score_regex)
    # P30_6 addition: expose every live_pool candidate with all three model scores,
    # P8/P11 consensus, hard bans, soft penalties, and final risk-rerank.
    try:
        write_p30_6_live_scoreboards(scored, daily, decision_date, args, out_dir, logger, score_cols)
    except Exception as e:
        logger.log('P30_6 live scoreboard ERROR | '+repr(e))
        pd.DataFrame([{'error':repr(e)}]).to_csv(Path(out_dir)/'V20_P30_6_LIVE_SCOREBOARD_ERROR.csv', index=False, encoding='utf-8-sig')
    rows=[]; top_frames=[]; raw_top_frames=[]
    model_keys=[('histgbr','HistGBR'),('lgbm','LGBM'),('rf','RF')]
    for key,name in model_keys:
        cols=[c for c in score_cols if key.lower() in c.lower()]
        if not cols: continue
        sc=cols[0]
        tmp=scored.copy()
        tmp['_score']=pd.to_numeric(tmp[sc],errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(-1e9)
        tmp['model']=name; tmp['score_col']=sc
        raw=tmp.sort_values('_score',ascending=False).head(int(args.live_top_n_per_model)).copy()
        raw_top_frames.append(raw)
        filt=tmp[tmp['live_is_buyable'].astype(bool)].sort_values('_score',ascending=False).head(int(args.live_top_n_per_model)).copy()
        top_frames.append(filt)
        if len(filt):
            r=filt.iloc[0]
            rows.append({'model':name,'decision_date_Tminus1':decision_date,'buy_date_T_open':buy_date,'symbol':str(r.get('symbol','')),'code6':_normalize_symbol_code6(r.get('symbol','')),'score':r.get('_score',np.nan),'score_col':sc,'live_is_buyable':bool(r.get('live_is_buyable',False)),'live_filter_reason':r.get('live_filter_reason',''),'consecutive_limitup_days_live':r.get('consecutive_limitup_days_live',np.nan),'limitup_countN_live':r.get('limitup_countN_live',np.nan),'near_limitup_countN_live':r.get('near_limitup_countN_live',np.nan),'amount_ratio20_live':r.get('amount_ratio20_live',np.nan),'amp_live':r.get('amp_live',np.nan),'buy_date_source':buy_date_source,'note':'LIVE: P8/P11 live_pool rerank if --live_p11_pool was provided; no future_ret_h used; filtered continuous/super-shrink/one-word limit-up stocks.'})
    if raw_top_frames:
        raw_all=pd.concat(raw_top_frames,ignore_index=True,sort=False)
        raw_all.to_csv(out_dir/'V20_P30_5_LIVE_raw_topN_before_buyability_filter.csv', index=False, encoding='utf-8-sig')
    if top_frames:
        filt_all=pd.concat(top_frames,ignore_index=True,sort=False)
        filt_all.to_csv(out_dir/'V20_P30_5_LIVE_filtered_buyable_topN.csv', index=False, encoding='utf-8-sig')
    compact=pd.DataFrame(rows)
    compact.to_csv(out_dir/'V20_P30_5_LIVE_NEXT_OPEN_BUY_SIGNALS_THREE_MODELS.csv', index=False, encoding='utf-8-sig')
    lines=['V20_P30_5 LIVE next-open buy signals', f"live_p11_pool={getattr(args,'live_p11_pool','')}", f'decision_date_Tminus1={decision_date}', f'buy_date_T_open={buy_date}', f'buy_date_source={buy_date_source}', f'live_filter_unbuyable_limitup={args.live_filter_unbuyable_limitup}', '']
    if len(compact)==0:
        lines.append('No buyable live signal after filters.')
    else:
        for _,r in compact.iterrows():
            lines.append(f"{r['model']}: {r['symbol']} code6={r['code6']} score={r['score']} reason={r['live_filter_reason']}")
    (out_dir/'V20_P30_5_LIVE_NEXT_OPEN_BUY_SIGNALS_THREE_MODELS.txt').write_text('\n'.join(lines), encoding='utf-8')
    logger.log(f'P30_5 live signal written | decision_date={decision_date.date()} buy_date={buy_date.date()} rows={len(compact)} raw_scores={len(scored):,}')
    return compact

def write_p30_5_latest_signals(selected_daily, daily, out_dir, logger):
    """Write the latest available daily recommendation for each of the three main models.

    This is the practical T-1 close decision -> T open buy file. It uses the latest
    trade_date present in the latest test fold scored rows. The previous trading date
    is inferred from the DuckDB daily calendar and saved as decision_date_Tminus1.
    """
    out_dir=Path(out_dir)
    if selected_daily is None or len(selected_daily)==0:
        logger.log('P30_5 latest signal skipped | selected_daily empty')
        return
    d=selected_daily.copy()
    d['trade_date']=pd.to_datetime(d['trade_date'], errors='coerce').dt.normalize()
    latest_date=d['trade_date'].max()
    latest=d[d['trade_date']==latest_date].copy()
    # map previous trading day from daily panel calendar
    decision_date=pd.NaT
    try:
        dd=daily.copy()
        date_col='trade_date' if 'trade_date' in dd.columns else ('date' if 'date' in dd.columns else None)
        if date_col is not None:
            cal=pd.to_datetime(dd[date_col], errors='coerce').dropna().dt.normalize().drop_duplicates().sort_values().tolist()
            prev=[x for x in cal if x < latest_date]
            if prev:
                decision_date=prev[-1]
    except Exception:
        pass
    latest['decision_date_Tminus1']=decision_date
    latest['buy_date_T_open']=latest['trade_date']
    latest['note']='T-1 close decision, T open buy; latest scored test-fold date'
    keep_cols=[c for c in ['strategy','score_col','policy','fold_id','split_name','decision_date_Tminus1','buy_date_T_open','trade_date','symbol','_score','future_ret_h','future_avg_daily_ret','hit16','hit20','big_loss','very_big_loss','mc_config_vote_count','mc_best_rank','mc_score_ensemble_seed'] if c in latest.columns]
    latest=latest.sort_values(['score_col','policy','_score'] if '_score' in latest.columns else ['score_col','policy']).copy()
    latest[keep_cols].to_csv(out_dir/'V20_P30_5_latest_day_all_strategy_signals.csv', index=False, encoding='utf-8-sig')

    # Three-model top1 compact table.
    rows=[]
    model_keys=[('histgbr','HistGBR'),('lgbm','LGBM'),('rf','RF')]
    for key,name in model_keys:
        sub=latest[latest.get('score_col',pd.Series(dtype=str)).astype(str).str.contains(key, case=False, na=False)].copy()
        if 'policy' in sub.columns:
            sub=sub[sub['policy'].astype(str).str.lower().eq('top1')]
        if len(sub)==0:
            continue
        r=sub.sort_values('_score', ascending=False).iloc[0] if '_score' in sub.columns else sub.iloc[0]
        rows.append({
            'model':name,
            'strategy':r.get('strategy',''),
            'fold_id':r.get('fold_id',''),
            'split_name':r.get('split_name',''),
            'decision_date_Tminus1':decision_date,
            'buy_date_T_open':latest_date,
            'symbol':str(r.get('symbol','')),
            'score':r.get('_score',np.nan),
            'future_ret_h_backtest_only':r.get('future_ret_h',np.nan),
            'future_avg_daily_ret_backtest_only':r.get('future_avg_daily_ret',np.nan),
            'note':'Use symbol for next available T open only when P11/P30 input includes the latest T candidate pool.'
        })
    compact=pd.DataFrame(rows)
    if len(compact):
        compact.to_csv(out_dir/'V20_P30_5_LATEST_T_OPEN_BUY_SIGNALS_THREE_MODELS.csv', index=False, encoding='utf-8-sig')
        # simple TXT for manual copy
        lines=['V20_P30_5 latest T-open buy signals', f'decision_date_Tminus1={decision_date}', f'buy_date_T_open={latest_date}', '']
        for _,r in compact.iterrows():
            lines.append(f"{r['model']}: {r['symbol']} | score={r['score']} | strategy={r['strategy']}")
        (out_dir/'V20_P30_5_LATEST_T_OPEN_BUY_SIGNALS_THREE_MODELS.txt').write_text('\n'.join(lines), encoding='utf-8')
    logger.log(f'P30_5 latest signal written | latest_trade_date={latest_date} | rows={len(compact)}')

def main():
    args=parse_args()
    out_dir=ensure_dir(args.out_dir)
    logger=Logger(out_dir)
    logger.log(f'{PKG_NAME} start')
    logger.log('args='+str(vars(args)))
    cfg=load_config(args.config) if Path(args.config).exists() else load_config(str(Path(__file__).resolve().parents[1]/'conf/v20_p30_5_formal_mainline.json'))
    save_json(vars(args), Path(out_dir)/'V20_P30_5_args.json')
    save_json(cfg, Path(out_dir)/'V20_P30_5_config_snapshot.json')

    
    # FIX2: history training/backtest pool and daily live_pool are two different inputs.
    # --history_p11_pool may point directly to the labeled recent10 P11 CSV;
    # --live_p11_pool points to the one-day latest_unlabeled live shrink pool and must not be audited as recent10.
    history_pool_source = args.history_p11_pool.strip() if getattr(args, 'history_p11_pool', '') else args.p11_out_dir
    logger.log(f'P30_5 history pool source={history_pool_source}')
    raw=load_stage2_pool(history_pool_source, logger)
    raw=norm_pool(raw, args.hold_days)
    exact,cfg_tbl=filter_exact_p11_configs(raw,args.exact_stage2_top_n,args.config_limit,logger,out_dir)
    exact=p30_5_temporal_fold_audit(exact,out_dir,logger,expected_unique_folds=args.expected_unique_folds,allow_fold_dedup=args.allow_fold_dedup)
    mc=build_multi_config_universe(exact,cfg,logger,out_dir,args.exact_stage2_top_n,args.mc_preselect_n)

    min_date=pd.to_datetime(mc['trade_date']).min()-pd.Timedelta(days=int(cfg.get('history_days',460)))
    max_date=pd.to_datetime(mc['trade_date']).max()+pd.Timedelta(days=max(10,args.hold_days+5))

    # P30_6 fix2_calendar_feature_date:
    # Historical recent10 pools may end before the live decision date.  In fix1,
    # daily was loaded only through (historical max trade_date + small buffer),
    # so a live run for 2026-05-08 could silently load bars only to 2026-05-07.
    # Then the live risk table marked candidates as no_bar_on_decision_date even
    # though DuckDB already contained 2026-05-08.  Also include symbols from
    # --live_p11_pool, because live_pool can contain symbols not present in the
    # historical training pool.
    live_extra_symbols=[]
    if bool(getattr(args,'live_predict',False)):
        for ds in [getattr(args,'live_decision_date',''), getattr(args,'live_buy_date','')]:
            if str(ds).strip():
                try:
                    max_date=max(max_date, pd.to_datetime(ds).normalize())
                except Exception:
                    pass
        lp=str(getattr(args,'live_p11_pool','') or '').strip()
        if lp and Path(lp).exists():
            try:
                _lp_head=pd.read_csv(lp, usecols=lambda c: str(c).lower() in {'symbol','ts_code','code','stock','ticker'})
                if 'symbol' not in _lp_head.columns:
                    for _c in ['ts_code','code','stock','ticker']:
                        if _c in _lp_head.columns:
                            _lp_head['symbol']=_lp_head[_c]
                            break
                if 'symbol' in _lp_head.columns:
                    live_extra_symbols=_lp_head['symbol'].astype(str).dropna().unique().tolist()
                    logger.log(f'P30_6 live daily read extends universe with live_pool symbols | n={len(live_extra_symbols):,}')
            except Exception as e:
                logger.log('P30_6 warning: failed to pre-read --live_p11_pool symbols for daily range/universe | '+repr(e))
    daily_symbols=list(dict.fromkeys([str(x) for x in mc['symbol'].unique().tolist()] + [str(x) for x in live_extra_symbols]))
    logger.log(f'P30_6 daily read range resolved | min_date={min_date.date()} max_date={max_date.date()} symbols={len(daily_symbols):,}')
    daily=read_daily_panel(args.duckdb_path,args.daily_table,daily_symbols,min_date,max_date,logger)
    mc=attach_future_labels_from_daily(mc,daily,args.hold_days,logger)
    daily_feat=build_daily_features(daily, logger)
    pool=attach_pretrade_features(mc,daily_feat,logger)
    pool,consensus_cols=add_agent_scores(pool,cfg,logger)
    # Base heuristic combo after agent attach.
    pool['p30_5_score_mc_agent_balanced']=0.35*pool['mc_score_ensemble_seed']+0.30*pool['p30_rule_balanced_score']+0.20*pool['p30_agent_consensus_support']-0.15*pool['p30_agent_risk_mean']
    pool['p30_5_score_attack_emotion']=0.30*pool['mc_score_fix3_like']+0.30*pool['p30_agent_attack_follow']+0.25*pool['p30_agent_market_emotion']-0.15*pool['p30_agent_reversal_risk']
    pool['p30_5_score_defense_quality']=0.30*pool['mc_score_vote_rank']+0.25*pool['p30_agent_trend_continue']+0.25*pool['p30_agent_room_quality']-0.20*pool['p30_agent_risk_exhaust']

    splits=make_p30_5_temporal_splits(pool, args.mode, args.train_fold_count, args.valid_fold_count, out_dir, logger)
    if args.mode=='quick' and args.max_models==0:
        args.max_models=3
    pool=add_training_labels_mc(pool)
    logger.log('P30_5 training labels built | group=fold_id+trade_date | labels forbidden from features')
    full_cols=safe_feature_columns(pool,out_dir,logger)
    if args.drop_feature_regex:
        import re
        pat=re.compile(args.drop_feature_regex, re.I)
        before=len(full_cols)
        dropped=[c for c in full_cols if pat.search(str(c))]
        full_cols=[c for c in full_cols if not pat.search(str(c))]
        pd.DataFrame({'dropped_feature':dropped}).to_csv(Path(out_dir)/'V20_P30_5_dropped_features_no_open_gap.csv', index=False, encoding='utf-8-sig')
        logger.log(f'P30_5 no_open_gap feature drop | regex={args.drop_feature_regex} | before={before} after={len(full_cols)} dropped={len(dropped)}')
    # P30_5: mc_vote_source_label_* 等跨配置投票字段是事前聚合特征，不能因为名字里含 source_label 被 P30_1 通用黑名单误删。
    extra_mc=[]
    for c in pool.columns:
        lc=c.lower()
        if c.startswith('mc_') and pool[c].dtype.kind in 'ifb':
            if any(b in lc for b in ['future','oracle','label_target','ret_h','avg_daily_ret','hit16','hit20','big_loss','very_big_loss','leak']):
                continue
            extra_mc.append(c)
    full_cols=list(dict.fromkeys(full_cols + extra_mc))
    pd.DataFrame({'feature':full_cols}).to_csv(Path(out_dir)/'V20_P30_5_feature_columns_used_final.csv', index=False, encoding='utf-8-sig')
    logger.log(f'P30_5 final feature columns after mc reinject | used={len(full_cols)} extra_mc={len(extra_mc)}')
    feature_sets=build_feature_sets(pool,full_cols,args.ablation,out_dir)
    # fix1_live: write latest_unlabeled live signals before OOF evaluation output; it trains final models
    # on all labeled historical rows and scores DuckDB latest decision date without future labels.
    try:
        write_p30_5_live_predict_signals(pool,daily,daily_feat,feature_sets,args,out_dir,logger)
    except Exception as e:
        logger.log('P30_5 live_predict ERROR | '+repr(e))
        pd.DataFrame([{'error':repr(e)}]).to_csv(Path(out_dir)/'V20_P30_5_LIVE_ERROR.csv', index=False, encoding='utf-8-sig')
    scored=fit_oof_scores(pool,splits,feature_sets,args.max_models,args.random_state,logger,out_dir)
    # add heuristic scores are already carried in scored.
    score_cols=candidate_score_columns(scored,args.score_regex)
    pd.DataFrame({'score_col':score_cols}).to_csv(Path(out_dir)/'V20_P30_5_all_score_columns.csv', index=False, encoding='utf-8-sig')
    logger.log(f'P30_5 score columns for evaluation | n={len(score_cols)}')
    if args.save_full_scored:
        scored.to_csv(Path(out_dir)/'V20_P30_5_oof_scored_rows.csv', index=False, encoding='utf-8-sig')
    policies=load_policies(cfg,args.policy_names)
    pd.DataFrame(policies).to_csv(Path(out_dir)/'V20_P30_5_selection_policies_used.csv', index=False, encoding='utf-8-sig')
    evaluate_scores.mc_pool_top_n=args.mc_pool_top_n
    evaluate_scores.hold_days=args.hold_days
    apply_policy_candidates.enable_p25_verybigloss_guard=args.enable_p25_verybigloss_guard
    apply_policy_candidates.verybigloss_guard_quantile=args.verybigloss_guard_quantile
    selected_daily=evaluate_scores(scored,score_cols,policies,out_dir,logger)
    write_p30_5_latest_signals(selected_daily,daily,out_dir,logger)
    write_p30_5_audit(out_dir, args, logger)
    logger.log(f'{PKG_NAME} finished | out_dir={out_dir}')

if __name__=='__main__':
    main()
