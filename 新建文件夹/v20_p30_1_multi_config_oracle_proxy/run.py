# -*- coding: utf-8 -*-
"""
V20_P30_1_MULTI_CONFIG_ORACLE_PROXY

新方向实验：在 P8/P11 30seed ensemble top15 缩池内，用多 agent 事前特征打分 + 广度融合模型，寻找 top15 内的 oracle proxy。

设计原则：
1) 读取接口沿用 P25：--p11_out_dir --duckdb_path --out_dir --daily_table --config --mode --hold_days
2) agent 第一层只用 trade_date 之前可得的 K线/市场/共识字段。
3) 第二层广度融合：固定规则、多权重规则、线性模型、树模型、MLP、可选 LightGBM 全部跑一遍。
4) 严禁使用 future/oracle/label/source_label 等后验字段作为特征；这些字段仅用于训练标签与评估。
"""

import argparse
import json
import gc
import math
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

from .utils import Logger, ensure_dir, save_json, cleanup
from .data import load_stage2_pool, read_daily_panel, load_config
from .features import build_daily_features, add_market_features
from .eval import summarize_daily, by_fold, nonoverlap_h2

PKG_NAME = "V20_P30_1_MULTI_CONFIG_ORACLE_PROXY"

FORBIDDEN_FEATURE_KEYWORDS = [
    "future", "oracle", "label", "target", "ret_h", "avg_daily_ret",
    "hit16", "hit20", "big_loss", "very_big_loss", "source_label",
    "rank_future", "daily_best", "is_best", "answer", "leak"
]


def parse_args():
    ap = argparse.ArgumentParser(description="V20_P30: multi-agent market/investor sentiment oracle proxy inside P8/P11 top15 pool")
    ap.add_argument('--p11_out_dir', default=r'C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P11_TRUE_TWO_STAGE_SHRINK_out')
    ap.add_argument('--duckdb_path', default=r'C:\Users\魏儒翌\Desktop\新建文件夹 (3)\data\ashare.duckdb')
    ap.add_argument('--out_dir', default=r'C:\Users\魏儒翌\Desktop\新建文件夹 (3)\V20_P30_1_MULTI_CONFIG_ORACLE_PROXY_out')
    ap.add_argument('--daily_table', default='stock_daily_mainboard')
    ap.add_argument('--config', default='conf/v20_p30_1_multi_config_oracle_proxy.json')
    ap.add_argument('--mode', default='rolling', choices=['recent','rolling','both','wide','quick'], help='wide=rolling全量宽实验；quick=recent冒烟')
    ap.add_argument('--hold_days', type=int, default=2)
    ap.add_argument('--random_state', type=int, default=202605)
    ap.add_argument('--max_models', type=int, default=0, help='debug only: limit learned model count; 0 = all')
    ap.add_argument('--config_limit', type=int, default=0, help='limit P11 configs for debug; 0 = cfg/default all')
    ap.add_argument('--exact_stage2_top_n', type=int, default=15, help='only run exact P11 configs with this stage2_top_n by default')
    ap.add_argument('--ablation', default='all', help='comma list: kline,agent,consensus,agent_kline,agent_consensus,full; all=cfg list')
    return ap.parse_args()


def to_dt64ns(series):
    return pd.Series(pd.to_datetime(series, errors='coerce')).dt.normalize().astype('datetime64[ns]')


def make_splits(cfg, mode):
    splits=[]
    if mode in ['recent','both'] and 'recent_split' in cfg:
        r=cfg['recent_split']
        splits.append({'split_name':'recent_'+'_'.join(r.get('test_folds',['recent'])),
                       'train_folds':r['train_folds'], 'valid_folds':r['valid_folds'], 'test_folds':r['test_folds']})
    if mode in ['rolling','both']:
        for r in cfg.get('rolling_tests', []):
            splits.append({'split_name':'rolling_'+r['test_fold'],
                           'train_folds':r['train_folds'], 'valid_folds':r['valid_folds'], 'test_folds':[r['test_fold']]})
    if not splits:
        raise RuntimeError('no split generated; check config/mode')
    return splits


def normalize_pool(df, hold_days=2):
    df=df.copy()
    if 'trade_date' not in df.columns:
        for c in ['date','dt','pred_date']:
            if c in df.columns:
                df['trade_date']=df[c]; break
    if 'symbol' not in df.columns:
        for c in ['ts_code','code','stock','ticker']:
            if c in df.columns:
                df['symbol']=df[c]; break
    if 'fold_id' not in df.columns and 'fold' in df.columns:
        df['fold_id']=df['fold']
    for c in ['trade_date','symbol','fold_id']:
        if c not in df.columns:
            raise RuntimeError(f'pool missing required column: {c}')
    df['trade_date']=to_dt64ns(df['trade_date']).values
    df['symbol']=df['symbol'].astype(str)
    df['fold_id']=df['fold_id'].astype(str)
    for c in ['shrink_rule','stage2_method','source_label']:
        if c in df.columns:
            df[c]=df[c].astype(str).str.strip()
    for c in ['shrink_top_k','stage2_top_n']:
        if c in df.columns:
            df[c]=pd.to_numeric(df[c], errors='coerce')
    if 'future_ret_h' in df.columns:
        df['future_ret_h']=pd.to_numeric(df['future_ret_h'], errors='coerce')
        if 'future_avg_daily_ret' not in df.columns:
            df['future_avg_daily_ret']=df['future_ret_h']/float(hold_days)
        else:
            df['future_avg_daily_ret']=pd.to_numeric(df['future_avg_daily_ret'], errors='coerce')
        df['big_loss']=(df['future_ret_h']<=-0.08).astype(int)
        df['very_big_loss']=(df['future_ret_h']<=-0.12).astype(int)
        df['hit16']=(df['future_avg_daily_ret']>=0.016).astype(int)
        df['hit20']=(df['future_avg_daily_ret']>=0.020).astype(int)
    return df


def choose_base_pool(df, cfg, logger, out_dir, hold_days=2):
    df=normalize_pool(df, hold_days=hold_days)
    out_dir=Path(out_dir); out_dir.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'columns':df.columns}).to_csv(out_dir/'V20_P30_base_pool_columns.csv',index=False,encoding='utf-8-sig')
    keys=[c for c in ['source_label','shrink_rule','shrink_top_k','stage2_method','stage2_top_n'] if c in df.columns]
    if keys:
        av=(df.groupby(keys, dropna=False)
              .agg(rows=('symbol','size'), dates=('trade_date','nunique'), symbols=('symbol','nunique'))
              .reset_index().sort_values(['dates','rows'], ascending=[False,False]))
        av.to_csv(out_dir/'V20_P30_available_p11_configs.csv',index=False,encoding='utf-8-sig')
    base=df.copy(); bf=cfg.get('base_filter',{})
    masks=[]
    if 'preferred_shrink_rule' in bf and 'shrink_rule' in base.columns:
        masks.append(base['shrink_rule'].astype(str).str.strip()==str(bf['preferred_shrink_rule']).strip())
    if 'preferred_stage2_method' in bf and 'stage2_method' in base.columns:
        masks.append(base['stage2_method'].astype(str).str.strip()==str(bf['preferred_stage2_method']).strip())
    if masks:
        m=masks[0]
        for mm in masks[1:]:
            m &= mm
        sub=base.loc[m].copy()
        if len(sub)>0:
            logger.log(f'P30 base pool matched preferred filter | rows={len(sub):,} dates={sub.trade_date.nunique()} symbols={sub.symbol.nunique()}')
            return sub
    logger.log(f'P30 WARNING preferred base filter not matched; using full stage2 pool | rows={len(base):,}')
    return base


def choose_score_col(df, cfg, out_dir, logger):
    # 先找“分数越大越好”的 P11 共识/投票/score 字段。
    for c in cfg.get('pool_score_candidates',[]):
        if c in df.columns and pd.to_numeric(df[c],errors='coerce').notna().sum()>0:
            Path(out_dir,'V20_P30_pool_score_column.txt').write_text(c,encoding='utf-8')
            logger.log(f'P30 P11 pool score column selected | {c} | higher_is_better=1')
            return c
    nums=[c for c in df.columns if df[c].dtype.kind in 'ifb']
    score_like=[c for c in nums if any(k in c.lower() for k in ['score','vote','zms','zscore','consensus','retained']) and not any(bad in c.lower() for bad in FORBIDDEN_FEATURE_KEYWORDS)]
    if score_like:
        c=score_like[0]
        Path(out_dir,'V20_P30_pool_score_column.txt').write_text(c,encoding='utf-8')
        logger.log(f'P30 P11 pool score fallback selected | {c} | higher_is_better=1')
        return c
    # 再找“rank 越小越好”的字段，反向转成 score。
    rank_like=[c for c in nums if ('rank' in c.lower() or c.lower() in ['topn','top_n','order']) and not any(bad in c.lower() for bad in FORBIDDEN_FEATURE_KEYWORDS)]
    if rank_like:
        c=rank_like[0]
        df['_p30_rank_inverse_score']=-pd.to_numeric(df[c], errors='coerce').fillna(999999.0)
        Path(out_dir,'V20_P30_pool_score_column.txt').write_text(c+' (inverse)',encoding='utf-8')
        logger.log(f'P30 P11 rank column selected | {c} | lower_is_better=1')
        return '_p30_rank_inverse_score'
    # 最后：如果 P11 文件本身已经是每日 top15 且按顺序输出，保留原始行序。
    if '_p30_source_order' in df.columns:
        df['_p30_source_order_score']=-pd.to_numeric(df['_p30_source_order'], errors='coerce').fillna(0.0)
        Path(out_dir,'V20_P30_pool_score_column.txt').write_text('_p30_source_order_score',encoding='utf-8')
        logger.log('P30 WARNING no explicit P11 score/rank found; using original CSV order within day as top15 order')
        return '_p30_source_order_score'
    df['_p30_dummy_score']=0.0
    Path(out_dir,'V20_P30_pool_score_column.txt').write_text('_p30_dummy_score',encoding='utf-8')
    logger.log('P30 WARNING no score/rank/order found; using dummy score')
    return '_p30_dummy_score'

def build_topn_pool(base, cfg, logger, out_dir):
    score_col=choose_score_col(base,cfg,out_dir,logger)
    d=base.copy()
    d['_p30_pool_score']=pd.to_numeric(d[score_col],errors='coerce').fillna(0.0)
    gkeys=['fold_id','trade_date']
    d=d.sort_values(gkeys+['_p30_pool_score'],ascending=[True,True,False]).drop_duplicates(['fold_id','trade_date','symbol'],keep='first')
    n=int(cfg.get('pool_top_n',15))
    topn=d.sort_values(gkeys+['_p30_pool_score'],ascending=[True,True,False]).groupby(gkeys,as_index=False).head(n).copy()
    topn['p30_pool_name']=f'p11_top{n}'
    topn['p30_pool_top_n']=n
    topn['p12_config_name']=topn['p30_pool_name']

    # 如果 P11 已带标签，先做一次 pool oracle 保留审计；如果没有标签，后续 DuckDB 补标签后再审计。
    if 'future_ret_h' in topn.columns and 'future_avg_daily_ret' in topn.columns:
        audit=make_pool_oracle_audit(topn, f'p11_top{n}')
        audit.to_csv(Path(out_dir)/'V20_P30_pool_oracle_retention_audit_prelabel.csv',index=False,encoding='utf-8-sig')
    logger.log(f'P30 P11 top{n} pool built | rows={len(topn):,} dates={topn.trade_date.nunique()} avg_pool_n={topn.groupby(gkeys).symbol.nunique().mean():.2f}')
    return topn.reset_index(drop=True)


def make_pool_oracle_audit(pool, pool_name='p11_top15'):
    gkeys=['fold_id','trade_date']
    daily=(pool.groupby(gkeys)
             .agg(pool_n=('symbol','nunique'), pool_oracle_ret_h=('future_ret_h','max'), pool_oracle_avg_daily_ret=('future_avg_daily_ret','max'))
             .reset_index())
    return pd.DataFrame([{'p30_pool_name':pool_name,'days':daily.trade_date.nunique(),'avg_pool_n':daily.pool_n.mean(),
                         'pool_oracle_avg_daily_ret':daily.pool_oracle_avg_daily_ret.mean(),
                         'pool_oracle_hit20':(daily.pool_oracle_avg_daily_ret>=0.02).mean()}])


def attach_future_labels_from_daily(pool, daily_raw, hold_days, logger):
    """如果 P11 pool 不带 future_ret_h，则用 DuckDB 日线补一个严格评估/训练标签。

    默认 fallback 为 close-to-close: signal trade_date 当日 close 到之后第 hold_days 个交易日 close。
    如果 P11 原本带 future_ret_h，则保留 P11 标签，不覆盖。
    """
    d=pool.copy()
    if 'future_ret_h' in d.columns and pd.to_numeric(d['future_ret_h'], errors='coerce').notna().sum()>0:
        d['future_ret_h']=pd.to_numeric(d['future_ret_h'], errors='coerce').fillna(0.0)
        if 'future_avg_daily_ret' not in d.columns:
            d['future_avg_daily_ret']=d['future_ret_h']/float(hold_days)
        else:
            d['future_avg_daily_ret']=pd.to_numeric(d['future_avg_daily_ret'], errors='coerce').fillna(d['future_ret_h']/float(hold_days))
        logger.log('P30 labels: using future_ret_h from P11 pool; labels are forbidden from features.')
    else:
        px=daily_raw[['symbol','date','close']].copy()
        px['symbol']=px['symbol'].astype(str)
        px['date']=pd.to_datetime(px['date']).dt.normalize()
        px['close']=pd.to_numeric(px['close'], errors='coerce')
        px=px.sort_values(['symbol','date'])
        px['future_close_h']=px.groupby('symbol')['close'].shift(-int(hold_days))
        lab=px[['symbol','date','close','future_close_h']].rename(columns={'date':'trade_date','close':'label_close_t'})
        d=d.merge(lab,on=['symbol','trade_date'],how='left')
        d['future_ret_h']=(pd.to_numeric(d['future_close_h'],errors='coerce')/pd.to_numeric(d['label_close_t'],errors='coerce')-1.0).replace([np.inf,-np.inf],np.nan).fillna(0.0)
        d['future_avg_daily_ret']=d['future_ret_h']/float(hold_days)
        logger.log('P30 labels: computed fallback close-to-close H%s labels from DuckDB because P11 pool had no future_ret_h.' % hold_days)
    d['big_loss']=(d['future_ret_h']<=-0.08).astype(int)
    d['very_big_loss']=(d['future_ret_h']<=-0.12).astype(int)
    d['hit16']=(d['future_avg_daily_ret']>=0.016).astype(int)
    d['hit20']=(d['future_avg_daily_ret']>=0.020).astype(int)
    return d

def attach_pretrade_features(pool, daily_feat, logger):
    """Attach latest symbol features with date < trade_date and market features available at trade_date.
    This keeps individual K-line features strictly pre-trade.
    """
    left=pool.copy()
    left['trade_date']=to_dt64ns(left['trade_date']).values
    left['symbol']=left['symbol'].astype(str)
    dfeat=daily_feat.copy()
    dfeat['date']=to_dt64ns(dfeat['date']).values
    dfeat['symbol']=dfeat['symbol'].astype(str)
    mkt=add_market_features(dfeat)

    sym_cols=[c for c in dfeat.columns if c not in ['date','symbol']]
    right=dfeat[['date','symbol']+sym_cols].sort_values(['symbol','date'])
    lsort=left.sort_values(['symbol','trade_date']).reset_index(drop=True)
    # Pandas merge_asof by symbol sometimes requires global key order, so do symbol loop for compatibility.
    frames=[]
    for sym,g in lsort.groupby('symbol', sort=False):
        rr=right[right['symbol']==sym].sort_values('date')
        if len(rr)==0:
            z=g.copy()
            for c in sym_cols: z[c]=0.0
            z['feature_date']=pd.NaT
        else:
            gg=g.sort_values('trade_date').copy()
            rrr=rr.sort_values('date').copy()
            # pandas merge_asof requires identical datetime precision; force ns on both sides.
            gg['trade_date']=to_dt64ns(gg['trade_date']).values
            rrr['date']=to_dt64ns(rrr['date']).values
            z=pd.merge_asof(gg, rrr, left_on='trade_date', right_on='date', by='symbol', direction='backward', allow_exact_matches=False)
            z=z.rename(columns={'date':'feature_date'})
        frames.append(z)
    out=pd.concat(frames, ignore_index=True) if frames else left

    mkt=mkt.rename(columns={'date':'trade_date'})
    mkt['trade_date']=to_dt64ns(mkt['trade_date']).values
    out['trade_date']=to_dt64ns(out['trade_date']).values
    out=out.merge(mkt, on='trade_date', how='left')
    num=[c for c in out.columns if out[c].dtype.kind in 'ifb']
    out[num]=out[num].replace([np.inf,-np.inf],np.nan).fillna(0.0)
    logger.log(f'P30 pretrade features attached | rows={len(out):,} sym_features={len(sym_cols)} market_features={len([c for c in mkt.columns if c!="trade_date"])}')
    return out


def pct_rank_by_day(df, col, ascending=True):
    if col not in df.columns:
        return pd.Series(0.5, index=df.index)
    x=pd.to_numeric(df[col], errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.0)
    return x.groupby([df['fold_id'], df['trade_date']]).rank(method='average', pct=True, ascending=ascending).fillna(0.5)


def z_by_day(df, col):
    if col not in df.columns:
        return pd.Series(0.0, index=df.index)
    x=pd.to_numeric(df[col], errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.0)
    mu=x.groupby([df['fold_id'], df['trade_date']]).transform('mean')
    sd=x.groupby([df['fold_id'], df['trade_date']]).transform('std').replace(0,np.nan)
    return ((x-mu)/sd).replace([np.inf,-np.inf],np.nan).fillna(0.0)


def clip01(s):
    return pd.to_numeric(s, errors='coerce').replace([np.inf,-np.inf],np.nan).fillna(0.0).clip(0,1)


def add_agent_scores(df, cfg, logger):
    d=df.copy()
    # Ensure common missing columns exist.
    common = ['ret_1','ret_3','ret_5','ret_10','ret_20','ret_60','ret_120','ret_180','ret_360',
              'ma5_ratio','ma20_ratio','ma60_ratio','ma120_ratio','ma180_ratio',
              'pos_60','pos_120','pos_180','pos_360','dist_high_60','dist_high_120','dist_high_180','dist_high_360',
              'dist_low_60','dist_low_120','dist_low_180','dist_low_360','ma_slope_60','ma_slope_120','ma_slope_180',
              'volatility_20','volatility_60','volatility_120','upper_shadow','lower_shadow','close_pos','amp','oc_ret','open_gap',
              'amount_ratio_1_20','volume_ratio_1_20','limitup_count_3','limitup_count_5','near_limitup_count_3','near_limitup_count_5',
              'up_days_3','up_days_5','up_days_10','accel_20_vs_120','accel_60_vs_180','high_level_accel_180','high_level_accel_360',
              'market_positive_ratio','market_ret_median','market_limitup_count','market_near_limitup_count','market_big_up_count','market_big_down_count','market_amount_median',
              '_p30_pool_score']
    for c in common:
        if c not in d.columns: d[c]=0.0
        d[c]=pd.to_numeric(d[c], errors='coerce').replace([np.inf,-np.inf], np.nan).fillna(0.0)

    # Agent A: 趋势延续，偏好中高位但不过热、长周期斜率向上。
    mid_pos180=(1.0-(d['pos_180']-0.68).abs()/0.68).clip(0,1)
    mid_pos360=(1.0-(d['pos_360']-0.62).abs()/0.62).clip(0,1)
    d['p30_agent_trend_continue']=(
        0.18*pct_rank_by_day(d,'ret_60') + 0.16*pct_rank_by_day(d,'ret_120') + 0.14*pct_rank_by_day(d,'ret_180') +
        0.12*pct_rank_by_day(d,'ma60_ratio') + 0.10*pct_rank_by_day(d,'ma120_ratio') +
        0.12*pct_rank_by_day(d,'ma_slope_120') + 0.10*pct_rank_by_day(d,'ma_slope_180') +
        0.10*mid_pos180 + 0.08*mid_pos360
    )

    # Agent B: 接力/追涨资金，偏好短期强、量能配合、近期涨停生态。
    d['p30_agent_attack_follow']=(
        0.20*pct_rank_by_day(d,'ret_3') + 0.20*pct_rank_by_day(d,'ret_5') + 0.15*pct_rank_by_day(d,'ret_10') +
        0.12*pct_rank_by_day(d,'amount_ratio_1_20') + 0.10*pct_rank_by_day(d,'volume_ratio_1_20') +
        0.10*pct_rank_by_day(d,'near_limitup_count_3') + 0.08*pct_rank_by_day(d,'limitup_count_5') +
        0.05*clip01(d['close_pos'])
    )

    # Agent C: 风险厌恶，高位加速、长上影、量价透支越高越危险。这里 high = bad。
    d['p30_agent_risk_exhaust']=(
        0.18*pct_rank_by_day(d,'pos_180') + 0.14*pct_rank_by_day(d,'pos_360') +
        0.16*pct_rank_by_day(d,'ret_20') + 0.12*pct_rank_by_day(d,'accel_20_vs_120') +
        0.10*pct_rank_by_day(d,'upper_shadow') + 0.08*pct_rank_by_day(d,'amp') +
        0.08*pct_rank_by_day(d,'amount_ratio_1_20') + 0.06*clip01(d['high_level_accel_180']) +
        0.04*clip01(d['high_level_accel_360']) + 0.04*pct_rank_by_day(d,'volatility_60')
    )

    # Agent D: 市场情绪/赚钱效应，全部来自市场聚合 T-1 shift。
    d['p30_agent_market_emotion']=(
        0.25*pct_rank_by_day(d,'market_positive_ratio') + 0.22*pct_rank_by_day(d,'market_ret_median') +
        0.18*pct_rank_by_day(d,'market_limitup_count') + 0.14*pct_rank_by_day(d,'market_near_limitup_count') +
        0.10*pct_rank_by_day(d,'market_big_up_count') + 0.06*pct_rank_by_day(d,'market_amount_median') +
        0.05*pct_rank_by_day(d,'market_big_down_count', ascending=False)
    )

    # Agent E: 共识/拥挤。共识强是正面；但“共识强 + 高位加速”会形成 crowding risk。
    consensus_cols=[]
    for c in d.columns:
        lc=c.lower()
        if d[c].dtype.kind in 'ifb' and any(k in lc for k in ['vote','consensus','retained','seed','zscore','score','rankpct','rank_pct']):
            if not any(bad in lc for bad in FORBIDDEN_FEATURE_KEYWORDS):
                consensus_cols.append(c)
    consensus_cols=list(dict.fromkeys(consensus_cols))[:40]
    if consensus_cols:
        zsum=np.zeros(len(d), dtype=float)
        for c in consensus_cols:
            # rank 列越小可能越好：如果字段名含 rank 且不含 pct，反向处理。
            asc = False if ('rank' in c.lower() and 'pct' not in c.lower()) else True
            zsum += pct_rank_by_day(d, c, ascending=asc).to_numpy()
        d['p30_agent_consensus_support']=zsum/max(len(consensus_cols),1)
    else:
        d['p30_agent_consensus_support']=pct_rank_by_day(d,'_p30_pool_score')
    d['p30_agent_crowding_risk']=(0.55*d['p30_agent_consensus_support'] + 0.25*d['p30_agent_risk_exhaust'] + 0.20*pct_rank_by_day(d,'ret_20')).clip(0,1)

    # Agent F: 反转/出货风险，长上影、收盘位置弱、开盘高开回落、市场弱时更危险。high = bad。
    d['p30_agent_reversal_risk']=(
        0.25*pct_rank_by_day(d,'upper_shadow') + 0.18*pct_rank_by_day(d,'close_pos', ascending=False) +
        0.14*pct_rank_by_day(d,'oc_ret', ascending=False) + 0.12*pct_rank_by_day(d,'open_gap') +
        0.10*pct_rank_by_day(d,'market_positive_ratio', ascending=False) + 0.10*pct_rank_by_day(d,'market_ret_median', ascending=False) +
        0.11*pct_rank_by_day(d,'market_big_down_count')
    )

    # Agent G: 空间/性价比，不能离 180/360 高点太近，又不能太弱。
    room180=(-d['dist_high_180']).clip(0,0.35)/0.35
    room360=(-d['dist_high_360']).clip(0,0.45)/0.45
    not_weak=(d['pos_120'].clip(0,1)*0.5 + d['pos_180'].clip(0,1)*0.5)
    d['p30_agent_room_quality']=(0.35*room180 + 0.25*room360 + 0.25*not_weak + 0.15*pct_rank_by_day(d,'ma_slope_120')).clip(0,1)

    # Agent H: 分歧过滤，过度单一逻辑强不如多逻辑共同认可。
    pos_agents=['p30_agent_trend_continue','p30_agent_attack_follow','p30_agent_market_emotion','p30_agent_consensus_support','p30_agent_room_quality']
    risk_agents=['p30_agent_risk_exhaust','p30_agent_crowding_risk','p30_agent_reversal_risk']
    d['p30_agent_positive_mean']=d[pos_agents].mean(axis=1)
    d['p30_agent_risk_mean']=d[risk_agents].mean(axis=1)
    d['p30_agent_disagreement']=d[pos_agents+risk_agents].std(axis=1).fillna(0.0)
    d['p30_agent_vote_count']=(d[pos_agents].gt(d[pos_agents].groupby([d['fold_id'],d['trade_date']]).transform('median'))).sum(axis=1)

    # Rule scores: attack score + risk penalties.
    d['p30_rule_balanced_score']=(
        0.23*d['p30_agent_trend_continue'] + 0.22*d['p30_agent_attack_follow'] + 0.16*d['p30_agent_market_emotion'] +
        0.16*d['p30_agent_consensus_support'] + 0.10*d['p30_agent_room_quality'] -
        0.15*d['p30_agent_risk_exhaust'] - 0.08*d['p30_agent_reversal_risk'] - 0.05*d['p30_agent_crowding_risk']
    )
    d['p30_rule_attack_score']=(
        0.32*d['p30_agent_attack_follow'] + 0.22*d['p30_agent_consensus_support'] + 0.18*d['p30_agent_trend_continue'] +
        0.12*d['p30_agent_market_emotion'] - 0.10*d['p30_agent_risk_exhaust'] - 0.06*d['p30_agent_reversal_risk']
    )
    d['p30_rule_defense_score']=(
        0.22*d['p30_agent_trend_continue'] + 0.18*d['p30_agent_room_quality'] + 0.16*d['p30_agent_market_emotion'] +
        0.14*d['p30_agent_consensus_support'] - 0.20*d['p30_agent_risk_exhaust'] - 0.18*d['p30_agent_reversal_risk'] -
        0.12*d['p30_agent_crowding_risk']
    )

    for c in ['p30_agent_risk_exhaust','p30_agent_crowding_risk','p30_agent_reversal_risk']:
        d[c+'_pct']=d.groupby(['split_name'] if 'split_name' in d.columns else ['fold_id'])[c].rank(method='average', pct=True).fillna(0.5)

    logger.log(f'P30 agent scores built | consensus_cols_used={len(consensus_cols)}')
    return d, consensus_cols


def assign_splits(pool, splits):
    parts=[]
    for sp in splits:
        folds=set(sp['train_folds']+sp['valid_folds']+sp['test_folds'])
        x=pool[pool['fold_id'].astype(str).isin(folds)].copy()
        if len(x)==0: continue
        x['split_name']=sp['split_name']
        x['split_role']='other'
        x.loc[x['fold_id'].astype(str).isin(sp['train_folds']),'split_role']='train'
        x.loc[x['fold_id'].astype(str).isin(sp['valid_folds']),'split_role']='valid'
        x.loc[x['fold_id'].astype(str).isin(sp['test_folds']),'split_role']='test'
        x=x[x['split_role'].isin(['train','valid','test'])]
        parts.append(x)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def add_training_labels(df):
    d=df.copy()
    g=['split_name','fold_id','trade_date']
    d['p30_rank_future_avg_ret']=d.groupby(g)['future_avg_daily_ret'].rank(method='first', ascending=False)
    d['p30_y_oracle_top1']=(d['p30_rank_future_avg_ret']==1).astype(int)
    d['p30_y_oracle_top3']=(d['p30_rank_future_avg_ret']<=3).astype(int)
    # day-neutral regression target to reduce fold/date distribution drift.
    mu=d.groupby(g)['future_avg_daily_ret'].transform('mean')
    sd=d.groupby(g)['future_avg_daily_ret'].transform('std').replace(0,np.nan)
    d['p30_y_ret_z']=((d['future_avg_daily_ret']-mu)/sd).replace([np.inf,-np.inf],np.nan).fillna(0.0)
    return d


def safe_feature_columns(df, out_dir, logger):
    agent_cols=[c for c in df.columns if c.startswith('p30_agent_') or c.startswith('p30_rule_')]
    # Add non-forbidden numeric pool/consensus columns for wide fusion.
    extra=[]
    for c in df.columns:
        lc=c.lower()
        if c in agent_cols: continue
        if c in ['fold_id','trade_date','symbol','split_name','split_role','feature_date']: continue
        if df[c].dtype.kind not in 'ifb': continue
        if any(k in lc for k in FORBIDDEN_FEATURE_KEYWORDS): continue
        if lc.startswith('p30_y_') or lc.startswith('p30_rank_future'): continue
        # Avoid raw OHLC future confusion; features attached are T-1, but raw fields from pool may be ambiguous.
        if lc in ['open','high','low','close','volume','amount']: continue
        extra.append(c)
    # Put agent cols first; cap wide raw features to avoid accidental overfit and giant matrices.
    cols=list(dict.fromkeys(agent_cols + extra))
    forbidden_removed=[]
    for c in df.columns:
        if df[c].dtype.kind in 'ifb' and any(k in c.lower() for k in FORBIDDEN_FEATURE_KEYWORDS):
            forbidden_removed.append(c)
    pd.DataFrame({'feature':cols}).to_csv(Path(out_dir)/'V20_P30_feature_columns_used.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame({'removed_forbidden_numeric_column':forbidden_removed}).to_csv(Path(out_dir)/'V20_P30_forbidden_columns_removed.csv', index=False, encoding='utf-8-sig')
    logger.log(f'P30 feature columns | used={len(cols)} removed_forbidden={len(forbidden_removed)}')
    return cols


def import_sklearn_models(random_state=202605):
    models=[]
    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor, LogisticRegression
        from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
        from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
        from sklearn.neural_network import MLPRegressor, MLPClassifier
        from sklearn.svm import LinearSVR

        def reg(name, est):
            return {'name':name, 'kind':'reg', 'est':make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), est)}
        def clf(name, est):
            return {'name':name, 'kind':'clf', 'est':make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), est)}
        def tree_reg(name, est):
            return {'name':name, 'kind':'reg', 'est':make_pipeline(SimpleImputer(strategy='median'), est)}
        def tree_clf(name, est):
            return {'name':name, 'kind':'clf', 'est':make_pipeline(SimpleImputer(strategy='median'), est)}

        models += [
            reg('ridge_ret', Ridge(alpha=1.0, random_state=random_state) if 'random_state' in Ridge().get_params() else Ridge(alpha=1.0)),
            reg('ridge_zret', Ridge(alpha=3.0)),
            reg('elastic_ret', ElasticNet(alpha=0.001, l1_ratio=0.15, max_iter=5000, random_state=random_state)),
            reg('huber_ret', HuberRegressor(max_iter=500)),
            reg('linear_svr_zret', LinearSVR(C=0.5, max_iter=5000, random_state=random_state)),
            tree_reg('rf_ret', RandomForestRegressor(n_estimators=180, max_depth=5, min_samples_leaf=12, n_jobs=-1, random_state=random_state)),
            tree_reg('extratrees_ret', ExtraTreesRegressor(n_estimators=240, max_depth=6, min_samples_leaf=10, n_jobs=-1, random_state=random_state)),
            tree_reg('gbr_ret', GradientBoostingRegressor(n_estimators=160, max_depth=2, learning_rate=0.035, subsample=0.75, random_state=random_state)),
            tree_reg('histgbr_ret', HistGradientBoostingRegressor(max_iter=180, max_leaf_nodes=15, learning_rate=0.035, l2_regularization=0.03, random_state=random_state)),
            reg('mlp_ret', MLPRegressor(hidden_layer_sizes=(48,16), alpha=0.002, learning_rate_init=0.001, max_iter=260, early_stopping=True, random_state=random_state)),
            clf('logit_oracle', LogisticRegression(C=0.65, max_iter=1000, class_weight='balanced', random_state=random_state)),
            clf('logit_hit20', LogisticRegression(C=0.65, max_iter=1000, class_weight='balanced', random_state=random_state)),
            tree_clf('rf_oracle', RandomForestClassifier(n_estimators=180, max_depth=5, min_samples_leaf=12, n_jobs=-1, class_weight='balanced_subsample', random_state=random_state)),
            tree_clf('extratrees_oracle', ExtraTreesClassifier(n_estimators=240, max_depth=6, min_samples_leaf=10, n_jobs=-1, class_weight='balanced', random_state=random_state)),
            tree_clf('gbr_oracle', GradientBoostingClassifier(n_estimators=160, max_depth=2, learning_rate=0.035, subsample=0.75, random_state=random_state)),
            tree_clf('histgb_oracle', HistGradientBoostingClassifier(max_iter=180, max_leaf_nodes=15, learning_rate=0.035, l2_regularization=0.03, random_state=random_state)),
            clf('mlp_oracle', MLPClassifier(hidden_layer_sizes=(48,16), alpha=0.002, learning_rate_init=0.001, max_iter=260, early_stopping=True, random_state=random_state)),
        ]
    except Exception as e:
        print('[WARN] sklearn model import failed:', repr(e), flush=True)

    # Optional LightGBM, if user environment has it.
    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.impute import SimpleImputer
        from lightgbm import LGBMRegressor, LGBMClassifier
        models.append({'name':'lgbm_ret', 'kind':'reg', 'est':make_pipeline(SimpleImputer(strategy='median'), LGBMRegressor(n_estimators=220, max_depth=3, num_leaves=15, learning_rate=0.025, subsample=0.75, colsample_bytree=0.75, reg_lambda=2.0, random_state=random_state, n_jobs=-1, verbosity=-1))})
        models.append({'name':'lgbm_oracle', 'kind':'clf', 'est':make_pipeline(SimpleImputer(strategy='median'), LGBMClassifier(n_estimators=220, max_depth=3, num_leaves=15, learning_rate=0.025, subsample=0.75, colsample_bytree=0.75, reg_lambda=2.0, random_state=random_state, n_jobs=-1, verbosity=-1))})
    except Exception:
        pass
    return models


def fixed_rule_scores(df, cfg):
    d=df.copy()
    variants=cfg.get('rule_weight_variants', {})
    if not variants:
        variants={
            'balanced': {'p30_agent_trend_continue':0.23,'p30_agent_attack_follow':0.22,'p30_agent_market_emotion':0.16,'p30_agent_consensus_support':0.16,'p30_agent_room_quality':0.10,'p30_agent_risk_exhaust':-0.15,'p30_agent_reversal_risk':-0.08,'p30_agent_crowding_risk':-0.05},
            'attack': {'p30_agent_attack_follow':0.32,'p30_agent_consensus_support':0.22,'p30_agent_trend_continue':0.18,'p30_agent_market_emotion':0.12,'p30_agent_risk_exhaust':-0.10,'p30_agent_reversal_risk':-0.06},
            'defense': {'p30_agent_trend_continue':0.22,'p30_agent_room_quality':0.18,'p30_agent_market_emotion':0.16,'p30_agent_consensus_support':0.14,'p30_agent_risk_exhaust':-0.20,'p30_agent_reversal_risk':-0.18,'p30_agent_crowding_risk':-0.12}
        }
    score_cols=[]
    for name,w in variants.items():
        col='p30_fixed_'+name
        d[col]=0.0
        for k,v in w.items():
            if k in d.columns:
                d[col]+=float(v)*pd.to_numeric(d[k], errors='coerce').fillna(0.0)
        score_cols.append(col)
    # Broad grid: positive agent family × risk penalty family.
    pos_sets={
        'trend': ['p30_agent_trend_continue','p30_agent_room_quality'],
        'attack': ['p30_agent_attack_follow','p30_agent_consensus_support'],
        'emotion': ['p30_agent_market_emotion','p30_agent_attack_follow'],
        'allpos': ['p30_agent_trend_continue','p30_agent_attack_follow','p30_agent_market_emotion','p30_agent_consensus_support','p30_agent_room_quality']
    }
    risk_sets={
        'norisk': [],
        'risk': ['p30_agent_risk_exhaust'],
        'riskrev': ['p30_agent_risk_exhaust','p30_agent_reversal_risk'],
        'allrisk': ['p30_agent_risk_exhaust','p30_agent_reversal_risk','p30_agent_crowding_risk']
    }
    penalties=cfg.get('grid_risk_penalties', [0.05,0.10,0.15,0.20,0.28])
    for pn,pcols in pos_sets.items():
        for rn,rcols in risk_sets.items():
            for pen in penalties:
                col=f'p30_grid_{pn}_{rn}_pen{str(pen).replace(".","")}'
                d[col]=0.0
                for c in pcols:
                    if c in d.columns: d[col]+=pd.to_numeric(d[c], errors='coerce').fillna(0.0)/len(pcols)
                for c in rcols:
                    if c in d.columns and rcols: d[col]-=float(pen)*pd.to_numeric(d[c], errors='coerce').fillna(0.0)/len(rcols)
                score_cols.append(col)
    return d, score_cols


def fit_predict_learned_scores(df, feature_cols, cfg, logger, random_state=202605, max_models=0):
    d=df.copy()
    score_cols=[]
    model_rows=[]
    models=import_sklearn_models(random_state=random_state)
    if max_models and max_models>0:
        models=models[:max_models]
    logger.log(f'P30 learned model candidates | n={len(models)}')
    Xall=d[feature_cols].replace([np.inf,-np.inf],np.nan)
    for sp, gidx in d.groupby('split_name').groups.items():
        idx=np.array(list(gidx))
        sub=d.loc[idx]
        train_mask=sub['split_role'].isin(['train','valid']).to_numpy()
        test_mask=(sub['split_role']=='test').to_numpy()
        if train_mask.sum()<50 or test_mask.sum()==0:
            continue
        train_idx=idx[train_mask]; test_idx=idx[test_mask]
        Xtr=Xall.loc[train_idx]; Xte=Xall.loc[test_idx]
        for spec in models:
            name=spec['name']
            kind=spec['kind']
            est=spec['est']
            # Different targets by name.
            if 'zret' in name or 'svr' in name:
                y=d.loc[train_idx,'p30_y_ret_z'].astype(float)
                target='ret_z'
            elif 'hit20' in name:
                y=d.loc[train_idx,'hit20'].astype(int)
                target='hit20'
            elif kind=='clf':
                y=d.loc[train_idx,'p30_y_oracle_top1'].astype(int)
                target='oracle_top1'
            else:
                y=d.loc[train_idx,'future_avg_daily_ret'].astype(float)
                target='ret'
            # Skip degenerate classifier.
            if kind=='clf' and y.nunique()<2:
                continue
            try:
                est.fit(Xtr, y)
                if kind=='clf' and hasattr(est, 'predict_proba'):
                    pred=est.predict_proba(Xte)[:,1]
                else:
                    pred=est.predict(Xte)
                col=f'p30_model_{name}'
                if col not in d.columns:
                    d[col]=np.nan
                d.loc[test_idx,col]=pred
                score_cols.append(col)
                model_rows.append({'split_name':sp,'model':name,'target':target,'train_rows':len(train_idx),'test_rows':len(test_idx),'status':'ok'})
            except Exception as e:
                model_rows.append({'split_name':sp,'model':name,'target':target,'train_rows':len(train_idx),'test_rows':len(test_idx),'status':'error','error':repr(e)[:300]})
        cleanup()
    score_cols=sorted(set(score_cols))
    # Fill non-test NaNs with 0; selection only uses test rows but this avoids CSV issues.
    for c in score_cols:
        d[c]=pd.to_numeric(d[c], errors='coerce').fillna(0.0)
    return d, score_cols, pd.DataFrame(model_rows)


def select_daily_with_policy(test_df, score_col, policy_name, risk_thr=0.86, max_rank=1, fallback='cash'):
    rows=[]
    gcols=['split_name','fold_id','trade_date']
    for key,g in test_df.sort_values(score_col, ascending=False).groupby(gcols, sort=False):
        gg=g.sort_values(score_col, ascending=False).reset_index(drop=True)
        pick=None
        if policy_name=='top1':
            pick=gg.iloc[0].copy()
        elif policy_name.startswith('risk_veto'):
            top=gg.head(max_rank)
            ok=top[(top['p30_agent_risk_exhaust_pct']<=risk_thr) & (top['p30_agent_reversal_risk_pct']<=min(0.92, risk_thr+0.06))]
            if len(ok)>0: pick=ok.iloc[0].copy()
        elif policy_name.startswith('emotion_guard'):
            top=gg.head(max_rank)
            ok=top[(top['p30_agent_market_emotion']>=0.42) & (top['p30_agent_risk_exhaust_pct']<=risk_thr)]
            if len(ok)>0: pick=ok.iloc[0].copy()
        elif policy_name.startswith('vote_guard'):
            top=gg.head(max_rank)
            ok=top[(top['p30_agent_vote_count']>=3) & (top['p30_agent_risk_mean']<=risk_thr)]
            if len(ok)>0: pick=ok.iloc[0].copy()
        elif policy_name.startswith('disagreement_guard'):
            top=gg.head(max_rank)
            # Avoid extreme disagreement when risk is high, but allow disagreement if positive agents dominate.
            ok=top[((top['p30_agent_disagreement']<=top['p30_agent_disagreement'].median()+1e-9) | (top['p30_agent_positive_mean']>top['p30_agent_risk_mean'])) & (top['p30_agent_risk_exhaust_pct']<=risk_thr)]
            if len(ok)>0: pick=ok.iloc[0].copy()
        if pick is None:
            if fallback=='cash':
                # Keep day count, simulate no trade.
                base=gg.iloc[0].copy()
                base['symbol']='CASH'
                base['future_ret_h']=0.0
                base['future_avg_daily_ret']=0.0
                base['hit16']=0; base['hit20']=0; base['big_loss']=0; base['very_big_loss']=0
                pick=base
            else:
                pick=gg.iloc[0].copy()
        pick['p30_selection_policy']=policy_name
        pick['p30_score_col']=score_col
        pick['p30_selected_score']=pick.get(score_col,0.0)
        rows.append(pick)
    return pd.DataFrame(rows)


def evaluate_score_columns(df, score_cols, cfg, logger):
    test=df[df['split_role']=='test'].copy()
    policies=cfg.get('selection_policies', [
        {'name':'top1','max_rank':1,'risk_thr':1.0,'fallback':'top1'},
        {'name':'risk_veto_top3_cash','max_rank':3,'risk_thr':0.86,'fallback':'cash'},
        {'name':'risk_veto_top5_cash','max_rank':5,'risk_thr':0.86,'fallback':'cash'},
        {'name':'emotion_guard_top3_cash','max_rank':3,'risk_thr':0.88,'fallback':'cash'},
        {'name':'vote_guard_top5_cash','max_rank':5,'risk_thr':0.88,'fallback':'cash'},
        {'name':'disagreement_guard_top5_cash','max_rank':5,'risk_thr':0.88,'fallback':'cash'},
    ])
    selected=[]
    total=len(score_cols)*len(policies)
    k=0
    for sc in score_cols:
        if sc not in test.columns: continue
        for pol in policies:
            k+=1
            if k % 50 == 0:
                logger.log(f'P30 evaluating selections | {k}/{total}')
            name=pol['name']
            sel=select_daily_with_policy(test, sc, name, risk_thr=float(pol.get('risk_thr',0.86)), max_rank=int(pol.get('max_rank',1)), fallback=pol.get('fallback','cash'))
            if len(sel)==0: continue
            sel['strategy']=f'p30_{sc}__{name}'
            selected.append(sel)
    return pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()


def add_oracle_gap_metrics(selected, pool):
    if selected.empty: return selected
    g=['split_name','fold_id','trade_date']
    oracle=(pool[pool['split_role']=='test']
            .sort_values(g+['future_avg_daily_ret'], ascending=[True,True,True,False])
            .groupby(g,as_index=False).head(1)[g+['symbol','future_ret_h','future_avg_daily_ret']]
            .rename(columns={'symbol':'p30_pool_oracle_symbol','future_ret_h':'p30_pool_oracle_ret_h','future_avg_daily_ret':'p30_pool_oracle_avg_daily_ret'}))
    out=selected.merge(oracle,on=g,how='left')
    out['p30_selected_is_pool_oracle']=(out['symbol'].astype(str)==out['p30_pool_oracle_symbol'].astype(str)).astype(int)
    out['p30_oracle_gap_daily_ret']=out['p30_pool_oracle_avg_daily_ret']-out['future_avg_daily_ret']
    return out


def summarize_h2(selected, hold_days):
    fold_h2, h2_summ, trades=nonoverlap_h2(selected, strategy_col='strategy', hold_days=hold_days)
    if trades.empty:
        return fold_h2, h2_summ, trades
    rows=[]
    per_year=252.0/float(hold_days)
    for name,g in trades.groupby('strategy'):
        r=g['trade_ret_h'].astype(float)
        mean=float(r.mean()) if len(r) else 0.0
        std=float(r.std(ddof=1)) if len(r)>1 else 0.0
        sharpe=(mean/std*math.sqrt(per_year)) if std>1e-12 else np.nan
        simple=mean*per_year
        compound=(1+mean)**per_year-1 if mean>-1 else -1.0
        rows.append({'strategy':name,'n_trades_total':len(r),'mean_h_ret':mean,'std_h_ret':std,'h2_sharpe_est':sharpe,
                     'simple_annual_est':simple,'compound_annual_est':compound})
    ann=pd.DataFrame(rows)
    h2_summ=h2_summ.merge(ann,on='strategy',how='left')
    return fold_h2, h2_summ, trades



# =========================
# V20_P30_1 additions: exact P11 config isolation + ablation + champion review
# =========================
P11_CONFIG_KEYS = ['source_label','shrink_rule','shrink_top_k','stage2_method','stage2_top_n']


def _safe_str_id(x):
    import re
    x=str(x)
    x=re.sub(r'[^0-9A-Za-z_\-\.]+','_',x)
    return x[:160]


def _config_id_from_row(row):
    parts=[]
    for k in P11_CONFIG_KEYS:
        if k in row.index:
            v=row[k]
            if pd.isna(v): v='NA'
            if k in ['shrink_top_k','stage2_top_n']:
                try: v=str(int(float(v)))
                except Exception: v=str(v)
            parts.append(f'{k}={v}')
    return _safe_str_id('|'.join(parts)) if parts else 'reconstructed_seed_local'


def normalize_config_cols_for_p30_1(df):
    d=normalize_pool(df, hold_days=2)
    for c in ['source_label','shrink_rule','stage2_method']:
        if c in d.columns:
            d[c]=d[c].astype(str).str.strip()
    for c in ['shrink_top_k','stage2_top_n']:
        if c in d.columns:
            d[c]=pd.to_numeric(d[c], errors='coerce')
    return d


def available_exact_p11_configs(df, cfg, out_dir, logger, exact_stage2_top_n=15, config_limit=0):
    d=normalize_config_cols_for_p30_1(df)
    keys=[c for c in P11_CONFIG_KEYS if c in d.columns]
    out_dir=Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if keys:
        av=(d.groupby(keys, dropna=False)
              .agg(rows=('symbol','size'), dates=('trade_date','nunique'), symbols=('symbol','nunique'))
              .reset_index())
        if 'stage2_top_n' in av.columns and exact_stage2_top_n:
            av['is_exact_top15_config']=(pd.to_numeric(av['stage2_top_n'], errors='coerce')==int(exact_stage2_top_n))
        else:
            av['is_exact_top15_config']=False
        sort_cols=['is_exact_top15_config','dates','rows']
        av=av.sort_values(sort_cols, ascending=[False,False,False]).reset_index(drop=True)
        av['p11_config_id']=av.apply(_config_id_from_row, axis=1)
        av.to_csv(out_dir/'V20_P30_1_available_exact_p11_configs.csv', index=False, encoding='utf-8-sig')
        # default: only exact stage2_top_n=15 configs. If no stage2_top_n available, use all keys as exact.
        if 'stage2_top_n' in av.columns and exact_stage2_top_n:
            sel=av[pd.to_numeric(av['stage2_top_n'], errors='coerce')==int(exact_stage2_top_n)].copy()
        else:
            sel=av.copy()
        if sel.empty:
            logger.log(f'P30_1 WARNING no exact stage2_top_n={exact_stage2_top_n}; using all available configs without full-pool fallback')
            sel=av.copy()
        lim=int(config_limit or cfg.get('config_limit',0) or 0)
        if lim>0:
            sel=sel.head(lim).copy()
        sel.to_csv(out_dir/'V20_P30_1_selected_exact_p11_configs.csv', index=False, encoding='utf-8-sig')
        logger.log(f'P30_1 exact P11 configs selected | n={len(sel)} | exact_stage2_top_n={exact_stage2_top_n} | total_available={len(av)}')
        return d, sel, keys
    # no exact config keys: likely uploaded summary-only/seed-local file. Reconstruct baseline.
    logger.log('P30_1 WARNING row-level P11 config columns not found; will reconstruct config baseline from seed-local rows if possible')
    pd.DataFrame({'notice':['no P11 config keys found in row-level pool; reconstructed baseline will be used']}).to_csv(out_dir/'V20_P30_1_selected_exact_p11_configs.csv', index=False, encoding='utf-8-sig')
    return d, pd.DataFrame(), []


def build_exact_config_top15_pools(raw, cfg, out_dir, logger, hold_days=2, exact_stage2_top_n=15, config_limit=0):
    d, configs, keys = available_exact_p11_configs(raw, cfg, out_dir, logger, exact_stage2_top_n=exact_stage2_top_n, config_limit=config_limit)
    pool_top_n=int(cfg.get('pool_top_n',15))
    if configs.empty:
        return reconstruct_seed_local_top15_pools(d, cfg, out_dir, logger, pool_top_n=pool_top_n)
    frames=[]
    score_rows=[]
    for _, spec in configs.iterrows():
        m=pd.Series(True,index=d.index)
        for k in keys:
            if k in ['shrink_top_k','stage2_top_n']:
                m &= (pd.to_numeric(d[k], errors='coerce') == pd.to_numeric(pd.Series([spec[k]]), errors='coerce').iloc[0])
            else:
                m &= (d[k].astype(str).str.strip() == str(spec[k]).strip())
        sub=d.loc[m].copy()
        if sub.empty: continue
        cfg_id=spec['p11_config_id']
        cfg_name=cfg_id
        sc=choose_score_col(sub, cfg, out_dir, logger)
        sub['_p30_pool_score']=pd.to_numeric(sub[sc], errors='coerce').fillna(0.0)
        gkeys=['fold_id','trade_date']
        sub=sub.sort_values(gkeys+['_p30_pool_score'], ascending=[True,True,False])
        sub=sub.drop_duplicates(['fold_id','trade_date','symbol'], keep='first')
        top=sub.groupby(gkeys, as_index=False).head(pool_top_n).copy()
        top['p11_config_id']=cfg_id
        top['p11_config_name']=cfg_name
        top['p30_pool_name']=f'{cfg_id}__top{pool_top_n}'
        top['p30_pool_top_n']=pool_top_n
        top['p12_config_name']=cfg_id
        frames.append(top)
        score_rows.append({'p11_config_id':cfg_id,'score_col':sc,'rows_raw':len(sub),'rows_topn':len(top),'dates':top.trade_date.nunique(),'avg_pool_n':top.groupby(gkeys).symbol.nunique().mean()})
    if not frames:
        raise RuntimeError('P30_1 no exact config pool was built; check V20_P30_1_available_exact_p11_configs.csv')
    topn=pd.concat(frames, ignore_index=True)
    pd.DataFrame(score_rows).to_csv(Path(out_dir)/'V20_P30_1_config_pool_score_columns.csv', index=False, encoding='utf-8-sig')
    # config-level pool oracle audit before features
    if 'future_ret_h' in topn.columns and 'future_avg_daily_ret' in topn.columns:
        audits=[]
        for cid,g in topn.groupby('p11_config_id'):
            a=make_pool_oracle_audit(g, cid)
            a['p11_config_id']=cid
            audits.append(a)
        pd.concat(audits, ignore_index=True).to_csv(Path(out_dir)/'V20_P30_1_pool_oracle_retention_audit_prelabel_by_config.csv', index=False, encoding='utf-8-sig')
    logger.log(f'P30_1 exact config top{pool_top_n} pools built | configs={len(frames)} rows={len(topn):,} dates={topn.trade_date.nunique()} avg_pool_n={topn.groupby(["p11_config_id","fold_id","trade_date"]).symbol.nunique().mean():.2f}')
    return topn.reset_index(drop=True)


def reconstruct_seed_local_top15_pools(d, cfg, out_dir, logger, pool_top_n=15):
    # Fallback for uploaded P11 result packages that omit V20_P11_TRUE_stage2_pool_sample.csv.
    cols={c.lower():c for c in d.columns}
    need={'seed','symbol','fold_id'}
    if 'seed' not in cols or 'seed_rank' not in cols:
        raise RuntimeError('P30_1 cannot build exact P11 configs because stage2 row-level config columns are missing, and seed/seed_rank fallback is unavailable. Use local V20_P11_TRUE_stage2_pool_sample.csv.')
    Path(out_dir,'V20_P30_1_RECONSTRUCTED_FROM_SEED_LOCAL_NOTICE.txt').write_text(
        'WARNING: V20_P11_TRUE_stage2_pool_sample.csv was not found. This run reconstructs baseline top15 pools from V20_P11_TRUE_seed_local_rows_basic.csv using seed_rank votes. It is not exact P11 stage2 config output. Use local row-level stage2 sample for final audit.\n',
        encoding='utf-8')
    gkeys=['fold_id','trade_date','symbol']
    dd=d.copy()
    dd['seed_rank']=pd.to_numeric(dd['seed_rank'], errors='coerce')
    agg=(dd.groupby(gkeys, as_index=False)
           .agg(retained_votes=('seed','nunique'), mean_seed_rank=('seed_rank','mean'), rank_min=('seed_rank','min'), rank_std=('seed_rank','std'),
                top10_votes=('seed_rank',lambda x:(x<=10).sum()), top5_votes=('seed_rank',lambda x:(x<=5).sum()), top3_votes=('seed_rank',lambda x:(x<=3).sum()), top1_votes=('seed_rank',lambda x:(x<=1).sum()),
                future_ret_h=('future_ret_h','first') if 'future_ret_h' in dd.columns else ('seed_rank','size'),
                future_avg_daily_ret=('future_avg_daily_ret','first') if 'future_avg_daily_ret' in dd.columns else ('seed_rank','size')))
    agg['cross_consensus_score']=agg['top1_votes']*5+agg['top3_votes']*3+agg['top5_votes']*2+agg['top10_votes']-0.03*agg['mean_seed_rank']
    agg['p11_config_id']='RECON_seedrank_votes_top15'
    agg['p11_config_name']=agg['p11_config_id']
    agg['source_label']='RECON'; agg['shrink_rule']='RECON_seedrank_votes'; agg['shrink_top_k']=15; agg['stage2_method']='RECON_seedrank_votes'; agg['stage2_top_n']=15
    agg['_p30_pool_score']=agg['cross_consensus_score']
    top=agg.sort_values(['fold_id','trade_date','_p30_pool_score'], ascending=[True,True,False]).groupby(['fold_id','trade_date'], as_index=False).head(pool_top_n).copy()
    top['p30_pool_name']='RECON_seedrank_votes_top15'
    top['p30_pool_top_n']=pool_top_n
    top['p12_config_name']=top['p11_config_id']
    pd.DataFrame([{'p11_config_id':'RECON_seedrank_votes_top15','score_col':'cross_consensus_score','rows_topn':len(top),'dates':top.trade_date.nunique()}]).to_csv(Path(out_dir)/'V20_P30_1_config_pool_score_columns.csv',index=False,encoding='utf-8-sig')
    logger.log(f'P30_1 reconstructed seed-local top{pool_top_n} pool built | rows={len(top):,} dates={top.trade_date.nunique()}')
    return top.reset_index(drop=True)


def make_pool_oracle_audit_by_config(pool, out_dir, label='postlabel'):
    rows=[]
    if 'p11_config_id' not in pool.columns:
        pool=pool.copy(); pool['p11_config_id']='single_config'
    for cid,g in pool.groupby('p11_config_id'):
        a=make_pool_oracle_audit(g, cid)
        a['p11_config_id']=cid
        rows.append(a)
    out=pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    out.to_csv(Path(out_dir)/f'V20_P30_1_pool_oracle_retention_audit_{label}_by_config.csv', index=False, encoding='utf-8-sig')
    return out


def get_ablation_feature_sets(pool, cfg, out_dir, logger, requested='all'):
    base=safe_feature_columns(pool, out_dir, logger)
    def ok_numeric(c):
        return c in pool.columns and pool[c].dtype.kind in 'ifb' and not any(k in c.lower() for k in FORBIDDEN_FEATURE_KEYWORDS)
    agent=[c for c in base if c.startswith('p30_agent_') or c.startswith('p30_rule_')]
    consensus=[]
    for c in base:
        lc=c.lower()
        if any(k in lc for k in ['vote','consensus','retained','seed','zscore','score','rankpct','rank_pct','stage2','shrink','pool']):
            if not c.startswith('p30_agent_') and not c.startswith('p30_rule_') and ok_numeric(c):
                consensus.append(c)
    # K线/市场：排除 agent/consensus/pool meta，保留 T-1 DuckDB 衍生特征和 market_*。
    kline=[]
    for c in base:
        lc=c.lower()
        if c in agent or c in consensus: continue
        if any(k in lc for k in ['ret_','ma','pos_','dist_','volatility','drawdown','slope','shadow','close_pos','open_gap','oc_ret','amp','amount','volume','limitup','near_limitup','up_days','accel','market_','room','high_level']):
            if ok_numeric(c): kline.append(c)
    sets={
        'kline': list(dict.fromkeys(kline)),
        'agent': list(dict.fromkeys(agent)),
        'consensus': list(dict.fromkeys(consensus)),
        'agent_kline': list(dict.fromkeys(agent+kline)),
        'agent_consensus': list(dict.fromkeys(agent+consensus)),
        'full': list(dict.fromkeys(base)),
    }
    if requested and requested!='all':
        keep=[x.strip() for x in requested.split(',') if x.strip()]
    else:
        keep=cfg.get('ablation_sets', list(sets.keys()))
    rows=[]
    final={}
    for name in keep:
        cols=sets.get(name, [])
        if not cols:
            logger.log(f'P30_1 ablation skip empty feature set | {name}')
            continue
        final[name]=cols
        for c in cols:
            rows.append({'ablation':name,'feature':c})
    pd.DataFrame(rows).to_csv(Path(out_dir)/'V20_P30_1_ablation_feature_columns.csv', index=False, encoding='utf-8-sig')
    logger.log('P30_1 ablation feature sets | ' + ', '.join([f'{k}:{len(v)}' for k,v in final.items()]))
    return final


def import_selected_models_for_p30_1(cfg, random_state=202605, max_models=0):
    models=import_sklearn_models(random_state=random_state)
    names=cfg.get('core_model_names', [])
    if names:
        wanted=set(names)
        models=[m for m in models if m['name'] in wanted]
    if max_models and max_models>0:
        models=models[:max_models]
    return models


def fit_predict_scores_by_config_ablation(df, feature_sets, cfg, logger, random_state=202605, max_models=0):
    d=df.copy()
    score_cols=[]
    diag=[]
    imp_rows=[]
    models=import_selected_models_for_p30_1(cfg, random_state=random_state, max_models=max_models)
    logger.log(f'P30_1 learned model candidates after filter | n={len(models)} | names={[m["name"] for m in models]}')
    group_col='p11_config_id'
    fi_models=set(cfg.get('feature_importance_models',['histgbr_ret','rf_ret']))
    fi_max=int(cfg.get('feature_importance_max_rows',800))
    for abl, fcols in feature_sets.items():
        Xall=d[fcols].replace([np.inf,-np.inf],np.nan)
        for cid, cidx in d.groupby(group_col).groups.items():
            cidx=np.array(list(cidx))
            for sp, sidx in d.loc[cidx].groupby('split_name').groups.items():
                idx=np.array(list(sidx))
                sub=d.loc[idx]
                train_mask=sub['split_role'].isin(['train','valid']).to_numpy()
                test_mask=(sub['split_role']=='test').to_numpy()
                if train_mask.sum()<40 or test_mask.sum()==0:
                    continue
                train_idx=idx[train_mask]; test_idx=idx[test_mask]
                Xtr=Xall.loc[train_idx]; Xte=Xall.loc[test_idx]
                for spec in models:
                    name=spec['name']; kind=spec['kind']; est=spec['est']
                    if 'zret' in name or 'svr' in name:
                        y=d.loc[train_idx,'p30_y_ret_z'].astype(float); target='ret_z'
                    elif 'hit20' in name:
                        y=d.loc[train_idx,'hit20'].astype(int); target='hit20'
                    elif kind=='clf':
                        y=d.loc[train_idx,'p30_y_oracle_top1'].astype(int); target='oracle_top1'
                    else:
                        y=d.loc[train_idx,'future_avg_daily_ret'].astype(float); target='ret'
                    if kind=='clf' and y.nunique()<2:
                        diag.append({'p11_config_id':cid,'ablation':abl,'split_name':sp,'model':name,'target':target,'train_rows':len(train_idx),'test_rows':len(test_idx),'status':'skip_degenerate'})
                        continue
                    col=f'p30_abl_{abl}__model_{name}'
                    try:
                        est.fit(Xtr, y)
                        if kind=='clf' and hasattr(est, 'predict_proba'):
                            pred=est.predict_proba(Xte)[:,1]
                        else:
                            pred=est.predict(Xte)
                        if col not in d.columns: d[col]=np.nan
                        d.loc[test_idx, col]=pred
                        score_cols.append(col)
                        diag.append({'p11_config_id':cid,'ablation':abl,'split_name':sp,'model':name,'target':target,'train_rows':len(train_idx),'test_rows':len(test_idx),'feature_count':len(fcols),'status':'ok'})
                        # Feature importance review for HistGBR/RF champion candidates.
                        if name in fi_models:
                            try:
                                # RF/ExtraTrees etc inside pipeline: last step may have feature_importances_.
                                last=est.steps[-1][1] if hasattr(est,'steps') else est
                                if hasattr(last,'feature_importances_'):
                                    vals=np.asarray(last.feature_importances_, dtype=float)
                                    top_idx=np.argsort(vals)[::-1][:80]
                                    for j in top_idx:
                                        imp_rows.append({'p11_config_id':cid,'ablation':abl,'split_name':sp,'model':name,'importance_type':'native','feature':fcols[j],'importance':float(vals[j])})
                                elif name.startswith('histgbr') and fi_max>0:
                                    from sklearn.inspection import permutation_importance
                                    sample_idx=np.arange(len(Xte))
                                    if len(sample_idx)>fi_max:
                                        rng=np.random.default_rng(random_state)
                                        sample_idx=rng.choice(sample_idx, size=fi_max, replace=False)
                                    Xs=Xte.iloc[sample_idx]
                                    ys=d.loc[test_idx,'future_avg_daily_ret'].astype(float).iloc[sample_idx]
                                    pi=permutation_importance(est, Xs, ys, n_repeats=2, random_state=random_state, scoring='neg_mean_squared_error')
                                    vals=np.asarray(pi.importances_mean, dtype=float)
                                    top_idx=np.argsort(vals)[::-1][:60]
                                    for j in top_idx:
                                        imp_rows.append({'p11_config_id':cid,'ablation':abl,'split_name':sp,'model':name,'importance_type':'permutation_neg_mse','feature':fcols[j],'importance':float(vals[j])})
                            except Exception as ee:
                                diag.append({'p11_config_id':cid,'ablation':abl,'split_name':sp,'model':name,'target':target,'train_rows':len(train_idx),'test_rows':len(test_idx),'feature_count':len(fcols),'status':'feature_importance_error','error':repr(ee)[:300]})
                    except Exception as e:
                        diag.append({'p11_config_id':cid,'ablation':abl,'split_name':sp,'model':name,'target':target,'train_rows':len(train_idx),'test_rows':len(test_idx),'feature_count':len(fcols),'status':'error','error':repr(e)[:300]})
                cleanup()
    score_cols=sorted(set(score_cols))
    for c in score_cols:
        d[c]=pd.to_numeric(d[c], errors='coerce').fillna(0.0)
    return d, score_cols, pd.DataFrame(diag), pd.DataFrame(imp_rows)


def select_daily_with_policy_p30_1(test_df, score_col, policy_name, risk_thr=0.86, max_rank=1, fallback='cash'):
    rows=[]
    gcols=['p11_config_id','split_name','fold_id','trade_date']
    for key,g in test_df.sort_values(score_col, ascending=False).groupby(gcols, sort=False):
        gg=g.sort_values(score_col, ascending=False).reset_index(drop=True)
        pick=None
        if policy_name=='top1':
            pick=gg.iloc[0].copy()
        elif policy_name.startswith('risk_veto'):
            top=gg.head(max_rank)
            ok=top[(top['p30_agent_risk_exhaust_pct']<=risk_thr) & (top['p30_agent_reversal_risk_pct']<=min(0.92, risk_thr+0.06))]
            if len(ok)>0: pick=ok.iloc[0].copy()
        elif policy_name.startswith('emotion_guard'):
            top=gg.head(max_rank)
            ok=top[(top['p30_agent_market_emotion']>=0.42) & (top['p30_agent_risk_exhaust_pct']<=risk_thr)]
            if len(ok)>0: pick=ok.iloc[0].copy()
        elif policy_name.startswith('vote_guard'):
            top=gg.head(max_rank)
            ok=top[(top['p30_agent_vote_count']>=3) & (top['p30_agent_risk_mean']<=risk_thr)]
            if len(ok)>0: pick=ok.iloc[0].copy()
        elif policy_name.startswith('disagreement_guard'):
            top=gg.head(max_rank)
            ok=top[((top['p30_agent_disagreement']<=top['p30_agent_disagreement'].median()+1e-9) | (top['p30_agent_positive_mean']>top['p30_agent_risk_mean'])) & (top['p30_agent_risk_exhaust_pct']<=risk_thr)]
            if len(ok)>0: pick=ok.iloc[0].copy()
        if pick is None:
            if fallback=='cash':
                base=gg.iloc[0].copy(); base['symbol']='CASH'; base['future_ret_h']=0.0; base['future_avg_daily_ret']=0.0
                base['hit16']=0; base['hit20']=0; base['big_loss']=0; base['very_big_loss']=0; pick=base
            else:
                pick=gg.iloc[0].copy()
        pick['p30_selection_policy']=policy_name
        pick['p30_score_col']=score_col
        pick['p30_selected_score']=pick.get(score_col,0.0)
        rows.append(pick)
    return pd.DataFrame(rows)


def evaluate_score_columns_p30_1(df, score_cols, cfg, logger):
    test=df[df['split_role']=='test'].copy()
    policies=cfg.get('selection_policies', [{'name':'top1','max_rank':1,'risk_thr':1.0,'fallback':'top1'}])
    selected=[]; total=len(score_cols)*len(policies); k=0
    for sc in score_cols:
        if sc not in test.columns: continue
        for pol in policies:
            k+=1
            if k%50==0: logger.log(f'P30_1 evaluating selections | {k}/{total}')
            sel=select_daily_with_policy_p30_1(test, sc, pol['name'], risk_thr=float(pol.get('risk_thr',0.86)), max_rank=int(pol.get('max_rank',1)), fallback=pol.get('fallback','cash'))
            if len(sel)==0: continue
            sel['strategy']=sel['p11_config_id'].astype(str)+'__p30_'+sc+'__'+pol['name']
            selected.append(sel)
    return pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()


def add_oracle_gap_metrics_p30_1(selected, pool):
    if selected.empty: return selected
    g=['p11_config_id','split_name','fold_id','trade_date']
    oracle=(pool[pool['split_role']=='test']
            .sort_values(g+['future_avg_daily_ret'], ascending=[True,True,True,True,False])
            .groupby(g, as_index=False).head(1)[g+['symbol','future_ret_h','future_avg_daily_ret']]
            .rename(columns={'symbol':'p30_pool_oracle_symbol','future_ret_h':'p30_pool_oracle_ret_h','future_avg_daily_ret':'p30_pool_oracle_avg_daily_ret'}))
    out=selected.merge(oracle,on=g,how='left')
    out['p30_selected_is_pool_oracle']=(out['symbol'].astype(str)==out['p30_pool_oracle_symbol'].astype(str)).astype(int)
    out['p30_oracle_gap_daily_ret']=out['p30_pool_oracle_avg_daily_ret']-out['future_avg_daily_ret']
    return out


def summarize_config_comparison(selected, summ):
    rows=[]
    if selected.empty: return pd.DataFrame()
    for (cid, sc), g in selected.groupby(['p11_config_id','p30_score_col']):
        ret=g['future_avg_daily_ret'].astype(float)
        rows.append({'p11_config_id':cid,'p30_score_col':sc,'days':len(g),'avg_daily_ret':ret.mean(),'hit20':(ret>=0.02).mean(),
                     'big_loss':(g['future_ret_h'].astype(float)<=-0.08).mean(),'very_big_loss':(g['future_ret_h'].astype(float)<=-0.12).mean(),
                     'selected_oracle_rate':float(g.get('p30_selected_is_pool_oracle',pd.Series(index=g.index,dtype=float)).mean()),
                     'positive_fold_count':int((g.groupby('fold_id')['future_avg_daily_ret'].mean()>0).sum()),'fold_count':g['fold_id'].nunique(),
                     'best_policy_count':g['p30_selection_policy'].nunique()})
    return pd.DataFrame(rows).sort_values(['positive_fold_count','avg_daily_ret'], ascending=[False,False])


def save_champion_reviews(selected, summ, fold, h2_summ, importance, out_dir, top_k=30):
    out_dir=Path(out_dir)
    if summ is None or summ.empty: return
    champs=summ.sort_values(['positive_fold_count','avg_daily_ret','selected_oracle_rate'], ascending=[False,False,False]).head(top_k).copy()
    champs.to_csv(out_dir/'V20_P30_1_champion_shortlist_top30.csv', index=False, encoding='utf-8-sig')
    if not fold.empty:
        fold[fold['strategy'].isin(champs['strategy'])].to_csv(out_dir/'V20_P30_1_champion_by_fold_top30.csv', index=False, encoding='utf-8-sig')
    if not h2_summ.empty:
        h2_summ[h2_summ['strategy'].isin(champs['strategy'])].to_csv(out_dir/'V20_P30_1_champion_H2_top30.csv', index=False, encoding='utf-8-sig')
    if importance is not None and not importance.empty:
        # Aggregate importance by model/ablation/config; especially useful for HistGBR/RF champion复核。
        imp=(importance.groupby(['p11_config_id','ablation','model','importance_type','feature'], as_index=False)['importance'].mean()
             .sort_values(['p11_config_id','ablation','model','importance'], ascending=[True,True,True,False]))
        imp.to_csv(out_dir/'V20_P30_1_histgbr_rf_feature_importance_by_split_raw.csv', index=False, encoding='utf-8-sig')
        imp.groupby(['p11_config_id','ablation','model'], group_keys=False).head(80).to_csv(out_dir/'V20_P30_1_histgbr_rf_feature_importance_top80.csv', index=False, encoding='utf-8-sig')

def main():
    args=parse_args()
    out_dir=Path(args.out_dir)
    ensure_dir(out_dir)
    logger=Logger(out_dir)
    logger.log(f'{PKG_NAME} start')
    logger.log(f'args={vars(args)}')

    cfg=load_config(args.config)
    if args.config_limit and args.config_limit>0:
        cfg['config_limit']=int(args.config_limit)
    if args.exact_stage2_top_n:
        cfg['exact_stage2_top_n']=int(args.exact_stage2_top_n)
    save_json({'args':vars(args),'config':cfg}, out_dir/'V20_P30_1_run_config_snapshot.json')

    raw=load_stage2_pool(args.p11_out_dir, logger)
    topn=build_exact_config_top15_pools(
        raw, cfg, out_dir, logger, hold_days=args.hold_days,
        exact_stage2_top_n=int(cfg.get('exact_stage2_top_n', args.exact_stage2_top_n or 15)),
        config_limit=int(cfg.get('config_limit',0) or 0)
    )

    min_date=topn['trade_date'].min()-pd.Timedelta(days=int(cfg.get('history_days',460)))
    max_date=topn['trade_date'].max()+pd.Timedelta(days=int(args.hold_days)+10)
    daily=read_daily_panel(args.duckdb_path, args.daily_table, topn['symbol'].unique().tolist(), min_date, max_date, logger)
    topn=attach_future_labels_from_daily(topn, daily, args.hold_days, logger)
    make_pool_oracle_audit_by_config(topn, out_dir, label='postlabel')

    daily_feat=build_daily_features(daily, logger)
    pool=attach_pretrade_features(topn, daily_feat, logger)
    del daily, daily_feat; cleanup()

    split_mode = 'rolling' if args.mode=='wide' else ('recent' if args.mode=='quick' else args.mode)
    splits=make_splits(cfg, split_mode)
    pd.DataFrame(splits).to_json(out_dir/'V20_P30_1_splits.json', orient='records', force_ascii=False, indent=2)
    pool=assign_splits(pool, splits)
    if pool.empty:
        raise RuntimeError('no pool rows after split assignment')

    pool, consensus_cols=add_agent_scores(pool, cfg, logger)
    pool=add_training_labels(pool)
    pool, fixed_score_cols=fixed_rule_scores(pool, cfg)
    logger.log(f'P30_1 fixed/grid rule scores | n={len(fixed_score_cols)}')

    feature_sets=get_ablation_feature_sets(pool, cfg, out_dir, logger, requested=args.ablation)
    pool, learned_score_cols, model_diag, importance=fit_predict_scores_by_config_ablation(
        pool, feature_sets, cfg, logger, random_state=args.random_state, max_models=args.max_models)
    model_diag.to_csv(out_dir/'V20_P30_1_model_fit_diagnostics.csv', index=False, encoding='utf-8-sig')
    if importance is not None and not importance.empty:
        importance.to_csv(out_dir/'V20_P30_1_feature_importance_raw.csv', index=False, encoding='utf-8-sig')

    # Fixed/grid score columns are common; learned columns are ablation-specific.
    all_score_cols=list(dict.fromkeys(['p30_rule_balanced_score','p30_rule_attack_score','p30_rule_defense_score'] + fixed_score_cols + learned_score_cols))
    pd.DataFrame({'score_col':all_score_cols}).to_csv(out_dir/'V20_P30_1_all_score_columns.csv', index=False, encoding='utf-8-sig')
    logger.log(f'P30_1 total score columns for selection | n={len(all_score_cols)}')

    pool.to_csv(out_dir/'V20_P30_1_exact_config_top15_pool_with_agent_model_scores.csv', index=False, encoding='utf-8-sig')

    selected=evaluate_score_columns_p30_1(pool, all_score_cols, cfg, logger)
    selected=add_oracle_gap_metrics_p30_1(selected, pool)
    selected.to_csv(out_dir/'V20_P30_1_selected_daily_all_strategies.csv', index=False, encoding='utf-8-sig')

    summ=summarize_daily(selected, strategy_col='strategy') if not selected.empty else pd.DataFrame()
    if not summ.empty:
        oracle=summarize_oracle_selected(selected)
        summ=summ.merge(oracle,on='strategy',how='left')
        # Extract config/ablation/model/policy tokens for easier screening.
        summ['p11_config_id']=summ['strategy'].astype(str).str.split('__p30_').str[0]
        summ['p30_score_col']=summ['strategy'].astype(str).str.extract(r'__p30_(.*?)__(?:top1|risk_veto|emotion_guard|vote_guard|disagreement_guard)', expand=False).fillna('')
        summ['p30_ablation']=summ['p30_score_col'].str.extract(r'p30_abl_([^_]+(?:_[^_]+)?)__model_', expand=False).fillna('fixed_or_grid')
    fold=by_fold(selected, strategy_col='strategy') if not selected.empty else pd.DataFrame()
    fold_h2, h2_summ, h2_trades=summarize_h2(selected, args.hold_days) if not selected.empty else (pd.DataFrame(),pd.DataFrame(),pd.DataFrame())

    if not summ.empty:
        summ.to_csv(out_dir/'V20_P30_1_summary_daily.csv', index=False, encoding='utf-8-sig')
        champion=summ.sort_values(['positive_fold_count','avg_daily_ret','selected_oracle_rate'], ascending=[False,False,False]).head(100)
        champion.to_csv(out_dir/'V20_P30_1_champion_shortlist_top100.csv', index=False, encoding='utf-8-sig')
        config_cmp=summarize_config_comparison(selected, summ)
        if not config_cmp.empty:
            config_cmp.to_csv(out_dir/'V20_P30_1_config_strategy_comparison.csv', index=False, encoding='utf-8-sig')
            # best strategy per P11 config
            config_cmp.sort_values(['p11_config_id','positive_fold_count','avg_daily_ret'], ascending=[True,False,False]).groupby('p11_config_id', as_index=False).head(10).to_csv(out_dir/'V20_P30_1_best10_strategy_per_p11_config.csv', index=False, encoding='utf-8-sig')
    if not fold.empty: fold.to_csv(out_dir/'V20_P30_1_by_fold.csv', index=False, encoding='utf-8-sig')
    if not h2_summ.empty: h2_summ.to_csv(out_dir/'V20_P30_1_nonoverlap_H2_summary.csv', index=False, encoding='utf-8-sig')
    if not fold_h2.empty: fold_h2.to_csv(out_dir/'V20_P30_1_nonoverlap_H2_by_fold.csv', index=False, encoding='utf-8-sig')
    if not h2_trades.empty: h2_trades.to_csv(out_dir/'V20_P30_1_nonoverlap_H2_trades.csv', index=False, encoding='utf-8-sig')

    pd.DataFrame({'consensus_col_used':consensus_cols}).to_csv(out_dir/'V20_P30_1_consensus_columns_used_by_agent.csv', index=False, encoding='utf-8-sig')
    save_champion_reviews(selected, summ, fold, h2_summ, importance, out_dir, top_k=30)

    logger.log(f'{PKG_NAME} done | out_dir={out_dir}')
    cleanup()


def summarize_oracle_selected(selected):
    rows=[]
    for name,g in selected.groupby('strategy'):
        rows.append({
            'strategy':name,
            'selected_oracle_rate':float(g['p30_selected_is_pool_oracle'].mean()) if 'p30_selected_is_pool_oracle' in g else np.nan,
            'avg_pool_oracle_daily_ret':float(g['p30_pool_oracle_avg_daily_ret'].mean()) if 'p30_pool_oracle_avg_daily_ret' in g else np.nan,
            'avg_oracle_gap_daily_ret':float(g['p30_oracle_gap_daily_ret'].mean()) if 'p30_oracle_gap_daily_ret' in g else np.nan,
            'cash_days':int((g['symbol'].astype(str)=='CASH').sum()),
            'cash_ratio':float((g['symbol'].astype(str)=='CASH').mean())
        })
    return pd.DataFrame(rows)


if __name__ == '__main__':
    main()
