import numpy as np, pandas as pd
from pathlib import Path
from tqdm import tqdm

def build_daily_features(daily, logger):
    outs=[]
    for sym,g in tqdm(daily.groupby('symbol', sort=False), desc='build_daily_features'):
        g=g.sort_values('date').reset_index(drop=True).copy()
        o=g['open'].astype(float); h=g['high'].astype(float); l=g['low'].astype(float); c=g['close'].astype(float)
        amt=g['amount'].astype(float); vol=g['volume'].astype(float)
        prev=c.shift(1)
        den=(h-l).replace(0,np.nan)
        f=pd.DataFrame({'date':g['date'],'symbol':sym})
        f['ret_1']=c/prev-1
        f['open_gap']=o/prev-1
        f['oc_ret']=c/o-1
        f['amp']=(h/l-1).replace([np.inf,-np.inf],np.nan).fillna(0)
        f['close_pos']=((c-l)/den).fillna(0.5).clip(0,1)
        f['upper_shadow']=((h-np.maximum(o,c))/c).replace([np.inf,-np.inf],np.nan).fillna(0)
        f['lower_shadow']=((np.minimum(o,c)-l)/c).replace([np.inf,-np.inf],np.nan).fillna(0)
        f['amount_ratio_1_20']=amt/amt.shift(1).rolling(20,min_periods=5).mean()
        f['volume_ratio_1_20']=vol/vol.shift(1).rolling(20,min_periods=5).mean()
        for w in [3,5,10,20,60,120,180,360]:
            f[f'ret_{w}']=c/c.shift(w)-1
        f['limitup_like']=(f['ret_1']>=0.095).astype(float)
        f['near_limitup_like']=(f['ret_1']>=0.07).astype(float)
        for w in [3,5,10]:
            f[f'limitup_count_{w}']=f['limitup_like'].shift(1).rolling(w,min_periods=1).sum()
            f[f'near_limitup_count_{w}']=f['near_limitup_like'].shift(1).rolling(w,min_periods=1).sum()
            f[f'up_days_{w}']=(f['ret_1']>0).shift(1).rolling(w,min_periods=1).sum()
        for w in [5,20,60,120,180,360]:
            ma=c.shift(1).rolling(w,min_periods=max(3,w//3)).mean()
            f[f'ma{w}_ratio']=c/ma-1
        # P18 长周期位置/风险结构特征：只使用 T-1 及以前窗口，辅助识别高位末端和大亏风险。
        for w in [60,120,180,360]:
            roll_high=c.shift(1).rolling(w,min_periods=max(10,w//4)).max()
            roll_low=c.shift(1).rolling(w,min_periods=max(10,w//4)).min()
            roll_mean=c.shift(1).rolling(w,min_periods=max(10,w//4)).mean()
            roll_std=f['ret_1'].shift(1).rolling(w,min_periods=max(10,w//4)).std()
            f[f'dist_high_{w}']=c/roll_high-1
            f[f'dist_low_{w}']=c/roll_low-1
            f[f'pos_{w}']=(c-roll_low)/(roll_high-roll_low).replace(0,np.nan)
            f[f'volatility_{w}']=roll_std
            f[f'drawdown_from_high_{w}']=c/roll_high-1
            f[f'ma_slope_{w}']=roll_mean/roll_mean.shift(max(5,w//6))-1
        f['accel_20_vs_120']=f['ret_20']-f['ret_120']
        f['accel_60_vs_180']=f['ret_60']-f['ret_180']
        f['high_level_accel_180']=((f['pos_180']>0.80)&(f['accel_20_vs_120']>0.10)).astype(float)
        f['high_level_accel_360']=((f['pos_360']>0.80)&(f['accel_60_vs_180']>0.15)).astype(float)
        outs.append(f)
    res=pd.concat(outs, ignore_index=True)
    num=[c for c in res.columns if c not in ['date','symbol']]
    res[num]=res[num].replace([np.inf,-np.inf],np.nan).fillna(0.0)
    logger.log(f'daily features built | rows={len(res):,} | features={len(num)}')
    return res

def add_market_features(daily_feat):
    agg=daily_feat.groupby('date').agg(
        market_positive_ratio=('ret_1', lambda x: float((x>0).mean())),
        market_ret_median=('ret_1','median'),
        market_limitup_count=('limitup_like','sum'),
        market_near_limitup_count=('near_limitup_like','sum'),
        market_big_up_count=('ret_1', lambda x: int((x>=0.05).sum())),
        market_big_down_count=('ret_1', lambda x: int((x<=-0.05).sum())),
        market_amount_median=('amount_ratio_1_20','median')
    ).reset_index()
    # T-1 可得，整体 shift 1
    agg=agg.sort_values('date')
    cols=[c for c in agg.columns if c!='date']
    agg[cols]=agg[cols].shift(1).fillna(0.0)
    return agg

def make_sequence_cache(candidates, daily_feat, seq_len, out_dir, logger, force=False):
    cache=Path(out_dir)/'_cache'/f'V20_P18_seq_cache_len{seq_len}.npz'
    meta_path=Path(out_dir)/'_cache'/f'V20_P18_seq_meta_len{seq_len}.csv'
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and meta_path.exists() and not force:
        logger.log(f'load seq cache | {cache}')
        meta=pd.read_csv(meta_path); arr=np.load(cache)['x']
        return meta, arr
    feat_cols=[c for c in daily_feat.columns if c not in ['date','symbol']]
    # 索引每个 symbol
    store={sym:g.sort_values('date').reset_index(drop=True) for sym,g in daily_feat.groupby('symbol',sort=False)}
    xs=[]; metas=[]
    cand=candidates[['trade_date','symbol']].drop_duplicates().reset_index(drop=True)
    for i,row in tqdm(cand.iterrows(), total=len(cand), desc='build_sequences'):
        sym=row.symbol; dt=pd.to_datetime(row.trade_date).normalize()
        g=store.get(sym)
        if g is None:
            x=np.zeros((seq_len,len(feat_cols)),dtype=np.float32)
        else:
            sub=g[g['date']<dt].tail(seq_len)
            vals=sub[feat_cols].to_numpy(dtype=np.float32)
            x=np.zeros((seq_len,len(feat_cols)),dtype=np.float32)
            if len(vals)>0: x[-len(vals):]=vals
        xs.append(x); metas.append((dt,sym))
    arr=np.stack(xs).astype(np.float32)
    meta=pd.DataFrame(metas,columns=['trade_date','symbol'])
    np.savez_compressed(cache,x=arr)
    meta.to_csv(meta_path,index=False)
    pd.DataFrame({'feature':feat_cols}).to_csv(Path(out_dir)/'V20_P18_sequence_feature_columns.csv',index=False)
    logger.log(f'seq cache saved | items={len(meta):,} | shape={arr.shape}')
    return meta, arr

def merge_sequences(candidates, seq_meta, seq_arr):
    key=seq_meta.copy(); key['seq_idx']=np.arange(len(key))
    df=candidates.merge(key,on=['trade_date','symbol'],how='left')
    if df['seq_idx'].isna().any():
        missing=int(df['seq_idx'].isna().sum()); raise RuntimeError(f'sequence missing rows={missing}')
    idx=df['seq_idx'].astype(int).to_numpy()
    return df, seq_arr[idx]

def feature_coverage(df, out_dir):
    cols=[c for c in df.columns if df[c].dtype.kind in 'ifb']
    rows=[]
    for c in cols:
        rows.append({'feature':c,'nonnull':int(df[c].notna().sum()),'total':len(df),'coverage':float(df[c].notna().mean())})
    pd.DataFrame(rows).sort_values('coverage').to_csv(Path(out_dir)/'V20_P18_feature_coverage_diag.csv',index=False)
