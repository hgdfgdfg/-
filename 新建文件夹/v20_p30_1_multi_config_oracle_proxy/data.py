import os, zipfile, glob
from pathlib import Path
import pandas as pd
import numpy as np
from .utils import norm_date

def _find_file(p11_out_dir, names):
    p=Path(p11_out_dir)
    for n in names:
        q=p/n
        if q.exists(): return str(q)
    matches=[]
    for n in names:
        matches += list(p.rglob(n))
    if matches: return str(matches[0])
    return None

def _header_columns_csv(fp, nrows=5):
    try:
        return pd.read_csv(fp, nrows=nrows)
    except Exception:
        try:
            return pd.read_csv(fp, nrows=nrows, encoding='utf-8-sig')
        except Exception:
            return None

def _looks_like_stage2_pool(cols):
    lc={str(c).lower() for c in cols}
    has_date=bool(lc & {'trade_date','date','dt','pred_date','signal_date'})
    has_symbol=bool(lc & {'symbol','ts_code','code','stock','ticker'})
    has_fold=bool(lc & {'fold_id','fold','test_fold'})
    return has_date and has_symbol and has_fold

def _bad_pool_filename(name):
    n=name.lower()
    bad=['summary','by_fold','nonoverlap','trades','oracle_summary','available','missed','columns','config','audit','log','readme']
    # 注意：只排除 oracle_summary/audit，不排除普通候选池里用于评估的 future/oracle 标签列。
    return any(b in n for b in bad)

def _score_candidate_file(fp, cols, rows_est=0):
    name=Path(fp).name.lower()
    score=0
    if 'p11' in name: score+=20
    if 'true' in name: score+=15
    if 'stage2' in name: score+=20
    if 'pool' in name: score+=18
    if 'candidate' in name: score+=12
    if 'shrink' in name: score+=8
    if 'top15' in name or 'top_15' in name: score+=20
    if 'top10' in name or 'top_10' in name: score+=8
    if _bad_pool_filename(name): score-=100
    lc={str(c).lower() for c in cols}
    for c in ['future_ret_h','future_avg_daily_ret','ret_h','target_ret_h']:
        if c in lc: score+=8
    for c in ['score','final_score','stage2_score','cross_consensus_score','champion_votes','retained_votes','rank','rank_pct','rankpct']:
        if c in lc: score+=3
    score += min(int(rows_est)//10000, 20)
    return score

def _discover_stage2_pool_file(p11_out_dir, logger):
    p=Path(p11_out_dir)
    exact_names=[
        'V20_P11_TRUE_stage2_pool_sample.csv',
        'V20_P11_TRUE_stage2_pool.csv',
        'V20_P11_stage2_pool.csv',
        'V20_P11_TRUE_TWO_STAGE_SHRINK_stage2_pool.csv',
        'V20_P11_TRUE_TWO_STAGE_SHRINK_pool.csv',
        'V20_P11_TRUE_TWO_STAGE_SHRINK_top15.csv',
        'V20_P11_TRUE_TWO_STAGE_SHRINK_candidates.csv',
        'V20_P11_top15_pool.csv',
        'V20_P11_candidate_pool.csv',
    ]
    fp=_find_file(p11_out_dir, exact_names)
    if fp:
        return fp
    rows=[]
    for fp in p.rglob('*.csv'):
        name=fp.name.lower()
        full=str(fp).lower().replace('\\','/')
        # P30_5 fix3/fix1: do not autodiscover daily live_pool/latest_unlabeled
        # as the historical recent10 P11 pool.  The live pool is loaded later
        # only by --live_p11_pool during live_predict.
        if ('/live_pool/' in full) or ('live_pool' in name) or ('latest_unlabeled' in name):
            continue
        if _bad_pool_filename(fp.name):
            continue
        head=_header_columns_csv(fp, nrows=5)
        if head is None or not _looks_like_stage2_pool(head.columns):
            continue
        try:
            # 只粗略估算行数，避免为了找文件把大 CSV 全读进内存。
            sz=fp.stat().st_size
        except Exception:
            sz=0
        sc=_score_candidate_file(fp, head.columns, rows_est=sz//120)
        rows.append({'file':str(fp),'score':sc,'size_bytes':sz,'columns':'|'.join(map(str,head.columns[:80]))})
    if rows:
        cand=pd.DataFrame(rows).sort_values(['score','size_bytes'], ascending=[False,False])
        try:
            cand.to_csv(p/'V20_P30_autodiscovered_p11_pool_candidates.csv', index=False, encoding='utf-8-sig')
        except Exception:
            pass
        logger.log('P30 autodiscover P11 pool candidates top5=' + str(cand.head(5)[['score','size_bytes','file']].to_dict('records')))
        return cand.iloc[0]['file']
    return None

def load_stage2_pool(p11_out_dir, logger):
    """只读取 P11 TRUE TWO STAGE SHRINK 输出目录，或直接读取 --history_p11_pool 指定的 CSV。

    P25 只作为接口参考，P30 不读取 P25 输出文件。这里会在 p11_out_dir 下自动寻找包含
    trade_date/date + symbol/code + fold_id/fold 的候选池 CSV；优先 P11/TRUE/stage2/pool/top15 文件。
    future_ret_h 如果不存在，后续会用 DuckDB 补 H2 标签；它绝不会作为特征输入。
    """
    src=Path(p11_out_dir)
    if src.is_file():
        fp=str(src)
        logger.log(f'P30 using explicit historical P11 pool csv: {fp}')
    else:
        fp=_discover_stage2_pool_file(p11_out_dir, logger)
    if not fp:
        raise FileNotFoundError(
            'P30 requires a P11 top15/stage2 candidate pool CSV inside p11_out_dir. '
            '请确认 --p11_out_dir 指向包含历史 recent10 stage2/top15 pool 的目录；如果该目录只有 live_pool，请用 --history_p11_pool 显式指定历史池CSV。'
        )
    if 'p25' in str(fp).lower():
        raise RuntimeError(f'P30 禁止读取 P25 输出文件：{fp}. 请把 --p11_out_dir 指向 V20_P11_TRUE_TWO_STAGE_SHRINK_out')
    df=pd.read_csv(fp)
    logger.log(f'loaded P11 stage2/top15 pool | file={fp} | rows={len(df):,} | cols={len(df.columns)}')
    df['_p30_source_file']=str(fp)
    df['_p30_source_order']=np.arange(len(df), dtype=np.int64)
    # aliases
    if 'trade_date' not in df.columns:
        for c in ['date','dt','pred_date','signal_date']:
            if c in df.columns: df['trade_date']=df[c]; break
    if 'symbol' not in df.columns:
        for c in ['ts_code','code','stock','ticker']:
            if c in df.columns: df['symbol']=df[c]; break
    if 'fold_id' not in df.columns:
        if 'fold' in df.columns: df['fold_id']=df['fold']
        elif 'test_fold' in df.columns: df['fold_id']=df['test_fold']
        else: raise ValueError('P11 pool missing fold_id/fold/test_fold')
    if 'trade_date' not in df.columns or 'symbol' not in df.columns:
        raise ValueError('P11 pool missing trade_date/date or symbol/code')
    df['trade_date']=pd.to_datetime(df['trade_date']).dt.normalize()
    df['symbol']=df['symbol'].astype(str)
    # optional labels
    if 'future_ret_h' not in df.columns:
        for c in ['ret_h','future_ret','target_ret_h','h_ret','hold_ret']:
            if c in df.columns: df['future_ret_h']=df[c]; break
    if 'future_ret_h' in df.columns:
        df['future_ret_h']=pd.to_numeric(df['future_ret_h'], errors='coerce')
        if 'future_avg_daily_ret' not in df.columns:
            df['future_avg_daily_ret']=df['future_ret_h'].astype(float)/2.0
    else:
        logger.log('P30 label notice: future_ret_h not found in P11 pool; will compute fallback H2 label from DuckDB close-to-close after daily panel read.')
    return df

def load_config(path):
    import json
    with open(path,'r',encoding='utf-8') as f: return json.load(f)

def _normalize_config_cols(df):
    df=df.copy()
    for c in ['shrink_rule','stage2_method','source_label']:
        if c in df.columns:
            df[c]=df[c].astype(str).str.strip()
    for c in ['shrink_top_k','stage2_top_n']:
        if c in df.columns:
            df[c]=pd.to_numeric(df[c], errors='coerce').astype('Int64')
    return df

def available_stage2_configs(df, out_dir=None):
    keys=[c for c in ['source_label','shrink_rule','shrink_top_k','stage2_method','stage2_top_n'] if c in df.columns]
    if not keys:
        return pd.DataFrame()
    av=(df.groupby(keys, dropna=False)
          .agg(rows=('symbol','size'), dates=('trade_date','nunique'), symbols=('symbol','nunique'))
          .reset_index()
          .sort_values(['dates','rows'], ascending=[False,False]))
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        av.to_csv(Path(out_dir)/'V20_P14_available_p11_configs.csv', index=False)
    return av

def _match_one_config(df, spec):
    m=pd.Series(True,index=df.index)
    for k,v in spec.items():
        if k=='name':
            continue
        if k not in df.columns:
            return pd.Series(False,index=df.index)
        if k in ['shrink_top_k','stage2_top_n']:
            m &= (pd.to_numeric(df[k],errors='coerce') == int(v))
        else:
            m &= (df[k].astype(str).str.strip() == str(v).strip())
    return m

def filter_stage2_configs(df, cfg, logger, out_dir=None):
    df=_normalize_config_cols(df)
    av=available_stage2_configs(df, out_dir=out_dir)
    logger.log(f'available P11 stage2 configs | n={len(av)} | saved=V20_P14_available_p11_configs.csv')
    out=[]; misses=[]
    for spec in cfg.get('selected_stage2_configs',[]):
        m=_match_one_config(df, spec)
        sub=df.loc[m].copy()
        if len(sub)==0:
            misses.append(spec)
            logger.log(f'CONFIG_MISS no rows: {spec}')
            continue
        sub['p12_config_name']=spec.get('name','config')
        out.append(sub)
        logger.log(f'config selected | {spec.get("name")} | rows={len(sub):,} | dates={sub.trade_date.nunique()} | symbols={sub.symbol.nunique()}')
    if not out:
        msg='No selected P11 stage2 config matched. See V20_P14_available_p11_configs.csv. Refusing to fallback to all_stage2_pool.'
        logger.log('ERROR '+msg)
        raise RuntimeError(msg)
    if out_dir is not None and misses:
        pd.DataFrame(misses).to_csv(Path(out_dir)/'V20_P14_missed_p11_configs.csv', index=False)
    res=pd.concat(out,ignore_index=True)
    key=[c for c in ['p12_config_name','fold_id','trade_date','symbol'] if c in res.columns]
    if key:
        before=len(res)
        res=res.drop_duplicates(key, keep='first').reset_index(drop=True)
        if len(res)!=before:
            logger.log(f'dedup selected configs | before={before:,} after={len(res):,}')
    return res

def read_daily_panel(duckdb_path, table, symbols, min_date, max_date, logger):
    import duckdb
    con=duckdb.connect(duckdb_path, read_only=True)
    cols=[r[1] for r in con.execute(f"PRAGMA table_info('{table}')").fetchall()]
    date_col='date' if 'date' in cols else ('trade_date' if 'trade_date' in cols else cols[0])
    sym_col='symbol' if 'symbol' in cols else ('ts_code' if 'ts_code' in cols else 'code')
    needed=[date_col, sym_col]
    for c in ['open','high','low','close','volume','vol','amount']:
        if c in cols: needed.append(c)
    needed=list(dict.fromkeys(needed))
    q=f"SELECT {','.join(needed)} FROM {table} WHERE {date_col} BETWEEN ? AND ?"
    df=con.execute(q, [str(min_date.date()), str(max_date.date())]).df()
    con.close()
    df=df.rename(columns={date_col:'date', sym_col:'symbol'})
    if 'volume' not in df.columns and 'vol' in df.columns: df=df.rename(columns={'vol':'volume'})
    for c in ['open','high','low','close','volume','amount']:
        if c not in df.columns: df[c]=np.nan
    df['date']=pd.to_datetime(df['date']).dt.normalize()
    df['symbol']=df['symbol'].astype(str)
    df=df[df['symbol'].isin(set(symbols))].copy()
    logger.log(f'daily panel read | rows={len(df):,} | symbols={df.symbol.nunique()}/{len(set(symbols))} | date={df.date.min()}..{df.date.max()}')
    return df.sort_values(['symbol','date']).reset_index(drop=True)
