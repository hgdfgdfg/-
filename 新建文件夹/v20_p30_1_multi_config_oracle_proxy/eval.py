import pandas as pd, numpy as np
from pathlib import Path

def pick_daily_top(df, score_col):
    """Pick top1 per strategy/fold/date.

    Important fix: group by strategy, not only by config/fold/date.
    Otherwise different model predictions are mixed together and most models
    appear to have only a few output days.
    """
    if 'strategy' not in df.columns:
        df=df.copy(); df['strategy']=df['p12_config_name'].astype(str)+'__'+df['model'].astype(str)+'__'+df['split_name'].astype(str)
    d=df.sort_values(['strategy','fold_id','trade_date',score_col], ascending=[True,True,True,False]).copy()
    return d.groupby(['strategy','fold_id','trade_date'],as_index=False).head(1)

def summarize_daily(df, strategy_col='strategy'):
    rows=[]
    for name,g in df.groupby(strategy_col):
        ret=g['future_avg_daily_ret'].astype(float)
        rows.append({
            strategy_col:name,
            'days':len(g),'avg_daily_ret':ret.mean(),'median_daily_ret':ret.median(),
            'hit16':(ret>=0.016).mean(),'hit20':(ret>=0.02).mean(),
            'big_loss':(g['future_ret_h'].astype(float)<=-0.08).mean(),
            'very_big_loss':(g['future_ret_h'].astype(float)<=-0.12).mean(),
            'positive_days':(ret>0).mean(),
            'worst_day':ret.min(),'best_day':ret.max(),
            'positive_fold_count': int((g.groupby('fold_id')['future_avg_daily_ret'].mean()>0).sum()),
            'fold_count': g['fold_id'].nunique(),
            'worst_fold_avg_daily_ret': g.groupby('fold_id')['future_avg_daily_ret'].mean().min()
        })
    return pd.DataFrame(rows).sort_values(['positive_fold_count','avg_daily_ret'],ascending=[False,False])

def by_fold(df, strategy_col='strategy'):
    rows=[]
    for (name,fold),g in df.groupby([strategy_col,'fold_id']):
        ret=g['future_avg_daily_ret'].astype(float)
        rows.append({strategy_col:name,'fold_id':fold,'days':len(g),'avg_daily_ret':ret.mean(),'hit20':(ret>=0.02).mean(),
                     'big_loss':(g['future_ret_h'].astype(float)<=-0.08).mean(),'positive_days':(ret>0).mean()})
    return pd.DataFrame(rows)

def nonoverlap_h2(df, strategy_col='strategy', hold_days=2):
    rows=[]; trades=[]
    for (name,fold),g in df.sort_values('trade_date').groupby([strategy_col,'fold_id']):
        g=g.sort_values('trade_date').reset_index(drop=True)
        cap=1.0; peak=1.0; mdd=0.0; i=0; ntr=0; wins=0; max_loss=0; max_gain=0
        while i < len(g):
            r=float(g.loc[i,'future_ret_h'])
            cap*= (1.0+r); peak=max(peak,cap); mdd=min(mdd,cap/peak-1.0)
            ntr+=1; wins += int(r>0); max_loss=min(max_loss,r); max_gain=max(max_gain,r)
            trades.append({strategy_col:name,'fold_id':fold,'trade_date':g.loc[i,'trade_date'],'symbol':g.loc[i].get('symbol',''), 'trade_ret_h':r,'capital_after':cap})
            i += hold_days
        rows.append({strategy_col:name,'fold_id':fold,'n_trades':ntr,'fold_return':cap-1.0,'win_rate':wins/max(ntr,1),
                     'max_single_loss':max_loss,'max_single_gain':max_gain,'max_drawdown':mdd})
    out=pd.DataFrame(rows)
    summ=out.groupby(strategy_col).agg(fold_count=('fold_id','nunique'), positive_fold_count=('fold_return',lambda x:int((x>0).sum())),
        avg_fold_return=('fold_return','mean'), median_fold_return=('fold_return','median'), worst_fold=('fold_return','min'), best_fold=('fold_return','max'),
        avg_win_rate=('win_rate','mean'), max_single_loss=('max_single_loss','min'), max_drawdown=('max_drawdown','min')).reset_index().sort_values(['positive_fold_count','avg_fold_return'],ascending=[False,False])
    return out, summ, pd.DataFrame(trades)
