import os, json, time, gc
from pathlib import Path

class Logger:
    def __init__(self, out_dir):
        self.out_dir=Path(out_dir); self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir/'logs').mkdir(exist_ok=True)
        self.path=self.out_dir/'logs'/'run.log'
    def log(self,msg):
        s=f"[time] {time.strftime('%Y-%m-%d %H:%M:%S')} | {msg}"
        print(s, flush=True)
        with open(self.path,'a',encoding='utf-8') as f: f.write(s+'\n')

def ensure_dir(p):
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return str(p)

def save_json(obj,path):
    with open(path,'w',encoding='utf-8') as f: json.dump(obj,f,ensure_ascii=False,indent=2)

def norm_date(s):
    import pandas as pd
    return pd.to_datetime(s).dt.tz_localize(None).dt.normalize()

def cleanup():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()
