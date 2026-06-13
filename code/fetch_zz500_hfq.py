"""下载中证500(与 zz500_raw_daily 同一批股票)的后复权收盘价，宽表缓存。
后复权用于算因子与收益(防 L1 复权前视)；不复权(已有)用于判可交易。
"""
import os
import time
import pandas as pd
import akshare as ak

START, END = "20220101", "20260601"
RAW = "data/parquet/zz500_raw_daily.parquet"
CACHE = "data/parquet/zz500_close_hfq.parquet"


def sina_sym(c6: str) -> str:
    return ("sh" if c6.startswith(("6", "9")) else "sz") + c6


def build():
    codes = sorted(pd.read_parquet(RAW, columns=["code"])["code"].unique().tolist())
    print(f"复用 {RAW} 的 {len(codes)} 只代码，下载后复权收盘价...", flush=True)
    series = {}
    for i, c6 in enumerate(codes, 1):
        for _ in range(2):
            try:
                d = ak.stock_zh_a_daily(symbol=sina_sym(c6),
                                        start_date=START, end_date=END, adjust="hfq")
                if d is not None and not d.empty:
                    d["date"] = pd.to_datetime(d["date"])
                    series[c6] = d.set_index("date")["close"].astype(float)
                break
            except Exception:
                time.sleep(0.5)
        if i % 50 == 0:
            print(f"  进度 {i}/{len(codes)} (已得 {len(series)})", flush=True)
        time.sleep(0.1)
    wide = pd.DataFrame(series).sort_index()
    wide.columns.name = "code"
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    wide.to_parquet(CACHE)
    print("已缓存", CACHE, wide.shape, flush=True)


if __name__ == "__main__":
    build()
