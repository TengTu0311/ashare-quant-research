"""下载中证500【历史并集854只】的行情(新浪), 给点位回测用。
产出 zz500pit_{raw_daily,close_hfq,meta}.parquet。真退市股新浪拉不到会跳过。
"""
import os
import time
import pandas as pd
import akshare as ak

START, END = "20220101", "20260601"
mem = pd.read_parquet("data/parquet/zz500_pit_members.parquet")
codes = sorted(mem["code"].unique())


def sina(c6):
    return ("sh" if c6.startswith(("6", "9")) else "sz") + c6


def get_industry(retries=6):
    for k in range(retries):
        try:
            yj = ak.stock_yjbb_em(date="20231231").rename(
                columns={"股票代码": "code", "所处行业": "industry"})[["code", "industry"]].dropna()
            return dict(zip(yj["code"], yj["industry"]))
        except Exception:
            time.sleep(10)
    return {}


print(f"下载并集 {len(codes)} 只...", flush=True)
raw_frames, hfq_series, shares = [], {}, {}
for i, c6 in enumerate(codes, 1):
    for _ in range(2):
        try:
            d = ak.stock_zh_a_daily(symbol=sina(c6), start_date=START, end_date=END, adjust="")
            if d is not None and not d.empty:
                cols = [c for c in ["date", "open", "high", "low", "close", "volume", "outstanding_share"] if c in d.columns]
                d = d[cols].copy(); d["code"] = c6
                raw_frames.append(d)
                if "outstanding_share" in d.columns:
                    shares[c6] = float(d["outstanding_share"].iloc[-1])
            break
        except Exception:
            time.sleep(0.4)
    for _ in range(2):
        try:
            h = ak.stock_zh_a_daily(symbol=sina(c6), start_date=START, end_date=END, adjust="hfq")
            if h is not None and not h.empty:
                h["date"] = pd.to_datetime(h["date"])
                hfq_series[c6] = h.set_index("date")["close"].astype(float)
            break
        except Exception:
            time.sleep(0.4)
    if i % 50 == 0:
        print(f"  {i}/{len(codes)} (raw {len(raw_frames)}, hfq {len(hfq_series)})", flush=True)
    time.sleep(0.1)

raw = pd.concat(raw_frames, ignore_index=True)
raw["date"] = pd.to_datetime(raw["date"])
for c in ["open", "high", "low", "close", "volume", "outstanding_share"]:
    if c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw.to_parquet("data/parquet/zz500pit_raw_daily.parquet")
pd.DataFrame(hfq_series).sort_index().to_parquet("data/parquet/zz500pit_close_hfq.parquet")

ind = get_industry()
meta = pd.DataFrame({"code": codes})
meta["industry"] = meta["code"].map(ind)
meta["shares"] = meta["code"].map(shares)
meta = meta.dropna(subset=["industry", "shares"])
meta = meta[meta["shares"] > 0]
meta.to_parquet("data/parquet/zz500pit_meta.parquet")
got = pd.DataFrame(hfq_series).shape[1]
print(f"完成: 拿到行情 {got}/{len(codes)} 只 (差额={len(codes)-got} 多为真退市股, 残留幸存者偏差)", flush=True)
print(f"meta(行业+股本) {len(meta)} 只", flush=True)
