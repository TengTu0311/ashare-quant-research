"""通用 universe 数据构建：给指数代码，拉齐该 universe 的三件套。
用法: python fetch_universe.py <指数代码> <前缀>   例: python fetch_universe.py 000300 hs300
产出:
  {prefix}_raw_daily.parquet  不复权 OHLCV + 流通股本(给 datalayer 判可交易/市值)
  {prefix}_close_hfq.parquet  后复权收盘宽表(给因子/收益)
  {prefix}_meta.parquet       code,industry,shares(给中性化)
数据源: 新浪(行情/股本, 稳) + 东财业绩报表(行业, 带重试)。代码统一6位。
"""
import os
import sys
import time
import pandas as pd
import akshare as ak

INDEX, PREFIX = sys.argv[1], sys.argv[2]
START, END = "20220101", "20260601"
RAW = f"data/parquet/{PREFIX}_raw_daily.parquet"
HFQ = f"data/parquet/{PREFIX}_close_hfq.parquet"
META = f"data/parquet/{PREFIX}_meta.parquet"


def get_codes():
    d = ak.index_stock_cons_csindex(symbol=INDEX)
    for col in d.columns:
        ss = d[col].astype(str).str.extract(r"^(\d{6})$")[0].dropna()
        if ss.nunique() > 100:
            return sorted(ss.unique().tolist())
    raise RuntimeError("无法取成分")


def sina(c6):
    return ("sh" if c6.startswith(("6", "9")) else "sz") + c6


def get_industry(retries=6):
    for k in range(retries):
        try:
            yj = ak.stock_yjbb_em(date="20231231").rename(
                columns={"股票代码": "code", "所处行业": "industry"})[["code", "industry"]].dropna()
            print(f"行业获取成功: {len(yj)} 条", flush=True)
            return dict(zip(yj["code"], yj["industry"]))
        except Exception as e:
            print(f"  行业第{k+1}次失败 {repr(e)[:50]}, 等10s", flush=True)
            time.sleep(10)
    return {}


codes = get_codes()
print(f"{PREFIX}({INDEX}) {len(codes)} 只，下载行情...", flush=True)
raw_frames, hfq_series, shares = [], {}, {}
for i, c6 in enumerate(codes, 1):
    for _ in range(2):
        try:
            d = ak.stock_zh_a_daily(symbol=sina(c6), start_date=START, end_date=END, adjust="")
            if d is not None and not d.empty:
                cols = [c for c in ["date", "open", "high", "low", "close", "volume", "outstanding_share"] if c in d.columns]
                d = d[cols].copy()
                d["code"] = c6
                raw_frames.append(d)
                if "outstanding_share" in d.columns:
                    shares[c6] = float(d["outstanding_share"].iloc[-1])
            break
        except Exception:
            time.sleep(0.5)
    for _ in range(2):
        try:
            h = ak.stock_zh_a_daily(symbol=sina(c6), start_date=START, end_date=END, adjust="hfq")
            if h is not None and not h.empty:
                h["date"] = pd.to_datetime(h["date"])
                hfq_series[c6] = h.set_index("date")["close"].astype(float)
            break
        except Exception:
            time.sleep(0.5)
    if i % 50 == 0:
        print(f"  进度 {i}/{len(codes)} (raw {len(raw_frames)}, hfq {len(hfq_series)})", flush=True)
    time.sleep(0.1)

os.makedirs("data/parquet", exist_ok=True)
raw = pd.concat(raw_frames, ignore_index=True)
raw["date"] = pd.to_datetime(raw["date"])
for c in ["open", "high", "low", "close", "volume", "outstanding_share"]:
    if c in raw.columns:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
raw.to_parquet(RAW)
pd.DataFrame(hfq_series).sort_index().to_parquet(HFQ)

ind = get_industry()
meta = pd.DataFrame({"code": codes})
meta["industry"] = meta["code"].map(ind)
meta["shares"] = meta["code"].map(shares)
meta = meta.dropna(subset=["industry", "shares"])
meta = meta[meta["shares"] > 0]
meta.to_parquet(META)

print(f"完成 raw{raw.shape} hfq{pd.DataFrame(hfq_series).shape} meta{meta.shape}", flush=True)
print(f"行业覆盖 {meta['code'].nunique()}/{len(codes)}", flush=True)
