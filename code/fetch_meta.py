"""取中证500股票的 行业 + 流通股本，缓存 data/parquet/zz500_meta.parquet。
行业: 东财业绩报表 '所处行业'(加重试抗限流)。
股本: 新浪日线 outstanding_share(流通股本, 稳)。流通市值=收盘×流通股本, 在 lesson 里逐日算。
"""
import os
import time
import pandas as pd
import akshare as ak

RAW = "data/parquet/zz500_raw_daily.parquet"
CACHE = "data/parquet/zz500_meta.parquet"
codes = sorted(pd.read_parquet(RAW, columns=["code"])["code"].unique().tolist())


def get_industry(retries=6):
    for k in range(retries):
        try:
            yj = ak.stock_yjbb_em(date="20231231").rename(
                columns={"股票代码": "code", "所处行业": "industry"})[["code", "industry"]]
            yj = yj.dropna(subset=["industry"])
            print(f"行业获取成功(第{k+1}次): {len(yj)} 条", flush=True)
            return dict(zip(yj["code"], yj["industry"]))
        except Exception as e:
            print(f"  行业第{k+1}次失败: {repr(e)[:60]}, 等10s重试", flush=True)
            time.sleep(10)
    return {}


def sina_sym(c6):
    return ("sh" if c6.startswith(("6", "9")) else "sz") + c6


def get_shares():
    res = {}
    for i, c6 in enumerate(codes, 1):
        for _ in range(2):
            try:
                d = ak.stock_zh_a_daily(symbol=sina_sym(c6),
                                        start_date="20260301", end_date="20260601", adjust="")
                if d is not None and not d.empty and "outstanding_share" in d.columns:
                    res[c6] = float(d["outstanding_share"].iloc[-1])
                break
            except Exception:
                time.sleep(0.4)
        if i % 50 == 0:
            print(f"  股本进度 {i}/{len(codes)} (已得 {len(res)})", flush=True)
        time.sleep(0.1)
    return res


ind = get_industry()
shares = get_shares()
meta = pd.DataFrame({"code": codes})
meta["industry"] = meta["code"].map(ind)
meta["shares"] = meta["code"].map(shares)
meta = meta.dropna(subset=["industry", "shares"])
meta = meta[meta["shares"] > 0]

os.makedirs(os.path.dirname(CACHE), exist_ok=True)
meta.to_parquet(CACHE)
print("已缓存", CACHE, meta.shape, flush=True)
print("行业覆盖", meta["code"].nunique(), "/", len(codes), "| 行业数", meta["industry"].nunique(), flush=True)
print(meta["industry"].value_counts().head(6).to_string(), flush=True)
