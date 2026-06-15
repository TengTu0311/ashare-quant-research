"""重建稳健alpha · 第一步: 在【真实点位股票池】上筛因子, 看谁能活下来。

对症: 量价alpha死于"押注垂死小盘"。测基本面(质量/价值/成长)+低波, 并试微盘排除。
全部在 zz500pit + 月度成分过滤 + 中性化, 算 RankIC。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from datalayer import DataLayer

H = 20
dl = DataLayer("data/parquet/zz500pit_raw_daily.parquet", "data/parquet/fin_pit2.parquet")
hfq = pd.read_parquet("data/parquet/zz500pit_close_hfq.parquet").sort_index()
meta = pd.read_parquet("data/parquet/zz500pit_meta.parquet")
members = pd.read_parquet("data/parquet/zz500_pit_members.parquet")
mem_dates = np.sort(members["date"].unique())
ret = hfq.pct_change()
vol20 = ret.rolling(20).std()
mom20 = hfq / hfq.shift(20) - 1
fwd = hfq.shift(-H) / hfq - 1
dates = list(hfq.index[20:len(hfq) - H:H])


def z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def wz(s):
    m = s.median()
    mad = (s - m).abs().median() * 1.4826
    return z(s.clip(m - 3 * mad, m + 3 * mad) if mad > 0 else s)


def neu(f, ind, lm):
    D = pd.get_dummies(ind, drop_first=True).astype(float)
    X = pd.concat([D.reset_index(drop=True), pd.Series(z(lm).values, name="s"),
                   pd.Series(1.0, index=range(len(f)), name="c")], axis=1)
    b, *_ = np.linalg.lstsq(X.values, f.values, rcond=None)
    return z(pd.Series(f.values - X.values @ b))


def sric(a, b):
    return pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank())


def active(T):
    d = mem_dates[mem_dates <= np.datetime64(T)]
    return set(members.loc[members["date"] == d[-1], "code"]) if len(d) else None


CANDS = ["量价反转", "质量", "价值BP", "成长", "低波", "基本面(质+值+长)", "稳健(基本面+低波)", "稳健·剔微盘"]
ic = {c: [] for c in CANDS}
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    u = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    am = active(T)
    if am:
        u = u[u["code"].isin(am)]
    u["log_mcap"] = np.log(u["close"] * u["shares"])
    for fld in ["roe", "gross_margin", "bps", "np_yoy", "rev_yoy"]:
        u = u.merge(dl.asof_financials(T, fld)[["code", fld]], on="code", how="left")
    u["rev20"] = -u["code"].map(mom20.loc[T])
    u["lowvol"] = -u["code"].map(vol20.loc[T])
    u["bp"] = u["bps"] / u["close"]
    u["fwd"] = u["code"].map(fwd.loc[T])
    df = u.dropna(subset=["roe", "gross_margin", "bp", "np_yoy", "rev_yoy", "rev20", "lowvol", "industry", "fwd"]).reset_index(drop=True)
    if len(df) < 50:
        continue
    N = lambda c: neu(wz(df[c]), df["industry"], df["log_mcap"])
    quality = (N("roe") + N("gross_margin")) / 2
    value = N("bp")
    growth = (N("np_yoy") + N("rev_yoy")) / 2
    lowvol = N("lowvol")
    fund = (quality + value + growth) / 3
    robust = (quality + value + growth + lowvol) / 4
    y = df["fwd"]
    ic["量价反转"].append(sric(N("rev20"), y))
    ic["质量"].append(sric(quality, y))
    ic["价值BP"].append(sric(value, y))
    ic["成长"].append(sric(growth, y))
    ic["低波"].append(sric(lowvol, y))
    ic["基本面(质+值+长)"].append(sric(fund, y))
    ic["稳健(基本面+低波)"].append(sric(robust, y))
    # 剔微盘: 去掉流通市值最小30%
    keep = df["log_mcap"] >= df["log_mcap"].quantile(0.30)
    if keep.sum() >= 50:
        ic["稳健·剔微盘"].append(sric(robust[keep.values], y[keep.values]))

n = len(ic["稳健(基本面+低波)"])
print("=" * 64)
print(f"真实点位股票池(zz500pit)上的因子 IC | 调仓 {n} 次")
print(f"{'候选因子':22}{'IC均值':>10}{'ICIR':>9}{'t值':>8}{'IC>0':>8}")
for c in CANDS:
    s = pd.Series(ic[c])
    icir = s.mean() / s.std()
    star = " ✓" if icir * np.sqrt(len(s)) >= 2 else (" ·" if s.mean() > 0 else " ✗")
    print(f"{c:22}{s.mean():>10.4f}{icir:>9.3f}{icir*np.sqrt(len(s)):>8.2f}{(s>0).mean()*100:>7.0f}%{star}")
print("=" * 64)
print("(对比: 量价反转就是杀死1.18的那类; 看基本面/稳健能否在真实池上正IC)")
