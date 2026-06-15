"""打磨 · Deflated Sharpe + 多重检验校正(防自欺终极锁)

我们测了~8个因子/组合 -> "试N次总有个看着显著"。
- PSR(Probabilistic Sharpe): 考虑样本长度+偏度+峰度, 真实ICIR>0 的概率。
- DSR(Deflated Sharpe): 把"试N次的期望最大Sharpe"当门槛, 真结果能否超过(扣多重检验)。
- 因子门槛: Harvey-Liu-Zhu 建议 t>3.0(非2.0), 正为多重检验。
全在真实点位股票池上。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis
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


CANDS = ["量价反转", "质量", "价值BP", "成长", "低波", "基本面(质值长)", "稳健(基本面+低波)"]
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
    qual = (N("roe") + N("gross_margin")) / 2
    val, grow, lv = N("bp"), (N("np_yoy") + N("rev_yoy")) / 2, N("lowvol")
    fund = (qual + val + grow) / 3
    rob = (qual + val + grow + lv) / 4
    y = df["fwd"]
    for c, f in [("量价反转", N("rev20")), ("质量", qual), ("价值BP", val), ("成长", grow),
                 ("低波", lv), ("基本面(质值长)", fund), ("稳健(基本面+低波)", rob)]:
        ic[c].append(sric(f, y))

n = len(ic["低波"])


def icir(c):
    s = pd.Series(ic[c])
    return s.mean() / s.std()


def psr(c, sr_ref=0.0):
    s = pd.Series(ic[c]).dropna()
    sr = s.mean() / s.std()
    g3, g4 = skew(s), kurtosis(s, fisher=False)
    return norm.cdf((sr - sr_ref) * np.sqrt(len(s) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))


# 多重检验门槛: 试N次的期望最大Sharpe
icirs = np.array([icir(c) for c in CANDS])
V = np.var(icirs)
Ntr = len(CANDS)
EM = 0.5772156649
sr_star = np.sqrt(V) * ((1 - EM) * norm.ppf(1 - 1 / Ntr) + EM * norm.ppf(1 - 1 / (Ntr * np.e)))

print("=" * 74)
print(f"Deflated Sharpe / 多重检验 @ 真实点位池 | 调仓 {n} 次 | 试了 {Ntr} 个因子/组合")
print(f"试N次的期望最大ICIR(纯运气门槛) = {sr_star:.3f}")
print("-" * 74)
print(f"{'因子':18}{'ICIR':>8}{'t值':>7}{'过t>2?':>8}{'过t>3?(HLZ)':>12}")
for c in CANDS:
    s = pd.Series(ic[c]); ir = s.mean() / s.std(); t = ir * np.sqrt(len(s))
    print(f"{c:18}{ir:>8.3f}{t:>7.2f}{('是' if t >= 2 else '否'):>7}{('是' if t >= 3 else '否'):>11}")
print("-" * 74)
ir_rob = icir("稳健(基本面+低波)")
ir_lv = icir("低波")
print(f"稳健组合: ICIR {ir_rob:.3f}")
print(f"  PSR(真ICIR>0 的概率)          = {psr('稳健(基本面+低波)', 0)*100:.1f}%")
print(f"  DSR(扣多重检验, 超过期望最大门槛) = {psr('稳健(基本面+低波)', sr_star)*100:.1f}%")
print(f"低波(最强单因子): ICIR {ir_lv:.3f}")
print(f"  PSR>0 = {psr('低波', 0)*100:.1f}%   DSR(扣多重检验) = {psr('低波', sr_star)*100:.1f}%")
print("=" * 74)
print("DSR<~95% = 扣掉'试了很多次'的运气后, 不能确信它真有效。")
