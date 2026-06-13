"""M2 · 第二课：行业 + 市值中性化

把 L1 的20日动量因子做"去极值→标准化→行业市值中性化"，对比中性化前后：
  · RankIC 与 ICIR（信号变强还是变弱？）
  · 因子与市值的相关（中性化应把它压到~0，证明规模影响被剔除）
  · 多空收益（原来的 +0.6% 是真动量还是市值/行业伪装？）

复用 M1 底座 datalayer.tradeable 拿干净池；因子/收益用后复权；市值=不复权收盘×流通股本。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datalayer import DataLayer

H = 20
dl = DataLayer("data/parquet/zz500_raw_daily.parquet")
hfq = pd.read_parquet("data/parquet/zz500_close_hfq.parquet").sort_index()
meta = pd.read_parquet("data/parquet/zz500_meta.parquet")

mom = hfq / hfq.shift(H) - 1
fwd = hfq.shift(-H) / hfq - 1
dates = list(hfq.index[H:len(hfq) - H:H])


def winsor_z(s):
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad > 0:
        s = s.clip(med - 3 * mad, med + 3 * mad)
    sd = s.std(ddof=0)
    return (s - s.mean()) / sd if sd > 0 else s * 0.0


def neutralize(f, industry, logmcap):
    """因子 f 对 [行业哑变量 + 标准化log市值 + 常数] 回归，取残差并标准化。"""
    D = pd.get_dummies(industry, drop_first=True).astype(float)
    size = (logmcap - logmcap.mean()) / logmcap.std(ddof=0)
    X = pd.concat([D.reset_index(drop=True),
                   pd.Series(size.values, name="size"),
                   pd.Series(1.0, index=range(len(f)), name="const")], axis=1)
    beta, *_ = np.linalg.lstsq(X.values, f.values, rcond=None)
    resid = f.values - X.values @ beta
    r = pd.Series(resid, index=f.index)
    sd = r.std(ddof=0)
    return (r - r.mean()) / sd if sd > 0 else r


def ls_spread(f, y):
    q = pd.qcut(f, 5, labels=False, duplicates="drop")
    g = y.groupby(q).mean().reindex(range(5))
    return (g.iloc[-1] - g.iloc[0]) * 100


rows = []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    t = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    t["log_mcap"] = np.log(t["close"] * t["shares"])
    t["mom"] = t["code"].map(mom.loc[T])
    t["fwd"] = t["code"].map(fwd.loc[T])
    t = t.dropna(subset=["mom", "fwd", "industry", "log_mcap"]).reset_index(drop=True)
    if len(t) < 50:
        continue
    f_raw = winsor_z(t["mom"])
    f_neu = neutralize(f_raw, t["industry"], t["log_mcap"])
    y, sz = t["fwd"], t["log_mcap"]
    rows.append({
        "ic_raw": f_raw.rank().corr(y.rank()),
        "ic_neu": f_neu.rank().corr(y.rank()),
        "sz_raw": f_raw.rank().corr(sz.rank()),     # 因子与市值的相关
        "sz_neu": f_neu.rank().corr(sz.rank()),
        "ls_raw": ls_spread(f_raw, y),
        "ls_neu": ls_spread(f_neu, y),
    })

R = pd.DataFrame(rows)
n = len(R)


def stat(col):
    s = R[col]
    return s.mean(), s.mean() / s.std() if s.std() > 0 else np.nan


icr, icrir = stat("ic_raw")
icn, icnir = stat("ic_neu")
print("=" * 64)
print(f"20日动量 @ 中证500 | 调仓 {n} 次 | 行业{meta['industry'].nunique()}个")
print(f"{'':14}{'原始(raw)':>12}{'中性化(neu)':>14}")
print(f"{'RankIC均值':14}{icr:>12.4f}{icn:>14.4f}")
print(f"{'ICIR':14}{icrir:>12.3f}{icnir:>14.3f}")
print(f"{'IC>0占比':14}{(R.ic_raw>0).mean()*100:>11.0f}%{(R.ic_neu>0).mean()*100:>13.0f}%")
print(f"{'与市值相关':14}{R.sz_raw.mean():>12.3f}{R.sz_neu.mean():>14.3f}   <- 中性化把它压到~0")
print(f"{'多空Q5-Q1(%)':14}{R.ls_raw.mean():>12.2f}{R.ls_neu.mean():>14.2f}")
print("=" * 64)

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
ax.bar(["raw", "neutralized"], [icr, icn], color=["#999", "#1f77b4"])
ax.axhline(0, color="k", lw=0.8)
ax.set_title(f"Mean RankIC: raw vs neutralized\nICIR  raw {icrir:+.2f}  /  neu {icnir:+.2f}")
ax.set_ylabel("mean RankIC")
for i, v in enumerate([icr, icn]):
    ax.text(i, v, f"{v:+.4f}", ha="center", va="bottom" if v >= 0 else "top")
ax.grid(alpha=0.3, axis="y")

ax2 = axes[1]
ax2.bar(["raw", "neutralized"], [R.sz_raw.mean(), R.sz_neu.mean()], color=["#d62728", "#2ca02c"])
ax2.axhline(0, color="k", lw=0.8)
ax2.set_title("Factor's correlation with size (log float-cap)\nneutralization removes the size bet -> ~0")
ax2.set_ylabel("mean rank-corr with size")
for i, v in enumerate([R.sz_raw.mean(), R.sz_neu.mean()]):
    ax2.text(i, v, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top")
ax2.grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig("results/lesson07_neutralize.png", dpi=130)
print("图已保存 results/lesson07_neutralize.png")
