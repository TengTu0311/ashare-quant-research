"""M2 · 第三课：ROE 质量因子（串起 M1 的 PIT 接口）

三方对比同一 ROE 因子：
  1) 偷看版 look-ahead: 按报告期末 end_date 对齐(季末即用, 提前~3个月) -> 前视虚增IC
  2) PIT 版: dl.asof_financials(T,'roe') 按公告日 ann_date -> 真实可得
  3) PIT + 行业市值中性化: ROE 行业差异极大(银行/白酒高), 看它扛不扛得住

复用: datalayer(可交易池+PIT) · fin_pit(ROE+ann_date) · zz500_close_hfq(收益) · zz500_meta(行业/股本)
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
dl = DataLayer("data/parquet/zz500_raw_daily.parquet", "data/parquet/fin_pit.parquet")
hfq = pd.read_parquet("data/parquet/zz500_close_hfq.parquet").sort_index()
meta = pd.read_parquet("data/parquet/zz500_meta.parquet")
fin = pd.read_parquet("data/parquet/fin_pit.parquet")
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
    D = pd.get_dummies(industry, drop_first=True).astype(float)
    size = (logmcap - logmcap.mean()) / logmcap.std(ddof=0)
    X = pd.concat([D.reset_index(drop=True),
                   pd.Series(size.values, name="size"),
                   pd.Series(1.0, index=range(len(f)), name="const")], axis=1)
    beta, *_ = np.linalg.lstsq(X.values, f.values, rcond=None)
    r = pd.Series(f.values - X.values @ beta, index=f.index)
    sd = r.std(ddof=0)
    return (r - r.mean()) / sd if sd > 0 else r


def asof_by_enddate(T):
    """look-ahead 反例: 按报告期末对齐(季末即假设可用), 故意制造前视。"""
    a = fin[fin["end_date"] <= T]
    if a.empty:
        return pd.DataFrame(columns=["code", "roe_la"])
    g = a.sort_values(["code", "end_date", "ann_date"]).groupby("code").tail(1)
    return g[["code", "roe"]].rename(columns={"roe": "roe_la"})


def ric(f, y):
    return f.rank().corr(y.rank())


def ls_spread(f, y):
    q = pd.qcut(f, 5, labels=False, duplicates="drop")
    g = y.groupby(q).mean().reindex(range(5))
    return (g.iloc[-1] - g.iloc[0]) * 100


rows, qacc = [], []
for T in dates:
    t = dl.tradeable(T.strftime("%Y-%m-%d"))
    if t.empty:
        continue
    t = t.loc[t["can_buy"], ["code", "close"]].merge(meta, on="code")
    pit = dl.asof_financials(T, "roe").rename(columns={"roe": "roe_pit"})[["code", "roe_pit"]]
    t = t.merge(pit, on="code", how="left").merge(asof_by_enddate(T), on="code", how="left")
    t["log_mcap"] = np.log(t["close"] * t["shares"])
    t["fwd"] = t["code"].map(fwd.loc[T])

    base = t.dropna(subset=["roe_pit", "fwd", "industry", "log_mcap"]).reset_index(drop=True)
    la = t.dropna(subset=["roe_la", "fwd"]).reset_index(drop=True)
    if len(base) < 50 or len(la) < 50:
        continue
    f_pit = winsor_z(base["roe_pit"])
    f_neu = neutralize(f_pit, base["industry"], base["log_mcap"])
    f_la = winsor_z(la["roe_la"])
    rows.append({
        "ic_la": ric(f_la, la["fwd"]),
        "ic_pit": ric(f_pit, base["fwd"]),
        "ic_neu": ric(f_neu, base["fwd"]),
        "ls_neu": ls_spread(f_neu, base["fwd"]),
    })
    q = pd.qcut(f_neu, 5, labels=False, duplicates="drop")
    qacc.append(base["fwd"].groupby(q).mean().reindex(range(5)).values * 100)

R = pd.DataFrame(rows)
n = len(R)
qmean = np.nanmean(qacc, axis=0)


def line(name, col):
    s = R[col]
    icir = s.mean() / s.std()
    t = icir * np.sqrt(n)
    print(f"{name:26}IC {s.mean():+.4f}  ICIR {icir:+.3f}  t {t:+.2f}  IC>0 {(s>0).mean()*100:.0f}%")
    return s.mean(), icir, t


print("=" * 68)
print(f"ROE 质量因子 @ 中证500 | 调仓 {n} 次")
la_ic, la_icir, la_t = line("① 偷看(end_date,前视)", "ic_la")
pit_ic, pit_icir, pit_t = line("② PIT(ann_date,正确)", "ic_pit")
neu_ic, neu_icir, neu_t = line("③ PIT+行业市值中性化", "ic_neu")
print(f"偷看 vs PIT 的 IC 虚增: {(la_ic - pit_ic):+.4f}  ({(la_ic/pit_ic-1)*100:+.0f}%)" if pit_ic else "")
print(f"③ 中性化后多空 Q5-Q1: {R['ls_neu'].mean():+.2f}%/{H}日")
print(f"③ 分层未来{H}日收益%: " + " ".join(f"Q{i+1}:{v:+.2f}" for i, v in enumerate(qmean)))
print("=" * 68)

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
names = ["look-ahead\n(end_date)", "PIT\n(ann_date)", "PIT +\nneutralized"]
vals = [la_ic, pit_ic, neu_ic]
cols = ["#d62728", "#1f77b4", "#2ca02c"]
bars = ax.bar(names, vals, color=cols)
ax.axhline(0, color="k", lw=0.8)
ax.set_title("ROE factor mean RankIC\nlook-ahead inflates IC; PIT is the honest number")
ax.set_ylabel("mean RankIC")
for b, v, tt in zip(bars, vals, [la_t, pit_t, neu_t]):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.4f}\nt {tt:+.1f}",
            ha="center", va="bottom" if v >= 0 else "top")
ax.grid(alpha=0.3, axis="y")

ax2 = axes[1]
ax2.plot([f"Q{i+1}" for i in range(5)], qmean, marker="o", color="#2ca02c")
ax2.axhline(0, color="k", lw=0.6)
ax2.set_title(f"PIT+neutralized ROE: quantile forward {H}-day return (%)\nQ1=low ROE ... Q5=high ROE")
ax2.set_ylabel(f"avg forward {H}d return %")
ax2.grid(alpha=0.3)
for i, v in enumerate(qmean):
    ax2.text(i, v, f"{v:+.2f}", ha="center", va="bottom")

fig.tight_layout()
fig.savefig("results/lesson09_roe_factor.png", dpi=130)
print("图已保存 results/lesson09_roe_factor.png")
