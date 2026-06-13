"""M2 · 第一课：单因子有效性检验（IC + 分层回测）

第一个真实因子：20日动量 mom20 = 后复权收盘[T]/后复权收盘[T-20] - 1。
检验它能否预测未来20日收益。

关键演示（印证 L1 + 复用 M1 底座）：
  · 可交易池: datalayer.tradeable(T) —— 一行拿到干净池(已剔停牌/一字/次新)
  · 因子与收益: 用【后复权】hfq 价(防复权前视)
  · 防前视: 因子只用 <=T 的数据; forward return 是预测目标(T->T+H)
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

H = 20  # 动量窗口 & 预测期(交易日)
dl = DataLayer("data/parquet/zz500_raw_daily.parquet")
hfq = pd.read_parquet("data/parquet/zz500_close_hfq.parquet").sort_index()

# 后复权: 过去H日收益(因子) 与 未来H日收益(目标)
mom = hfq / hfq.shift(H) - 1
fwd = hfq.shift(-H) / hfq - 1

# 调仓日: 每H个交易日一次, 保证前后都有H天
dates = list(hfq.index[H:len(hfq) - H:H])

ics, qrets, used = [], [], []
for T in dates:
    univ = dl.tradeable(T.strftime("%Y-%m-%d"))
    if univ.empty:
        continue
    buyable = set(univ.loc[univ["can_buy"], "code"])         # ← 底座给的干净可交易池
    cols = [c for c in hfq.columns if c in buyable]
    f = mom.loc[T, cols].dropna()
    r = fwd.loc[T, cols].reindex(f.index).dropna()
    idx = f.index.intersection(r.index)
    if len(idx) < 50:
        continue
    f, r = f[idx], r[idx]
    ric = f.rank().corr(r.rank())                            # RankIC = 排名的相关
    q = pd.qcut(f, 5, labels=False, duplicates="drop")       # 按因子分5层
    grp = r.groupby(q).mean()
    ics.append(ric)
    qrets.append(grp.reindex(range(5)).values)
    used.append(T)

ic = pd.Series(ics, index=used)
qmean = pd.DataFrame(qrets, index=used).mean() * 100          # 各层平均未来H日收益(%)
mean_ic, std_ic = ic.mean(), ic.std()
icir = mean_ic / std_ic
tstat = icir * np.sqrt(len(ic))
ls = (qmean.iloc[4] - qmean.iloc[0])                          # 多空(第5层-第1层)

print("=" * 60)
print(f"因子: {H}日动量 | 调仓 {len(ic)} 次 | 每次约 "
      f"{int(np.nanmean([len(dl.tradeable(t.strftime('%Y-%m-%d')).query('can_buy')) for t in used[:1]]))}+ 只可交易")
print(f"RankIC 均值 : {mean_ic:+.4f}   (|IC|>0.03 即有信号)")
print(f"IC 标准差   : {std_ic:.4f}")
print(f"ICIR        : {icir:+.3f}   t值 {tstat:+.2f}   IC>0占比 {(ic>0).mean()*100:.0f}%")
print(f"分层平均未来{H}日收益(%): " + "  ".join(f"Q{i+1}:{v:+.2f}" for i, v in enumerate(qmean)))
print(f"多空(Q5-Q1) : {ls:+.2f}%/{H}日")
print("=" * 60)
sign = "负(反转: 近期涨多的反而跌)" if mean_ic < 0 else "正(动量: 近期涨多的继续涨)"
print(f"结论: IC {sign}")

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
ax.bar(range(len(ic)), ic.values, color=["#1f77b4" if v >= 0 else "#d62728" for v in ic.values])
ax.axhline(mean_ic, color="k", ls="--", lw=1.2, label=f"mean IC {mean_ic:+.3f}")
ax.set_title(f"{H}-day momentum: RankIC over time\nICIR {icir:+.2f}, t {tstat:+.1f}, IC>0 {(ic>0).mean()*100:.0f}%")
ax.set_xlabel("rebalance #"); ax.set_ylabel("RankIC"); ax.legend(); ax.grid(alpha=0.3, axis="y")

ax2 = axes[1]
colors = ["#d62728" if mean_ic < 0 else "#1f77b4"] * 5
ax2.bar([f"Q{i+1}" for i in range(5)], qmean.values, color="#888")
ax2.axhline(0, color="k", lw=0.8)
ax2.set_title(f"Quantile mean forward {H}-day return (%)\nQ1=lowest momentum ... Q5=highest; long-short(Q5-Q1) {ls:+.2f}%")
ax2.set_ylabel(f"avg forward {H}d return %"); ax2.grid(alpha=0.3, axis="y")
for i, v in enumerate(qmean.values):
    ax2.text(i, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top")

fig.tight_layout()
fig.savefig("results/lesson06_momentum_ic.png", dpi=130)
print("图已保存 results/lesson06_momentum_ic.png")
