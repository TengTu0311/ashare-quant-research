"""M1 capstone 演示：数据底座 datalayer.DataLayer 的四个接口。
重点验证两件事：
  1. tradeable(T) 给出"当日真实可买/可卖"的干净股票池。
  2. asof_financials(T) 只返回 ann_date<=T 的最新财报——信息随公告逐渐可见，绝不偷看未来。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(__file__))   # 让 import datalayer 生效
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from datalayer import DataLayer

dl = DataLayer("data/parquet/zz500_raw_daily.parquet", "data/parquet/fin_pit.parquet")

# 1) 交易日历
days = dl.trading_days()
print(f"① 交易日历: {days.iloc[0].date()} ~ {days.iloc[-1].date()}, 共 {len(days)} 个交易日")

# 2) T 日可交易池（含回测头部日期，验证 is_new 修复：头部不再整池误判次新）
print("\n② 可交易池:")
for T in ["2022-02-10", "2024-06-19"]:
    u = dl.tradeable(T)
    print(f"   [{T}] 有行情 {len(u)} | 可买 {int(u.can_buy.sum())} | 可卖 {int(u.can_sell.sum())}"
          f" | 一字涨停 {int(u.yizi_up.sum())} 一字跌停 {int(u.yizi_down.sum())} 次新 {int(u.is_new.sum())}")
# 空分支不再崩溃：非交易日返回带全列的空表
wk = dl.tradeable("2024-06-22")   # 周六
print(f"   [2024-06-22 周六] 返回行数 {len(wk)}, 含列 can_buy? {'can_buy' in wk.columns}")

# 3) PIT as-of: 同一报告期的信息随时间逐渐可见
print("\n③ asof_financials(只看已公告) 在不同日期看到的'最新报告期'分布:")
for d in ["2024-02-01", "2024-04-01", "2024-05-10"]:
    a = dl.asof_financials(d, "roe")
    top = a["end_date"].value_counts().sort_index().tail(3)
    desc = ", ".join(f"{k.date()}:{v}只" for k, v in top.items())
    print(f"   截至 {d}: 共 {len(a)} 股有可用财报 | 最新几期 -> {desc}")

# 4) 数据质量校验
print("\n④ 数据质量校验:", dl.quality_report())

# 5) 可视化 PIT: 2023年报"逐渐变得可见"的过程
universe = set(dl.tradeable(T)["code"])
ann2023 = dl.fin[(dl.fin["end_date"] == pd.Timestamp("2023-12-31"))
                 & (dl.fin["code"].isin(universe))]
dates = pd.date_range("2024-01-05", "2024-06-28", freq="W-FRI")
frac = [(ann2023["ann_date"] <= d).sum() / len(universe) * 100 for d in dates]

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(dates, frac, marker="o", ms=4, color="#d62728")
ax.axhline(100, color="gray", ls=":", lw=0.8)
ax.set_ylim(0, 105)
ax.set_title("PIT in action: % of universe whose 2023 ANNUAL report is already public\n"
             "a backtest may only use this report from each firm's actual announcement date")
ax.set_ylabel("% of stocks (2023 annual public)")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/lesson05_pit_visibility.png", dpi=130)
print("\n图已保存 results/lesson05_pit_visibility.png")
