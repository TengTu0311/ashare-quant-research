"""
M1 · 第四课：财报"报告期 vs 公告日" —— Point-in-Time(PIT) 对齐

财报对应报告期末(end_date)，但要等公司实际公告(ann_date)才公开：
  一季报 3/31 → 多在 4 月底公告(滞后~1个月)
  年报  12/31 → 多在次年 3-4 月公告(滞后 3-4 个月!)
若因子按 end_date 对齐 = 提前 1-4 个月偷看了未公开的业绩 = 前视。
正确做法: 财报只能从各公司真实 ann_date 之后才进入回测。

数据: 巨潮"预约披露时间表" ak.stock_report_disclosure 的"实际披露"列=真实首次公告日,
一次返回全市场某报告期(不同于东财"最新公告日期"会被日后更正披露污染)。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import akshare as ak

# 展示名 -> (akshare周期名, 报告期末)
PERIODS = {
    "2023Q1": ("2023一季", "2023-03-31"),
    "2023H1": ("2023半年报", "2023-06-30"),
    "2023Q3": ("2023三季", "2023-09-30"),
    "2023年报": ("2023年报", "2023-12-31"),
    "2024Q1": ("2024一季", "2024-03-31"),
}

rows = []
for name, (period, end_s) in PERIODS.items():
    d = ak.stock_report_disclosure(market="沪深京", period=period)
    d = d.rename(columns={"股票代码": "code", "实际披露": "ann"})[["code", "ann"]].copy()
    d = d[d["code"].astype(str).str.match(r"^(0|3|6)")]   # 沪深, 去北交所
    d["ann"] = pd.to_datetime(d["ann"], errors="coerce")
    end = pd.to_datetime(end_s)
    d["lag"] = (d["ann"] - end).dt.days
    d = d[d["lag"].between(0, 200)]   # 去掉未披露/异常
    d["period"] = name
    rows.append(d)
    print(f"{name}({end_s}): {len(d):>5} 家已披露", flush=True)

alldf = pd.concat(rows, ignore_index=True)
print("=" * 62)
print(f"{'报告':<10}{'公司数':>6}{'中位滞后':>9}{'90分位':>8}{'最大':>7}")
for name in PERIODS:
    g = alldf[alldf["period"] == name]["lag"]
    print(f"{name:<10}{len(g):>6}{g.median():>8.0f}天{g.quantile(0.9):>6.0f}天{g.max():>5.0f}天")
print("=" * 62)
ann_med = alldf[alldf["period"] == "2023年报"]["lag"].median()
q1_med = alldf[alldf["period"] == "2023Q1"]["lag"].median()
ann_max = alldf[alldf["period"] == "2023年报"]["lag"].max()
print(f"按 end_date 对齐(错误): 年报中位提前 ~{ann_med:.0f} 天(最晚 {ann_max:.0f} 天)、"
      f"一季报 ~{q1_med:.0f} 天偷看未公开业绩。")
print("正确(PIT): 财报只能从各公司真实公告日 ann_date 之后才可用。")
print("=" * 62)

# ---- 画图: 季报 vs 年报 的"公开滞后"分布 ----
fig, ax = plt.subplots(figsize=(11, 5.5))
bins = range(0, 145, 5)
q1 = alldf[alldf["period"] == "2023Q1"]["lag"]
annual = alldf[alldf["period"] == "2023年报"]["lag"]
ax.hist(q1, bins=bins, alpha=0.6, color="#1f77b4",
        label=f"2023 Q1 quarterly (end Mar 31) · median {q1.median():.0f}d")
ax.hist(annual, bins=bins, alpha=0.6, color="#d62728",
        label=f"2023 annual (end Dec 31) · median {annual.median():.0f}d")
ax.axvline(q1.median(), color="#1f77b4", ls="--", lw=1.3)
ax.axvline(annual.median(), color="#d62728", ls="--", lw=1.3)
ax.set_xlabel("days from report period-end to actual public announcement")
ax.set_ylabel("number of companies")
ax.set_title("When do A-share financials actually become public?\n"
             "aligning a factor on end_date = using earnings 1-4 months before they exist")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/lesson04_pit.png", dpi=130)
print("图已保存 results/lesson04_pit.png", flush=True)
