"""
M1 · 第一课：复权(price adjustment)与"前复权陷阱"

用贵州茅台(600519)验证：
  - 不复权(raw, baostock adjustflag=3): 真实成交价，除权除息日有"假跌幅"
  - 后复权(hfq, baostock adjustflag=1): 锚定起点，价格连续、历史值稳定 → 回测用它

识别除权日的稳健方法：正常交易日里，不复权与后复权的"日收益率"完全相等
(同比例涨跌)；只有除权除息日，不复权多跌了一个分红比例 → 两者收益出现缺口。
缺口 = (后复权日收益 - 不复权日收益) ≈ 当日分红/送股比例。
"""
import matplotlib
matplotlib.use("Agg")  # 服务器无显示器，用非交互后端直接存图
import matplotlib.pyplot as plt
import pandas as pd
import baostock as bs

CODE = "sh.600519"
START, END = "2020-01-01", "2026-06-01"


def fetch(adjustflag: str) -> pd.Series:
    """从 baostock 取日线收盘价。adjustflag: 1=后复权 2=前复权 3=不复权"""
    rs = bs.query_history_k_data_plus(
        CODE, "date,close",
        start_date=START, end_date=END,
        frequency="d", adjustflag=adjustflag,
    )
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    s = pd.DataFrame(rows, columns=["date", "close"])
    s["date"] = pd.to_datetime(s["date"])
    s["close"] = s["close"].astype(float)
    return s.set_index("date")["close"]


bs.login()
raw = fetch("3")   # 不复权
hfq = fetch("1")   # 后复权
bs.logout()

df = pd.DataFrame({"raw": raw, "hfq": hfq}).dropna()
raw_ret = df["raw"].pct_change()
hfq_ret = df["hfq"].pct_change()
gap = (hfq_ret - raw_ret)          # 除权日 > 0，正常日 ≈ 0

exdays = gap.nlargest(6).sort_index()
print("=" * 64)
print("自动识别的除权除息日(不复权 vs 后复权 日收益出现缺口)：")
print(f"{'日期':<12}{'不复权日收益':>12}{'后复权日收益':>12}{'缺口(≈分红)':>14}")
for d in exdays.index:
    print(f"{str(d.date()):<12}{raw_ret.loc[d]*100:>11.2f}%{hfq_ret.loc[d]*100:>11.2f}%{gap.loc[d]*100:>13.2f}%")

# 累计影响：若用不复权价直接算收益，会比真实(后复权)少多少
cum_raw = (1 + raw_ret.fillna(0)).prod() - 1
cum_hfq = (1 + hfq_ret.fillna(0)).prod() - 1
print("-" * 64)
print(f"区间累计收益  不复权(错): {cum_raw*100:7.1f}%   后复权(对): {cum_hfq*100:7.1f}%")
print(f"仅因除权'假跌幅'被低估的收益 ≈ {(cum_hfq-cum_raw)*100:.1f} 个百分点")
print("=" * 64)

# ---- 画图：左=全区间归一化对比，右=放大某个除权日(归一化) ----
# 归一化到起点=100：后复权绝对数值无意义，有意义的是比例变化。
# 归一后两条线可比，分红造成的"假跌幅"一目了然。
exdate = gap.idxmax()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

ax = axes[0]
ax.plot(df.index, df["raw"] / df["raw"].iloc[0] * 100, lw=1.2, label="raw (unadjusted)")
ax.plot(df.index, df["hfq"] / df["hfq"].iloc[0] * 100, lw=1.2, label="back-adjusted (hfq)")
for d in exdays.index:
    ax.axvline(d, color="red", ls=":", lw=0.6, alpha=0.5)
ax.set_title("600519 Moutai, normalized to 100 at start\n"
             "raw drifts BELOW hfq — each ex-div day raw loses the dividend")
ax.set_ylabel("index (start = 100)")
ax.legend(); ax.grid(alpha=0.3)

win = df.loc[exdate - pd.Timedelta(days=18): exdate + pd.Timedelta(days=18)].copy()
win_n = win / win.iloc[0] * 100  # 归一到窗口起点
ax2 = axes[1]
ax2.plot(win_n.index, win_n["raw"], marker="o", ms=4, label="raw")
ax2.plot(win_n.index, win_n["hfq"], marker="o", ms=4, label="hfq")
ax2.axvline(exdate, color="red", ls="--", lw=1.2)
ax2.set_title(f"zoom @ {exdate.date()} (ex-dividend), normalized\n"
              f"raw gaps DOWN ~{abs(raw_ret.loc[exdate])*100:.1f}%, hfq stays continuous")
ax2.set_ylabel("index (window start = 100)")
ax2.legend(); ax2.grid(alpha=0.3)
for lab in ax2.get_xticklabels():
    lab.set_rotation(30)

fig.tight_layout()
out = "results/lesson01_fuquan.png"
fig.savefig(out, dpi=130)
print("图已保存:", out)
