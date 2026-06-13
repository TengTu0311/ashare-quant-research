"""
M1 · 第三课：可成交掩码(tradability mask) —— 让回测的"成交"也变真

A股三种不可成交情形：
  停牌      区间内交易日缺失(新浪源跳过停牌日，用日历缺口估计)  —— 买卖都不行
  一字涨停  振幅=0(最高=最低) 且 当日上涨                       —— 想买买不进
  一字跌停  振幅=0(最高=最低) 且 当日下跌                       —— 想卖卖不掉
技巧：用"振幅=0(最高==最低)"识别一字板，比逐个算涨停价更稳，且不必判断ST。
收盘涨停(打板信号)：涨跌幅 >= 板块上限(主板9.8% / 创业科创19.8%)。

实验：打板(追涨停)策略的现实检验。
  打板池 = 当天收盘涨停的股票；naive 假装都能买，realistic 剔除买不进的一字涨停。
  关键：一字涨停往往是最强、次日最容易继续涨的那批——而你恰恰买不到。

数据：中证500成分股不复权日线，akshare(新浪源)，缓存到 data/parquet/(只存服务器)。
"""
import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import akshare as ak

START, END = "20220101", "20260601"
CACHE = "data/parquet/zz500_raw_daily.parquet"


def get_codes() -> list:
    d = ak.index_stock_cons_csindex(symbol="000905")
    for col in d.columns:
        ss = d[col].astype(str).str.extract(r"^(\d{6})$")[0].dropna()
        if ss.nunique() > 100:   # 成分券列(约500个不同) 而非指数代码列(只1个)
            codes = sorted(ss.unique().tolist())
            print(f"成分来源 列='{col}', {len(codes)} 只", flush=True)
            return codes
    raise RuntimeError("无法获取中证500成分代码")


def sina_sym(c6: str) -> str:
    return ("sh" if c6.startswith(("6", "9")) else "sz") + c6


def download() -> pd.DataFrame:
    codes = get_codes()
    print(f"akshare新浪下载 {len(codes)} 只不复权日线 {START}~{END} ...", flush=True)
    frames = []
    for i, c6 in enumerate(codes, 1):
        for _ in range(2):
            try:
                d = ak.stock_zh_a_daily(symbol=sina_sym(c6),
                                        start_date=START, end_date=END, adjust="")
                if d is not None and not d.empty:
                    d = d[["date", "open", "high", "low", "close", "volume"]].copy()
                    d["code"] = c6
                    frames.append(d)
                break
            except Exception:
                time.sleep(0.5)
        if i % 25 == 0:
            print(f"  进度 {i}/{len(codes)} (已得 {len(frames)} 只)", flush=True)
        time.sleep(0.1)   # 节流，避免把新浪也打到限流
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    df.to_parquet(CACHE)
    print("已缓存", CACHE, df.shape, flush=True)
    return df


df = pd.read_parquet(CACHE) if os.path.exists(CACHE) else download()
print("数据:", df.shape, "| 股票数", df["code"].nunique(), flush=True)
assert df["code"].nunique() > 100, "股票数异常，数据有问题！"
df = df.sort_values(["code", "date"]).reset_index(drop=True)

# ---- 自算涨跌幅(新浪不给) ----
df["preclose"] = df.groupby("code")["close"].shift(1)
df["pctChg"] = (df["close"] / df["preclose"] - 1) * 100

# ---- 识别不可成交 ----
c6 = df["code"]
thr = np.where(c6.str.startswith(("300", "688")), 19.8, 9.8)
amp0 = (df["high"] - df["low"]).abs() < 1e-6
df["yizi_up"] = amp0 & (df["pctChg"] > 0)       # 一字涨停: 不可买
df["yizi_down"] = amp0 & (df["pctChg"] < 0)     # 一字跌停: 不可卖
df["closed_up"] = df["pctChg"] >= thr           # 收盘涨停: 打板信号
df["can_buy"] = ~df["yizi_up"]                  # 可成交掩码(后续模块复用)
df["can_sell"] = ~df["yizi_down"]

# ---- 停牌估计：用全样本交易日并集当日历，统计各股活跃区间内缺失天数 ----
cal = pd.Index(np.sort(df["date"].unique()))
susp = present = 0
for _, g in df.groupby("code"):
    rng = cal[(cal >= g["date"].iloc[0]) & (cal <= g["date"].iloc[-1])]
    present += len(g)
    susp += len(rng) - g["date"].nunique()
susp_rate = susp / (present + susp) * 100

N = len(df)
print("=" * 64)
print(f"总样本(股票×交易日): {N:,}")
print(f"停牌(日历缺口估计) : {susp:>8,}  ({susp_rate:5.2f}%)  买卖都不行")
print(f"一字涨停(不可买)   : {int(df['yizi_up'].sum()):>8,}  ({df['yizi_up'].mean()*100:5.3f}%)")
print(f"一字跌停(不可卖)   : {int(df['yizi_down'].sum()):>8,}  ({df['yizi_down'].mean()*100:5.3f}%)")
print(f"收盘涨停(打板池)   : {int(df['closed_up'].sum()):>8,}")
print("=" * 64)

# ---- 打板策略现实检验 ----
df["ret_next"] = df.groupby("code")["close"].shift(-1) / df["close"] - 1.0
pool = df["closed_up"] & df["ret_next"].notna()
buyable = pool & (~df["yizi_up"])
unbuyable = pool & df["yizi_up"]
naive_ret = df.loc[pool, "ret_next"].mean()
real_ret = df.loc[buyable, "ret_next"].mean()
unbuy_ret = df.loc[unbuyable, "ret_next"].mean() if int(unbuyable.sum()) else float("nan")

print("打板(追涨停)次日平均收益：")
print(f"  naive   假装都能买(含一字) : {naive_ret*100:6.2f}%   样本 {int(pool.sum()):,}")
print(f"  realistic 剔除买不进的一字  : {real_ret*100:6.2f}%   样本 {int(buyable.sum()):,}")
print(f"  其中'买不进的一字涨停'那批  : {unbuy_ret*100:6.2f}%   样本 {int(unbuyable.sum()):,}  <- 往往最强")
print("=" * 64)

# ---- 画图 ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
labels = ["suspended\n(est.)", "sealed limit-up\n(can't buy)", "sealed limit-down\n(can't sell)"]
vals = [susp_rate, df["yizi_up"].mean()*100, df["yizi_down"].mean()*100]
bars = ax.bar(labels, vals, color=["#888888", "#d62728", "#2ca02c"])
ax.set_title("ZZ500 2022-2026: share of untradeable stock-days")
ax.set_ylabel("% of stock-days")
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, v, f"{v:.2f}%", ha="center", va="bottom")
ax.grid(alpha=0.3, axis="y")

ax2 = axes[1]
heights = [naive_ret*100, real_ret*100]
b2 = ax2.bar(["naive\n(assume all buyable)", "realistic\n(drop sealed limit-up)"],
             heights, color=["#d62728", "#1f77b4"])
ax2.axhline(0, color="k", lw=0.8)
ax2.set_title("Chase-limit-up: next-day avg return\nstrongest names are exactly the ones you can't buy")
ax2.set_ylabel("next-day return %")
for b, v in zip(b2, heights):
    ax2.text(b.get_x()+b.get_width()/2, v, f"{v:.2f}%", ha="center",
             va="bottom" if v >= 0 else "top")
ax2.grid(alpha=0.3, axis="y")

fig.tight_layout()
fig.savefig("results/lesson03_tradability.png", dpi=130)
print("图已保存 results/lesson03_tradability.png", flush=True)
