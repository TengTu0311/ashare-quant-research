"""
M1 · 第二课：前视偏差(look-ahead bias)与"延后一天"自检法

制造一次前视，再延后一天看它崩塌：
  信号 = 每只股票"最新一天的截面收益"(去均值 -> 多空中性权重)
  - 前视版 lag0: 用 w[T] 去吃 ret[T]      (偷看：吃的正是你排序所依据的收益)
  - 诚实版 lag1: 用 w[T] 去吃 ret[T+1]     (真实可交易：信号在收盘后才有，只能赚次日)
两版唯一差别就是一个 .shift(1)。前视版年化/夏普离谱，延后一天后归于平淡。

数据: 沪深300成分股后复权日线，缓存到 data/parquet/(只存服务器)。
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import baostock as bs

START, END = "2022-01-01", "2026-06-01"
CACHE = "data/parquet/hs300_close_hfq.parquet"


def download() -> pd.DataFrame:
    bs.login()
    rs = bs.query_hs300_stocks()
    codes = []
    while rs.error_code == "0" and rs.next():
        codes.append(rs.get_row_data()[1])
    print(f"沪深300成分股 {len(codes)} 只，下载后复权日线 {START}~{END} ...")
    series = {}
    for i, code in enumerate(codes, 1):
        r = bs.query_history_k_data_plus(
            code, "date,close", start_date=START, end_date=END,
            frequency="d", adjustflag="1")
        rows = []
        while r.error_code == "0" and r.next():
            rows.append(r.get_row_data())
        if rows:
            d = pd.DataFrame(rows, columns=["date", "close"])
            d["date"] = pd.to_datetime(d["date"])
            d["close"] = pd.to_numeric(d["close"], errors="coerce")
            series[code] = d.set_index("date")["close"]
        if i % 50 == 0:
            print(f"  下载进度 {i}/{len(codes)}")
    bs.logout()
    close = pd.DataFrame(series).sort_index()
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    close.to_parquet(CACHE)
    print("已缓存:", CACHE, close.shape)
    return close


close = pd.read_parquet(CACHE) if os.path.exists(CACHE) else download()
if os.path.exists(CACHE):
    print("载入缓存:", CACHE, close.shape)

# 只保留数据较全的股票(>=80% 非缺失)，避免停牌/新上市污染
close = close.dropna(axis=1, thresh=int(len(close) * 0.8))
ret = close.pct_change()

# 信号 = 最新一天截面收益；去均值 -> 多空中性；归一化总暴露=1
s = ret.sub(ret.mean(axis=1), axis=0)
w = s.div(s.abs().sum(axis=1), axis=0)

pnl_lookahead = (w * ret).sum(axis=1, min_count=1)          # w[T]·ret[T]   前视
pnl_honest = (w.shift(1) * ret).sum(axis=1, min_count=1)    # w[T]·ret[T+1] 诚实


def stats(p):
    p = p.dropna()
    ann = p.mean() * 242
    vol = p.std() * np.sqrt(242)
    sharpe = ann / vol if vol > 0 else float("nan")
    return ann, vol, sharpe


print("=" * 60)
print(f"{'版本':<22}{'年化收益':>10}{'年化波动':>10}{'夏普':>8}")
for name, p in [("前视 lag0 (吃当天)", pnl_lookahead), ("诚实 lag1 (吃次日)", pnl_honest)]:
    a, v, sh = stats(p)
    print(f"{name:<22}{a*100:>9.1f}%{v*100:>9.1f}%{sh:>8.2f}")
print("=" * 60)
print("同一套权重，只差一个 .shift(1)。这就是'延后一天'自检法。")

eq0 = (1 + pnl_lookahead.fillna(0)).cumprod()
eq1 = (1 + pnl_honest.fillna(0)).cumprod()

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(eq0.index, eq0, lw=1.6, label="look-ahead (lag 0: eat SAME-day return)")
ax.plot(eq1.index, eq1, lw=1.6, label="honest (lag 1: eat NEXT-day return)")
ax.set_yscale("log")
ax.set_title("Look-ahead bias demo — HS300, same signal\n"
             "shift the signal by ONE day and the 'edge' collapses")
ax.set_ylabel("equity, log scale (start = 1)")
ax.legend(); ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("results/lesson02_lookahead.png", dpi=130)
print("图已保存 results/lesson02_lookahead.png")
