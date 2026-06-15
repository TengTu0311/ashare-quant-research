"""扩充财报 PIT 表(质量/价值/成长因子用): 在 fin_pit 基础上多取几列。
ann_date=巨潮实际披露; 指标=东财业绩报表。产出 data/parquet/fin_pit2.parquet。
列: code, end_date, ann_date, roe, np_yoy, rev_yoy, gross_margin, bps, eps
"""
import os
import time
import pandas as pd
import akshare as ak

CACHE = "data/parquet/fin_pit2.parquet"
QEND = {"一季": "03-31", "半年报": "06-30", "三季": "09-30", "年报": "12-31"}
QYMD = {"一季": "0331", "半年报": "0630", "三季": "0930", "年报": "1231"}
COLS = {"股票代码": "code", "净资产收益率": "roe", "净利润-同比增长": "np_yoy",
        "营业总收入-同比增长": "rev_yoy", "销售毛利率": "gross_margin",
        "每股净资产": "bps", "每股收益": "eps"}


def build():
    frames = []
    for y in [2022, 2023, 2024, 2025]:
        for q in ["一季", "半年报", "三季", "年报"]:
            period, end, ymd = f"{y}{q}", f"{y}-{QEND[q]}", f"{y}{QYMD[q]}"
            try:
                disc = ak.stock_report_disclosure(market="沪深京", period=period)
                disc = disc.rename(columns={"股票代码": "code", "实际披露": "ann_date"})[["code", "ann_date"]]
                perf = ak.stock_yjbb_em(date=ymd).rename(columns=COLS)[list(COLS.values())]
                m = disc.merge(perf, on="code", how="inner")
                m["end_date"] = end
                frames.append(m)
                print(f"{period}: {len(m)}", flush=True)
            except Exception as e:
                print(f"{period} 跳过 {repr(e)[:60]}", flush=True)
            time.sleep(0.3)
    fin = pd.concat(frames, ignore_index=True)
    fin["ann_date"] = pd.to_datetime(fin["ann_date"], errors="coerce")
    fin["end_date"] = pd.to_datetime(fin["end_date"])
    for c in ["roe", "np_yoy", "rev_yoy", "gross_margin", "bps", "eps"]:
        fin[c] = pd.to_numeric(fin[c], errors="coerce")
    fin = fin.dropna(subset=["ann_date"])
    fin = fin[fin["code"].astype(str).str.match(r"^(0|3|6)")].reset_index(drop=True)
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    fin.to_parquet(CACHE)
    print("已缓存", CACHE, fin.shape, "| 报告期", fin["end_date"].nunique(), "| 股票", fin["code"].nunique(), flush=True)


if __name__ == "__main__":
    build()
