"""M1 capstone · A股数据底座 (data layer)

把前四课的防前视/防不可成交规则整合进一层，基于 DuckDB + Parquet。
对外接口**绝不泄露查询日 T 之后的信息**：
  trading_days()             交易日历
  tradeable(T)               T日可交易股票池 + can_buy/can_sell（停牌/一字板/次新股已剔除）
  asof_financials(T, field)  PIT: 每股只返回 ann_date<=T 的最新一期财报（防财报前视）
  quality_report()           数据质量校验

注：日线为不复权(判断涨跌停/可成交)；后复权收益由上层另接 hfq 数据。
"""
import duckdb
import pandas as pd


class DataLayer:
    def __init__(self, daily_parquet, fin_parquet=None):
        self.con = duckdb.connect()
        # 物化日线，并用窗口函数补 preclose(前收) 和 bar_no(上市以来第几个交易日)
        self.con.execute(f"""
            CREATE TABLE dd AS
            SELECT *,
                lag(close)   OVER w AS preclose,
                row_number() OVER w AS bar_no
            FROM read_parquet('{daily_parquet}')
            WINDOW w AS (PARTITION BY code ORDER BY date)
        """)
        self.fin = None
        if fin_parquet:
            self.fin = pd.read_parquet(fin_parquet).sort_values(["code", "end_date"])

    # ---- 交易日历 ----
    def trading_days(self):
        return self.con.execute("SELECT DISTINCT date FROM dd ORDER BY date").df()["date"]

    # ---- T 日可交易池 ----
    def tradeable(self, date, min_listed_days=60):
        d = pd.Timestamp(date).strftime("%Y-%m-%d")
        df = self.con.execute(
            "SELECT code,open,high,low,close,preclose,volume,bar_no FROM dd WHERE date = ?",
            [d]).df()
        if df.empty:
            return df
        amp0 = (df["high"] - df["low"]).abs() < 1e-6           # 振幅=0 -> 一字板
        df["yizi_up"] = amp0 & (df["close"] > df["preclose"])  # 一字涨停: 不可买
        df["yizi_down"] = amp0 & (df["close"] < df["preclose"])  # 一字跌停: 不可卖
        df["is_new"] = df["bar_no"] < min_listed_days          # 次新股
        df["suspended"] = df["volume"] <= 0
        df["can_buy"] = ~(df["yizi_up"] | df["is_new"] | df["suspended"])
        df["can_sell"] = ~(df["yizi_down"] | df["suspended"])
        return df

    # ---- PIT as-of 财报（防前视的核心）----
    def asof_financials(self, date, field="roe"):
        if self.fin is None:
            raise RuntimeError("未加载财报数据(fin_parquet)")
        d = pd.Timestamp(date)
        avail = self.fin[self.fin["ann_date"] <= d]            # 只看 date 之前已公告的
        if avail.empty:
            return pd.DataFrame(columns=["code", "end_date", "ann_date", field])
        idx = avail.groupby("code")["end_date"].idxmax()       # 每股取已公告的最新报告期
        return avail.loc[idx, ["code", "end_date", "ann_date", field]].reset_index(drop=True)

    # ---- 数据质量校验 ----
    def quality_report(self):
        c = self.con
        return {
            "重复(code,date)": c.execute(
                "SELECT count(*) FROM (SELECT code,date FROM dd GROUP BY 1,2 HAVING count(*)>1)").fetchone()[0],
            "价格<=0": c.execute("SELECT count(*) FROM dd WHERE close<=0 OR open<=0").fetchone()[0],
            "成交量<=0": c.execute("SELECT count(*) FROM dd WHERE volume<=0").fetchone()[0],
            "日涨跌幅>22%(疑似错误)": c.execute(
                "SELECT count(*) FROM dd WHERE preclose>0 AND abs(close/preclose-1)>0.22").fetchone()[0],
        }
