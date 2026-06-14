"""抓中证500的【历史时点成分股】(point-in-time), 修幸存者偏差/成分前视的第一步。
baostock query_zz500_stocks(date) 给某日真实成分(含后来掉出/退市的)。月度抓。
产出 data/parquet/zz500_pit_members.parquet (date, code) + 打印并集大小。
"""
import baostock as bs
import pandas as pd

bs.login()
dates = pd.date_range("2022-01-31", "2026-05-31", freq="ME")
rows = []
for i, d in enumerate(dates, 1):
    ds = d.strftime("%Y-%m-%d")
    rs = bs.query_zz500_stocks(date=ds)
    cnt = 0
    while rs.error_code == "0" and rs.next():
        rows.append((ds, rs.get_row_data()[1].split(".")[1]))   # "sh.600519"->"600519"
        cnt += 1
    if i % 10 == 0:
        print(f"  {i}/{len(dates)} {ds}: {cnt}只", flush=True)
bs.logout()

df = pd.DataFrame(rows, columns=["date", "code"])
df["date"] = pd.to_datetime(df["date"])
df.to_parquet("data/parquet/zz500_pit_members.parquet")
union = sorted(df["code"].unique())
print(f"月度成分快照 {df['date'].nunique()} 期, 并集 {len(union)} 只(含掉出/退市)", flush=True)
print(f"对比: 当前固定名单只有约500只 -> 多出 {len(union)-500} 只是历史上在过、后来掉出的", flush=True)
