"""
Fetch 3-year hourly OHLCV from Binance (free, no API key)
ราคาเป็น USDT  |  1 แถว = 1 ชั่วโมง
บันทึกไว้ที่ data/<SYMBOL>_1h_3y.csv
"""

import requests
import pandas as pd
import os
import time
from datetime import datetime, timezone

COINS = ["BTC", "ETH", "BNB", "XRP", "ADA", "SOL", "DOT", "LINK", "LTC"]
QUOTE = "USDT"
INTERVAL = "1h"
YEARS = 3
OUT_DIR = "data"
BASE_URL = "https://api.binance.com/api/v3/klines"
LIMIT = 1000  # max per request

os.makedirs(OUT_DIR, exist_ok=True)

def fetch_klines(symbol, interval, start_ms, end_ms):
    """ดึง klines ทีละ 1000 แถว วนจนครบช่วงเวลา"""
    rows = []
    current = start_ms
    while current < end_ms:
        params = {
            "symbol":    symbol,
            "interval":  interval,
            "startTime": current,
            "endTime":   end_ms,
            "limit":     LIMIT,
        }
        r = requests.get(BASE_URL, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        if not data:
            break
        rows.extend(data)
        # เลื่อน cursor ไปหลัง timestamp สุดท้าย
        current = data[-1][0] + 1
        if len(data) < LIMIT:
            break
        time.sleep(0.15)   # rate limit
    return rows

def klines_to_df(rows):
    df = pd.DataFrame(rows, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades",
        "taker_buy_base", "taker_buy_quote", "ignore"
    ])
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df[["datetime", "open", "high", "low", "close", "volume", "trades"]].copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["trades"] = df["trades"].astype(int)
    return df.set_index("datetime")

def main():
    now_ms    = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms  = now_ms - YEARS * 365 * 24 * 3600 * 1000

    print(f"ดึงข้อมูล {INTERVAL} ย้อนหลัง {YEARS} ปี")
    print(f"ช่วง: {datetime.utcfromtimestamp(start_ms/1000):%Y-%m-%d} "
          f"→ {datetime.utcnow():%Y-%m-%d}\n")

    for coin in COINS:
        symbol = f"{coin}{QUOTE}"
        out_path = os.path.join(OUT_DIR, f"{coin}_1h_3y.csv")

        # ข้ามถ้ามีไฟล์แล้ว
        if os.path.exists(out_path):
            existing = pd.read_csv(out_path)
            print(f"  {symbol}: มีอยู่แล้ว ({len(existing):,} แถว) ข้าม")
            continue

        print(f"  {symbol}...", end=" ", flush=True)
        try:
            rows = fetch_klines(symbol, INTERVAL, start_ms, now_ms)
            if not rows:
                print("ไม่มีข้อมูล")
                continue
            df = klines_to_df(rows)
            df.to_csv(out_path)
            size_kb = os.path.getsize(out_path) / 1024
            print(f"{len(df):,} แถว | {size_kb:.0f} KB → {out_path}")
        except Exception as e:
            print(f"ERROR: {e}")
        time.sleep(0.3)

    print("\nเสร็จสิ้น — ไฟล์ทั้งหมดอยู่ใน ./data/")
    print("\nตัวอย่างข้อมูล BTC:")
    sample_path = os.path.join(OUT_DIR, "BTC_1h_3y.csv")
    if os.path.exists(sample_path):
        df = pd.read_csv(sample_path, index_col=0, parse_dates=True)
        print(df.head(3).to_string())
        print(f"\nรวม: {len(df):,} แถว | "
              f"{df.index[0]:%Y-%m-%d %H:%M} → {df.index[-1]:%Y-%m-%d %H:%M}")

if __name__ == "__main__":
    main()
