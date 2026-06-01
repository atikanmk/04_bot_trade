"""
Bitkub Bounce Analyzer
======================
วิเคราะห์ pattern การเด้งกลับระหว่างช่วงขาลง (downtrend bounces)
แล้ว backtest กลยุทธ์ที่ใช้ประโยชน์จาก pattern นั้น

ต้องการ: pip install requests numpy pandas tabulate
"""

import requests
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from tabulate import tabulate
import time

# ──────────────────────────────────────────────
# 1. ดึงข้อมูล
# ──────────────────────────────────────────────

BASE = "https://api.bitkub.com"

def get_top_symbols(n=10):
    """เลือก n เหรียญที่ volume 24h สูงสุด (จับคู่กับ THB) และมีข้อมูลพอ"""
    r = requests.get(f"{BASE}/api/market/ticker", timeout=10)
    r.raise_for_status()
    data = r.json()
    thb = {k: v for k, v in data.items() if k.startswith("THB_")}
    ranked = sorted(thb.items(), key=lambda x: float(x[1].get("baseVolume", 0)), reverse=True)
    # กรองเอาเฉพาะเหรียญที่ไม่ใช่ meme ใหม่ และน่าจะมีข้อมูลพอ
    skip_keywords = ["BABY", "INU", "DEGEN", "PEPE", "MOG", "MEME", "BONK", "BTT", "LUNA"]
    candidates = []
    for sym, _ in ranked:
        coin = sym.replace("THB_", "")
        if any(kw in coin for kw in skip_keywords):
            continue
        candidates.append(coin)
        if len(candidates) >= n:
            break
    # fallback ถ้าได้ไม่ถึง n
    if len(candidates) < n:
        # ใช้รายชื่อที่รู้ว่ามีข้อมูลพอ
        fallback = ["BTC", "ETH", "BNB", "XRP", "ADA", "DOT", "MATIC", "LINK", "LTC", "SOL"]
        for f in fallback:
            if f not in candidates:
                candidates.append(f)
            if len(candidates) >= n:
                break
    return candidates[:n]

def get_ohlcv(symbol, days=730):
    """ดึง OHLCV รายวัน ย้อนหลัง `days` วัน"""
    to_ts   = int(datetime.now().timestamp())
    from_ts = int((datetime.now() - timedelta(days=days)).timestamp())
    url = f"{BASE}/tradingview/history"
    params = dict(symbol=f"THB_{symbol}", resolution="D",
                  from_=from_ts, to=to_ts)
    r = requests.get(url, params=params, timeout=15)
    r.raise_for_status()
    d = r.json()
    if d.get("s") != "ok" or not d.get("t"):
        return None
    df = pd.DataFrame({
        "ts":     d["t"],
        "open":   d["o"],
        "high":   d["h"],
        "low":    d["l"],
        "close":  d["c"],
        "volume": d["v"],
    })
    df["date"] = pd.to_datetime(df["ts"], unit="s")
    df = df.set_index("date").sort_index()
    return df

# ──────────────────────────────────────────────
# 2. ตรวจจับ Downtrend
# ──────────────────────────────────────────────

def add_indicators(df):
    df = df.copy()
    df["ema50"]  = df["close"].ewm(span=50,  adjust=False).mean()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    # rolling max 60 วัน → วัด drawdown จากจุดสูง
    df["roll_max"] = df["close"].rolling(60, min_periods=1).max()
    df["drawdown_pct"] = (df["close"] - df["roll_max"]) / df["roll_max"] * 100
    # ขาลง = ราคาต่ำกว่า EMA200 และ drawdown > -20%
    df["in_downtrend"] = (df["close"] < df["ema200"]) & (df["drawdown_pct"] < -20)
    return df

# ──────────────────────────────────────────────
# 3. หา Bounce Events
# ──────────────────────────────────────────────

def find_bounces(df, drop_thresh=-10, recover_thresh=5):
    """
    ในช่วง downtrend:
    - หาวันที่ราคาตกสะสม >= drop_thresh% จากจุดสูงในช่วง 14 วัน
    - แล้วติดตามว่าเด้งกลับมาได้กี่ % ใน 14 วันถัดไป
    """
    events = []
    closes = df["close"].values
    dates  = df.index
    in_dt  = df["in_downtrend"].values
    n = len(df)

    i = 14
    while i < n - 14:
        if not in_dt[i]:
            i += 1
            continue
        window_high = closes[i-14:i].max()
        drop = (closes[i] - window_high) / window_high * 100
        if drop <= drop_thresh:
            # หา max bounce ใน 14 วันข้างหน้า
            future = closes[i:i+15]
            entry_price = closes[i]
            max_price   = future.max()
            bounce      = (max_price - entry_price) / entry_price * 100
            days_to_max = int(np.argmax(future))
            # ราคาต่ำสุด (worst case) ก่อนถึง max
            min_price   = future[:days_to_max+1].min() if days_to_max > 0 else entry_price
            max_drop    = (min_price - entry_price) / entry_price * 100

            events.append({
                "date":        dates[i],
                "entry":       round(entry_price, 4),
                "drop_pct":    round(drop, 2),
                "bounce_pct":  round(bounce, 2),
                "days_to_max": days_to_max,
                "max_drop_pct":round(max_drop, 2),
                "bounced":     bounce >= recover_thresh,
            })
            i += 15  # ข้ามไปไม่ให้นับซ้ำ
        else:
            i += 1
    return pd.DataFrame(events)

# ──────────────────────────────────────────────
# 4. Backtest กลยุทธ์ Bounce
# ──────────────────────────────────────────────

def backtest_bounce(df, drop_thresh=-10, take_profit=6.0, stop_loss=-5.0, fee=0.0025):
    """
    ซื้อเมื่อตก >= drop_thresh% (ในช่วง downtrend)
    ขายเมื่อ: กำไรถึง take_profit% หรือ ขาดทุนถึง stop_loss%
    หรือเมื่อครบ 14 วันแล้วขายที่ราคาตลาด
    """
    closes  = df["close"].values
    in_dt   = df["in_downtrend"].values
    dates   = df.index
    n       = len(df)
    trades  = []
    capital = 10000.0
    equity  = capital
    i = 14

    while i < n - 14:
        if not in_dt[i]:
            i += 1
            continue
        window_high = closes[i-14:i].max()
        drop = (closes[i] - window_high) / window_high * 100
        if drop <= drop_thresh:
            entry = closes[i] * (1 + fee)
            for j in range(1, 15):
                price = closes[i+j]
                pnl_pct = (price - entry) / entry * 100
                if pnl_pct >= take_profit or pnl_pct <= stop_loss or j == 14:
                    exit_price = price * (1 - fee)
                    pnl_pct_net = (exit_price - entry) / entry * 100
                    lot = equity * 0.1  # ใช้ 10% ของพอร์ตต่อครั้ง
                    pnl_thb = lot * pnl_pct_net / 100
                    equity += pnl_thb
                    trades.append({
                        "entry_date": dates[i],
                        "exit_date":  dates[i+j],
                        "hold_days":  j,
                        "entry":      round(entry, 4),
                        "exit":       round(exit_price, 4),
                        "pnl_pct":    round(pnl_pct_net, 2),
                        "pnl_thb":    round(pnl_thb, 2),
                        "equity":     round(equity, 2),
                        "reason":     "TP" if pnl_pct >= take_profit else ("SL" if pnl_pct <= stop_loss else "TIME"),
                    })
                    i += j + 1
                    break
        else:
            i += 1

    return pd.DataFrame(trades), equity

# ──────────────────────────────────────────────
# 5. Grid Search พารามิเตอร์
# ──────────────────────────────────────────────

def grid_search(df):
    results = []
    for drop in [-8, -10, -12, -15]:
        for tp in [4, 6, 8, 10]:
            for sl in [-3, -5, -7]:
                trades, final_eq = backtest_bounce(df, drop_thresh=drop,
                                                   take_profit=tp, stop_loss=sl)
                if len(trades) < 5:
                    continue
                win_rate = (trades["pnl_pct"] > 0).mean() * 100
                avg_pnl  = trades["pnl_pct"].mean()
                results.append({
                    "drop": drop, "tp": tp, "sl": sl,
                    "trades": len(trades),
                    "win_rate": round(win_rate, 1),
                    "avg_pnl": round(avg_pnl, 2),
                    "final_eq": round(final_eq, 0),
                    "score": round(win_rate * avg_pnl, 1),  # metric รวม
                })
    if not results:
        return pd.DataFrame()
    return pd.DataFrame(results).sort_values("score", ascending=False)

# ──────────────────────────────────────────────
# 6. Main
# ──────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Bitkub Bounce Analyzer")
    print("=" * 60)

    print("\n[1/3] กำลังดึง top-10 เหรียญจาก Bitkub...")
    symbols = get_top_symbols(10)
    print(f"      เหรียญที่เลือก: {', '.join(symbols)}")

    all_bounces = []
    all_results = []

    for sym in symbols:
        print(f"\n[2/3] วิเคราะห์ {sym}...", end=" ", flush=True)
        try:
            df = get_ohlcv(sym, days=730)
            if df is None or len(df) < 250:
                print("ข้อมูลไม่พอ ข้าม")
                continue
            df = add_indicators(df)

            # --- Bounce pattern analysis ---
            bounces = find_bounces(df)
            if len(bounces):
                bounces["symbol"] = sym
                all_bounces.append(bounces)
                n_bounce   = bounces["bounced"].sum()
                avg_bounce = bounces.loc[bounces["bounced"], "bounce_pct"].mean() if n_bounce else 0
                print(f"{len(bounces)} events | เด้งได้ {n_bounce} ครั้ง ({avg_bounce:.1f}% avg)")
            else:
                print("ไม่พบ event")
                continue

            # --- Backtest ---
            trades, final_eq = backtest_bounce(df)
            if len(trades) == 0:
                continue
            win_rate = (trades["pnl_pct"] > 0).mean() * 100
            roi      = (final_eq - 10000) / 10000 * 100
            all_results.append({
                "symbol":   sym,
                "trades":   len(trades),
                "win_rate": round(win_rate, 1),
                "avg_pnl":  round(trades["pnl_pct"].mean(), 2),
                "best":     round(trades["pnl_pct"].max(), 2),
                "worst":    round(trades["pnl_pct"].min(), 2),
                "roi_2y":   round(roi, 1),
                "final_eq": round(final_eq, 0),
            })
        except Exception as e:
            print(f"ERROR: {e}")
        time.sleep(0.3)

    # ──── สรุป Bounce Patterns ────
    print("\n" + "=" * 60)
    print("  ผลวิเคราะห์ Bounce Pattern (ทุกเหรียญรวมกัน)")
    print("=" * 60)

    if all_bounces:
        df_b = pd.concat(all_bounces, ignore_index=True)
        total   = len(df_b)
        bounced = df_b["bounced"].sum()
        print(f"\n  จำนวน event ตก >= 10% ในช่วง downtrend: {total}")
        print(f"  เด้งกลับ >= 5%: {bounced} ครั้ง ({bounced/total*100:.1f}%)")
        print(f"  ไม่เด้ง / ร่วงต่อ: {total - bounced} ครั้ง ({(total-bounced)/total*100:.1f}%)")

        b = df_b[df_b["bounced"]]
        if len(b):
            print(f"\n  เมื่อเด้งได้:")
            print(f"    เฉลี่ยเด้ง:    {b['bounce_pct'].mean():.1f}%")
            print(f"    เฉลี่ยกี่วัน:  {b['days_to_max'].mean():.1f} วัน")
            print(f"    max drop ก่อน:  {b['max_drop_pct'].mean():.1f}% (ก่อนเด้ง ราคายังลงต่อได้)")

        nb = df_b[~df_b["bounced"]]
        if len(nb):
            print(f"\n  เมื่อไม่เด้ง (ร่วงต่อ):")
            print(f"    เฉลี่ย drop ต่อ: {nb['bounce_pct'].mean():.1f}%")

    # ──── สรุป Backtest ────
    print("\n" + "=" * 60)
    print("  ผล Backtest กลยุทธ์ Bounce (TP=6% / SL=5% / hold<=14วัน)")
    print("  ทุนเริ่ม 10,000 บาท, ใช้ 10% ต่อไม้")
    print("=" * 60)

    if all_results:
        df_r = pd.DataFrame(all_results)
        print("\n" + tabulate(df_r, headers="keys", tablefmt="rounded_outline",
                              showindex=False, floatfmt=".1f"))

        avg_wr  = df_r["win_rate"].mean()
        avg_roi = df_r["roi_2y"].mean()
        print(f"\n  เฉลี่ยข้ามทุกเหรียญ:")
        print(f"    Win rate:  {avg_wr:.1f}%")
        print(f"    ROI 2 ปี:  {avg_roi:.1f}%")

    # ──── Grid Search ────
    print("\n" + "=" * 60)
    print("  Grid Search: หาพารามิเตอร์ที่ดีที่สุด (ใช้เหรียญแรก)")
    print("=" * 60)
    try:
        sym0 = symbols[0]
        df0  = get_ohlcv(sym0, days=730)
        if df0 is not None and len(df0) >= 250:
            df0 = add_indicators(df0)
            gs  = grid_search(df0)
            if len(gs):
                print(f"\n  Top 10 พารามิเตอร์สำหรับ {sym0}:")
                print(tabulate(gs.head(10), headers="keys",
                               tablefmt="rounded_outline", showindex=False))
    except Exception as e:
        print(f"  Grid search error: {e}")

    print("\n" + "=" * 60)
    print("  เสร็จสิ้น")
    print("=" * 60)

if __name__ == "__main__":
    main()
