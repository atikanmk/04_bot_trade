"""
Bounce Analyzer + Plotter
ดึงข้อมูล 365 วันจาก CoinGecko แล้ว plot ผล
"""

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import time

COINS = {
    "BTC":   "bitcoin",
    "ETH":   "ethereum",
    "BNB":   "binancecoin",
    "XRP":   "ripple",
    "ADA":   "cardano",
    "SOL":   "solana",
    "DOT":   "polkadot",
    "LINK":  "chainlink",
    "LTC":   "litecoin",
    "MATIC": "matic-network",
}

# ──────────────────────────────────────────────
# 1. ดึงข้อมูล
# ──────────────────────────────────────────────

def fetch_ohlcv(cg_id, days=365):
    url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart"
    r = requests.get(url, params={"vs_currency": "thb", "days": days, "interval": "daily"}, timeout=15)
    r.raise_for_status()
    data = r.json()
    prices = data["prices"]
    df = pd.DataFrame(prices, columns=["ts", "close"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    df = df.set_index("date")[["close"]]
    return df

# ──────────────────────────────────────────────
# 2. Indicators + Downtrend
# ──────────────────────────────────────────────

def add_indicators(df):
    df = df.copy()
    df["ema50"]    = df["close"].ewm(span=50,  adjust=False).mean()
    df["ema200"]   = df["close"].ewm(span=200, adjust=False).mean()
    df["roll_max"] = df["close"].rolling(60, min_periods=1).max()
    df["drawdown"] = (df["close"] - df["roll_max"]) / df["roll_max"] * 100
    df["in_down"]  = (df["close"] < df["ema200"]) & (df["drawdown"] < -15)
    return df

# ──────────────────────────────────────────────
# 3. หา Bounce Events
# ──────────────────────────────────────────────

def find_bounces(df, drop_thresh=-8, forward=14):
    closes = df["close"].values
    in_dt  = df["in_down"].values
    dates  = df.index
    n = len(df)
    events = []
    i = 14
    while i < n - forward:
        if not in_dt[i]:
            i += 1
            continue
        window_high = closes[i-14:i].max()
        drop = (closes[i] - window_high) / window_high * 100
        if drop <= drop_thresh:
            future = closes[i:i+forward+1]
            bounce = (future.max() - closes[i]) / closes[i] * 100
            days_to_max = int(np.argmax(future))
            further_drop = (future.min() - closes[i]) / closes[i] * 100
            events.append({
                "date": dates[i],
                "drop": round(drop, 2),
                "bounce": round(bounce, 2),
                "further_drop": round(further_drop, 2),
                "days_to_max": days_to_max,
                "success": bounce >= 5,
            })
            i += forward
        else:
            i += 1
    return pd.DataFrame(events)

# ──────────────────────────────────────────────
# 4. Backtest
# ──────────────────────────────────────────────

def backtest(df, drop_thresh=-8, tp=6.0, sl=-5.0, fee=0.0025):
    closes = df["close"].values
    in_dt  = df["in_down"].values
    dates  = df.index
    n = len(df)
    trades = []
    equity = 10000.0
    equity_curve = [equity]
    i = 14
    while i < n - 14:
        if not in_dt[i]:
            equity_curve.append(equity)
            i += 1
            continue
        window_high = closes[i-14:i].max()
        drop = (closes[i] - window_high) / window_high * 100
        if drop <= drop_thresh:
            entry = closes[i] * (1 + fee)
            for j in range(1, 15):
                if i+j >= n:
                    break
                price  = closes[i+j]
                pnl    = (price - entry) / entry * 100
                reason = None
                if pnl >= tp:
                    reason = "TP"
                elif pnl <= sl:
                    reason = "SL"
                elif j == 14:
                    reason = "TIME"
                if reason:
                    exit_p = price * (1 - fee)
                    pnl_net = (exit_p - entry) / entry * 100
                    lot = equity * 0.1
                    equity += lot * pnl_net / 100
                    trades.append({
                        "entry_date": dates[i],
                        "exit_date":  dates[i+j],
                        "pnl":        round(pnl_net, 2),
                        "reason":     reason,
                        "equity":     round(equity, 2),
                    })
                    i += j + 1
                    break
            equity_curve.append(equity)
        else:
            equity_curve.append(equity)
            i += 1
    return pd.DataFrame(trades), equity_curve

# ──────────────────────────────────────────────
# 5. Plot
# ──────────────────────────────────────────────

def plot_all(results):
    """
    results = list of dict:
      symbol, df, bounces, trades, equity_curve
    """
    n = len(results)
    fig = plt.figure(figsize=(20, n * 5 + 6))
    fig.patch.set_facecolor("#0f0f1a")
    fig.suptitle("Bounce Strategy Analysis — Bitkub Top Coins (365d)",
                 color="white", fontsize=16, fontweight="bold", y=0.99)

    gs_outer = gridspec.GridSpec(n + 1, 1, figure=fig, hspace=0.6)

    # ── แถวสรุป ──────────────────────────────────
    ax_sum = fig.add_subplot(gs_outer[0])
    ax_sum.set_facecolor("#0f0f1a")
    ax_sum.axis("off")

    summary_rows = []
    for r in results:
        b = r["bounces"]
        t = r["trades"]
        wr = (t["pnl"] > 0).mean() * 100 if len(t) else 0
        roi = (r["equity_curve"][-1] - 10000) / 100
        pct_bounce = b["success"].mean() * 100 if len(b) else 0
        summary_rows.append([
            r["symbol"],
            len(b),
            f"{pct_bounce:.0f}%",
            f"{b['bounce'].mean():.1f}%" if len(b) else "-",
            len(t),
            f"{wr:.0f}%",
            f"{roi:+.1f}%",
        ])

    col_labels = ["เหรียญ", "Bounce\nEvents", "สำเร็จ\n(≥5%)", "Avg\nBounce",
                  "Trades", "Win\nRate", "ROI\n1ปี"]
    tbl = ax_sum.table(
        cellText=summary_rows, colLabels=col_labels,
        cellLoc="center", loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.8)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_facecolor("#1a1a2e" if row % 2 == 0 else "#16213e")
        cell.set_text_props(color="white")
        cell.set_edgecolor("#333355")
    ax_sum.set_title("สรุปผลทุกเหรียญ", color="white", fontsize=12, pad=10)

    # ── แถวรายเหรียญ ──────────────────────────────
    for idx, r in enumerate(results):
        gs_inner = gridspec.GridSpecFromSubplotSpec(
            1, 3, subplot_spec=gs_outer[idx + 1], wspace=0.35
        )
        sym    = r["symbol"]
        df     = r["df"]
        b      = r["bounces"]
        t      = r["trades"]
        eq     = r["equity_curve"]

        # ── กราฟ 1: ราคา + EMA + Bounce events ──
        ax1 = fig.add_subplot(gs_inner[0])
        ax1.set_facecolor("#0d1117")
        ax1.plot(df.index, df["close"], color="#58a6ff", lw=1, label="Close")
        ax1.plot(df.index, df["ema50"],  color="#ffa657", lw=0.8, alpha=0.7, label="EMA50")
        ax1.plot(df.index, df["ema200"], color="#ff7b72", lw=0.8, alpha=0.7, label="EMA200")
        # แรเงา downtrend
        in_dt = df["in_down"]
        for i in range(len(df) - 1):
            if in_dt.iloc[i]:
                ax1.axvspan(df.index[i], df.index[i+1],
                            color="red", alpha=0.07, linewidth=0)
        # จุด bounce events
        if len(b):
            success = b[b["success"]]
            fail    = b[~b["success"]]
            if len(success):
                prices_ok = [df.loc[df.index.asof(d), "close"] if d in df.index
                             else df["close"].iloc[-1] for d in success["date"]]
                ax1.scatter(success["date"], prices_ok,
                            color="#3fb950", s=60, zorder=5, label="Bounce ✓")
            if len(fail):
                prices_no = [df.loc[df.index.asof(d), "close"] if d in df.index
                             else df["close"].iloc[-1] for d in fail["date"]]
                ax1.scatter(fail["date"], prices_no,
                            color="#f85149", s=60, marker="x", zorder=5, label="ไม่เด้ง ✗")
        ax1.set_title(f"{sym} — ราคา + Downtrend", color="white", fontsize=10)
        ax1.tick_params(colors="gray", labelsize=7)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b%y"))
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)
        for spine in ax1.spines.values():
            spine.set_edgecolor("#333355")
        ax1.legend(fontsize=7, facecolor="#0d1117", labelcolor="white",
                   loc="upper left", framealpha=0.6)
        ax1.yaxis.set_tick_params(labelcolor="gray")

        # ── กราฟ 2: Bounce distribution ──
        ax2 = fig.add_subplot(gs_inner[1])
        ax2.set_facecolor("#0d1117")
        if len(b):
            colors = ["#3fb950" if s else "#f85149" for s in b["success"]]
            ax2.bar(range(len(b)), b["bounce"], color=colors, edgecolor="#0d1117", width=0.7)
            ax2.axhline(0, color="white", lw=0.5, alpha=0.5)
            ax2.axhline(5, color="#3fb950", lw=0.8, ls="--", alpha=0.6, label="TP threshold 5%")
            ax2.set_xlabel("Event #", color="gray", fontsize=8)
            ax2.set_ylabel("Bounce %", color="gray", fontsize=8)
            ax2.legend(fontsize=7, facecolor="#0d1117", labelcolor="white")
        ax2.set_title(f"{sym} — Bounce % ต่อ Event", color="white", fontsize=10)
        ax2.tick_params(colors="gray", labelsize=7)
        for spine in ax2.spines.values():
            spine.set_edgecolor("#333355")

        # ── กราฟ 3: Equity curve ──
        ax3 = fig.add_subplot(gs_inner[2])
        ax3.set_facecolor("#0d1117")
        ax3.plot(eq, color="#58a6ff", lw=1.2)
        ax3.axhline(10000, color="white", lw=0.6, ls="--", alpha=0.5, label="เริ่มต้น 10,000")
        ax3.fill_between(range(len(eq)), eq, 10000,
                         where=[e >= 10000 for e in eq], color="#3fb950", alpha=0.15)
        ax3.fill_between(range(len(eq)), eq, 10000,
                         where=[e < 10000 for e in eq],  color="#f85149", alpha=0.15)
        # Drawdown
        eq_arr = np.array(eq)
        running_max = np.maximum.accumulate(eq_arr)
        dd = (eq_arr - running_max) / running_max * 100
        ax3_twin = ax3.twinx()
        ax3_twin.fill_between(range(len(dd)), dd, 0, color="#f85149", alpha=0.2)
        ax3_twin.set_ylabel("Drawdown %", color="#f85149", fontsize=7)
        ax3_twin.tick_params(colors="#f85149", labelsize=7)
        ax3_twin.set_ylim(-60, 5)

        final_eq = eq[-1]
        roi_pct = (final_eq - 10000) / 100
        ax3.set_title(f"{sym} — Equity Curve  ROI {roi_pct:+.1f}%", color="white", fontsize=10)
        ax3.tick_params(colors="gray", labelsize=7)
        ax3.legend(fontsize=7, facecolor="#0d1117", labelcolor="white")
        for spine in ax3.spines.values():
            spine.set_edgecolor("#333355")
        ax3.yaxis.label.set_color("gray")

    plt.savefig("bounce_analysis.png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("บันทึกภาพ → bounce_analysis.png")
    plt.show()

# ──────────────────────────────────────────────
# 6. Main
# ──────────────────────────────────────────────

def main():
    print("กำลังดึงข้อมูล 10 เหรียญจาก CoinGecko...")
    results = []
    for sym, cg_id in COINS.items():
        print(f"  {sym}...", end=" ", flush=True)
        try:
            df = fetch_ohlcv(cg_id, days=365)
            if len(df) < 200:
                print("ข้อมูลไม่พอ")
                continue
            df = add_indicators(df)
            bounces = find_bounces(df)
            trades, eq_curve = backtest(df)
            results.append({
                "symbol": sym, "df": df,
                "bounces": bounces, "trades": trades,
                "equity_curve": eq_curve,
            })
            n_ok = bounces["success"].sum() if len(bounces) else 0
            print(f"OK — {len(bounces)} events, {n_ok} สำเร็จ, {len(trades)} trades")
        except Exception as e:
            print(f"ERROR: {e}")
        time.sleep(1.2)   # CoinGecko rate limit

    if not results:
        print("ไม่มีข้อมูล")
        return

    print("\nกำลัง plot...")
    plot_all(results)

if __name__ == "__main__":
    main()
