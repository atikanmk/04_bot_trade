"""
DCA Accumulate Strategy Backtest
=================================
Rules:
  - Entry:    price drops >= 15% from recent 30-day high
  - Add more: price drops >= 5% from last buy price
  - Exit:     average position profit >= 20%
  - No stop-loss
  - Each buy uses equal fixed lot (1,000 THB)
"""

import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
import time
from datetime import datetime, timedelta

COINS = {
    "BTC":  "bitcoin",
    "ETH":  "ethereum",
    "BNB":  "binancecoin",
    "XRP":  "ripple",
    "ADA":  "cardano",
    "SOL":  "solana",
    "DOT":  "polkadot",
    "LINK": "chainlink",
    "LTC":  "litecoin",
}

FEE     = 0.0025   # 0.25% per trade
LOT_THB = 1000.0   # บาทต่อไม้
MAX_LOTS = 20      # จำกัดไม้สูงสุดไว้ (safety)

# ──────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────

def fetch_ohlcv(cg_id, days=365):
    url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart"
    r = requests.get(url, params={"vs_currency": "thb", "days": days,
                                  "interval": "daily"}, timeout=15)
    r.raise_for_status()
    prices = r.json()["prices"]
    df = pd.DataFrame(prices, columns=["ts", "close"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    return df.set_index("date")[["close"]]

# ──────────────────────────────────────────────
# Backtest Engine
# ──────────────────────────────────────────────

def backtest_dca(df):
    closes = df["close"].values
    dates  = df.index
    n      = len(closes)

    trades        = []
    equity_curve  = []

    # State
    lots         = []   # list of (buy_price, qty_coin, cost_thb)
    total_spent  = 0.0
    total_coins  = 0.0
    last_buy_px  = None
    in_position  = False
    cash         = 0.0  # realized PnL

    for i in range(30, n):
        px = closes[i]
        recent_high    = closes[i-30:i].max()
        drop_from_high = (px - recent_high) / recent_high * 100

        if not in_position:
            # ── Entry: ตก >= 15% จาก 30-day high ──
            if drop_from_high <= -15:
                lot_size = LOT_THB  # ไม้แรก 1,000
                qty = lot_size * (1 - FEE) / px
                lots.append((px, qty, lot_size))
                total_spent += lot_size
                total_coins += qty
                last_buy_px  = px
                in_position  = True

        else:
            # ── Add more: ตก >= 5% จากราคาซื้อล่าสุด ──
            if len(lots) < MAX_LOTS:
                drop_from_last = (px - last_buy_px) / last_buy_px * 100
                if drop_from_last <= -5:
                    # ไม้ที่ k = LOT_THB * 1.25^(k-1)
                    lot_size = LOT_THB * (1.25 ** len(lots))
                    qty = lot_size * (1 - FEE) / px
                    lots.append((px, qty, lot_size))
                    total_spent += lot_size
                    total_coins += qty
                    last_buy_px  = px

            # ── Exit: ราคาปัจจุบัน >= ราคาไม้ล่าสุด * 1.10 ──
            if px >= last_buy_px * 1.10:
                avg_cost    = total_spent / total_coins
                sell_val    = total_coins * px * (1 - FEE)
                pnl         = sell_val - total_spent
                profit_pct  = pnl / total_spent * 100
                cash       += pnl
                trades.append({
                    "exit_date":    dates[i],
                    "lots":         len(lots),
                    "avg_cost":     round(avg_cost, 4),
                    "exit_price":   round(px, 4),
                    "spent_thb":    round(total_spent, 2),
                    "received_thb": round(sell_val, 2),
                    "pnl_thb":      round(pnl, 2),
                    "pnl_pct":      round(profit_pct, 2),
                    "max_dd_lots":  len(lots),
                })
                # Reset
                lots        = []
                total_spent = 0.0
                total_coins = 0.0
                last_buy_px = None
                in_position = False

        # Equity = realized cash + unrealized mark-to-market
        if in_position and total_coins > 0:
            unrealized = total_coins * px - total_spent
        else:
            unrealized = 0
        equity_curve.append(cash + unrealized)

    # Open position at end
    open_pos = None
    if in_position and total_coins > 0:
        last_px  = closes[-1]
        unreal   = total_coins * last_px * (1 - FEE) - total_spent
        open_pos = {
            "lots":      len(lots),
            "spent":     round(total_spent, 2),
            "curr_val":  round(total_coins * last_px, 2),
            "unrealized":round(unreal, 2),
            "pnl_pct":   round(unreal / total_spent * 100, 2),
        }

    return pd.DataFrame(trades), equity_curve, open_pos

# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────

def plot_results(results):
    n = len(results)
    fig = plt.figure(figsize=(20, n * 4.5 + 5))
    fig.patch.set_facecolor("#0f0f1a")
    fig.suptitle("DCA Accumulate Strategy  |  Entry -15%  |  Add -5%  |  Exit +20% profit",
                 color="white", fontsize=14, fontweight="bold", y=0.995)

    gs_outer = gridspec.GridSpec(n + 1, 1, figure=fig, hspace=0.65)

    # ── Summary table ──
    ax_s = fig.add_subplot(gs_outer[0])
    ax_s.set_facecolor("#0f0f1a")
    ax_s.axis("off")

    rows = []
    for r in results:
        t = r["trades"]
        op = r["open_pos"]
        completed = len(t)
        total_pnl = t["pnl_thb"].sum() if completed else 0
        avg_lots  = t["max_dd_lots"].mean() if completed else "-"
        open_str  = f"{op['lots']} lots / {op['pnl_pct']:+.1f}%" if op else "none"
        rows.append([
            r["symbol"],
            completed,
            f"{total_pnl:+.0f}",
            f"{avg_lots:.1f}" if completed else "-",
            open_str,
        ])

    tbl = ax_s.table(
        cellText=rows,
        colLabels=["Coin", "Completed\nRounds", "Total PnL\n(THB)", "Avg\nLots Used", "Open Position"],
        cellLoc="center", loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.9)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_facecolor("#1a1a2e" if row % 2 == 0 else "#16213e")
        cell.set_text_props(color="white")
        cell.set_edgecolor("#333355")
    ax_s.set_title("Summary", color="white", fontsize=12, pad=10)

    # ── Per-coin rows ──
    for idx, r in enumerate(results):
        gs_in = gridspec.GridSpecFromSubplotSpec(
            1, 3, subplot_spec=gs_outer[idx + 1], wspace=0.38)
        sym = r["symbol"]
        df  = r["df"]
        t   = r["trades"]
        eq  = r["equity_curve"]
        op  = r["open_pos"]

        # ── Chart 1: Price + buy/sell markers ──
        ax1 = fig.add_subplot(gs_in[0])
        ax1.set_facecolor("#0d1117")
        ax1.plot(df.index[30:], df["close"].values[30:], color="#58a6ff", lw=1)

        if len(t):
            # sell markers
            for _, row in t.iterrows():
                ed = row["exit_date"]
                if ed in df.index:
                    ax1.axvline(ed, color="#3fb950", lw=0.8, alpha=0.5)
                    ax1.scatter([ed], [df.loc[ed, "close"]],
                                color="#3fb950", s=50, zorder=5)

        ax1.set_title(f"{sym} — Price  ({len(t)} rounds closed)", color="white", fontsize=9)
        ax1.tick_params(colors="gray", labelsize=7)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b%y"))
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)
        for spine in ax1.spines.values():
            spine.set_edgecolor("#333355")

        # ── Chart 2: PnL per round ──
        ax2 = fig.add_subplot(gs_in[1])
        ax2.set_facecolor("#0d1117")
        if len(t):
            colors = ["#3fb950" if p > 0 else "#f85149" for p in t["pnl_thb"]]
            ax2.bar(range(len(t)), t["pnl_thb"], color=colors, edgecolor="#0d1117")
            ax2.axhline(0, color="white", lw=0.5, alpha=0.4)
            # annotate lots used
            for i, (_, row) in enumerate(t.iterrows()):
                ax2.text(i, row["pnl_thb"] + (50 if row["pnl_thb"] >= 0 else -120),
                         f"{int(row['max_dd_lots'])}L",
                         color="white", fontsize=6, ha="center")
            ax2.set_xlabel("Round #", color="gray", fontsize=8)
            ax2.set_ylabel("PnL (THB)", color="gray", fontsize=8)
        ax2.set_title(f"{sym} — PnL per Round (annotation = lots used)", color="white", fontsize=9)
        ax2.tick_params(colors="gray", labelsize=7)
        for spine in ax2.spines.values():
            spine.set_edgecolor("#333355")

        # ── Chart 3: Equity curve ──
        ax3 = fig.add_subplot(gs_in[2])
        ax3.set_facecolor("#0d1117")
        ax3.plot(eq, color="#58a6ff", lw=1.2)
        ax3.axhline(0, color="white", lw=0.6, ls="--", alpha=0.4)
        ax3.fill_between(range(len(eq)), eq, 0,
                         where=[e >= 0 for e in eq], color="#3fb950", alpha=0.15)
        ax3.fill_between(range(len(eq)), eq, 0,
                         where=[e < 0 for e in eq], color="#f85149", alpha=0.2)

        final = eq[-1] if eq else 0
        open_note = f"  (open: {op['pnl_pct']:+.1f}%)" if op else ""
        ax3.set_title(f"{sym} — Equity  Final {final:+.0f} THB{open_note}",
                      color="white", fontsize=9)
        ax3.tick_params(colors="gray", labelsize=7)
        for spine in ax3.spines.values():
            spine.set_edgecolor("#333355")

    plt.savefig("dca_result.png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("Saved -> dca_result.png")
    plt.show()

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    print("Fetching data from CoinGecko...")
    results = []
    for sym, cg_id in COINS.items():
        print(f"  {sym}...", end=" ", flush=True)
        try:
            df = fetch_ohlcv(cg_id, days=365)
            if len(df) < 200:
                print("not enough data")
                continue
            trades, eq_curve, open_pos = backtest_dca(df)
            completed = len(trades)
            total_pnl = trades["pnl_thb"].sum() if completed else 0
            print(f"{completed} rounds | PnL {total_pnl:+.0f} THB", end="")
            if open_pos:
                print(f" | open {open_pos['lots']} lots {open_pos['pnl_pct']:+.1f}%", end="")
            print()
            results.append({
                "symbol": sym, "df": df,
                "trades": trades, "equity_curve": eq_curve,
                "open_pos": open_pos,
            })
        except Exception as e:
            print(f"ERROR: {e}")
        time.sleep(2.5)

    if not results:
        print("No data")
        return

    print("\nPlotting...")
    plot_results(results)

if __name__ == "__main__":
    main()
