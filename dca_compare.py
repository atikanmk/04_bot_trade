"""
DCA Strategy Comparison — Version A vs B vs C
==============================================
A: Exit when price +10% from last buy price
B: Exit when total portfolio profit >= 10%
C: B + RSI<35 entry filter + 90-day time stop + EMA200 filter
"""

import requests, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates
warnings.filterwarnings("ignore")

COINS = {
    "BTC":  "bitcoin",
    "ETH":  "ethereum",
    "BNB":  "binancecoin",
    "XRP":  "ripple",
    "ADA":  "cardano",
    "SOL":  "solana",
}

FEE      = 0.0025
LOT_BASE = 1000.0
MAX_LOTS = 7          # max ~15,000 THB per coin
TIME_STOP = 90        # days (Version C only)

# ──────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────

def fetch(cg_id, days=365):
    r = requests.get(
        f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart",
        params={"vs_currency": "thb", "days": days, "interval": "daily"},
        timeout=15)
    r.raise_for_status()
    prices = r.json()["prices"]
    df = pd.DataFrame(prices, columns=["ts", "close"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    df = df.set_index("date")[["close"]]
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    # RSI-14
    delta = df["close"].diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))
    return df

# ──────────────────────────────────────────────
# Engine
# ──────────────────────────────────────────────

def run(df, version="A"):
    closes  = df["close"].values
    rsi_arr = df["rsi"].values
    ema200  = df["ema200"].values
    dates   = df.index
    n       = len(closes)

    trades, eq_curve = [], []
    lots, total_spent, total_coins = [], 0.0, 0.0
    last_buy_px, entry_day = None, None
    cash = 0.0

    def do_buy(i, lot_num):
        nonlocal total_spent, total_coins, last_buy_px, entry_day
        lot_size = LOT_BASE * (1.25 ** lot_num)
        qty = lot_size * (1 - FEE) / closes[i]
        lots.append((closes[i], qty, lot_size))
        total_spent += lot_size
        total_coins += qty
        last_buy_px  = closes[i]
        if entry_day is None:
            entry_day = i

    def do_sell(i, reason):
        nonlocal total_spent, total_coins, last_buy_px, entry_day, cash
        px       = closes[i]
        sell_val = total_coins * px * (1 - FEE)
        pnl      = sell_val - total_spent
        cash    += pnl
        trades.append({
            "exit_date":  dates[i],
            "lots":       len(lots),
            "spent":      round(total_spent, 2),
            "sell_val":   round(sell_val, 2),
            "pnl_thb":    round(pnl, 2),
            "pnl_pct":    round(pnl / total_spent * 100, 2),
            "hold_days":  i - entry_day,
            "reason":     reason,
        })
        lots.clear()
        total_spent = total_coins = 0.0
        last_buy_px = entry_day = None

    for i in range(30, n):
        px          = closes[i]
        recent_high = closes[i-30:i].max()
        drop_high   = (px - recent_high) / recent_high * 100
        in_pos      = len(lots) > 0

        if not in_pos:
            entry_ok = drop_high <= -15
            if version == "C":
                # เพิ่ม RSI filter + EMA200 filter
                rsi_ok  = rsi_arr[i] < 35 if not np.isnan(rsi_arr[i]) else False
                ema_ok  = px > ema200[i] * 0.60  # ไม่ต่ำกว่า EMA200 เกิน 40%
                entry_ok = entry_ok and rsi_ok and ema_ok
            if entry_ok:
                do_buy(i, 0)
        else:
            # Add more
            if len(lots) < MAX_LOTS:
                if (px - last_buy_px) / last_buy_px * 100 <= -5:
                    do_buy(i, len(lots))

            # ── Exit conditions ──
            curr_val   = total_coins * px * (1 - FEE)
            port_profit = (curr_val - total_spent) / total_spent * 100

            if version == "A":
                if px >= last_buy_px * 1.10:
                    do_sell(i, "TP+10%_lastbuy")

            elif version == "B":
                if port_profit >= 10:
                    do_sell(i, "TP+10%_portfolio")

            elif version == "C":
                if port_profit >= 10:
                    do_sell(i, "TP")
                elif entry_day and (i - entry_day) >= TIME_STOP:
                    do_sell(i, "TIME90d")

        # Equity
        if len(lots) > 0:
            eq_curve.append(cash + total_coins * closes[i] - total_spent)
        else:
            eq_curve.append(cash)

    # Open position stats
    open_pos = None
    if len(lots) > 0:
        curr = total_coins * closes[-1] * (1 - FEE)
        open_pos = {
            "lots":    len(lots),
            "spent":   round(total_spent, 2),
            "pnl_pct": round((curr - total_spent) / total_spent * 100, 2),
        }

    return pd.DataFrame(trades), eq_curve, open_pos

# ──────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────

COLORS = {"A": "#ff7b72", "B": "#ffa657", "C": "#3fb950"}
LABELS = {
    "A": "A: +10% last buy",
    "B": "B: +10% portfolio",
    "C": "C: +10% port + RSI + 90d stop",
}

def plot(all_data):
    coins   = list(all_data.keys())
    versions = ["A", "B", "C"]
    n = len(coins)

    fig = plt.figure(figsize=(22, n * 5 + 6))
    fig.patch.set_facecolor("#0f0f1a")
    fig.suptitle("DCA Strategy Comparison  |  A vs B vs C",
                 color="white", fontsize=15, fontweight="bold", y=0.999)

    gs_outer = gridspec.GridSpec(n + 1, 1, figure=fig, hspace=0.65)

    # ── Summary table ──
    ax_s = fig.add_subplot(gs_outer[0])
    ax_s.axis("off"); ax_s.set_facecolor("#0f0f1a")

    rows = []
    for sym in coins:
        row = [sym]
        for v in versions:
            t  = all_data[sym][v]["trades"]
            op = all_data[sym][v]["open_pos"]
            eq = all_data[sym][v]["equity"]
            total_pnl  = t["pnl_thb"].sum() if len(t) else 0
            rounds     = len(t)
            open_str   = f"{op['lots']}L {op['pnl_pct']:+.0f}%" if op else "-"
            row += [f"{rounds}r / {total_pnl:+.0f}฿", open_str]
        rows.append(row)

    col_labels = ["Coin",
                  "A: rounds/PnL", "A: open",
                  "B: rounds/PnL", "B: open",
                  "C: rounds/PnL", "C: open"]
    tbl = ax_s.table(cellText=rows, colLabels=col_labels,
                     cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1, 2.0)
    col_clrs = ["#0d1117",
                "#2d1b1b", "#2d1b1b",
                "#1b2210", "#1b2210",
                "#0d2218", "#0d2218"]
    for (row, col), cell in tbl.get_celld().items():
        cell.set_facecolor(col_clrs[col] if row > 0 else "#1a1a2e")
        cell.set_text_props(color="white"); cell.set_edgecolor("#333355")
    ax_s.set_title("Summary — Completed Rounds / Total PnL / Open Position",
                   color="white", fontsize=11, pad=8)

    # ── Per-coin rows ──
    for idx, sym in enumerate(coins):
        gs_in = gridspec.GridSpecFromSubplotSpec(
            1, 3, subplot_spec=gs_outer[idx + 1], wspace=0.38)

        df = all_data[sym]["df"]

        # Chart 1: Price + sell markers (all versions)
        ax1 = fig.add_subplot(gs_in[0])
        ax1.set_facecolor("#0d1117")
        ax1.plot(df.index[30:], df["close"].values[30:],
                 color="#58a6ff", lw=1, alpha=0.8)
        for v in versions:
            t = all_data[sym][v]["trades"]
            if len(t):
                for _, row in t.iterrows():
                    ed = row["exit_date"]
                    if ed in df.index:
                        ax1.axvline(ed, color=COLORS[v], lw=0.7, alpha=0.4)
        # legend proxy
        from matplotlib.lines import Line2D
        handles = [Line2D([0],[0], color=COLORS[v], lw=1.5, label=LABELS[v])
                   for v in versions]
        ax1.legend(handles=handles, fontsize=6, facecolor="#0d1117",
                   labelcolor="white", loc="upper right", framealpha=0.7)
        ax1.set_title(f"{sym} — Price + Exit Points", color="white", fontsize=9)
        ax1.tick_params(colors="gray", labelsize=7)
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b%y"))
        ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30)
        for sp in ax1.spines.values(): sp.set_edgecolor("#333355")

        # Chart 2: PnL per round (grouped bar)
        ax2 = fig.add_subplot(gs_in[1])
        ax2.set_facecolor("#0d1117")
        max_rounds = max(len(all_data[sym][v]["trades"]) for v in versions)
        if max_rounds > 0:
            bw = 0.28
            for vi, v in enumerate(versions):
                t = all_data[sym][v]["trades"]
                if len(t) == 0:
                    continue
                xs = np.arange(len(t)) + vi * bw
                clrs = [COLORS[v] if p >= 0 else "#f85149" for p in t["pnl_thb"]]
                ax2.bar(xs, t["pnl_thb"], width=bw, color=clrs,
                        edgecolor="#0d1117", label=LABELS[v])
            ax2.axhline(0, color="white", lw=0.5, alpha=0.4)
            ax2.set_xlabel("Round #", color="gray", fontsize=7)
            ax2.set_ylabel("PnL (THB)", color="gray", fontsize=7)
        ax2.set_title(f"{sym} — PnL per Round", color="white", fontsize=9)
        ax2.tick_params(colors="gray", labelsize=7)
        for sp in ax2.spines.values(): sp.set_edgecolor("#333355")

        # Chart 3: Equity curves
        ax3 = fig.add_subplot(gs_in[2])
        ax3.set_facecolor("#0d1117")
        for v in versions:
            eq = all_data[sym][v]["equity"]
            ax3.plot(eq, color=COLORS[v], lw=1.2, label=LABELS[v], alpha=0.9)
        ax3.axhline(0, color="white", lw=0.5, ls="--", alpha=0.4)
        ax3.fill_between(range(len(all_data[sym]["C"]["equity"])),
                         all_data[sym]["C"]["equity"], 0,
                         where=[e >= 0 for e in all_data[sym]["C"]["equity"]],
                         color="#3fb950", alpha=0.08)
        ax3.fill_between(range(len(all_data[sym]["C"]["equity"])),
                         all_data[sym]["C"]["equity"], 0,
                         where=[e < 0 for e in all_data[sym]["C"]["equity"]],
                         color="#f85149", alpha=0.08)
        finals = {v: all_data[sym][v]["equity"][-1] for v in versions}
        title_str = "  ".join([f"{v}:{finals[v]:+.0f}" for v in versions])
        ax3.set_title(f"{sym} — Equity  [{title_str}] THB",
                      color="white", fontsize=8)
        ax3.legend(fontsize=6, facecolor="#0d1117", labelcolor="white",
                   loc="lower left", framealpha=0.6)
        ax3.tick_params(colors="gray", labelsize=7)
        for sp in ax3.spines.values(): sp.set_edgecolor("#333355")

    plt.savefig("dca_compare.png", dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print("Saved -> dca_compare.png")
    plt.show()

# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

def main():
    print("Fetching data...")
    all_data = {}
    for sym, cg_id in COINS.items():
        print(f"  {sym}...", end=" ", flush=True)
        try:
            df = fetch(cg_id, days=365)
            if len(df) < 200:
                print("skip"); continue
            results = {"df": df}
            for v in ["A", "B", "C"]:
                t, eq, op = run(df.copy(), version=v)
                results[v] = {"trades": t, "equity": eq, "open_pos": op}
                pnl = t["pnl_thb"].sum() if len(t) else 0
                print(f"{v}:{len(t)}r/{pnl:+.0f}", end="  ")
            all_data[sym] = results
            print()
        except Exception as e:
            print(f"ERROR: {e}")
        time.sleep(2.5)

    if not all_data:
        print("No data"); return

    # ── Print detailed summary ──
    print("\n" + "="*65)
    print(f"{'Coin':<6} {'Ver':<4} {'Rounds':>7} {'PnL(THB)':>10} "
          f"{'Win%':>6} {'AvgPnL':>8} {'Open':>16}")
    print("="*65)
    for sym, data in all_data.items():
        for v in ["A","B","C"]:
            t  = data[v]["trades"]
            op = data[v]["open_pos"]
            if len(t):
                wr  = (t["pnl_thb"] > 0).mean() * 100
                avg = t["pnl_thb"].mean()
                tot = t["pnl_thb"].sum()
            else:
                wr = avg = tot = 0
            op_str = f"{op['lots']}lots {op['pnl_pct']:+.1f}%" if op else "-"
            marker = " <--" if v == "C" else ""
            print(f"{sym:<6} {v:<4} {len(t):>7} {tot:>10.0f} "
                  f"{wr:>6.0f} {avg:>8.0f} {op_str:>16}{marker}")
        print("-"*65)

    print("\nPlotting...")
    plot(all_data)

if __name__ == "__main__":
    main()
