import numpy as np
import pandas as pd


def run_backtest(bars: pd.DataFrame, strategy, timeframe: str = "1min",
                 leverage: float = 1.0, commission_per_unit: float = 0.02,
                 slippage_ticks: float = 0.01, risk_per_trade: float = 0.01,
                 initial_capital: float = 100000.0, asset=None,
                 session_hours=(9, 16), overnight_swap_pct: float = 0.0):
    sig_df = strategy.generate_signals(bars)
    work = bars.copy()
    work["signal"] = sig_df["signal"].values
    work["stop_loss"] = sig_df["stop_loss"].values
    work["take_profit"] = sig_df["take_profit"].values

    capital = initial_capital
    equity = [capital]
    trades = []
    in_pos = False
    last_swap_date = None
    side = 0  # 1 long, -1 short
    entry_price = 0.0
    entry_idx = None
    stop = 0.0
    tp = 0.0
    units = 0.0
    entry_capital = capital

    for i in range(len(work)):
        row = work.iloc[i]
        price_close = float(row["close"])
        bid_close = float(row["bid_close"])
        ask_close = float(row["ask_close"])
        sig = int(row["signal"]) if not pd.isna(row["signal"]) else 0
        sl = row["stop_loss"]
        tpv = row["take_profit"]
        atr = float(row["atr_14"]) if not pd.isna(row["atr_14"]) else 0.0

        # update trailing stop/tp if in position
        if in_pos:
            if not pd.isna(sl):
                if side == 1:
                    if float(sl) > stop:
                        stop = float(sl)
                else:
                    if float(sl) < stop:
                        stop = float(sl)
            if not pd.isna(tpv):
                tp = float(tpv)

            # overnight swap deduction on session/day rollover
            if last_swap_date is not None and row.name.date() > last_swap_date:
                swap_cost = overnight_swap_pct * abs(units) * price_close
                capital -= swap_cost
                last_swap_date = row.name.date()
            exit_price = None
            if side == 1:
                exec_px = bid_close - slippage_ticks
                if exec_px <= stop or exec_px >= tp or sig == -1:
                    exit_price = exec_px
            else:
                exec_px = ask_close + slippage_ticks
                if exec_px >= stop or exec_px <= tp or sig == 1:
                    exit_price = exec_px

            if exit_price is not None:
                if side == 1:
                    pnl = (exit_price - entry_price) * units
                else:
                    pnl = (entry_price - exit_price) * units
                cost = commission_per_unit * units
                capital += pnl - cost
                trades.append({
                    "entry_time": work.index[entry_idx],
                    "exit_time": work.index[i],
                    "side": "long" if side == 1 else "short",
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "units": units,
                    "pnl": pnl - cost,
                    "capital_after": capital,
                })
                equity.append(capital)
                in_pos = False
                side = 0

        if not in_pos and sig != 0:
            avg_spread = float(row["avg_spread"]) if "avg_spread" in work.columns and not pd.isna(row["avg_spread"]) else 0.0
            atr_val = float(row["atr_14"]) if not pd.isna(row["atr_14"]) else 0.0
            if atr_val <= 0 or (avg_spread + slippage_ticks * 2.0) > 0.25 * atr_val:
                continue
            if sig == 1:
                entry_price = ask_close + slippage_ticks
                if pd.isna(sl) or pd.isna(tpv):
                    continue
                stop = float(sl)
                tp = float(tpv)
                if not (stop < entry_price < tp):
                    continue
                stop_dist = entry_price - stop
            else:
                entry_price = bid_close - slippage_ticks
                if pd.isna(sl) or pd.isna(tpv):
                    continue
                stop = float(sl)
                tp = float(tpv)
                if not (tp < entry_price < stop):
                    continue
                stop_dist = stop - entry_price

            if stop_dist <= 0:
                continue
            risk_amount = capital * risk_per_trade
            units = risk_amount / stop_dist
            # leverage cap
            max_units = (capital * leverage) / max(entry_price, 1e-9)
            if units > max_units:
                units = max_units
            if units <= 0:
                continue
            in_pos = True
            side = sig
            entry_idx = i
            last_swap_date = work.index[i].date()
            entry_capital = capital

    # close open position at last bar if any
    if in_pos:
        row = work.iloc[-1]
        if side == 1:
            exit_price = float(row["bid_close"]) - slippage_ticks
            pnl = (exit_price - entry_price) * units
        else:
            exit_price = float(row["ask_close"]) + slippage_ticks
            pnl = (entry_price - exit_price) * units
        cost = commission_per_unit * units
        capital += pnl - cost
        trades.append({
            "entry_time": work.index[entry_idx],
            "exit_time": work.index[-1],
            "side": "long" if side == 1 else "short",
            "entry_price": entry_price,
            "exit_price": exit_price,
            "units": units,
            "pnl": pnl - cost,
            "capital_after": capital,
        })
        equity.append(capital)

    trades_df = pd.DataFrame(trades)
    total_trades = len(trades_df)
    if total_trades > 0:
        wins = (trades_df["pnl"] > 0).sum()
        win_rate = wins / total_trades * 100.0
        gross_profit = trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum()
        gross_loss = -trades_df.loc[trades_df["pnl"] <= 0, "pnl"].sum()
        profit_factor = gross_profit / (gross_loss + 1e-9)
    else:
        win_rate = 0.0
        profit_factor = 0.0

    # max drawdown
    eq = np.array(equity, dtype=float)
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / (peak + 1e-9)
    max_dd = -dd.min() * 100.0 if len(dd) else 0.0

    # sharpe
    if total_trades > 1:
        rets = trades_df["pnl"].values / initial_capital
        sharpe = (rets.mean() / (rets.std(ddof=1) + 1e-12)) * np.sqrt(252)
    else:
        sharpe = 0.0

    buy_hold_return = (float(work["close"].iloc[-1]) / float(work["close"].iloc[0]) - 1.0) * 100.0
    net_return = (capital / initial_capital - 1.0) * 100.0

    metrics = {
        "asset": asset if asset is not None else "NA",
        "strategy": strategy.__class__.__name__,
        "timeframe": timeframe,
        "leverage": leverage,
        "final_capital": capital,
        "net_return_pct": net_return,
        "buy_hold_return_pct": buy_hold_return,
        "total_trades": total_trades,
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown_pct": max_dd,
        "sharpe_ratio": sharpe,
    }
    return metrics, trades_df
