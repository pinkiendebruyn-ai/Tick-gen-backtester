import numpy as np
import pandas as pd


def _simulate(work, leverage, commission_per_unit, slippage_ticks,
              risk_per_trade, initial_capital, overnight_swap_pct):
    capital = initial_capital
    equity_records = [(work.index[0], capital)] if len(work) else []
    trades = []
    in_pos = False
    side = 0
    entry_price = 0.0
    entry_idx = None
    stop = 0.0
    tp = 0.0
    units = 0.0
    last_swap_date = None

    for i in range(len(work)):
        row = work.iloc[i]
        price_close = float(row["close"])
        bid_close = float(row["bid_close"])
        ask_close = float(row["ask_close"])
        sig = int(row["signal"]) if not pd.isna(row["signal"]) else 0
        sl = row["stop_loss"]
        tpv = row["take_profit"]

        if in_pos:
            if last_swap_date is not None and row.name.date() > last_swap_date:
                capital -= overnight_swap_pct * abs(units) * price_close
                last_swap_date = row.name.date()

            if not pd.isna(sl):
                if side == 1:
                    if float(sl) > stop:
                        stop = float(sl)
                else:
                    if float(sl) < stop:
                        stop = float(sl)
            if not pd.isna(tpv):
                tp = float(tpv)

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
                in_pos = False
                side = 0
                last_swap_date = None

        if not in_pos and sig != 0:
            avg_spread = float(row["avg_spread"]) if "avg_spread" in work.columns and not pd.isna(row["avg_spread"]) else 0.0
            atr_val = float(row["atr_14"]) if not pd.isna(row["atr_14"]) else 0.0
            if atr_val <= 0 or (avg_spread + slippage_ticks * 2.0) > 0.25 * atr_val:
                pass
            else:
                if sig == 1:
                    entry_price = ask_close + slippage_ticks
                    if pd.isna(sl) or pd.isna(tpv):
                        pass
                    else:
                        stop = float(sl)
                        tp = float(tpv)
                        if stop < entry_price < tp:
                            stop_dist = entry_price - stop
                            if stop_dist > 0:
                                effective_risk = risk_per_trade * min(leverage, 3.0)
                                units = (capital * effective_risk) / stop_dist
                                max_units = (capital * leverage) / max(entry_price, 1e-9)
                                if units > max_units:
                                    units = max_units
                                if units > 0:
                                    in_pos = True
                                    side = sig
                                    entry_idx = i
                                    last_swap_date = work.index[i].date()
                else:
                    entry_price = bid_close - slippage_ticks
                    if pd.isna(sl) or pd.isna(tpv):
                        pass
                    else:
                        stop = float(sl)
                        tp = float(tpv)
                        if tp < entry_price < stop:
                            stop_dist = stop - entry_price
                            if stop_dist > 0:
                                effective_risk = risk_per_trade * min(leverage, 3.0)
                                units = (capital * effective_risk) / stop_dist
                                max_units = (capital * leverage) / max(entry_price, 1e-9)
                                if units > max_units:
                                    units = max_units
                                if units > 0:
                                    in_pos = True
                                    side = sig
                                    entry_idx = i
                                    last_swap_date = work.index[i].date()

        # trailing updates for open position even on no-exit bar
        if in_pos:
            cur_sl = row["stop_loss"]
            cur_tp = row["take_profit"]
            if not pd.isna(cur_sl):
                if side == 1 and float(cur_sl) > stop:
                    stop = float(cur_sl)
                elif side == -1 and float(cur_sl) < stop:
                    stop = float(cur_sl)
            if not pd.isna(cur_tp):
                tp = float(cur_tp)

        unreal = 0.0
        if in_pos:
            if side == 1:
                unreal = (price_close - entry_price) * units
            else:
                unreal = (entry_price - price_close) * units
        equity_records.append((work.index[i], capital + unreal))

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
        equity_records.append((work.index[-1], capital))

    trades_df = pd.DataFrame(trades)
    total_trades = len(trades_df)
    if total_trades > 0:
        wins = int((trades_df["pnl"] > 0).sum())
        win_rate = wins / total_trades * 100.0
        gross_profit = float(trades_df.loc[trades_df["pnl"] > 0, "pnl"].sum())
        gross_loss = float(-trades_df.loc[trades_df["pnl"] <= 0, "pnl"].sum())
        if gross_loss == 0:
            profit_factor = 99.99
        else:
            profit_factor = gross_profit / gross_loss
    else:
        win_rate = 0.0
        profit_factor = 0.0

    eq_df = pd.DataFrame(equity_records, columns=["ts", "equity"]).set_index("ts")
    if len(eq_df) > 1:
        n_days = len(np.unique(eq_df.index.date))
        if n_days >= 5:
            daily_eq = eq_df["equity"].resample("1D").last().dropna()
            rets = daily_eq.pct_change().dropna()
            ann = np.sqrt(252)
        else:
            rets = eq_df["equity"].pct_change().dropna()
            bars_per_day = len(eq_df) / max(n_days, 1)
            ann = np.sqrt(252 * bars_per_day)
        if len(rets) > 1 and float(rets.std(ddof=1)) > 0:
            sharpe = float(rets.mean() / rets.std(ddof=1) * ann)
        else:
            sharpe = 0.0
    else:
        sharpe = 0.0
    if total_trades < 5:
        sharpe = 0.0

    eq_arr = eq_df["equity"].to_numpy(dtype=float) if len(eq_df) else np.array([initial_capital])
    peak = np.maximum.accumulate(eq_arr)
    dd = (eq_arr - peak) / (peak + 1e-9)
    max_dd = float(-dd.min() * 100.0) if len(dd) else 0.0

    buy_hold_return = (float(work["close"].iloc[-1]) / float(work["close"].iloc[0]) - 1.0) * 100.0 if len(work) else 0.0
    net_return = (capital / initial_capital - 1.0) * 100.0

    metrics = {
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


def run_backtest(bars: pd.DataFrame, strategy, timeframe: str = "1min",
                 leverage: float = 1.0, commission_per_unit: float = 0.02,
                 slippage_ticks: float = 0.01, risk_per_trade: float = 0.01,
                 initial_capital: float = 100000.0, asset=None,
                 session_hours=(9, 16), overnight_swap_pct: float = 0.0,
                 train_test_split: float = 0.70):
    sig_df = strategy.generate_signals(bars)
    work = bars.copy()
    work["signal"] = sig_df["signal"].values
    work["stop_loss"] = sig_df["stop_loss"].values
    work["take_profit"] = sig_df["take_profit"].values

    split_idx = int(len(work) * train_test_split)
    is_work = work.iloc[:split_idx].copy()
    oos_work = work.iloc[split_idx:].copy()

    full_metrics, full_trades = _simulate(work, leverage, commission_per_unit, slippage_ticks,
                                           risk_per_trade, initial_capital, overnight_swap_pct)
    is_metrics, is_trades = _simulate(is_work, leverage, commission_per_unit, slippage_ticks,
                                       risk_per_trade, initial_capital, overnight_swap_pct)
    oos_metrics, oos_trades = _simulate(oos_work, leverage, commission_per_unit, slippage_ticks,
                                         risk_per_trade, initial_capital, overnight_swap_pct)

    metrics = {
        "asset": asset if asset is not None else "NA",
        "strategy": strategy.__class__.__name__,
        "timeframe": timeframe,
        "leverage": leverage,
    }
    metrics.update(full_metrics)
    metrics["is_sharpe"] = is_metrics["sharpe_ratio"]
    metrics["is_return_pct"] = is_metrics["net_return_pct"]
    metrics["is_trades"] = is_metrics["total_trades"]
    metrics["oos_sharpe"] = oos_metrics["sharpe_ratio"]
    metrics["oos_return_pct"] = oos_metrics["net_return_pct"]
    metrics["oos_trades"] = oos_metrics["total_trades"]
    metrics["oos_profit_factor"] = oos_metrics["profit_factor"]
    metrics["oos_max_drawdown_pct"] = oos_metrics["max_drawdown_pct"]

    return metrics, oos_trades
