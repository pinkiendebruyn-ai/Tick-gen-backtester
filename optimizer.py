import itertools
import warnings

import numpy as np
import optuna
import pandas as pd

from backtester import run_backtest
from strategies.obi_momentum import OBIMomentum
from strategies.vwap_reversion import VWAPReversion
from strategies.cvd_divergence import CVDDivergence
from strategies.orb_breakout import OpeningRangeBreakout
from strategies.ut_bot_atr import UTBotATR
from strategies.squeeze_momentum import SqueezeMomentum
from strategies.liquidity_sweep import LiquiditySweepReversal
from strategies.ema_ribbon_pullback import EMARibbonPullback
from strategies.bollinger_keltner_fade import BollingerMeanReversion
from strategies.macd_delta_cross import MACDOrderFlowCross
from strategies.supertrend_scalp import SuperTrendScalp
from strategies.keltner_breakout import KeltnerChannelBreakout

STRATEGY_MAP = {
    "OBIMomentum": OBIMomentum,
    "VWAPReversion": VWAPReversion,
    "CVDDivergence": CVDDivergence,
    "OpeningRangeBreakout": OpeningRangeBreakout,
    "UTBotATR": UTBotATR,
    "SqueezeMomentum": SqueezeMomentum,
    "LiquiditySweepReversal": LiquiditySweepReversal,
    "EMARibbonPullback": EMARibbonPullback,
    "BollingerMeanReversion": BollingerMeanReversion,
    "MACDOrderFlowCross": MACDOrderFlowCross,
    "SuperTrendScalp": SuperTrendScalp,
    "KeltnerChannelBreakout": KeltnerChannelBreakout,
}

DEFAULT_PARAMS = {
    "OBIMomentum": {"adx_threshold": 20, "cmf_threshold": 0.05, "obi_threshold": 0.1, "sl_atr_mult": 1.5, "tp_atr_mult": 3.0},
    "VWAPReversion": {"atr_ext": 2.0, "rsi_low": 28, "rsi_high": 72, "sl_atr_mult": 1.5, "tp_atr_mult": 2.0},
    "CVDDivergence": {"pivot_lookback": 10, "sl_atr_mult": 2.0, "tp_atr_mult": 4.0},
    "OpeningRangeBreakout": {"vol_mult": 1.3, "sl_atr_mult": 1.5, "tp_atr_mult": 2.0, "or_minutes": 30},
    "UTBotATR": {"key_value": 2.0, "atr_period": 10, "tp_atr_mult": 3.0},
    "SqueezeMomentum": {"bb_std": 2.0, "kc_mult": 1.5, "sl_atr_mult": 1.5, "tp_atr_mult": 3.0},
    "LiquiditySweepReversal": {"swing_lookback": 20, "delta_mult": 1.5, "sl_atr_mult": 1.5, "tp_atr_mult": 2.0},
    "EMARibbonPullback": {"adx_threshold": 20, "cmf_threshold": 0.0, "rsi_pullback": 52, "rsi_short": 48, "sl_atr_mult": 1.5, "tp_atr_mult": 3.0},
    "BollingerMeanReversion": {"bb_std": 2.5, "adx_max": 22, "sl_atr_mult": 1.5, "tp_atr_mult": 2.0},
    "MACDOrderFlowCross": {"fast_ema": 12, "slow_ema": 26, "signal_ema": 9, "obi_threshold": 0.1, "sl_atr_mult": 1.5, "tp_atr_mult": 3.0},
    "SuperTrendScalp": {"atr_period": 10, "multiplier": 3.0, "tp_atr_mult": 3.0},
    "KeltnerChannelBreakout": {"kc_mult": 2.0, "vol_mult": 1.3, "sl_atr_mult": 1.5, "tp_atr_mult": 3.0},
}

TUNABLES = {
    "OBIMomentum": ["adx_threshold", "cmf_threshold"],
    "VWAPReversion": ["atr_ext", "rsi_low"],
    "CVDDivergence": ["pivot_lookback", "sl_atr_mult"],
    "OpeningRangeBreakout": ["vol_mult", "or_minutes"],
    "UTBotATR": ["key_value", "atr_period"],
    "SqueezeMomentum": ["bb_std", "kc_mult"],
    "LiquiditySweepReversal": ["swing_lookback", "delta_mult"],
    "EMARibbonPullback": ["adx_threshold", "rsi_pullback"],
    "BollingerMeanReversion": ["bb_std", "adx_max"],
    "MACDOrderFlowCross": ["fast_ema", "obi_threshold"],
    "SuperTrendScalp": ["atr_period", "multiplier"],
    "KeltnerChannelBreakout": ["kc_mult", "vol_mult"],
}

BAYESIAN_RANGES = {
    "adx_threshold": ("int", 10, 40, 1),
    "cmf_threshold": ("float", 0.01, 0.2, 0.01),
    "obi_threshold": ("float", 0.05, 0.3, 0.05),
    "atr_ext": ("float", 1.0, 4.0, 0.1),
    "rsi_low": ("int", 20, 40, 1),
    "rsi_high": ("int", 60, 80, 1),
    "pivot_lookback": ("int", 5, 20, 1),
    "vol_mult": ("float", 1.0, 2.0, 0.1),
    "or_minutes": ("int", 15, 60, 5),
    "key_value": ("float", 1.0, 4.0, 0.1),
    "atr_period": ("int", 5, 20, 1),
    "bb_std": ("float", 1.5, 3.5, 0.1),
    "kc_mult": ("float", 1.0, 3.0, 0.1),
    "swing_lookback": ("int", 10, 40, 1),
    "delta_mult": ("float", 1.0, 3.0, 0.1),
    "rsi_pullback": ("int", 40, 60, 1),
    "rsi_short": ("int", 40, 60, 1),
    "adx_max": ("int", 15, 35, 1),
    "fast_ema": ("int", 8, 16, 1),
    "slow_ema": ("int", 20, 30, 1),
    "signal_ema": ("int", 5, 12, 1),
    "multiplier": ("float", 2.0, 5.0, 0.1),
    "sl_atr_mult": ("float", 0.5, 5.0, 0.1),
    "tp_atr_mult": ("float", 0.5, 8.0, 0.1),
}

GRID_VALUES = {
    "adx_threshold": [15, 20, 25, 30],
    "cmf_threshold": [0.03, 0.05, 0.08, 0.1],
    "obi_threshold": [0.05, 0.1, 0.15, 0.2],
    "atr_ext": [1.5, 2.0, 2.5, 3.0],
    "rsi_low": [24, 28, 32],
    "rsi_high": [68, 72, 76],
    "pivot_lookback": [5, 10, 15, 20],
    "vol_mult": [1.1, 1.3, 1.5],
    "or_minutes": [15, 30, 45, 60],
    "key_value": [1.5, 2.0, 2.5, 3.0],
    "atr_period": [7, 10, 14, 20],
    "bb_std": [1.8, 2.0, 2.2, 2.5],
    "kc_mult": [1.2, 1.5, 1.8, 2.0],
    "swing_lookback": [10, 20, 30, 40],
    "delta_mult": [1.2, 1.5, 1.8, 2.0],
    "rsi_pullback": [48, 52, 56],
    "rsi_short": [44, 48, 52],
    "adx_max": [18, 22, 26, 30],
    "fast_ema": [8, 10, 12, 14],
    "slow_ema": [20, 24, 26, 30],
    "signal_ema": [7, 9, 11],
    "multiplier": [2.5, 3.0, 3.5, 4.0],
    "sl_atr_mult": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0],
    "tp_atr_mult": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0],
}


def _make_strategy(strategy_name, params, session_start_hour=None):
    cls = STRATEGY_MAP[strategy_name]
    if strategy_name == "OpeningRangeBreakout":
        return cls(session_start_hour=session_start_hour if session_start_hour is not None else 9, params=params)
    if strategy_name == "UTBotATR":
        return cls(params=params, key_value=params.get("key_value"), atr_period=params.get("atr_period"))
    if strategy_name == "SuperTrendScalp":
        return cls(params=params, atr_period=params.get("atr_period"), multiplier=params.get("multiplier"))
    return cls(params=params)


def _evaluate(bars, strategy_name, params, timeframe, leverage, asset, profile, cost_gate_ratio=0.25, risk_per_trade=0.01):
    session_start = profile["session_hours"][0]
    strategy = _make_strategy(strategy_name, params, session_start)
    metrics, _ = run_backtest(
        bars,
        strategy,
        timeframe=timeframe,
        leverage=leverage,
        commission_per_unit=profile["commission_per_unit"],
        slippage_ticks=profile["slippage_ticks"],
        risk_per_trade=risk_per_trade,
        initial_capital=100000.0,
        asset=asset,
        session_hours=profile["session_hours"],
        overnight_swap_pct=profile["overnight_swap_pct"],
        sl_atr_mult=params.get("sl_atr_mult"),
        tp_atr_mult=params.get("tp_atr_mult"),
        cost_gate_ratio=cost_gate_ratio,
    )
    oos_trades = metrics.get("oos_trades", 0)
    oos_dd = metrics.get("oos_max_drawdown_pct", 0)
    if oos_trades < 10 or oos_dd > 25:
        score = -999.0
    else:
        score = 0.7 * metrics.get("oos_sharpe", 0.0) + 0.3 * metrics.get("is_sharpe", 0.0)
    metrics["robustness_score"] = score
    return metrics, score


def run_parameter_optimization(
    bars,
    strategy_name,
    asset,
    timeframe,
    leverage,
    profile,
    method="Bayesian (Optuna TPE)",
    max_trials=50,
    cost_gate_ratio=0.25,
    risk_per_trade=0.01,
    progress_callback=None,
):
    if strategy_name not in STRATEGY_MAP:
        raise ValueError(f"Unknown strategy: {strategy_name}")

    base_params = dict(DEFAULT_PARAMS.get(strategy_name, {}))
    tunables = TUNABLES.get(strategy_name, [])[:2]
    param_names = ["sl_atr_mult", "tp_atr_mult"] + tunables

    results = []

    def record(params, metrics, score, trial_number):
        row = {"trial": trial_number}
        for name in param_names:
            row[name] = params.get(name)
        row.update(
            {
                "is_sharpe": metrics.get("is_sharpe", 0.0),
                "oos_sharpe": metrics.get("oos_sharpe", 0.0),
                "oos_return_pct": metrics.get("oos_return_pct", 0.0),
                "oos_profit_factor": metrics.get("oos_profit_factor", 0.0),
                "oos_win_rate_pct": metrics.get("win_rate_pct", 0.0),
                "oos_max_drawdown_pct": metrics.get("oos_max_drawdown_pct", 0.0),
                "oos_trades": metrics.get("oos_trades", 0),
                "robustness_score": score,
            }
        )
        results.append(row)

    if method.startswith("Bayesian"):
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = dict(base_params)
            params["sl_atr_mult"] = trial.suggest_float("sl_atr_mult", 0.5, 5.0, step=0.1)
            params["tp_atr_mult"] = trial.suggest_float("tp_atr_mult", 0.5, 8.0, step=0.1)
            for name in tunables:
                kind, lo, hi, step = BAYESIAN_RANGES[name]
                if kind == "int":
                    params[name] = trial.suggest_int(name, lo, hi, step=step)
                else:
                    params[name] = trial.suggest_float(name, lo, hi, step=step)
            metrics, score = _evaluate(
                bars, strategy_name, params, timeframe, leverage, asset, profile,
                cost_gate_ratio=cost_gate_ratio, risk_per_trade=risk_per_trade,
            )
            for key in ("is_sharpe", "oos_sharpe", "oos_return_pct", "oos_profit_factor", "oos_win_rate_pct", "oos_max_drawdown_pct", "oos_trades", "robustness_score"):
                trial.set_user_attr(key, metrics.get(key if key != "oos_win_rate_pct" else "win_rate_pct", metrics.get(key, 0.0)))
            trial.set_user_attr("robustness_score", score)
            trial.set_user_attr("params", params)
            return score

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
        completed = 0

        def callback(study, trial):
            nonlocal completed
            completed += 1
            params = trial.user_attrs.get("params", {})
            metrics = {
                "is_sharpe": trial.user_attrs.get("is_sharpe", 0.0),
                "oos_sharpe": trial.user_attrs.get("oos_sharpe", 0.0),
                "oos_return_pct": trial.user_attrs.get("oos_return_pct", 0.0),
                "oos_profit_factor": trial.user_attrs.get("oos_profit_factor", 0.0),
                "win_rate_pct": trial.user_attrs.get("oos_win_rate_pct", 0.0),
                "oos_max_drawdown_pct": trial.user_attrs.get("oos_max_drawdown_pct", 0.0),
                "oos_trades": trial.user_attrs.get("oos_trades", 0),
                "robustness_score": trial.user_attrs.get("robustness_score", trial.value),
            }
            record(params, metrics, trial.user_attrs.get("robustness_score", trial.value), completed)
            if progress_callback is not None:
                progress_callback(completed, max_trials)

        study.optimize(objective, n_trials=max_trials, callbacks=[callback], show_progress_bar=False)

    else:
        sl_values = GRID_VALUES["sl_atr_mult"]
        tp_values = GRID_VALUES["tp_atr_mult"]
        top_grids = []
        for name in tunables:
            top_grids.append(GRID_VALUES.get(name, [base_params.get(name)]))
        combos = list(itertools.product(sl_values, tp_values, *top_grids))
        if len(combos) > max_trials:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(combos), size=max_trials, replace=False)
            combos = [combos[i] for i in idx]

        for i, combo in enumerate(combos, start=1):
            params = dict(base_params)
            params["sl_atr_mult"] = float(combo[0])
            params["tp_atr_mult"] = float(combo[1])
            for j, name in enumerate(tunables):
                value = combo[2 + j]
                if isinstance(value, (np.integer,)):
                    value = int(value)
                params[name] = value
            metrics, score = _evaluate(
                bars, strategy_name, params, timeframe, leverage, asset, profile,
                cost_gate_ratio=cost_gate_ratio, risk_per_trade=risk_per_trade,
            )
            record(params, metrics, score, i)
            if progress_callback is not None:
                progress_callback(i, len(combos))

    results_df = pd.DataFrame(results)
    if results_df.empty:
        return results_df, {}
    results_df = results_df.sort_values(["robustness_score", "oos_sharpe"], ascending=False).reset_index(drop=True)
    best_row = results_df.iloc[0]
    best_params = {}
    for name in param_names:
        value = best_row[name]
        if isinstance(value, (np.integer,)):
            value = int(value)
        elif isinstance(value, (np.floating,)):
            value = float(value)
        best_params[name] = value
    for key, value in base_params.items():
        if key not in best_params:
            if isinstance(value, (np.integer,)):
                value = int(value)
            elif isinstance(value, (np.floating,)):
                value = float(value)
            best_params[key] = value
    return results_df, best_params
