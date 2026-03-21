"""Main entry point for the Options Bot.

Runs Phase 1-4 diagnostics or Phase 5 paper trading.

Usage:
    # Diagnostic mode (Phase 1-4 output):
    python -m options_bot.main

    # Paper trading (Phase 5 — single cycle):
    python -m options_bot.main --paper

    # Paper trading (continuous — 1-hour interval):
    python -m options_bot.main --paper --continuous

    # Paper trading with live Alpaca execution (not dry-run):
    python -m options_bot.main --paper --live
"""

from __future__ import annotations

import argparse
import logging
import sys

from options_bot.config import AppConfig
from options_bot.data_engine import DataEngine
from options_bot.execution_engine import ExecutionEngine
from options_bot.feature_pipeline import FeaturePipeline
from options_bot.logging_config import setup_logging
from options_bot.ml_pipeline import VolEnsemble
from options_bot.risk_manager import RiskManager
from options_bot.signal_engine import SignalEngine

logger = logging.getLogger(__name__)


def main() -> None:
    """Full pipeline: data → vol → intelligence → signals."""
    # 1. Load config
    config = AppConfig()
    setup_logging(
        level=config.trading.log_level,
        log_dir=config.log_dir,
    )

    logger.info("=" * 60)
    logger.info("OPTIONS BOT — Phase 1 + 2: Foundation + Intelligence")
    logger.info("=" * 60)

    # 2. Validate config
    try:
        config.validate()
    except ValueError as exc:
        logger.error("Configuration error: %s", exc)
        sys.exit(1)

    # 3. Initialize engines
    data_engine = DataEngine(config)
    pipeline = FeaturePipeline(data_engine, config)
    signal_engine = SignalEngine(config, data_engine)

    # 4. Fetch account info
    try:
        account = data_engine.get_account()
        logger.info(
            "Account: equity=$%s, buying_power=$%s, status=%s",
            f"{account['equity']:,.2f}",
            f"{account['buying_power']:,.2f}",
            account["status"],
        )
    except Exception as exc:
        logger.error("Could not fetch account: %s", exc)

    # ================================================================
    # PHASE 1: Volatility Snapshots + Feature History
    # ================================================================
    logger.info("-" * 60)
    logger.info("PHASE 1: Computing volatility snapshots...")
    logger.info("-" * 60)

    snapshots = pipeline.compute_features()

    for symbol, snap in snapshots.items():
        logger.info(
            "\n%s VOLATILITY SNAPSHOT:\n"
            "  RV (Close-to-Close, 20d): %6.2f%%\n"
            "  RV (Parkinson, 20d):      %6.2f%%\n"
            "  RV (Garman-Klass, 20d):   %6.2f%%\n"
            "  RV (Yang-Zhang, 20d):     %6.2f%%\n"
            "  IV ATM:                   %6.2f%%\n"
            "  IV Rank:                  %6.1f\n"
            "  IV Percentile:            %6.1f\n"
            "  VRP:                      %6.2f%%\n"
            "  VRP Favorable:            %s",
            symbol,
            snap.rv_close_to_close * 100,
            snap.rv_parkinson * 100,
            snap.rv_garman_klass * 100,
            snap.rv_yang_zhang * 100,
            snap.iv_atm * 100,
            snap.iv_rank,
            snap.iv_percentile,
            snap.vrp * 100,
            snap.vrp_favorable,
        )

    # Feature history for backtesting
    logger.info("-" * 60)
    logger.info("PHASE 1: Computing feature history...")
    logger.info("-" * 60)

    for symbol in config.trading.symbols:
        try:
            features = pipeline.compute_feature_history(symbol)
            out_path = config.data_dir / f"{symbol}_features.csv"
            features.to_csv(out_path)
            logger.info(
                "%s: %d features x %d days → %s",
                symbol,
                len(features.columns),
                len(features),
                out_path,
            )
        except Exception as exc:
            logger.error("Feature history for %s: %s", symbol, exc)

    # ================================================================
    # PHASE 2: Intelligence Layer — GARCH + Regime + Signals
    # ================================================================
    logger.info("=" * 60)
    logger.info("PHASE 2: Intelligence Layer")
    logger.info("=" * 60)

    signals = signal_engine.generate_signals()

    for symbol, sig in signals.items():
        logger.info(
            "\n%s TRADE SIGNAL:\n"
            "  Composite Score:    %6.0f / 100 (%s)\n"
            "  ─── Components ───\n"
            "  VRP Score:          %6.0f  (weight %.0f%%)\n"
            "  IV Rank Score:      %6.0f  (weight %.0f%%)\n"
            "  Regime Score:       %6.0f  (weight %.0f%%)\n"
            "  Term Structure:     %6.0f  (weight %.0f%%)\n"
            "  ─── Data ───\n"
            "  ATM IV:             %6.2f%%\n"
            "  GARCH Forecast RV:  %6.2f%%\n"
            "  VRP (IV - RV):      %6.2f%%\n"
            "  IV Rank:            %6.1f\n"
            "  IV Percentile:      %6.1f\n"
            "  Regime:             %s (conf=%.0f%%)\n"
            "  ─── Recommendation ───\n"
            "  Strategy:           %s\n"
            "  Target Delta:       %s\n"
            "  Target DTE:         %s days\n"
            "  Position Size:      %.2f%% of account\n"
            "  Actionable:         %s",
            symbol,
            sig.composite_score,
            sig.signal_strength,
            sig.vrp_score,
            SignalEngine.VRP_WEIGHT * 100,
            sig.iv_rank_score,
            SignalEngine.IVR_WEIGHT * 100,
            sig.regime_score,
            SignalEngine.REGIME_WEIGHT * 100,
            sig.term_structure_score,
            SignalEngine.TERM_WEIGHT * 100,
            sig.atm_iv * 100,
            sig.garch_forecast_rv * 100,
            sig.vrp * 100,
            sig.iv_rank_value,
            sig.iv_percentile_value,
            sig.regime.value,
            sig.regime_confidence * 100,
            sig.strategy.value,
            f"{sig.target_delta:.2f}" if sig.target_delta else "N/A",
            sig.target_dte if sig.target_dte else "N/A",
            sig.position_size_pct * 100,
            sig.is_actionable,
        )

    # ================================================================
    # PHASE 3: ML Ensemble — Volatility Prediction
    # ================================================================
    logger.info("=" * 60)
    logger.info("PHASE 3: ML Ensemble Volatility Prediction")
    logger.info("=" * 60)

    ensemble = VolEnsemble(config, data_engine)

    for symbol in config.trading.symbols:
        try:
            logger.info("-" * 60)
            logger.info("Training ensemble for %s...", symbol)
            logger.info("-" * 60)

            result = ensemble.fit_and_predict(
                symbol,
                n_cv_folds=5,
                forward_window=22,
                use_gru=False,
            )

            if result.cv_scores:
                logger.info(
                    "\n%s ML ENSEMBLE RESULTS:\n"
                    "  ─── Cross-Validation ───\n"
                    "  CV Folds:           %d\n"
                    "  Mean R²:            %6.4f\n"
                    "  Std R²:             %6.4f\n"
                    "  Per-Fold R²:        %s\n"
                    "  ─── Meta-Learner Weights ───\n"
                    "  GARCH:              %6.2f%%\n"
                    "  Random Forest:      %6.2f%%\n"
                    "  Gradient Boost:     %6.2f%%\n"
                    "  ─── Current Prediction ───\n"
                    "  Predicted Vol:      %6.2f%%\n"
                    "  GARCH Component:    %6.2f%%\n"
                    "  RF Component:       %6.2f%%\n"
                    "  GBT Component:      %6.2f%%\n"
                    "  ─── Top 5 Features ───\n"
                    "  %s",
                    symbol,
                    len(result.cv_scores),
                    result.mean_cv_r2,
                    result.std_cv_r2,
                    ", ".join(f"{s:.4f}" for s in result.cv_scores),
                    result.weights.get("garch", 0) * 100,
                    result.weights.get("random_forest", 0) * 100,
                    result.weights.get("gradient_boost", 0) * 100,
                    result.predicted_vol * 100,
                    result.prediction_components.get("garch", 0) * 100,
                    result.prediction_components.get("random_forest", 0) * 100,
                    result.prediction_components.get("gradient_boost", 0) * 100,
                    "\n  ".join(
                        f"{name}: {imp:.4f}"
                        for name, imp in list(
                            result.feature_importances.items()
                        )[:5]
                    )
                    if result.feature_importances
                    else "N/A",
                )
            else:
                logger.warning(
                    "%s: Insufficient data for ensemble training", symbol
                )

        except Exception as exc:
            logger.error("ML ensemble for %s: %s", symbol, exc, exc_info=True)

    # ================================================================
    # PHASE 4: Risk Management & Execution Engine
    # ================================================================
    logger.info("=" * 60)
    logger.info("PHASE 4: Risk Management & Execution Engine")
    logger.info("=" * 60)

    risk_manager = RiskManager(config)
    execution = ExecutionEngine(config, risk_manager, dry_run=True)

    # Fetch account equity
    account_equity = 25000.0  # Default
    try:
        acct = data_engine.get_account()
        account_equity = acct["equity"]
        risk_manager.kill_state.peak_equity = account_equity
        risk_manager.kill_state.current_equity = account_equity
    except Exception:
        logger.warning("Could not fetch account — using default equity")

    # Check kill switches before any trading
    killed = risk_manager.check_kill_switches(account_equity)
    logger.info("Kill switch status: %s", "ACTIVE" if killed else "OK")

    # Process signals through risk manager
    for symbol, sig in signals.items():
        if not sig.is_actionable:
            logger.info(
                "%s: Signal not actionable (score=%d, strategy=%s) — skipping",
                symbol,
                sig.composite_score,
                sig.strategy.value,
            )
            continue

        # Check entry conditions
        allowed, reason = risk_manager.check_entry_conditions()
        if not allowed:
            logger.warning("%s: Entry blocked — %s", symbol, reason)
            continue

        # Compute position size
        premium_estimate = sig.atm_iv * 0.10  # Rough premium estimate
        contracts = risk_manager.compute_position_size(
            composite_score=sig.composite_score,
            regime=sig.regime,
            account_equity=account_equity,
            premium_per_contract=premium_estimate,
            underlying_price=snapshots[symbol].rv_close_to_close * 100,
            n_existing_positions=len(risk_manager.positions),
        )

        if contracts > 0:
            logger.info(
                "\n%s EXECUTION PLAN:\n"
                "  Strategy:       %s\n"
                "  Contracts:      %d\n"
                "  Target Delta:   %s\n"
                "  Target DTE:     %s days\n"
                "  Est. Premium:   $%.2f/contract\n"
                "  Mode:           %s",
                symbol,
                sig.strategy.value,
                contracts,
                f"{sig.target_delta:.2f}" if sig.target_delta else "N/A",
                sig.target_dte if sig.target_dte else "N/A",
                premium_estimate * 100,
                "DRY RUN" if execution.is_dry_run else "LIVE",
            )
        else:
            logger.info(
                "%s: Position sizing returned 0 contracts", symbol
            )

    # Portfolio summary
    summary = risk_manager.portfolio_summary(account_equity)
    logger.info(
        "\nPORTFOLIO SUMMARY:\n"
        "  Positions:      %d\n"
        "  Net Delta:      %.2f\n"
        "  Net Theta:      $%.2f/day\n"
        "  Net Vega:       %.2f\n"
        "  Kill Switch:    %s",
        summary["n_positions"],
        summary["net_delta"],
        summary["net_theta"] * 100,
        summary["net_vega"],
        "ACTIVE" if summary["kill_switch"] else "OK",
    )

    logger.info("=" * 60)
    logger.info("Phase 1 + 2 + 3 + 4 complete. All systems operational.")
    logger.info("=" * 60)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Options Bot — Institutional quant-grade options trading"
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Run Phase 5 paper trading mode",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Run paper trading continuously (default: single cycle)",
    )
    parser.add_argument(
        "--interval",
        type=int,
        default=3600,
        help="Seconds between cycles in continuous mode (default: 3600)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute real orders on Alpaca (default: dry-run simulation)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.paper:
        from options_bot.trading_loop import run_paper_trading

        run_paper_trading(
            single_run=not args.continuous,
            interval=args.interval,
            dry_run=not args.live,
        )
    else:
        main()
