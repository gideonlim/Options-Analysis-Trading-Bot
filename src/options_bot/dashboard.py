"""Options Bot Dashboard: interactive performance visualization.

Launch with:
    streamlit run src/options_bot/dashboard.py

Requires the 'dashboard' optional dependency group:
    pip install -e ".[dashboard]"
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from options_bot.report_generator import ReportGenerator

# =====================================================================
# Constants
# =====================================================================

_STRATEGY_NAMES = {
    "short_put": "Short Put",
    "short_call": "Short Call",
    "short_strangle": "Short Strangle",
    "iron_condor": "Iron Condor",
    "put_credit_spread": "Put Credit Spread",
    "call_credit_spread": "Call Credit Spread",
    "no_trade": "No Trade",
}


def _strategy_display(raw: str) -> str:
    return _STRATEGY_NAMES.get(raw, raw.replace("_", " ").title())


# =====================================================================
# Data Loading (cached)
# =====================================================================

def _resolve_data_dir() -> Path:
    """Resolve the data directory from project root."""
    # Try relative to working directory
    candidates = [
        Path.cwd() / "data",
        Path(__file__).resolve().parent.parent.parent / "data",
    ]
    for p in candidates:
        if p.exists():
            return p
    # Default: create relative to project root
    data_dir = Path(__file__).resolve().parent.parent.parent / "data"
    return data_dir


@st.cache_data(ttl=60)
def load_trades(data_dir: str) -> list[dict]:
    path = Path(data_dir) / "trade_journal.json"
    if not path.exists():
        return []
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return []


@st.cache_data(ttl=60)
def load_equity_curve(data_dir: str) -> pd.DataFrame:
    path = Path(data_dir) / "equity_curve.csv"
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(path, parse_dates=["date"])
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60)
def load_metrics(data_dir: str) -> dict:
    path = Path(data_dir) / "performance_metrics.json"
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


@st.cache_data(ttl=60)
def load_bot_state(data_dir: str) -> dict:
    path = Path(data_dir) / "bot_state.json"
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


@st.cache_data(ttl=60)
def load_portfolio_snapshot(data_dir: str) -> dict | None:
    path = Path(data_dir) / "portfolio_snapshot.json"
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


# =====================================================================
# Chart Builders
# =====================================================================

def build_equity_curve_chart(equity_df: pd.DataFrame) -> go.Figure:
    if equity_df.empty or "equity" not in equity_df.columns:
        return go.Figure()

    initial = equity_df["equity"].iloc[0]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity_df["date"],
        y=equity_df["equity"],
        mode="lines",
        name="Equity",
        line=dict(color="#2196F3", width=2),
        hovertemplate=(
            "<b>%{x|%Y-%m-%d}</b><br>"
            "Equity: $%{y:,.2f}<br>"
            "<extra></extra>"
        ),
    ))
    fig.add_hline(
        y=initial, line_dash="dash", line_color="gray",
        annotation_text=f"Initial: ${initial:,.0f}",
    )
    fig.update_layout(
        title="Equity Curve",
        xaxis_title="Date",
        yaxis_title="Equity ($)",
        hovermode="x unified",
        height=400,
    )
    return fig


def build_daily_pnl_chart(equity_df: pd.DataFrame) -> go.Figure:
    if equity_df.empty or "daily_pnl" not in equity_df.columns:
        return go.Figure()

    colors = [
        "#4CAF50" if v >= 0 else "#F44336"
        for v in equity_df["daily_pnl"]
    ]
    fig = go.Figure(go.Bar(
        x=equity_df["date"],
        y=equity_df["daily_pnl"],
        marker_color=colors,
        hovertemplate=(
            "<b>%{x|%Y-%m-%d}</b><br>"
            "P&L: $%{y:,.2f}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title="Daily P&L",
        xaxis_title="Date",
        yaxis_title="P&L ($)",
        height=350,
    )
    return fig


def build_pnl_distribution_chart(trades: list[dict]) -> go.Figure:
    if not trades:
        return go.Figure()

    pnls = [t.get("pnl", 0) for t in trades]
    fig = go.Figure(go.Histogram(
        x=pnls,
        nbinsx=30,
        marker_color="#2196F3",
        hovertemplate="P&L: $%{x:,.2f}<br>Count: %{y}<extra></extra>",
    ))
    fig.add_vline(x=0, line_dash="dash", line_color="red")
    winners = sum(1 for p in pnls if p > 0)
    losers = len(pnls) - winners
    fig.update_layout(
        title=f"P&L Distribution ({winners}W / {losers}L)",
        xaxis_title="P&L ($)",
        yaxis_title="Count",
        height=350,
    )
    return fig


def build_cumulative_pnl_chart(trades: list[dict]) -> go.Figure:
    if not trades:
        return go.Figure()

    sorted_trades = sorted(trades, key=lambda t: t.get("exit_time", ""))
    dates = [t.get("exit_time", "")[:10] for t in sorted_trades]
    cumulative = []
    total = 0
    for t in sorted_trades:
        total += t.get("pnl", 0)
        cumulative.append(total)

    fig = go.Figure(go.Scatter(
        x=dates,
        y=cumulative,
        mode="lines",
        line=dict(color="#4CAF50", width=2),
        fill="tozeroy",
        hovertemplate=(
            "<b>%{x}</b><br>"
            "Cumulative P&L: $%{y:,.2f}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title="Cumulative P&L (by trade)",
        xaxis_title="Date",
        yaxis_title="Cumulative P&L ($)",
        height=350,
    )
    return fig


def build_drawdown_chart(equity_df: pd.DataFrame) -> go.Figure:
    if equity_df.empty or "equity" not in equity_df.columns:
        return go.Figure()

    equity = equity_df["equity"]
    running_max = equity.cummax()
    drawdown_pct = (equity - running_max) / running_max * 100

    fig = go.Figure(go.Scatter(
        x=equity_df["date"],
        y=drawdown_pct,
        fill="tozeroy",
        fillcolor="rgba(244, 67, 54, 0.3)",
        line=dict(color="#F44336", width=1),
        hovertemplate=(
            "<b>%{x|%Y-%m-%d}</b><br>"
            "Drawdown: %{y:.2f}%<extra></extra>"
        ),
    ))
    fig.update_layout(
        title="Drawdown",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        height=350,
    )
    return fig


def build_strategy_comparison_chart(strategy_breakdown: dict) -> go.Figure:
    if not strategy_breakdown:
        return go.Figure()

    names = [_strategy_display(s) for s in strategy_breakdown.keys()]
    pnls = [v.get("total_pnl", 0) for v in strategy_breakdown.values()]
    win_rates = [
        v.get("win_rate", 0) * 100 if v.get("win_rate", 0) <= 1
        else v.get("win_rate", 0)
        for v in strategy_breakdown.values()
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names,
        y=pnls,
        name="Total P&L",
        marker_color="#2196F3",
    ))
    fig.add_trace(go.Scatter(
        x=names,
        y=win_rates,
        name="Win Rate (%)",
        yaxis="y2",
        mode="lines+markers",
        line=dict(color="#FF9800", width=2),
    ))
    fig.update_layout(
        title="Strategy Comparison",
        yaxis=dict(title="Total P&L ($)"),
        yaxis2=dict(title="Win Rate (%)", overlaying="y", side="right",
                    range=[0, 100]),
        height=400,
    )
    return fig


def build_strategy_cumulative_chart(trades: list[dict]) -> go.Figure:
    if not trades:
        return go.Figure()

    sorted_trades = sorted(trades, key=lambda t: t.get("exit_time", ""))

    # Group by strategy
    strategy_cum: dict[str, list[tuple[str, float]]] = {}
    strategy_totals: dict[str, float] = {}

    for t in sorted_trades:
        strat = t.get("strategy", "unknown")
        strategy_totals[strat] = strategy_totals.get(strat, 0) + t.get("pnl", 0)
        if strat not in strategy_cum:
            strategy_cum[strat] = []
        strategy_cum[strat].append(
            (t.get("exit_time", "")[:10], strategy_totals[strat])
        )

    fig = go.Figure()
    for strat, points in strategy_cum.items():
        dates, vals = zip(*points)
        fig.add_trace(go.Scatter(
            x=dates,
            y=vals,
            mode="lines",
            name=_strategy_display(strat),
        ))

    fig.update_layout(
        title="Cumulative P&L by Strategy",
        xaxis_title="Date",
        yaxis_title="Cumulative P&L ($)",
        height=400,
    )
    return fig


def build_dte_risk_scatter(positions: list[dict]) -> go.Figure:
    if not positions:
        return go.Figure()

    dtes = []
    pnls = []
    labels = []
    sizes = []

    today = date.today()
    for p in positions:
        exp_str = p.get("expiration", "")
        if exp_str:
            try:
                exp = date.fromisoformat(exp_str)
                dte = (exp - today).days
            except ValueError:
                dte = 0
        else:
            dte = 0
        dtes.append(dte)
        pnls.append(p.get("unrealized_pnl", 0))
        labels.append(p.get("underlying", p.get("symbol", "?")))
        sizes.append(max(abs(p.get("quantity", 1)) * 10, 8))

    fig = go.Figure(go.Scatter(
        x=dtes,
        y=pnls,
        mode="markers",
        marker=dict(
            size=sizes,
            color=pnls,
            colorscale="RdYlGn",
            showscale=True,
            colorbar=dict(title="P&L ($)"),
        ),
        text=labels,
        hovertemplate=(
            "<b>%{text}</b><br>"
            "DTE: %{x}<br>"
            "Unrealized P&L: $%{y:,.2f}<extra></extra>"
        ),
    ))
    fig.update_layout(
        title="Position Risk: DTE vs Unrealized P&L",
        xaxis_title="Days to Expiration",
        yaxis_title="Unrealized P&L ($)",
        height=400,
    )
    return fig


# =====================================================================
# Page Renderers
# =====================================================================

def render_overview(
    trades: list[dict],
    equity_df: pd.DataFrame,
    metrics: dict,
    bot_state: dict,
) -> None:
    st.header("Overview")

    if not metrics and not trades:
        st.info("No performance data available yet. Run the bot to generate data.")
        return

    # KPI cards
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total P&L", f"${metrics.get('total_pnl', 0):,.2f}")
    c2.metric("Win Rate", f"{metrics.get('win_rate', 0) * 100:.1f}%")
    c3.metric("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.2f}")
    c4.metric("Max Drawdown", f"{metrics.get('max_drawdown_pct', 0):.2f}%")

    positions_count = 0
    if not equity_df.empty and "positions_count" in equity_df.columns:
        positions_count = int(equity_df["positions_count"].iloc[-1])
    c5.metric("Open Positions", positions_count)

    kill_active = bot_state.get("kill_switch", False)
    c6.metric("Kill Switch", "ACTIVE" if kill_active else "OFF")

    # Equity curve
    if not equity_df.empty:
        st.plotly_chart(
            build_equity_curve_chart(equity_df), use_container_width=True
        )
        st.plotly_chart(
            build_daily_pnl_chart(equity_df), use_container_width=True
        )

    # Bot status in sidebar
    st.sidebar.markdown("---")
    st.sidebar.subheader("Bot Status")
    st.sidebar.text(f"Mode: {bot_state.get('mode', '?')}")
    st.sidebar.text(f"Last Run: {bot_state.get('last_run', 'N/A')[:19]}")
    st.sidebar.text(f"Total Runs: {bot_state.get('total_runs', 0)}")
    st.sidebar.text(f"Errors: {bot_state.get('errors', 0)}")


def render_trades(
    trades: list[dict],
    equity_df: pd.DataFrame,
) -> None:
    st.header("Trade Journal")

    if not trades:
        st.info("No trades recorded yet.")
        return

    # Filters
    col1, col2, col3 = st.columns(3)

    strategies = sorted(set(t.get("strategy", "") for t in trades))
    strategy_options = ["All"] + [_strategy_display(s) for s in strategies]
    selected_strategy = col1.selectbox("Strategy", strategy_options)

    result_filter = col2.radio("Result", ["All", "Winners", "Losers"],
                                horizontal=True)

    # Date range
    exit_dates = [
        t.get("exit_time", "")[:10]
        for t in trades if t.get("exit_time", "")
    ]
    if exit_dates:
        min_date = date.fromisoformat(min(exit_dates))
        max_date = date.fromisoformat(max(exit_dates))
    else:
        min_date = date.today() - timedelta(days=30)
        max_date = date.today()

    date_range = col3.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    # Apply filters
    filtered = trades.copy()

    if selected_strategy != "All":
        raw_strat = next(
            (s for s in strategies if _strategy_display(s) == selected_strategy),
            None,
        )
        if raw_strat:
            filtered = [t for t in filtered if t.get("strategy") == raw_strat]

    if result_filter == "Winners":
        filtered = [t for t in filtered if t.get("pnl", 0) > 0]
    elif result_filter == "Losers":
        filtered = [t for t in filtered if t.get("pnl", 0) <= 0]

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_str = date_range[0].isoformat()
        end_str = date_range[1].isoformat()
        filtered = [
            t for t in filtered
            if start_str <= t.get("exit_time", "")[:10] <= end_str
        ]

    # Sort by exit time descending
    filtered.sort(key=lambda t: t.get("exit_time", ""), reverse=True)

    # Trade table
    if filtered:
        df = pd.DataFrame([
            {
                "Trade ID": t.get("trade_id", ""),
                "Underlying": t.get("underlying", ""),
                "Strategy": _strategy_display(t.get("strategy", "")),
                "Side": t.get("side", ""),
                "Qty": t.get("quantity", 0),
                "Entry $": t.get("entry_price", 0),
                "Exit $": t.get("exit_price", 0),
                "P&L ($)": t.get("pnl", 0),
                "P&L (%)": t.get("pnl_pct", 0) * 100,
                "Exit Date": t.get("exit_time", "")[:10],
            }
            for t in filtered
        ])
        st.dataframe(
            df,
            use_container_width=True,
            column_config={
                "P&L ($)": st.column_config.NumberColumn(format="$%.2f"),
                "P&L (%)": st.column_config.NumberColumn(format="%.1f%%"),
                "Entry $": st.column_config.NumberColumn(format="$%.2f"),
                "Exit $": st.column_config.NumberColumn(format="$%.2f"),
            },
        )
        st.caption(f"Showing {len(filtered)} of {len(trades)} trades")
    else:
        st.warning("No trades match the current filters.")

    # Charts
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(
            build_pnl_distribution_chart(filtered),
            use_container_width=True,
        )
    with col_right:
        st.plotly_chart(
            build_cumulative_pnl_chart(filtered),
            use_container_width=True,
        )


def render_risk(
    trades: list[dict],
    equity_df: pd.DataFrame,
    metrics: dict,
    bot_state: dict,
    portfolio: dict | None,
) -> None:
    st.header("Risk Dashboard")

    # Portfolio Greeks from snapshot
    if portfolio:
        ts = portfolio.get("timestamp", "N/A")
        st.caption(f"Portfolio snapshot: {ts[:19]} UTC")

        pg = portfolio.get("portfolio_greeks", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Net Delta", f"{pg.get('delta', 0):.2f}")
        c2.metric("Net Gamma", f"{pg.get('gamma', 0):.4f}")
        c3.metric("Net Theta ($/day)", f"${pg.get('theta', 0) * 100:.2f}")
        c4.metric("Net Vega", f"{pg.get('vega', 0):.2f}")

        # Positions table
        positions = portfolio.get("positions", [])
        if positions:
            st.subheader("Open Positions")
            pos_df = pd.DataFrame([
                {
                    "Underlying": p.get("underlying", ""),
                    "Type": p.get("option_type", "").upper(),
                    "Strike": p.get("strike", 0),
                    "Expiration": p.get("expiration", ""),
                    "Qty": p.get("quantity", 0),
                    "Entry $": p.get("entry_price", 0),
                    "Current $": p.get("current_price", 0),
                    "Unrealized P&L": p.get("unrealized_pnl", 0),
                    "P&L %": p.get("pnl_pct", 0) * 100,
                }
                for p in positions
            ])
            st.dataframe(
                pos_df,
                use_container_width=True,
                column_config={
                    "Unrealized P&L": st.column_config.NumberColumn(
                        format="$%.2f"
                    ),
                    "P&L %": st.column_config.NumberColumn(format="%.1f%%"),
                    "Entry $": st.column_config.NumberColumn(format="$%.2f"),
                    "Current $": st.column_config.NumberColumn(format="$%.2f"),
                    "Strike": st.column_config.NumberColumn(format="$%.2f"),
                },
            )

            # DTE scatter
            st.plotly_chart(
                build_dte_risk_scatter(positions),
                use_container_width=True,
            )
        else:
            st.info("No open positions.")

        # Kill switch
        ks = portfolio.get("kill_switch", {})
        if ks.get("is_killed"):
            st.error(
                f"Kill Switch ACTIVE: {ks.get('kill_reason', 'Unknown')} "
                f"(since {ks.get('kill_time', 'N/A')})"
            )
        else:
            st.success("Kill Switch: OFF")
    else:
        st.info("No portfolio snapshot available. Run the bot to generate one.")

    # Drawdown chart (always available if equity data exists)
    if not equity_df.empty:
        st.plotly_chart(
            build_drawdown_chart(equity_df), use_container_width=True
        )


def render_strategy(
    trades: list[dict],
    metrics: dict,
) -> None:
    st.header("Strategy Analysis")

    strategy_breakdown = metrics.get("strategy_breakdown", {})

    if not strategy_breakdown and not trades:
        st.info("No strategy data available yet.")
        return

    # Strategy breakdown table
    if strategy_breakdown:
        st.subheader("Performance by Strategy")
        rows = []
        for strat, data in sorted(strategy_breakdown.items()):
            count = data.get("count", 0)
            total_pnl = data.get("total_pnl", 0)
            win_rate = data.get("win_rate", 0)
            if win_rate <= 1:
                win_rate *= 100
            avg_pnl = total_pnl / count if count else 0
            rows.append({
                "Strategy": _strategy_display(strat),
                "Trades": count,
                "Total P&L": total_pnl,
                "Win Rate (%)": win_rate,
                "Avg P&L": avg_pnl,
            })

        df = pd.DataFrame(rows)
        st.dataframe(
            df,
            use_container_width=True,
            column_config={
                "Total P&L": st.column_config.NumberColumn(format="$%.2f"),
                "Avg P&L": st.column_config.NumberColumn(format="$%.2f"),
                "Win Rate (%)": st.column_config.NumberColumn(format="%.1f%%"),
            },
        )

        # Strategy comparison chart
        st.plotly_chart(
            build_strategy_comparison_chart(strategy_breakdown),
            use_container_width=True,
        )

    # Strategy cumulative P&L over time
    if trades:
        st.plotly_chart(
            build_strategy_cumulative_chart(trades),
            use_container_width=True,
        )


def render_reports(
    data_dir: Path,
    trades: list[dict],
    equity_df: pd.DataFrame,
    metrics: dict,
) -> None:
    st.header("Reports")

    rg = ReportGenerator(data_dir)

    # Report generation
    st.subheader("Generate Report")
    col1, col2, col3 = st.columns(3)

    with col1:
        daily_date = st.date_input("Daily report date", value=date.today())
        if st.button("Generate Daily Report"):
            content = rg.generate_daily_report(daily_date)
            rg.save_report(content, "daily", daily_date)
            st.success(f"Daily report saved for {daily_date}")
            st.cache_data.clear()

    with col2:
        weekly_date = st.date_input("Week ending", value=date.today())
        if st.button("Generate Weekly Report"):
            content = rg.generate_weekly_report(weekly_date)
            rg.save_report(content, "weekly", weekly_date)
            st.success(f"Weekly report saved for week ending {weekly_date}")
            st.cache_data.clear()

    with col3:
        report_year = st.number_input("Year", value=date.today().year,
                                       min_value=2020, max_value=2030)
        report_month = st.number_input("Month", value=date.today().month,
                                        min_value=1, max_value=12)
        if st.button("Generate Monthly Report"):
            content = rg.generate_monthly_report(int(report_year),
                                                  int(report_month))
            rg.save_report(content, "monthly", date(int(report_year),
                                                     int(report_month), 1))
            st.success(f"Monthly report saved for {report_year}-{report_month:02d}")
            st.cache_data.clear()

    # Browse saved reports
    st.subheader("Saved Reports")
    reports = rg.list_reports()

    if not reports:
        st.info("No saved reports. Use the buttons above to generate one.")
        return

    report_names = [p.name for p in reports]
    selected = st.selectbox("Select report", report_names)

    if selected:
        selected_path = next(p for p in reports if p.name == selected)
        content = rg.read_report(selected_path)
        st.markdown(content)
        st.download_button(
            "Download Report",
            data=content,
            file_name=selected,
            mime="text/markdown",
        )


# =====================================================================
# Main
# =====================================================================

def main() -> None:
    st.set_page_config(
        page_title="Options Bot Dashboard",
        layout="wide",
    )

    st.title("Options Bot Dashboard")

    data_dir = _resolve_data_dir()

    # Sidebar navigation
    page = st.sidebar.radio("Navigation", [
        "Overview", "Trades", "Risk", "Strategy", "Reports"
    ])

    # Load data
    dir_str = str(data_dir)
    trades = load_trades(dir_str)
    equity_df = load_equity_curve(dir_str)
    metrics = load_metrics(dir_str)
    bot_state = load_bot_state(dir_str)
    portfolio = load_portfolio_snapshot(dir_str)

    if page == "Overview":
        render_overview(trades, equity_df, metrics, bot_state)
    elif page == "Trades":
        render_trades(trades, equity_df)
    elif page == "Risk":
        render_risk(trades, equity_df, metrics, bot_state, portfolio)
    elif page == "Strategy":
        render_strategy(trades, metrics)
    elif page == "Reports":
        render_reports(data_dir, trades, equity_df, metrics)


if __name__ == "__main__":
    main()
