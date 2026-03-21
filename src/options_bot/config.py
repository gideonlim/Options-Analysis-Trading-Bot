"""Application configuration loaded from environment variables.

Uses python-dotenv (no pydantic dependency required).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# Load .env from project root
load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class AlpacaSettings:
    """Alpaca API credentials and connection settings."""

    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_base_url: str = "https://paper-api.alpaca.markets"

    def __post_init__(self) -> None:
        self.alpaca_api_key = os.getenv(
            "ALPACA_API_KEY", self.alpaca_api_key
        )
        self.alpaca_secret_key = os.getenv(
            "ALPACA_SECRET_KEY", self.alpaca_secret_key
        )
        self.alpaca_base_url = os.getenv(
            "ALPACA_BASE_URL", self.alpaca_base_url
        )

    @property
    def is_paper(self) -> bool:
        return "paper" in self.alpaca_base_url


@dataclass
class TradingSettings:
    """Trading parameters and risk limits."""

    watchlist: str = "SPY,QQQ,IWM,DIA,EEM,XLF,XLE,XLK,XLV,XLU,GLD,SLV,TLT,HYG,EFA,AAPL,MSFT,AMZN,NVDA,TSLA,META,GOOGL,AMD,INTC,MU,AVGO,CRM,ORCL,ADBE,NFLX,SHOP,UBER,SQ,PYPL,SNOW,PLTR,NET,JPM,BAC,GS,MS,WFC,C,V,MA,AXP,SCHW,BRK.B,JNJ,UNH,PFE,ABBV,MRK,LLY,BMY,AMGN,GILD,CVS,XOM,CVX,COP,SLB,OXY,WMT,COST,HD,TGT,NKE,SBUX,MCD,DIS,KO,PEP,BA,CAT,GE,UPS,DE,HON,RTX,LMT,T,VZ,CMCSA,TMUS,COIN,ROKU,DKNG,ABNB,CRWD,PANW,SMCI,SNAP,RIVN,SOFI,F,GM,FCX,NEM,DELL"
    account_size: float = 25000.0
    max_position_pct: float = 0.05
    risk_free_rate: float = 0.05
    data_feed: str = "iex"  # "iex" (free) or "sip" (paid subscription)
    log_level: str = "INFO"
    defined_risk_only: bool = True  # Only use defined-risk strategies (spreads, condors)

    def __post_init__(self) -> None:
        self.watchlist = os.getenv("WATCHLIST", self.watchlist)
        self.account_size = float(
            os.getenv("ACCOUNT_SIZE", str(self.account_size))
        )
        self.max_position_pct = float(
            os.getenv("MAX_POSITION_PCT", str(self.max_position_pct))
        )
        self.risk_free_rate = float(
            os.getenv("RISK_FREE_RATE", str(self.risk_free_rate))
        )
        self.data_feed = os.getenv("DATA_FEED", self.data_feed).lower()
        self.log_level = os.getenv("LOG_LEVEL", self.log_level)
        self.defined_risk_only = os.getenv(
            "DEFINED_RISK_ONLY", str(self.defined_risk_only)
        ).lower() in ("true", "1", "yes")

    @property
    def symbols(self) -> list[str]:
        return [s.strip().upper() for s in self.watchlist.split(",")]


class AppConfig:
    """Aggregated application configuration."""

    __slots__ = ("alpaca", "trading", "_project_root")

    def __init__(self) -> None:
        self.alpaca = AlpacaSettings()
        self.trading = TradingSettings()
        self._project_root = PROJECT_ROOT

    @property
    def data_dir(self) -> Path:
        path = self._project_root / "data"
        path.mkdir(exist_ok=True)
        return path

    @property
    def log_dir(self) -> Path:
        path = self._project_root / "logs"
        path.mkdir(exist_ok=True)
        return path

    def validate(self) -> None:
        """Raise if critical config is missing."""
        if not self.alpaca.alpaca_api_key:
            raise ValueError(
                "ALPACA_API_KEY not set. "
                "Copy .env.example to .env and fill in your keys."
            )
        if not self.alpaca.alpaca_secret_key:
            raise ValueError("ALPACA_SECRET_KEY not set.")
        logger.info(
            "Config loaded: %s mode, watchlist=%s, account=$%s",
            "PAPER" if self.alpaca.is_paper else "LIVE",
            self.trading.symbols,
            f"{self.trading.account_size:,.0f}",
        )
