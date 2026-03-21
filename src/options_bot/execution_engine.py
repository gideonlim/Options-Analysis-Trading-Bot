"""Execution Engine: Alpaca options order management.

Handles order lifecycle for options trades:
- Order construction for single-leg and multi-leg (spread) orders
- Order submission, monitoring, and cancellation via Alpaca API
- Fill tracking and position synchronization
- Retry logic with exponential backoff
- Dry-run mode for testing without real orders

Phase 4 of the Options Bot implementation.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

import numpy as np

from zoneinfo import ZoneInfo

from options_bot.config import AppConfig
from options_bot.exceptions import ExecutionError
from options_bot.models import Greeks, OptionContract, OptionType
from options_bot.risk_manager import (
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    RiskManager,
)

logger = logging.getLogger(__name__)

# Lazy import Alpaca
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import (
        GetOrdersRequest,
        LimitOrderRequest,
        MarketOrderRequest,
        OptionLegRequest,
    )
    from alpaca.trading.enums import (
        OrderSide as AlpacaOrderSide,
        OrderType as AlpacaOrderType,
        TimeInForce,
        QueryOrderStatus,
        OrderClass,
        AssetClass,
    )

    _ALPACA_AVAILABLE = True
except Exception as exc:  # noqa: BLE001
    import traceback as _tb

    _EXEC_IMPORT_ERROR = exc
    _EXEC_IMPORT_TB = _tb.format_exc()
    logger.error("alpaca-py import failed in execution_engine:\n%s", _tb.format_exc())
    _ALPACA_AVAILABLE = False


# =====================================================================
# Data Structures
# =====================================================================

@dataclass
class TradeOrder:
    """A planned or submitted trade order."""
    # Identification
    order_id: str = ""  # Alpaca order ID (set after submission)
    client_order_id: str = ""

    # Contract details
    symbol: str = ""  # OCC symbol
    underlying: str = ""
    option_type: OptionType = OptionType.PUT
    strike: float = 0.0
    expiration: str = ""

    # Order parameters
    side: OrderSide = OrderSide.SELL
    order_type: OrderType = OrderType.LIMIT
    quantity: int = 0
    limit_price: float = 0.0  # Per-contract

    # Status tracking
    status: OrderStatus = OrderStatus.PENDING
    filled_qty: int = 0
    filled_price: float = 0.0
    submitted_at: str = ""
    filled_at: str = ""
    error_message: str = ""

    # Original contract reference (for risk validation)
    _contract: OptionContract | None = None

    @property
    def is_terminal(self) -> bool:
        """Whether order is in a terminal state."""
        return self.status in (
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        )


@dataclass(slots=True)
class SpreadOrder:
    """A multi-leg spread order (e.g., credit spread, iron condor)."""
    legs: list[TradeOrder] = field(default_factory=list)
    net_credit: float = 0.0  # Expected net credit
    max_loss: float = 0.0  # Max loss = width - credit
    order_id: str = ""
    status: OrderStatus = OrderStatus.PENDING


# =====================================================================
# Execution Engine
# =====================================================================

class ExecutionEngine:
    """Manages order execution via Alpaca API.

    Supports:
    - Single-leg option orders (short puts, short calls)
    - Credit spread orders (vertical spreads)
    - Order monitoring and fill tracking
    - Position synchronization with RiskManager
    - Dry-run mode for testing

    Usage:
        engine = ExecutionEngine(config, risk_manager, dry_run=True)
        order = engine.build_order(contract, side=SELL, quantity=1)
        result = engine.submit_order(order)
        engine.sync_positions()  # Update RiskManager from Alpaca
    """

    MAX_RETRIES = 3
    RETRY_DELAY = 2.0  # seconds

    def __init__(
        self,
        config: AppConfig,
        risk_manager: RiskManager,
        dry_run: bool = True,
    ) -> None:
        self._config = config
        self._risk = risk_manager
        self._dry_run = dry_run
        self._client: object | None = None
        self._orders: dict[str, TradeOrder] = {}
        self._order_counter = 0

        if not dry_run and _ALPACA_AVAILABLE:
            self._client = TradingClient(
                api_key=config.alpaca.alpaca_api_key,
                secret_key=config.alpaca.alpaca_secret_key,
                url_override=config.alpaca.alpaca_base_url,
            )
            logger.info("Execution engine initialized (LIVE mode)")
        else:
            if dry_run:
                logger.info("Execution engine initialized (DRY RUN mode)")
            else:
                logger.warning(
                    "alpaca-py not available — forced into dry run mode"
                )
                self._dry_run = True

    @property
    def is_dry_run(self) -> bool:
        return self._dry_run

    @staticmethod
    def is_market_open() -> bool:
        """Check if US options market is currently open.

        Options trade 9:30 AM - 4:00 PM ET, Mon-Fri.
        Does NOT account for holidays.
        """
        et = ZoneInfo("America/New_York")
        now = datetime.now(et)
        if now.weekday() >= 5:  # Saturday=5, Sunday=6
            return False
        market_open = now.replace(hour=9, minute=30, second=0, microsecond=0)
        market_close = now.replace(hour=16, minute=0, second=0, microsecond=0)
        return market_open <= now <= market_close

    # ------------------------------------------------------------------
    # Order Construction
    # ------------------------------------------------------------------

    def build_order(
        self,
        contract: OptionContract,
        side: OrderSide,
        quantity: int,
        order_type: OrderType = OrderType.LIMIT,
        limit_price: float | None = None,
    ) -> TradeOrder:
        """Construct a trade order from a contract.

        Args:
            contract: The option contract to trade.
            side: BUY or SELL.
            quantity: Number of contracts.
            order_type: LIMIT or MARKET.
            limit_price: Override limit price (default: mid price).

        Returns:
            TradeOrder ready for submission.
        """
        self._order_counter += 1
        client_id = f"optbot_{self._order_counter}_{int(time.time())}"

        # Default limit price: use mid, slightly favorable
        if limit_price is None:
            mid = contract.mid_price or 0.0
            if side == OrderSide.SELL:
                # Sell slightly above mid for better fill
                limit_price = round(mid * 1.02, 2)
            else:
                # Buy slightly below mid
                limit_price = round(mid * 0.98, 2)

        order = TradeOrder(
            client_order_id=client_id,
            symbol=contract.symbol,
            underlying=contract.underlying,
            option_type=contract.option_type,
            strike=contract.strike,
            expiration=contract.expiration,
            side=side,
            order_type=order_type,
            quantity=quantity,
            limit_price=max(limit_price, 0.01),  # Min tick
        )
        order._contract = contract  # Preserve for risk validation
        return order

    def build_credit_spread(
        self,
        short_leg: OptionContract,
        long_leg: OptionContract,
        quantity: int,
    ) -> SpreadOrder:
        """Construct a credit spread (sell short, buy long).

        For a put credit spread: sell higher strike, buy lower strike.
        For a call credit spread: sell lower strike, buy higher strike.

        Args:
            short_leg: Contract to sell (higher premium).
            long_leg: Contract to buy (lower premium, protection).
            quantity: Number of spreads.

        Returns:
            SpreadOrder with two legs.
        """
        sell_order = self.build_order(
            short_leg, OrderSide.SELL, quantity
        )
        buy_order = self.build_order(
            long_leg, OrderSide.BUY, quantity
        )

        short_mid = short_leg.mid_price or 0.0
        long_mid = long_leg.mid_price or 0.0
        net_credit = (short_mid - long_mid) * 100 * quantity
        width = abs(short_leg.strike - long_leg.strike)
        max_loss = (width * 100 - net_credit / quantity) * quantity

        return SpreadOrder(
            legs=[sell_order, buy_order],
            net_credit=net_credit,
            max_loss=max_loss,
        )

    def build_iron_condor(
        self,
        put_short: OptionContract,
        put_long: OptionContract,
        call_short: OptionContract,
        call_long: OptionContract,
        quantity: int,
    ) -> SpreadOrder:
        """Construct a 4-leg iron condor order.

        Args:
            put_short: Put to sell (higher strike put).
            put_long: Put to buy (lower strike put, protection).
            call_short: Call to sell (lower strike call).
            call_long: Call to buy (higher strike call, protection).
            quantity: Number of condors.

        Returns:
            SpreadOrder with four legs.
        """
        sell_put = self.build_order(put_short, OrderSide.SELL, quantity)
        buy_put = self.build_order(put_long, OrderSide.BUY, quantity)
        sell_call = self.build_order(call_short, OrderSide.SELL, quantity)
        buy_call = self.build_order(call_long, OrderSide.BUY, quantity)

        # Net credit = (short put + short call premiums) - (long put + long call premiums)
        put_short_mid = put_short.mid_price or 0.0
        put_long_mid = put_long.mid_price or 0.0
        call_short_mid = call_short.mid_price or 0.0
        call_long_mid = call_long.mid_price or 0.0
        net_credit = (
            (put_short_mid + call_short_mid) - (put_long_mid + call_long_mid)
        ) * 100 * quantity

        # Max loss = wider of the two spreads × 100 - net credit
        put_width = abs(put_short.strike - put_long.strike)
        call_width = abs(call_long.strike - call_short.strike)
        max_width = max(put_width, call_width)
        max_loss = (max_width * 100 * quantity) - net_credit

        return SpreadOrder(
            legs=[sell_put, buy_put, sell_call, buy_call],
            net_credit=net_credit,
            max_loss=max_loss,
        )

    # ------------------------------------------------------------------
    # Order Submission
    # ------------------------------------------------------------------

    def submit_order(self, order: TradeOrder) -> TradeOrder:
        """Submit an order to Alpaca (or simulate in dry run).

        Includes retry logic with exponential backoff.

        Args:
            order: The order to submit.

        Returns:
            Updated TradeOrder with status and fill info.

        Raises:
            ExecutionError: If order fails after all retries.
        """
        # Validate via risk manager first
        try:
            # Use original contract if available, else rebuild minimal
            contract = order._contract or OptionContract(
                symbol=order.symbol,
                underlying=order.underlying,
                option_type=order.option_type,
                strike=order.strike,
                expiration=order.expiration,
                bid=order.limit_price if order.side == OrderSide.SELL else 0,
                ask=order.limit_price if order.side == OrderSide.BUY else 0,
            )
            self._risk.validate_new_trade(
                contract,
                order.quantity,
                self._risk.kill_state.current_equity,
                order.side,
            )
        except Exception as exc:
            order.status = OrderStatus.REJECTED
            order.error_message = str(exc)
            logger.error("Order rejected by risk manager: %s", exc)
            return order

        if self._dry_run:
            return self._simulate_fill(order)

        return self._submit_live(order)

    def submit_spread(self, spread: SpreadOrder) -> SpreadOrder:
        """Submit a spread order as a single multi-leg order.

        In dry run, simulates fills for both legs.
        In live mode, submits as a single MLEG order to Alpaca so the
        broker treats it as a defined-risk spread (required for Level 3).

        Args:
            spread: The spread order to submit.

        Returns:
            Updated SpreadOrder.
        """
        if self._dry_run:
            for leg in spread.legs:
                self._simulate_fill(leg)
            spread.status = OrderStatus.FILLED
            spread.order_id = f"spread_{int(time.time())}"

            # Register positions
            for leg in spread.legs:
                if leg.status == OrderStatus.FILLED:
                    self._register_fill(leg)

            logger.info(
                "Spread filled (dry run): credit=$%.2f, max_loss=$%.2f",
                spread.net_credit,
                spread.max_loss,
            )
            return spread

        # Live: submit as multi-leg (MLEG) order via Alpaca API
        return self._submit_mleg(spread)

    # ------------------------------------------------------------------
    # Order Monitoring
    # ------------------------------------------------------------------

    def check_order_status(self, order: TradeOrder) -> TradeOrder:
        """Check the current status of a submitted order.

        Args:
            order: Order to check.

        Returns:
            Updated TradeOrder.
        """
        if self._dry_run or not order.order_id:
            return order

        if not self._client or not _ALPACA_AVAILABLE:
            return order

        try:
            alpaca_order = self._client.get_order_by_id(order.order_id)
            order.status = self._map_status(str(alpaca_order.status))
            if hasattr(alpaca_order, "filled_qty") and alpaca_order.filled_qty:
                order.filled_qty = int(alpaca_order.filled_qty)
            if hasattr(alpaca_order, "filled_avg_price") and alpaca_order.filled_avg_price:
                order.filled_price = float(alpaca_order.filled_avg_price)
        except Exception as exc:
            logger.error("Failed to check order %s: %s", order.order_id, exc)

        return order

    def cancel_order(self, order: TradeOrder) -> TradeOrder:
        """Cancel a pending/submitted order.

        Args:
            order: Order to cancel.

        Returns:
            Updated TradeOrder.
        """
        if self._dry_run:
            order.status = OrderStatus.CANCELLED
            logger.info("Order cancelled (dry run): %s", order.client_order_id)
            return order

        if not self._client or not order.order_id:
            return order

        try:
            self._client.cancel_order_by_id(order.order_id)
            order.status = OrderStatus.CANCELLED
            logger.info("Order cancelled: %s", order.order_id)
        except Exception as exc:
            logger.error("Failed to cancel order %s: %s", order.order_id, exc)

        return order

    def cancel_all_orders(self) -> int:
        """Cancel all open orders.

        Returns:
            Number of orders cancelled.
        """
        if self._dry_run:
            count = sum(
                1 for o in self._orders.values()
                if not o.is_terminal
            )
            for o in self._orders.values():
                if not o.is_terminal:
                    o.status = OrderStatus.CANCELLED
            logger.info("Cancelled %d orders (dry run)", count)
            return count

        if not self._client:
            return 0

        try:
            self._client.cancel_orders()
            count = sum(1 for o in self._orders.values() if not o.is_terminal)
            for o in self._orders.values():
                if not o.is_terminal:
                    o.status = OrderStatus.CANCELLED
            logger.info("Cancelled %d orders", count)
            return count
        except Exception as exc:
            logger.error("Failed to cancel all orders: %s", exc)
            return 0

    # ------------------------------------------------------------------
    # Position Sync
    # ------------------------------------------------------------------

    def sync_positions(self) -> int:
        """Synchronize RiskManager positions from Alpaca account.

        Fetches current positions from Alpaca and updates the
        RiskManager's position book.

        Returns:
            Number of positions synced.
        """
        if self._dry_run or not self._client:
            return len(self._risk.positions)

        try:
            alpaca_positions = self._client.get_all_positions()
            synced = 0

            for ap in alpaca_positions:
                # Filter for options positions
                if not hasattr(ap, "asset_class") or str(ap.asset_class) != "us_option":
                    continue

                symbol = str(ap.symbol)
                qty = int(ap.qty) if hasattr(ap, "qty") else 0
                avg_price = float(ap.avg_entry_price) if hasattr(ap, "avg_entry_price") else 0
                current = float(ap.current_price) if hasattr(ap, "current_price") else 0

                # Parse OCC symbol for underlying, type, strike, expiration
                parsed = self._parse_occ_symbol(symbol)

                pos = Position(
                    symbol=symbol,
                    underlying=parsed.get("underlying", ""),
                    option_type=OptionType.CALL if parsed.get("type") == "C" else OptionType.PUT,
                    strike=parsed.get("strike", 0.0),
                    expiration=parsed.get("expiration", ""),
                    quantity=qty,
                    entry_price=avg_price,
                    entry_time=datetime.now(timezone.utc).isoformat(),
                    current_price=current,
                )
                self._risk.positions[symbol] = pos
                synced += 1

            logger.info("Synced %d positions from Alpaca", synced)
            return synced

        except Exception as exc:
            logger.error("Position sync failed: %s", exc)
            return 0

    # ------------------------------------------------------------------
    # Private Helpers
    # ------------------------------------------------------------------

    def _simulate_fill(self, order: TradeOrder) -> TradeOrder:
        """Simulate an order fill in dry-run mode."""
        order.status = OrderStatus.FILLED
        order.filled_qty = order.quantity
        # Simulate slight slippage (0.5% adverse)
        if order.side == OrderSide.SELL:
            order.filled_price = round(order.limit_price * 0.995, 2)
        else:
            order.filled_price = round(order.limit_price * 1.005, 2)
        order.filled_at = datetime.now(timezone.utc).isoformat()
        order.order_id = f"dry_{order.client_order_id}"

        self._orders[order.order_id] = order
        self._register_fill(order)

        logger.info(
            "Order filled (dry run): %s %d × %s @ $%.2f",
            order.side.value,
            order.quantity,
            order.symbol,
            order.filled_price,
        )
        return order

    def _submit_live(self, order: TradeOrder) -> TradeOrder:
        """Submit an order to Alpaca with retry logic."""
        if not self._client or not _ALPACA_AVAILABLE:
            order.status = OrderStatus.REJECTED
            order.error_message = "Alpaca client not available"
            return order

        if not self.is_market_open():
            order.status = OrderStatus.REJECTED
            order.error_message = "Options market is closed"
            logger.warning(
                "Order skipped for %s: options market is closed "
                "(options trade 9:30 AM - 4:00 PM ET, Mon-Fri)",
                order.symbol,
            )
            return order

        for attempt in range(self.MAX_RETRIES):
            try:
                if order.order_type == OrderType.LIMIT:
                    req = LimitOrderRequest(
                        symbol=order.symbol,
                        qty=order.quantity,
                        side=(
                            AlpacaOrderSide.SELL
                            if order.side == OrderSide.SELL
                            else AlpacaOrderSide.BUY
                        ),
                        type=AlpacaOrderType.LIMIT,
                        time_in_force=TimeInForce.DAY,
                        limit_price=order.limit_price,
                        client_order_id=order.client_order_id,
                    )
                else:
                    req = MarketOrderRequest(
                        symbol=order.symbol,
                        qty=order.quantity,
                        side=(
                            AlpacaOrderSide.SELL
                            if order.side == OrderSide.SELL
                            else AlpacaOrderSide.BUY
                        ),
                        type=AlpacaOrderType.MARKET,
                        time_in_force=TimeInForce.DAY,
                        client_order_id=order.client_order_id,
                    )

                result = self._client.submit_order(req)
                order.order_id = str(result.id)
                order.status = OrderStatus.SUBMITTED
                order.submitted_at = datetime.now(timezone.utc).isoformat()

                self._orders[order.order_id] = order
                logger.info(
                    "Order submitted: %s %d × %s @ $%.2f (ID: %s)",
                    order.side.value,
                    order.quantity,
                    order.symbol,
                    order.limit_price,
                    order.order_id,
                )
                return order

            except Exception as exc:
                delay = self.RETRY_DELAY * (2 ** attempt)
                logger.warning(
                    "Order submission attempt %d failed: %s (retry in %.1fs)",
                    attempt + 1,
                    exc,
                    delay,
                )
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(delay)
                else:
                    order.status = OrderStatus.REJECTED
                    order.error_message = str(exc)
                    raise ExecutionError(
                        f"Order failed after {self.MAX_RETRIES} attempts: {exc}"
                    ) from exc

        return order

    def _submit_mleg(self, spread: SpreadOrder) -> SpreadOrder:
        """Submit a multi-leg order to Alpaca.

        Uses Alpaca's MLEG order class so the broker recognizes the
        trade as a defined-risk spread. This is required for accounts
        with Level 3 options approval (no naked/uncovered positions).

        Args:
            spread: SpreadOrder with 2-4 legs.

        Returns:
            Updated SpreadOrder with fill info.
        """
        if not self._client or not _ALPACA_AVAILABLE:
            spread.status = OrderStatus.REJECTED
            logger.error("Cannot submit MLEG order: Alpaca client not available")
            return spread

        # Check market hours before attempting submission
        if not self.is_market_open():
            spread.status = OrderStatus.REJECTED
            for leg in spread.legs:
                leg.status = OrderStatus.REJECTED
                leg.error_message = "Options market is closed"
            logger.warning(
                "MLEG order skipped: options market is closed "
                "(options trade 9:30 AM - 4:00 PM ET, Mon-Fri)"
            )
            return spread

        # Build OptionLegRequest for each leg
        # IMPORTANT: ratio_qty is the RATIO between legs (always 1 for
        # equal-width spreads/condors). The actual number of spreads
        # goes in the parent order's qty field.
        option_legs = []
        order_qty = spread.legs[0].quantity if spread.legs else 1
        for leg in spread.legs:
            alpaca_side = (
                AlpacaOrderSide.SELL
                if leg.side == OrderSide.SELL
                else AlpacaOrderSide.BUY
            )
            option_legs.append(OptionLegRequest(
                symbol=leg.symbol,
                side=alpaca_side,
                ratio_qty=1,  # ratio between legs, NOT absolute quantity
            ))

        for attempt in range(self.MAX_RETRIES):
            try:
                req = MarketOrderRequest(
                    qty=order_qty,
                    order_class=OrderClass.MLEG,
                    time_in_force=TimeInForce.DAY,
                    legs=option_legs,
                )

                result = self._client.submit_order(req)
                spread.order_id = str(result.id)
                spread.status = OrderStatus.SUBMITTED

                # Update individual legs
                for leg in spread.legs:
                    leg.status = OrderStatus.SUBMITTED
                    leg.submitted_at = datetime.now(timezone.utc).isoformat()
                    self._register_fill(leg)

                logger.info(
                    "MLEG order submitted: %d legs, credit=$%.2f, "
                    "max_loss=$%.2f (ID: %s)",
                    len(spread.legs),
                    spread.net_credit,
                    spread.max_loss,
                    spread.order_id,
                )
                return spread

            except Exception as exc:
                delay = self.RETRY_DELAY * (2 ** attempt)
                logger.warning(
                    "MLEG submission attempt %d failed: %s (retry in %.1fs)",
                    attempt + 1,
                    exc,
                    delay,
                )
                if attempt < self.MAX_RETRIES - 1:
                    time.sleep(delay)
                else:
                    spread.status = OrderStatus.REJECTED
                    for leg in spread.legs:
                        leg.status = OrderStatus.REJECTED
                        leg.error_message = str(exc)
                    raise ExecutionError(
                        f"MLEG order failed after {self.MAX_RETRIES} attempts: {exc}"
                    ) from exc

        return spread

    def _register_fill(self, order: TradeOrder) -> None:
        """Register a filled order as a position in RiskManager."""
        qty = order.quantity if order.side == OrderSide.BUY else -order.quantity

        pos = Position(
            symbol=order.symbol,
            underlying=order.underlying,
            option_type=order.option_type,
            strike=order.strike,
            expiration=order.expiration,
            quantity=qty,
            entry_price=order.filled_price,
            entry_time=order.filled_at,
            current_price=order.filled_price,
        )

        # If position exists, update quantity
        if order.symbol in self._risk.positions:
            existing = self._risk.positions[order.symbol]
            existing.quantity += qty
            if existing.quantity == 0:
                self._risk.remove_position(order.symbol)
        else:
            self._risk.add_position(pos)

    @staticmethod
    def _parse_occ_symbol(occ: str) -> dict:
        """Parse OCC option symbol into components.

        Format: UNDERLYING(6) + YYMMDD + C/P + STRIKE(8, no decimal)
        Example: SPY   260417P00550000 → SPY, 2026-04-17, PUT, 550.00

        Returns:
            Dict with underlying, expiration, type, strike.
        """
        try:
            # OCC symbols are 21 chars: 6 underlying + 6 date + 1 type + 8 price
            underlying = occ[:6].strip()
            date_str = occ[6:12]
            opt_type = occ[12]
            strike_raw = occ[13:21]

            expiration = f"20{date_str[:2]}-{date_str[2:4]}-{date_str[4:6]}"
            strike = int(strike_raw) / 1000.0

            return {
                "underlying": underlying,
                "expiration": expiration,
                "type": opt_type,
                "strike": strike,
            }
        except (IndexError, ValueError):
            return {"underlying": "", "expiration": "", "type": "", "strike": 0.0}

    @staticmethod
    def _map_status(alpaca_status: str) -> OrderStatus:
        """Map Alpaca order status to our enum."""
        mapping = {
            "new": OrderStatus.SUBMITTED,
            "accepted": OrderStatus.SUBMITTED,
            "pending_new": OrderStatus.PENDING,
            "partially_filled": OrderStatus.PARTIALLY_FILLED,
            "filled": OrderStatus.FILLED,
            "canceled": OrderStatus.CANCELLED,
            "cancelled": OrderStatus.CANCELLED,
            "expired": OrderStatus.CANCELLED,
            "rejected": OrderStatus.REJECTED,
        }
        return mapping.get(alpaca_status.lower(), OrderStatus.PENDING)
