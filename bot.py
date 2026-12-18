
from __future__ import annotations

import asyncio
import importlib
import os
import re
import shlex
import sys
import time
import threading
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, Optional, Set


PCT_VALUE: Decimal = Decimal("0.00025")
DEFAULT_SYMBOLS: tuple[str, ...] = ("ETH", "BTC", "ZEC", "SOL", "HYPE")

SUPPORTED_SYMBOLS: Set[str] = {
    "DOGE", "SUI", "HYPE", "SOL", "BTC", "ETH", "ZEC", "GOLD"
}

MARKET_ID_MAP: Dict[str, int] = {
    "BTC": 2, "ETH": 3, "SOL": 4, "DOGE": 6,
    "HYPE": 7, "ZEC": 8, "SUI": 9, "GOLD": 10,
}

ACTIVE_ORDERS_CACHE_SEC = 0.25


def _now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _short_err(exc: Exception) -> str:
    raw = " ".join(str(exc).splitlines()).strip()
    if not raw:
        return exc.__class__.__name__
    m = re.search(r"(chain error\s+\S+\s*\([^)]+\))", raw, re.IGNORECASE)
    if m:
        return m.group(1)
    head = raw.split(":", 1)[0].strip()
    return head[:62].rstrip() + "..." if len(head) > 65 else head


def _load_dotenv_if_present() -> None:
    env_path = Path(__file__).resolve().parent / ".env"
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'").strip('"')
        if k and v and k not in os.environ:
            os.environ[k] = v


def _load_sdk_components() -> tuple[Any, Any, Any, Any, Any]:
    here = Path(__file__).resolve().parent

    for p in (
        str(here),
        str(here / "deepx-python-sdk" / "src"),
        str(here / "deepx-python-sdk"),
        str(here.parent / "deepx-python-sdk" / "src"),
    ):
        if p not in sys.path:
            sys.path.insert(0, p)

    for base in ("", "deepx_sdk.", "deepx.", "sdk."):
        try:
            client_mod = importlib.import_module(f"{base}client")
            units_mod = importlib.import_module(f"{base}units")
            return (
                client_mod.ChainClient,
                units_mod.from_base_unit,
                units_mod.from_quote_unit,
                units_mod.to_base_unit,
                units_mod.to_quote_unit,
            )
        except ImportError:
            continue

    raise ImportError(
        "DeepX SDK পাওয়া যায়নি। deepx-python-sdk ফোল্ডারটি আপলোড করুন।"
    )


_load_dotenv_if_present()
ChainClient, from_base_unit, from_quote_unit, to_base_unit, to_quote_unit = (
    _load_sdk_components()
)


@dataclass
class BotConfig:
    substrate_ws: str = field(
        default_factory=lambda: os.getenv(
            "SUBSTRATE_WS", os.getenv("WS_URL", "")
        )
    )
    evm_rpc_url: str = field(
        default_factory=lambda: os.getenv(
            "EVM_RPC_URL", os.getenv("RPC_URL", "")
        )
    )
    private_key: str = field(
        default_factory=lambda: os.getenv("PRIVATE_KEY", "")
    )
    subaccount: str = field(
        default_factory=lambda: os.getenv(
            "SUBACCOUNT", os.getenv("SUBACCOUNT_ADDRESS", "")
        )
    )
    net: Optional[str] = field(
        default_factory=lambda: os.getenv("NET") or None
    )
    min_notional_usdc: Decimal = field(
        default_factory=lambda: Decimal(
            os.getenv("MIN_NOTIONAL_USDC", "1000")
        )
    )
    max_notional_usdc: Decimal = field(
        default_factory=lambda: Decimal(
            os.getenv("MAX_NOTIONAL_USDC", "1250")
        )
    )
    notional_usdc: Decimal = field(
        default_factory=lambda: Decimal(
            os.getenv("NOTIONAL_USDC", "1100")
        )
    )
    default_is_long: bool = field(
        default_factory=lambda: os.getenv(
            "DEFAULT_IS_LONG", "true"
        ).strip().lower() in {"1", "true", "yes", "long", "buy"}
    )
    quote_decimals: int = field(
        default_factory=lambda: int(os.getenv("QUOTE_DECIMALS", "6"))
    )
    poll_interval_sec: float = field(
        default_factory=lambda: float(os.getenv("POLL_INTERVAL_SEC", "1.0"))
    )
    auto_restart_loop: bool = field(
        default_factory=lambda: os.getenv(
            "AUTO_RESTART_LOOP", "true"
        ).strip().lower() in {"1", "true", "yes", "on"}
    )


@dataclass
class MarketSpecCache:
    symbol: str
    market_id: int
    base_decimals: int
    min_order_size_raw: int
    tick_size_raw: int
    step_size_raw: int


@dataclass
class TrackedOrder:
    order_id: int
    is_long: bool
    is_close_order: bool
    target_price_raw: int
    remaining_size_raw: int


class PerpAutonomousBot:
    def __init__(self, cfg: BotConfig) -> None:
        self.cfg = cfg
        self.client = ChainClient(
            substrate_ws=cfg.substrate_ws,
            evm_rpc_url=cfg.evm_rpc_url,
            private_key=cfg.private_key,
            subaccount=cfg.subaccount,
            net=cfg.net,
        )

        self._specs: Dict[str, MarketSpecCache] = {}
        self._enabled: Set[str] = set()
        self._tasks: Dict[str, asyncio.Task] = {}
        self._tracked: Dict[str, TrackedOrder] = {}
        self._open_side_map: Dict[str, bool] = {}
        self._side_toggle: bool = cfg.default_is_long

        self._stop = asyncio.Event()
        self._ctrl_lock = asyncio.Lock()
        self._io_lock = asyncio.Lock()

        # Shared Active Orders cache.
        # All symbol loops reuse the same recent SDK response.
        self._orders_cache = None
        self._orders_cache_time = 0.0
        self._orders_cache_lock = threading.Lock()

    def _next_initial_side(self, sym: str) -> bool:
        if sym in self._open_side_map:
            return self._open_side_map[sym]

        chosen = self._side_toggle
        self._side_toggle = not self._side_toggle
        self._open_side_map[sym] = chosen
        return chosen

    async def _emit(self, line: str) -> None:
        async with self._io_lock:
            print(line, flush=True)

    async def log_open(self, sym: str, is_long: bool, price_raw: int) -> None:
        side = "Long" if is_long else "Short"
        price_str = str(
            from_quote_unit(price_raw, self.cfg.quote_decimals)
        )
        await self._emit(
            f"{_now_str()} | Open | {sym} | {side} | {price_str}"
        )

    async def log_close(self, sym: str, is_long: bool, price_raw: int) -> None:
        side = "Long" if is_long else "Short"
        price_str = str(
            from_quote_unit(price_raw, self.cfg.quote_decimals)
        )
        await self._emit(
            f"{_now_str()} | Close | {sym} | {side} | {price_str}"
        )

    async def log_modify(self, sym: str, is_long: bool, price_raw: int) -> None:
        side = "Long" if is_long else "Short"
        price_str = str(
            from_quote_unit(price_raw, self.cfg.quote_decimals)
        )
        await self._emit(
            f"{_now_str()} | Modify | {sym} | {side} | {price_str}"
        )

    async def log_error(self, sym: str, exc: Exception) -> None:
        await self._emit(
            f"{_now_str()} | Error | {sym} | {_short_err(exc)}"
        )

    def _resolve_mid(self, symbol: str) -> int:
        sym = symbol.upper()
        if sym in MARKET_ID_MAP:
            return MARKET_ID_MAP[sym]
        return int(
            self.client._resolve_perp_market_id(
                market_id=None, symbol=sym
            )
        )

    def _get_spec(self, symbol: str) -> MarketSpecCache:
        sym = symbol.upper()
        cached = self._specs.get(sym)
        if cached is not None:
            return cached

        mid = self._resolve_mid(sym)
        info = self.client.perp_market.perp_markets(market_id=mid)
        spec = info.order_spec

        cached = MarketSpecCache(
            symbol=sym,
            market_id=mid,
            base_decimals=int(info.base_decimal),
            min_order_size_raw=int(spec.min_order_size),
            tick_size_raw=int(spec.tick_size),
            step_size_raw=int(spec.step_size),
        )
        self._specs[sym] = cached
        return cached

    def _snap_size_raw(
        self, raw_size: int, spec: MarketSpecCache
    ) -> int:
        step = max(1, spec.step_size_raw)
        snapped = (max(0, int(raw_size)) // step) * step
        return max(snapped, spec.min_order_size_raw)

    def _snap_price_raw(
        self, raw_price: int, spec: MarketSpecCache, is_long: bool
    ) -> int:
        tick = max(1, spec.tick_size_raw)
        p = max(1, int(raw_price))
        return (
            (p // tick) * tick
            if is_long
            else ((p + tick - 1) // tick) * tick
        )

    def _target_price_raw(
        self, mark_price_raw: int, sym: str, is_long: bool
    ) -> int:
        mark_dec = from_quote_unit(
            mark_price_raw, self.cfg.quote_decimals
        )
        target_dec = (
            mark_dec - PCT_VALUE
            if is_long
            else mark_dec + PCT_VALUE
        )
        q_scale = Decimal(10) ** -self.cfg.quote_decimals
        raw_p = to_quote_unit(
            target_dec.quantize(q_scale, rounding=ROUND_HALF_UP),
            self.cfg.quote_decimals,
        )
        return self._snap_price_raw(
            raw_p, self._get_spec(sym), is_long=is_long
        )

    def _open_size_raw(self, mark_price_raw: int, sym: str) -> int:
        spec = self._get_spec(sym)
        mark_dec = from_quote_unit(
            mark_price_raw, self.cfg.quote_decimals
        )

        if mark_dec <= 0:
            return spec.min_order_size_raw

        notional = min(
            max(
                self.cfg.notional_usdc,
                self.cfg.min_notional_usdc,
            ),
            self.cfg.max_notional_usdc,
        )

        b_scale = Decimal(10) ** -spec.base_decimals
        base_qty = (notional / mark_dec).quantize(
            b_scale, rounding=ROUND_DOWN
        )

        return self._snap_size_raw(
            to_base_unit(base_qty, spec.base_decimals), spec
        )

    @staticmethod
    def _extract_order_id(
        res: Any, fallback: Optional[int] = None
    ) -> Optional[int]:
        for attr in ("order_id", "new_order_id", "id"):
            val = getattr(res, attr, None)
            if val is not None:
                return int(val)

        ev = getattr(res, "event", None)
        if isinstance(ev, dict):
            for k in ("order_id", "new_order_id", "orderId"):
                if ev.get(k) is not None:
                    return int(ev[k])

        return fallback

    def _fetch_order_detail(self, order_id: int) -> Optional[Any]:
        try:
            return self.client.perp_market.order_info(
                user=self.cfg.subaccount,
                order_id=int(order_id),
            )
        except Exception:
            return None

    def _get_active_orders(self):
        """
        Fetch global active orders once per cache window.
        The lock prevents multiple symbol threads from making
        the same request simultaneously.
        """
        now = time.monotonic()

        with self._orders_cache_lock:
            now = time.monotonic()

            if (
                self._orders_cache is not None
                and now - self._orders_cache_time
                < ACTIVE_ORDERS_CACHE_SEC
            ):
                return self._orders_cache

            orders = self.client.perp_market.user_active_orders(
                user=self.cfg.subaccount
            )

            # Keep one shared immutable container instead of
            # retaining multiple copies for each symbol.
            self._orders_cache = tuple(orders)
            self._orders_cache_time = time.monotonic()
            return self._orders_cache

    def _read_snapshot(self, sym: str):
        spec = self._get_spec(sym)

        mark_raw = int(
            self.client.perp_market.mark_price_for(
                market_id=spec.market_id
            )
        )

        positions = self.client.perp_market.user_perp_positions(
            user=self.cfg.subaccount,
            market_ids=[spec.market_id],
        )

        all_orders = self._get_active_orders()

        active_orders = [
            o for o in all_orders
            if int(getattr(o, "market_id", -1)) == spec.market_id
        ]

        active_pos: Optional[tuple[int, bool]] = None

        for p in positions:
            raw_amt = int(getattr(p, "base_asset_amount", 0))
            if raw_amt != 0:
                is_long_attr = getattr(p, "is_long", None)
                pos_is_long = (
                    bool(is_long_attr)
                    if is_long_attr is not None
                    else raw_amt > 0
                )
                active_pos = (abs(raw_amt), pos_is_long)
                break

        return spec, mark_raw, active_pos, active_orders

    async def _submit_limit_maker(
        self,
        *,
        sym: str,
        market_id: int,
        is_long: bool,
        size_raw: int,
        price_raw: int,
        is_close_order: bool,
    ) -> None:
        if int(size_raw) <= 0:
            return

        res = await asyncio.to_thread(
            self.client.perp_market.place_perp_order_limit,
            market_id=market_id,
            is_long=is_long,
            size=int(size_raw),
            price=int(price_raw),
            take_profit=None,
            stop_loss=None,
            post_only=1,
        )

        oid = self._extract_order_id(res)

        if oid is not None:
            self._tracked[sym] = TrackedOrder(
                oid,
                is_long,
                is_close_order,
                int(price_raw),
                int(size_raw),
            )

        if is_close_order:
            await self.log_close(sym, is_long, int(price_raw))
        else:
            await self.log_open(sym, is_long, int(price_raw))

    async def _atomic_modify_maker(
        self,
        *,
        sym: str,
        market_id: int,
        order_id: int,
        is_long: bool,
        new_price_raw: int,
        remaining_size_raw: int,
        is_close_order: bool,
    ) -> None:
        if int(remaining_size_raw) <= 0:
            return

        try:
            res = await asyncio.to_thread(
                self.client.perp_market.modify_order,
                market_id=market_id,
                order_id=int(order_id),
                is_long=is_long,
                price=int(new_price_raw),
                size=int(remaining_size_raw),
                new_total_quantity=None,
                take_profit=None,
                stop_loss=None,
                post_only=1,
            )
        except Exception as exc:
            if "OrderNotFound" in str(exc) or "22_13" in str(exc):
                self._tracked.pop(sym, None)
                return
            raise

        new_oid = self._extract_order_id(
            res, fallback=int(order_id)
        )

        self._tracked[sym] = TrackedOrder(
            int(new_oid),
            is_long,
            is_close_order,
            int(new_price_raw),
            int(remaining_size_raw),
        )

        await self.log_modify(sym, is_long, int(new_price_raw))

    async def _cancel_order(
        self, sym: str, market_id: int, order_id: int
    ) -> None:
        try:
            await asyncio.to_thread(
                self.client.perp_market.cancel_order,
                market_id=market_id,
                order_id=int(order_id),
            )
        except Exception as exc:
            if (
                "OrderNotFound" not in str(exc)
                and "22_13" not in str(exc)
            ):
                raise
        finally:
            self._tracked.pop(sym, None)

    async def _symbol_loop(self, sym: str) -> None:
        while not self._stop.is_set() and sym in self._enabled:
            try:
                spec, mark_raw, active_pos, active_orders = (
                    await asyncio.to_thread(
                        self._read_snapshot, sym
                    )
                )

                if active_pos is not None:
                    pos_size_raw, pos_is_long = active_pos
                    close_is_long = not pos_is_long

                    expected_close_price = self._target_price_raw(
                        mark_raw, sym, is_long=close_is_long
                    )

                    if active_orders:
                        order = active_orders[0]
                        oid = int(getattr(order, "order_id"))

                        detail = await asyncio.to_thread(
                            self._fetch_order_detail, oid
                        )

                        rem_raw = (
                            int(getattr(detail, "size_remain", 0))
                            if detail is not None
                            else pos_size_raw
                        )

                        target_rem = min(pos_size_raw, rem_raw)

                        prev = self._tracked.get(sym)
                        last_price = (
                            prev.target_price_raw
                            if prev and prev.is_close_order
                            else -1
                        )

                        if (
                            target_rem > 0
                            and expected_close_price != last_price
                        ):
                            await self._atomic_modify_maker(
                                sym=sym,
                                market_id=spec.market_id,
                                order_id=oid,
                                is_long=close_is_long,
                                new_price_raw=expected_close_price,
                                remaining_size_raw=target_rem,
                                is_close_order=True,
                            )
                    else:
                        await self._submit_limit_maker(
                            sym=sym,
                            market_id=spec.market_id,
                            is_long=close_is_long,
                            size_raw=pos_size_raw,
                            price_raw=expected_close_price,
                            is_close_order=True,
                        )

                else:
                    open_side = self._next_initial_side(sym)

                    if active_orders:
                        order = active_orders[0]
                        oid = int(getattr(order, "order_id"))

                        detail = await asyncio.to_thread(
                            self._fetch_order_detail, oid
                        )

                        if detail is None:
                            self._tracked.pop(sym, None)
                            await asyncio.sleep(
                                self.cfg.poll_interval_sec
                            )
                            continue

                        orig_raw = int(getattr(detail, "size", 0))
                        rem_raw = int(
                            getattr(detail, "size_remain", 0)
                        )
                        filled_raw = int(
                            getattr(
                                detail,
                                "size_filled",
                                max(0, orig_raw - rem_raw),
                            )
                        )

                        if rem_raw <= 0:
                            self._tracked.pop(sym, None)
                            await asyncio.sleep(
                                self.cfg.poll_interval_sec
                            )
                            continue

                        expected_open_price = self._target_price_raw(
                            mark_raw, sym, is_long=open_side
                        )

                        prev = self._tracked.get(sym)
                        last_price = (
                            prev.target_price_raw
                            if prev and not prev.is_close_order
                            else -1
                        )

                        if expected_open_price != last_price:
                            if filled_raw > 0 and rem_raw > 0:
                                await self._cancel_order(
                                    sym, spec.market_id, oid
                                )
                                continue

                            await self._atomic_modify_maker(
                                sym=sym,
                                market_id=spec.market_id,
                                order_id=oid,
                                is_long=open_side,
                                new_price_raw=expected_open_price,
                                remaining_size_raw=rem_raw,
                                is_close_order=False,
                            )

                    else:
                        self._tracked.pop(sym, None)

                        open_sz = self._open_size_raw(
                            mark_raw, sym
                        )
                        open_pr = self._target_price_raw(
                            mark_raw, sym, is_long=open_side
                        )

                        await self._submit_limit_maker(
                            sym=sym,
                            market_id=spec.market_id,
                            is_long=open_side,
                            size_raw=open_sz,
                            price_raw=open_pr,
                            is_close_order=False,
                        )

            except asyncio.CancelledError:
                break

            except Exception as exc:
                await self.log_error(sym, exc)
                if not self.cfg.auto_restart_loop:
                    break

            await asyncio.sleep(self.cfg.poll_interval_sec)

    async def _enable_locked(self, sym: str) -> None:
        self._enabled.add(sym)
        self._next_initial_side(sym)

        await asyncio.to_thread(self._get_spec, sym)

        self._tasks[sym] = asyncio.create_task(
            self._symbol_loop(sym),
            name=f"perp-{sym}",
        )

    async def _disable_locked(self, sym: str) -> None:
        self._enabled.discard(sym)
        self._tracked.pop(sym, None)

        task = self._tasks.pop(sym, None)

        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def enable_symbols(self, symbols: list[str]) -> list[str]:
        msgs: list[str] = []

        async with self._ctrl_lock:
            for raw in symbols:
                sym = raw.strip().upper()

                if sym not in SUPPORTED_SYMBOLS:
                    msgs.append(f"invalid symbol: {raw}")
                elif sym in self._enabled:
                    msgs.append(f"{sym}: already running")
                else:
                    await self._enable_locked(sym)
                    msgs.append(f"{sym}: enabled")

        return msgs

    async def disable_symbols(self, symbols: list[str]) -> list[str]:
        msgs: list[str] = []

        async with self._ctrl_lock:
            for raw in symbols:
                sym = raw.strip().upper()

                if sym not in self._enabled:
                    msgs.append(f"{sym}: already stopped")
                else:
                    await self._disable_locked(sym)
                    msgs.append(f"{sym}: disabled")

        return msgs

    async def set_symbols(self, symbols: list[str]) -> str:
        target = {
            s.strip().upper()
            for s in symbols
            if s.strip().upper() in SUPPORTED_SYMBOLS
        }

        async with self._ctrl_lock:
            for sym in list(self._enabled - target):
                await self._disable_locked(sym)

            for sym in list(target - self._enabled):
                await self._enable_locked(sym)

        return self.status_text()

    def status_text(self) -> str:
        active = sorted(self._enabled)
        return (
            f"active ({len(active)}): "
            f"{', '.join(active) if active else 'none'}"
        )

    async def terminal_loop(self) -> None:
        print(
            "Commands: enable <SYM...> | disable <SYM...> | "
            "set <SYM...> | status | quit",
            flush=True,
        )

        loop = asyncio.get_running_loop()

        while not self._stop.is_set():
            try:
                line = await loop.run_in_executor(
                    None, sys.stdin.readline
                )
            except Exception:
                await asyncio.sleep(2.0)
                continue

            if not line:
                await asyncio.sleep(5.0)
                continue

            parts = shlex.split(line.strip())

            if not parts:
                continue

            cmd, args = parts[0].lower(), parts[1:]

            if cmd in {"quit", "exit"}:
                self._stop.set()
                await self.set_symbols([])
                break

            if cmd == "status":
                print(self.status_text(), flush=True)

            elif cmd == "enable":
                for m in await self.enable_symbols(args):
                    print(m, flush=True)

            elif cmd == "disable":
                for m in await self.disable_symbols(args):
                    print(m, flush=True)

            elif cmd == "set":
                print(await self.set_symbols(args), flush=True)

    async def run(
        self, initial_symbols: Optional[list[str]] = None
    ) -> None:
        if initial_symbols:
            await self.set_symbols(initial_symbols)

        await self.terminal_loop()
        self.client.close()


if __name__ == "__main__":
    cfg = BotConfig()
    bot = PerpAutonomousBot(cfg)

    raw_init = os.getenv(
        "INITIAL_SYMBOLS",
        ",".join(DEFAULT_SYMBOLS),
    )

    init_list = [
        s.strip().upper()
        for s in raw_init.split(",")
        if s.strip()
    ]

    asyncio.run(bot.run(init_list))
