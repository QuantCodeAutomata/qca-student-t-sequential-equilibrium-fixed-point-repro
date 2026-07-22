"""
Synthetic LOBSTER data generator.

Generates realistic HFT message and order-book files in LOBSTER format
for AAPL, MSFT, and INTC to enable empirical experiments without requiring
a LOBSTER subscription.

Custom implementation — no library equivalent for LOBSTER synthetic generation.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
from pathlib import Path


# Stock-specific parameters
STOCK_PARAMS: dict[str, dict] = {
    "AAPL": {
        "mid_price": 175.0,
        "spread_bps": 0.7,
        "avg_trade_size": 200,
        "trade_freq_per_sec": 8,
        "tick_size": 0.01,
    },
    "MSFT": {
        "mid_price": 420.0,
        "spread_bps": 0.6,
        "avg_trade_size": 150,
        "trade_freq_per_sec": 5,
        "tick_size": 0.01,
    },
    "INTC": {
        "mid_price": 25.0,
        "spread_bps": 1.5,
        "avg_trade_size": 500,
        "trade_freq_per_sec": 3,
        "tick_size": 0.01,
    },
}

# Session in seconds since midnight
SESSION_START_S = 34200   # 9:30 AM
SESSION_END_S = 57600     # 4:00 PM
SESSION_DURATION_S = SESSION_END_S - SESSION_START_S  # 23400 s

# Block boundaries in seconds (55-minute blocks starting at 10:00 AM = 36000s)
BLOCK_BOUNDARIES_S = [36000, 39300, 42600, 45900, 49200, 52500, 55800]

NS_PER_SEC = 1_000_000_000


def _generate_book_levels(
    mid: float,
    half_spread: float,
    rng: np.random.Generator,
    n_levels: int = 10,
    tick: float = 0.01,
) -> dict:
    """Generate a synthetic 10-level order book around mid price."""
    ask = mid + half_spread
    bid = mid - half_spread

    book: dict = {}
    for lvl in range(1, n_levels + 1):
        ask_px = round(ask + (lvl - 1) * tick, 4)
        bid_px = round(bid - (lvl - 1) * tick, 4)
        ask_sz = int(rng.lognormal(mean=5.0, sigma=0.8))
        bid_sz = int(rng.lognormal(mean=5.0, sigma=0.8))
        book[f"ask_price_{lvl}"] = ask_px
        book[f"ask_size_{lvl}"] = max(ask_sz, 100)
        book[f"bid_price_{lvl}"] = bid_px
        book[f"bid_size_{lvl}"] = max(bid_sz, 100)
    return book


def _is_heavy_second(t_sec: int) -> bool:
    """Return True if t_sec falls in a heavy-tail block (blocks 0 and 3 of 6)."""
    for b_idx in range(6):
        if BLOCK_BOUNDARIES_S[b_idx] <= t_sec < BLOCK_BOUNDARIES_S[b_idx + 1]:
            return b_idx % 3 == 0
    return False


def generate_lobster_day(
    stock: str, date: str, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate one day of synthetic LOBSTER message and order-book data.

    Fully vectorized via numpy batch sampling for speed.

    Parameters
    ----------
    stock : str — ticker symbol ('AAPL', 'MSFT', 'INTC')
    date : str — date string 'YYYY-MM-DD'
    seed : int — random seed for reproducibility

    Returns
    -------
    messages_df : pd.DataFrame with LOBSTER message format
    book_df : pd.DataFrame with LOBSTER order-book format
    """
    if stock not in STOCK_PARAMS:
        raise ValueError(f"Unknown stock: {stock}. Choose from {list(STOCK_PARAMS.keys())}")

    rng = np.random.default_rng(seed)
    p = STOCK_PARAMS[stock]
    mid = p["mid_price"]
    spread_bps = p["spread_bps"]
    avg_size = p["avg_trade_size"]
    freq = p["trade_freq_per_sec"]
    tick = p["tick_size"]
    half_spread_base = mid * spread_bps / 20000.0

    # ------------------------------------------------------------------ #
    # 1. Classify every session second as heavy or normal (vectorized)     #
    # ------------------------------------------------------------------ #
    all_secs = np.arange(SESSION_START_S, SESSION_END_S, dtype=np.int64)  # 23400
    heavy_mask = np.zeros(len(all_secs), dtype=bool)
    for b_idx in range(6):
        lo_b = BLOCK_BOUNDARIES_S[b_idx]
        hi_b = BLOCK_BOUNDARIES_S[b_idx + 1]
        if b_idx % 3 == 0:
            heavy_mask |= (all_secs >= lo_b) & (all_secs < hi_b)

    eff_freq_trade = np.where(heavy_mask, freq * 2.0, freq * 1.0)  # (23400,)
    eff_freq_limit = eff_freq_trade * 3.0

    # ------------------------------------------------------------------ #
    # 2. Sample per-second event counts in bulk                            #
    # ------------------------------------------------------------------ #
    n_trades_per_sec = rng.poisson(eff_freq_trade)   # (23400,)
    n_limits_per_sec = rng.poisson(eff_freq_limit)   # (23400,)
    total_trades = int(n_trades_per_sec.sum())
    total_limits = int(n_limits_per_sec.sum())
    total_msgs = total_trades + total_limits

    # ------------------------------------------------------------------ #
    # 3. Build second-level index arrays via repeat                        #
    # ------------------------------------------------------------------ #
    trade_sec_idx = np.repeat(np.arange(len(all_secs)), n_trades_per_sec)
    limit_sec_idx = np.repeat(np.arange(len(all_secs)), n_limits_per_sec)

    trade_secs = all_secs[trade_sec_idx]           # base seconds for trades
    limit_secs = all_secs[limit_sec_idx]           # base seconds for limits
    trade_heavy = heavy_mask[trade_sec_idx]        # heavy flag per trade

    # ------------------------------------------------------------------ #
    # 4. Vectorized trade generation                                        #
    # ------------------------------------------------------------------ #
    # Timestamps (sub-second jitter)
    trade_ts = trade_secs * NS_PER_SEC + rng.integers(0, NS_PER_SEC, total_trades)

    # Sizes
    # Heavy: Pareto-like  size = avg * U^{-1/2}; Normal: lognormal
    u_heavy = rng.uniform(0, 1, total_trades)
    size_heavy = (avg_size * (1 - u_heavy) ** (-0.5)).clip(1, avg_size * 50)
    size_normal = np.exp(
        rng.normal(np.log(avg_size) - 0.5 * 0.7**2, 0.7, total_trades)
    ).clip(1)
    trade_sizes = np.where(trade_heavy, size_heavy, size_normal).astype(np.int64).clip(1)

    # Directions and event types
    trade_dir = rng.choice(np.array([1, -1]), total_trades)
    trade_type = rng.choice(np.array([4, 5]), total_trades, p=[0.85, 0.15])

    # Mid prices: cumulative random walk applied at trade level
    mid_increments = rng.normal(0, mid * 0.00005, total_trades)
    mid_walk = mid + np.cumsum(mid_increments)
    mid_walk = np.maximum(mid_walk, mid * 0.85)  # prevent extreme downward drift
    trade_prices = ((mid_walk + trade_dir * half_spread_base) * 10000).astype(np.int64)

    # ------------------------------------------------------------------ #
    # 5. Vectorized limit-order generation                                  #
    # ------------------------------------------------------------------ #
    limit_ts = limit_secs * NS_PER_SEC + rng.integers(0, NS_PER_SEC, total_limits)
    limit_type = rng.choice(np.array([1, 2, 3]), total_limits, p=[0.5, 0.3, 0.2])
    limit_sizes = np.exp(
        rng.normal(np.log(avg_size), 0.5, total_limits)
    ).clip(1).astype(np.int64)
    limit_dir = rng.choice(np.array([1, -1]), total_limits)
    final_mid = mid_walk[-1] if total_trades > 0 else mid
    limit_prices = ((final_mid + limit_dir * half_spread_base
                     * rng.uniform(0.5, 2.0, total_limits)) * 10000).astype(np.int64)

    # ------------------------------------------------------------------ #
    # 6. Assemble messages DataFrame                                        #
    # ------------------------------------------------------------------ #
    trade_df = pd.DataFrame({
        "timestamp": trade_ts,
        "event_type": trade_type,
        "order_id": np.arange(1_000_000, 1_000_000 + total_trades, dtype=np.int64),
        "size": trade_sizes,
        "price": trade_prices,
        "direction": trade_dir,
    })
    limit_df = pd.DataFrame({
        "timestamp": limit_ts,
        "event_type": limit_type,
        "order_id": np.arange(2_000_000, 2_000_000 + total_limits, dtype=np.int64),
        "size": limit_sizes,
        "price": limit_prices,
        "direction": limit_dir,
    })
    messages_df = (
        pd.concat([trade_df, limit_df], ignore_index=True)
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------------ #
    # 7. Book snapshots every second (vectorized level generation)          #
    # ------------------------------------------------------------------ #
    n_levels = 10
    # Per-second mid price from random-walk: use last trade mid in each second.
    # Vectorized using np.unique + direct assignment, then forward-fill.
    sec_mid = np.full(len(all_secs), mid, dtype=np.float64)
    if total_trades > 0:
        # For each second index, find the global index of the LAST trade
        # (trade_sec_idx is non-decreasing since trades are ordered by second).
        # np.unique with return_index gives the FIRST occurrence; we want the last.
        unique_si, last_pos = np.unique(trade_sec_idx[::-1], return_index=True)
        last_trade_in_sec = (total_trades - 1) - last_pos   # map back to forward order
        sec_mid[unique_si] = mid_walk[last_trade_in_sec]
        # Forward-fill: propagate mid to seconds with no trades
        # Mark unset entries as NaN, then ffill, then fill leading NaN with mid
        unset = np.ones(len(all_secs), dtype=bool)
        unset[unique_si] = False
        sec_mid_s = pd.Series(sec_mid)
        sec_mid_s[unset] = np.nan
        sec_mid_s = sec_mid_s.ffill().fillna(mid)
        sec_mid = sec_mid_s.to_numpy(dtype=np.float64)

    half_spreads = sec_mid * spread_bps / 20000.0
    book_ts = all_secs * NS_PER_SEC

    # Generate all book levels at once
    n_secs = len(all_secs)
    # Level offsets: shape (n_secs, n_levels)
    level_offsets = np.arange(n_levels, dtype=np.float64) * tick

    ask_prices = np.round(sec_mid[:, None] + half_spreads[:, None] + level_offsets[None, :], 4)
    bid_prices = np.round(sec_mid[:, None] - half_spreads[:, None] - level_offsets[None, :], 4)
    ask_sizes = np.exp(rng.normal(5.0, 0.8, (n_secs, n_levels))).clip(100).astype(int)
    bid_sizes = np.exp(rng.normal(5.0, 0.8, (n_secs, n_levels))).clip(100).astype(int)

    book_data: dict = {"timestamp": book_ts}
    for lvl in range(1, n_levels + 1):
        book_data[f"ask_price_{lvl}"] = ask_prices[:, lvl - 1]
        book_data[f"ask_size_{lvl}"] = ask_sizes[:, lvl - 1]
        book_data[f"bid_price_{lvl}"] = bid_prices[:, lvl - 1]
        book_data[f"bid_size_{lvl}"] = bid_sizes[:, lvl - 1]

    book_df = pd.DataFrame(book_data).sort_values("timestamp").reset_index(drop=True)

    return messages_df, book_df


def generate_sample(stock: str, dates: list[str], output_dir: str) -> None:
    """
    Generate and save synthetic LOBSTER files for all specified dates.

    Files are saved as:
    {output_dir}/{stock}/{stock}_{date}_34200000_57600000_message_10.csv
    {output_dir}/{stock}/{stock}_{date}_34200000_57600000_orderbook_10.csv

    Parameters
    ----------
    stock : str — ticker
    dates : list[str] — list of date strings 'YYYY-MM-DD'
    output_dir : str — base directory for output
    """
    stock_dir = Path(output_dir) / stock
    stock_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {len(dates)} days of synthetic LOBSTER data for {stock}...")
    for i, date in enumerate(dates):
        seed = hash((stock, date)) % (2**31)
        messages_df, book_df = generate_lobster_day(stock, date, seed)

        # Save in LOBSTER CSV format (no header for book, header for messages)
        msg_file = stock_dir / f"{stock}_{date}_34200000_57600000_message_10.csv"
        book_file = stock_dir / f"{stock}_{date}_34200000_57600000_orderbook_10.csv"

        messages_df.to_csv(msg_file, index=False)
        book_df.to_csv(book_file, index=False)

        if (i + 1) % 5 == 0 or (i + 1) == len(dates):
            print(f"  [{stock}] {i+1}/{len(dates)} days done.")

    print(f"  Done. Files saved to {stock_dir}")


if __name__ == "__main__":
    dates = pd.bdate_range("2026-04-01", "2026-05-01").strftime("%Y-%m-%d").tolist()
    print(f"Trading dates: {dates[0]} to {dates[-1]}, total={len(dates)}")
    output_dir = Path(__file__).parent
    for stock in ["AAPL", "MSFT", "INTC"]:
        generate_sample(stock, dates, str(output_dir))
    print("All synthetic LOBSTER data generated.")
