"""
LOBSTER message and order-book data preprocessing pipeline.

Converts raw LOBSTER files to cleaned 5-second window panels with
signed execution flow, midquote, and relative quoted spread.

Custom implementation — no standard package handles LOBSTER-specific format.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


# Session bounds in seconds since midnight
SESSION_START_S = 36000   # 10:00 AM
SESSION_END_S = 55800     # 3:30 PM
NS_PER_SEC = 1_000_000_000
WINDOW_SIZE_S = 5


def load_lobster_day(
    stock: str, date: str, data_dir: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load LOBSTER message and order-book files for one stock-day.

    Parameters
    ----------
    stock : str — ticker
    date : str — 'YYYY-MM-DD'
    data_dir : str — directory containing {stock}/ subdirectory

    Returns
    -------
    (messages_df, book_df)
    """
    base = Path(data_dir) / stock
    msg_file = base / f"{stock}_{date}_34200000_57600000_message_10.csv"
    book_file = base / f"{stock}_{date}_34200000_57600000_orderbook_10.csv"

    messages_df = pd.read_csv(msg_file)
    book_df = pd.read_csv(book_file)

    # Ensure expected columns
    if "timestamp" not in messages_df.columns:
        messages_df.columns = [
            "timestamp", "event_type", "order_id", "size", "price", "direction"
        ]

    book_cols = ["timestamp"]
    for lvl in range(1, 11):
        book_cols += [f"ask_price_{lvl}", f"ask_size_{lvl}"]
    for lvl in range(1, 11):
        book_cols += [f"bid_price_{lvl}", f"bid_size_{lvl}"]

    if list(book_df.columns) != book_cols:
        if len(book_df.columns) == 41:
            book_df.columns = book_cols

    return messages_df, book_df


def apply_session_filter(
    messages: pd.DataFrame, book: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Restrict to 10:00–15:30 Eastern and remove invalid quote states.

    Converts nanosecond timestamps to seconds and filters to session window.
    Crossed-spread observations are removed.

    Parameters
    ----------
    messages : pd.DataFrame
    book : pd.DataFrame

    Returns
    -------
    Filtered (messages, book)
    """
    # Convert nanosecond timestamps to seconds
    messages = messages.copy()
    book = book.copy()

    messages["ts_sec"] = messages["timestamp"] / NS_PER_SEC
    book["ts_sec"] = book["timestamp"] / NS_PER_SEC

    # Session filter
    msg_mask = (messages["ts_sec"] >= SESSION_START_S) & (messages["ts_sec"] < SESSION_END_S)
    book_mask = (book["ts_sec"] >= SESSION_START_S) & (book["ts_sec"] < SESSION_END_S)

    messages = messages[msg_mask].reset_index(drop=True)
    book = book[book_mask].reset_index(drop=True)

    # Remove crossed-spread book snapshots
    if "ask_price_1" in book.columns and "bid_price_1" in book.columns:
        valid_spread = book["ask_price_1"] > book["bid_price_1"]
        book = book[valid_spread].reset_index(drop=True)

    return messages, book


def build_5s_windows(messages: pd.DataFrame, book: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate data into non-overlapping 5-second windows.

    Execution flow Q is computed from message types 4 and 5 only,
    with LOBSTER sign convention reversed so buy-initiated = +1.

    Parameters
    ----------
    messages : pd.DataFrame — filtered messages with 'ts_sec' column
    book : pd.DataFrame — filtered book with 'ts_sec' column

    Returns
    -------
    pd.DataFrame with 3960 rows per day, columns:
    window_idx, window_start, window_end, Q, abs_Q, mid, bid, ask, spread_bps
    """
    window_starts = np.arange(SESSION_START_S, SESSION_END_S, WINDOW_SIZE_S)
    n_windows = len(window_starts)  # should be 3960

    # Execution messages only (types 4 and 5)
    exec_mask = messages["event_type"].isin([4, 5])
    exec_msgs = messages[exec_mask].copy()
    # Reverse LOBSTER sign: LOBSTER 1=sell-initiated, so multiply by -1 to get signed trade
    # Paper: buy-initiated executions are positive
    exec_msgs["signed_size"] = -exec_msgs["direction"] * exec_msgs["size"]

    # Assign each execution to a window
    exec_msgs["window_idx"] = (
        (exec_msgs["ts_sec"] - SESSION_START_S) // WINDOW_SIZE_S
    ).astype(int).clip(0, n_windows - 1)

    # Aggregate Q per window
    Q_agg = exec_msgs.groupby("window_idx")["signed_size"].sum()

    # Build book lookup for end-of-window quotes
    # For each window [t, t+5), use last book entry before t+5
    book_sorted = book.sort_values("ts_sec")
    book_sorted["window_idx"] = (
        (book_sorted["ts_sec"] - SESSION_START_S) // WINDOW_SIZE_S
    ).astype(int).clip(0, n_windows - 1)

    # For each window, take the last book snapshot
    book_last = book_sorted.groupby("window_idx").last().reset_index()
    book_dict: dict[int, dict] = {}
    for _, row in book_last.iterrows():
        idx = int(row["window_idx"])
        book_dict[idx] = {
            "ask": float(row.get("ask_price_1", np.nan)),
            "bid": float(row.get("bid_price_1", np.nan)),
        }

    rows: list[dict] = []
    prev_ask, prev_bid = np.nan, np.nan

    for i, ws in enumerate(window_starts):
        we = ws + WINDOW_SIZE_S
        Q = float(Q_agg.get(i, 0.0))

        # Get end-of-window quote (forward-fill if missing)
        if i in book_dict:
            ask = book_dict[i]["ask"]
            bid = book_dict[i]["bid"]
            if np.isfinite(ask) and np.isfinite(bid) and ask > bid:
                prev_ask, prev_bid = ask, bid
            else:
                ask, bid = prev_ask, prev_bid
        else:
            ask, bid = prev_ask, prev_bid

        mid = (ask + bid) / 2.0 if (np.isfinite(ask) and np.isfinite(bid)) else np.nan
        spread_bps = (
            10000.0 * (ask - bid) / mid
            if (np.isfinite(mid) and mid > 0)
            else np.nan
        )

        rows.append({
            "window_idx": i,
            "window_start": float(ws),
            "window_end": float(we),
            "Q": Q,
            "abs_Q": abs(Q),
            "mid": mid,
            "bid": bid,
            "ask": ask,
            "spread_bps": spread_bps,
        })

    return pd.DataFrame(rows, dtype=np.float64).assign(window_idx=lambda x: x["window_idx"].astype(int))


def compute_normalized_flow(window_panel: pd.DataFrame) -> pd.DataFrame:
    """
    Compute normalized flow X and signed flow regressor q.

    X = |Q| / median{|Q| : |Q| > 0}
    q = sign(Q) * log(1 + X), with q=0 when Q=0.

    Parameters
    ----------
    window_panel : pd.DataFrame — output from build_5s_windows

    Returns
    -------
    pd.DataFrame with added columns X, q, median_nonzero_abs_Q
    """
    wp = window_panel.copy()
    nonzero_mask = wp["abs_Q"] > 0
    if nonzero_mask.sum() == 0:
        wp["median_nonzero_abs_Q"] = np.nan
        wp["X"] = 0.0
        wp["q"] = 0.0
        return wp

    median_abs_Q = float(np.median(wp.loc[nonzero_mask, "abs_Q"].values))
    wp["median_nonzero_abs_Q"] = median_abs_Q
    wp["X"] = wp["abs_Q"] / median_abs_Q
    wp["q"] = np.where(
        wp["Q"] != 0,
        np.sign(wp["Q"]) * np.log1p(wp["X"]),
        0.0
    )
    return wp
