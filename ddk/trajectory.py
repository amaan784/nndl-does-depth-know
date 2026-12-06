"""layer trajectory of one answer token and its scalar features d, f and r"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

ENTROPY_COLUMNS = ("entropy_resid", "entropy_attn", "entropy_mlp")
FLOAT_COLUMNS = ("p_final_token", *ENTROPY_COLUMNS)


class TraceError(ValueError):
    """a token's layer rows do not form one complete trace"""

    def __init__(self, reason: str, message: str):
        super().__init__(f"{reason}: {message}")
        self.reason = reason


@dataclass
class TokenTrace:
    """per-layer values for one answer token, ordered from the first layer to the last"""

    top_tokens: list[int]
    p_final: list[float]
    entropy_resid: list[float]
    entropy_attn: list[float]
    entropy_mlp: list[float]

    @property
    def num_layers(self) -> int:
        return len(self.top_tokens)

    @property
    def final_confidence(self) -> float:
        # probability the last layer gives its own top token
        return self.p_final[-1]


def _num_layers(top_tokens) -> int:
    num_layers = len(top_tokens)
    if num_layers == 0:
        raise TraceError("empty_trace", "a trajectory needs at least one layer")
    return num_layers


def convergence_depth(top_tokens) -> float:
    """first layer from which the top token stays the final one, over the layer count"""
    num_layers = _num_layers(top_tokens)
    final_token = top_tokens[-1]
    first_layer = num_layers
    # walk back from the last layer while the top token still matches the final one
    while first_layer > 1 and top_tokens[first_layer - 2] == final_token:
        first_layer -= 1
    return first_layer / num_layers


def flip_count(top_tokens) -> int:
    """number of layer-to-layer changes of the top token"""
    num_layers = _num_layers(top_tokens)
    flips = 0
    for layer in range(1, num_layers):
        if top_tokens[layer] != top_tokens[layer - 1]:
            flips += 1
    return flips


def patience(top_tokens) -> float:
    """longest run of consecutive layers with the same top token, over the layer count"""
    num_layers = _num_layers(top_tokens)
    longest_run = 1
    current_run = 1
    for layer in range(1, num_layers):
        if top_tokens[layer] == top_tokens[layer - 1]:
            current_run += 1
        else:
            current_run = 1
        longest_run = max(longest_run, current_run)
    return longest_run / num_layers


def scalar_features(top_tokens) -> dict[str, float]:
    """d is convergence depth, f is the flip count and r is patience"""
    return {
        "d": convergence_depth(top_tokens),
        "f": float(flip_count(top_tokens)),
        "r": patience(top_tokens),
    }


def trace_from_rows(rows: pd.DataFrame, num_layers: int | None = None) -> TokenTrace:
    """rebuild one token's trace from its token_layers rows, given in any order"""
    if rows.empty:
        raise TraceError("empty_trace", "no layer rows for this token")
    layers = rows["layer"].astype(int)
    repeated = layers[layers.duplicated()]
    if not repeated.empty:
        raise TraceError("duplicate_layers", f"layers repeat: {sorted(repeated.unique().tolist())}")

    ordered = rows.sort_values("layer", kind="stable")
    found_layers = ordered["layer"].astype(int).tolist()
    expected_count = len(found_layers) if num_layers is None else num_layers
    expected_layers = list(range(1, expected_count + 1))
    if found_layers != expected_layers:
        raise TraceError("missing_layers", f"expected layers 1..{expected_count}, found {found_layers}")

    values = ordered[list(FLOAT_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise TraceError("non_finite", "a probability or entropy is NaN or infinite")

    top_tokens = ordered["top_token_id"].astype(int).tolist()
    final_tops = ordered["final_top_token_id"].astype(int).unique().tolist()
    # the cache defines the final token as the last layer's top token, so both must agree
    if len(final_tops) != 1 or final_tops[0] != top_tokens[-1]:
        raise TraceError(
            "final_top_mismatch",
            f"final_top_token_id {final_tops} does not match layer {expected_count} top {top_tokens[-1]}",
        )

    return TokenTrace(
        top_tokens=top_tokens,
        p_final=ordered["p_final_token"].astype(float).tolist(),
        entropy_resid=ordered["entropy_resid"].astype(float).tolist(),
        entropy_attn=ordered["entropy_attn"].astype(float).tolist(),
        entropy_mlp=ordered["entropy_mlp"].astype(float).tolist(),
    )
