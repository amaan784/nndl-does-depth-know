"""question-level feature records built from the per-layer cache

each answer row becomes one record per token-position variant
"""

from __future__ import annotations

import pandas as pd

from ddk.trajectory import TokenTrace, TraceError, scalar_features, trace_from_rows

VARIANTS = ("first_content", "last_token", "aggregate")
ANSWER_KEY = ["run_id", "question_id", "sample_idx"]
TOKEN_KEY = [*ANSWER_KEY, "answer_token_index"]
LABEL_COLUMNS = ["correct_strict", "correct_lenient"]
RECORD_COLUMNS = [*ANSWER_KEY, "split", *LABEL_COLUMNS, "variant", "status", "n_tokens", "token_index"]
SCALARS = ["d", "f", "r"]


def layer_columns(prefix: str, num_layers: int) -> list[str]:
    """per-layer names such as traj_01 to traj_28, zero-padded so they sort by layer"""
    names = []
    for layer in range(1, num_layers + 1):
        names.append(f"{prefix}_{layer:02d}")
    return names


def feature_families(num_layers: int) -> dict[str, list[str]]:
    """feature columns grouped into the families the detector compares"""
    return {
        "confidence": ["final_conf"],
        "trajectory": layer_columns("traj", num_layers),
        "entropy_resid": layer_columns("ent_resid", num_layers),
        "entropy_attn": layer_columns("ent_attn", num_layers),
        "entropy_mlp": layer_columns("ent_mlp", num_layers),
        "scalars": list(SCALARS),
    }


def feature_columns(num_layers: int) -> list[str]:
    columns = []
    for family in feature_families(num_layers).values():
        columns.extend(family)
    return columns


def token_features(trace: TokenTrace) -> dict[str, float]:
    """final confidence, d, f, r and the four per-layer vectors of one answer token"""
    features = {"final_conf": trace.final_confidence}
    features.update(scalar_features(trace.top_tokens))
    for position in range(trace.num_layers):
        suffix = f"{position + 1:02d}"
        features[f"traj_{suffix}"] = trace.p_final[position]
        features[f"ent_resid_{suffix}"] = trace.entropy_resid[position]
        features[f"ent_attn_{suffix}"] = trace.entropy_attn[position]
        features[f"ent_mlp_{suffix}"] = trace.entropy_mlp[position]
    return features


def mean_features(per_token: list[dict[str, float]]) -> dict[str, float]:
    """element-wise mean over answer tokens, used by the aggregate variant"""
    totals = {}
    for features in per_token:
        for name, value in features.items():
            totals[name] = totals.get(name, 0.0) + value
    means = {}
    for name, total in totals.items():
        means[name] = total / len(per_token)
    return means


def selected_tokens(answer: dict, variant: str) -> tuple[list[int], str]:
    """answer-token indices a variant reads, or no tokens and the reason why"""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}, expected one of {VARIANTS}")
    start = int(answer["answer_token_start"])
    end = int(answer["answer_token_end"])
    if answer["trace_status"] == "empty_answer" or end <= start:
        return [], "empty_answer"
    if variant == "first_content":
        first = answer["first_content_token_idx"]
        if pd.isna(first):
            return [], "no_content_token"
        return [int(first)], "ok"
    if variant == "last_token":
        return [end - 1], "ok"
    return list(range(start, end)), "ok"


class TraceLookup:
    """rebuilds each answer token's trace once and remembers why a trace failed"""

    def __init__(self, token_layers: pd.DataFrame, num_layers: int):
        self.num_layers = num_layers
        self.groups = {}
        for key, rows in token_layers.groupby(TOKEN_KEY, sort=False):
            self.groups[key] = rows
        self.results = {}

    def features(self, key: tuple) -> dict[str, float] | str:
        if key not in self.results:
            rows = self.groups.get(key)
            if rows is None:
                self.results[key] = "missing_token_rows"
            else:
                try:
                    trace = trace_from_rows(rows, self.num_layers)
                    self.results[key] = token_features(trace)
                except TraceError as error:
                    self.results[key] = error.reason
        return self.results[key]


def build_feature_table(answers: pd.DataFrame, token_layers: pd.DataFrame, num_layers: int | None = None,
                        variants=VARIANTS) -> pd.DataFrame:
    """one record per answer row and variant, with a status explaining any missing features"""
    repeated = answers[answers.duplicated(ANSWER_KEY, keep=False)]
    if not repeated.empty:
        raise ValueError(f"answers repeat a (run, question, sample) key: {repeated[ANSWER_KEY].head()}")
    if num_layers is None:
        num_layers = int(token_layers["layer"].max())
    lookup = TraceLookup(token_layers, num_layers)

    records = []
    for answer in answers.to_dict("records"):
        for variant in variants:
            record = {}
            for name in [*ANSWER_KEY, "split", *LABEL_COLUMNS]:
                record[name] = answer.get(name)
            tokens, status = selected_tokens(answer, variant)
            per_token = []
            for token in tokens:
                key = (answer["run_id"], answer["question_id"], int(answer["sample_idx"]), token)
                result = lookup.features(key)
                # one bad token makes the whole record unusable, so keep its reason
                if isinstance(result, str):
                    status = result
                    break
                per_token.append(result)
            record["variant"] = variant
            record["status"] = status
            record["n_tokens"] = len(tokens) if status == "ok" else 0
            if status == "ok" and len(tokens) == 1:
                record["token_index"] = tokens[0]
            if status == "ok":
                record.update(mean_features(per_token))
            records.append(record)

    # failed records carry nan in every feature column
    table = pd.DataFrame(records, columns=[*RECORD_COLUMNS, *feature_columns(num_layers)])
    table["token_index"] = table["token_index"].astype("Int64")
    check_one_row_per_answer(table, variants)
    return table


def check_one_row_per_answer(table: pd.DataFrame, variants=VARIANTS) -> None:
    """every (run, question, sample) has exactly one record for each variant"""
    counts = table.groupby([*ANSWER_KEY, "variant"]).size()
    if (counts != 1).any():
        raise ValueError(f"repeated records: {counts[counts != 1].head()}")
    per_answer = table.groupby(ANSWER_KEY)["variant"].nunique()
    if (per_answer != len(variants)).any():
        raise ValueError(f"answers missing a variant: {per_answer[per_answer != len(variants)].head()}")


def status_counts(table: pd.DataFrame) -> pd.DataFrame:
    """records per variant and status, so every comparison can state its denominator"""
    return table.groupby(["variant", "status"]).size().rename("records").reset_index()


def variants_side_by_side(table: pd.DataFrame, question_id: str, columns=("final_conf", *SCALARS)) -> pd.DataFrame:
    """one question's features under each variant, as rows, for checking by eye"""
    rows = table[table["question_id"] == question_id]
    return rows.set_index("variant")[["status", "n_tokens", "token_index", *columns]]
