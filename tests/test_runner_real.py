"""Interrupted and resumed run on the real Qwen model (plan step 8). Slow."""

import pandas as pd
import pytest

pytestmark = pytest.mark.slow


def test_interrupted_real_run_matches_clean_run(tmp_path):
    from test_runner import Recorder

    from ddk.config import DataConfig, DecodingConfig, ModelConfig, RunConfig
    from ddk.data.triviaqa import load_records
    from ddk.lens import LogitLens
    from ddk.models import load_model
    from ddk.runner import run

    model = ModelConfig(name="Qwen/Qwen2.5-1.5B-Instruct", revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306")
    lm = load_model(model, "auto")
    records = load_records("pilot")[:22]  # chunks of 8, 8, 6
    lens = LogitLens(lm.model)

    def cfg(run_id):
        return RunConfig(run_id=run_id, model=model, data=DataConfig(split="pilot"), decoding=DecodingConfig(),
                         output_dir=str(tmp_path), batch_size=4, checkpoint_every=8)

    run(cfg("clean"), lm, records, lens=lens, log=lambda s: None)
    with pytest.raises(KeyboardInterrupt):
        run(cfg("resumed"), lm, records, lens=lens, generate_fn=Recorder(fail_on_call=4), log=lambda s: None)
    run(cfg("resumed"), lm, records, lens=lens, log=lambda s: None)

    for name in ("answers.parquet", "token_layers.parquet"):
        a = pd.read_parquet(tmp_path / "clean" / name).drop(columns="run_id")
        b = pd.read_parquet(tmp_path / "resumed" / name).drop(columns="run_id")
        pd.testing.assert_frame_equal(a, b)
