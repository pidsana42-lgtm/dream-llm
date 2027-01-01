"""Check the timing contract and terminal rendering of compression progress."""

from io import StringIO

import pytest
from transformers import GPT2Config, GPT2LMHeadModel

from dream_subspace import ProgressUpdate, pack_model_dreamsplit_2bit, quantize_model_dream
from dream_subspace import calibration
from dream_subspace.cli import _CLIProgress


class _Tokenizer:
    bos_token_id = 1
    eos_token_id = 2


@pytest.mark.parametrize("compress,phase", [
    (quantize_model_dream, "Quantizing blocks"),
    (pack_model_dreamsplit_2bit, "Packing blocks"),
])
def test_model_compression_reports_eta_after_completed_blocks(monkeypatch, compress, phase):
    model = GPT2LMHeadModel(GPT2Config(vocab_size=24, n_embd=16, n_head=2, n_layer=2)).eval()
    events = []
    ticks = iter([10.0, 12.0, 15.0])
    monkeypatch.setattr(calibration, "monotonic", ticks.__next__)

    compress(
        model, _Tokenizer(), seq_len=1, n_dreams=1, group_size=8, min_dim=4,
        progress_callback=events.append,
    )

    assert events == [
        ProgressUpdate("Preparing calibration data"),
        ProgressUpdate(phase, total=2),
        ProgressUpdate(phase, completed=1, total=2, eta_seconds=2.0),
        ProgressUpdate(phase, completed=2, total=2, eta_seconds=0.0),
    ]


def test_interactive_bar_and_eta():
    class Terminal(StringIO):
        def isatty(self):
            return True

    stream = Terminal()
    progress = _CLIProgress(stream)
    progress(ProgressUpdate("Packing blocks", total=2))
    progress(ProgressUpdate("Packing blocks", completed=1, total=2, eta_seconds=75.0))
    progress(ProgressUpdate("Packing blocks", completed=2, total=2, eta_seconds=0.0))
    progress.close()

    assert "\rPacking blocks [------------------] 0/2 (0%) | ETA estimating..." in stream.getvalue()
    assert "\rPacking blocks [#########---------] 1/2 (50%) | ETA 01:15" in stream.getvalue()
    assert stream.getvalue().rstrip().endswith("2/2 (100%) | ETA 00:00")
    assert stream.getvalue().count("\n") == 1
