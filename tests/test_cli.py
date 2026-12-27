import json

import pytest

from darknode_ai import cli


@pytest.mark.parametrize("preset", ["tiny", "small", "colab_t4"])
def test_pipeline_uses_the_preset_and_evaluates(preset, tmp_path, monkeypatch, capsys):
    """pipeline --preset must reach training, and the checkpoint it wrote must be evaluated."""
    from darknode_ai.eval import evaluate as ev
    from darknode_ai.train import trainer
    seen = {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(trainer, "train", lambda m, t: seen.update(m=m, t=t) or {"ok": True})
    monkeypatch.setattr(ev, "evaluate", lambda ckpt, tok: seen.update(ckpt=ckpt) or {"heldout_perplexity": 1})
    cli.main(["pipeline", "--preset", preset, "--vocab-size", "300"])
    model, train = cli._preset(preset, seen["m"].vocab_size)
    assert seen["m"] == model
    assert seen["t"].max_steps == train.max_steps
    assert seen["ckpt"] == f"runs/darknode-{preset}/ckpt.pt"
    assert "heldout_perplexity" in capsys.readouterr().out
