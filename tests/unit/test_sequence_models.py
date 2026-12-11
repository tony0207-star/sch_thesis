import pytest

torch = pytest.importorskip("torch")

from surge_crash_detection.research.sequence_models import MinuteSequenceNet


def test_all_five_architectures_accept_masked_minute_sequences():
    torch.set_num_threads(2)
    values = torch.randn(3, 15, 8)
    mask = torch.ones(3, 15)
    mask[:, :2] = 0
    for kind in ("cnn", "tcn", "gru", "lstm", "transformer"):
        output = MinuteSequenceNet(kind)(values, mask)
        assert output.shape == (3,)
        assert torch.isfinite(output).all()
