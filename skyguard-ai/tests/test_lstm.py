"""Phase 7 test: Causal LSTM band prediction, companion masking, and channel localisation."""

from __future__ import annotations

import torch

from skyguard.detectors.lstm import QuantileLSTMNet, localise_fault_channel, pinball_loss


def test_lstm_quantiles_and_localisation() -> None:
    net = QuantileLSTMNet(input_dim=9, hidden_dim=16)
    x = torch.randn(4, 12, 9)
    preds = net(x)
    assert preds.shape == (4, 3)
    # Ordered quantiles q05 <= q50 <= q95
    assert (preds[:, 0] <= preds[:, 1]).all()
    assert (preds[:, 1] <= preds[:, 2]).all()

    loss = pinball_loss(preds, torch.zeros(4), [0.05, 0.50, 0.95])
    assert torch.isfinite(loss) and loss.item() >= 0.0

    # Localisation blames channel whose full score dominates companions
    ch, info = localise_fault_channel(
        full_scores={"temperature": 4.2, "pressure": 0.4, "humidity": 0.6},
        withheld_scores={"temperature": 4.5, "pressure": 1.2, "humidity": 1.8},
        ratio_threshold=1.25,
    )
    assert ch == "temperature"
    assert info["dominance_ratio"] > 1.25
