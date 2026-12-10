"""Diagnostic: can the shared Transformer learn non-flat future trajectories?"""

import torch
from torch import nn

from models.temporal.transformer_ed import TransformerEncoderDecoder


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    device = torch.device("cpu")
    batch_size = 16
    history = 20
    horizon = 10
    d_model = 32

    model = TransformerEncoderDecoder(
        d_model=d_model,
        nhead=4,
        num_encoder_layers=1,
        num_decoder_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        forecast_horizon=horizon,
        history_dim=0,
    ).to(device)

    head = nn.Linear(d_model, 2).to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(head.parameters()),
        lr=0.003,
    )

    # Fixed synthetic trajectories:
    # valence increases; arousal decreases over time.
    t = torch.arange(history + horizon).float()
    valence = -0.5 + 0.04 * t
    arousal = 0.6 - 0.035 * t
    trajectory = torch.stack([valence, arousal], dim=-1)

    inputs = torch.zeros(batch_size, history, d_model)
    inputs[:, :, :2] = trajectory[:history]
    targets = trajectory[history:].unsqueeze(0).expand(batch_size, -1, -1)

    print("Target first future step:", targets[0, 0].tolist())
    print("Target last future step:", targets[0, -1].tolist())

    model.train()
    for step in range(301):
        optimizer.zero_grad()

        _, decoder_output = model(inputs, label_history=None)
        prediction = head(decoder_output)

        loss = torch.mean((prediction - targets) ** 2)
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            print(f"Step {step}: MSE={loss.item():.8f}", flush=True)

    model.eval()
    with torch.no_grad():
        _, decoder_output = model(inputs)
        prediction = head(decoder_output)

    pred = prediction[0]
    true = targets[0]

    print("\nFirst predicted:", pred[0].tolist())
    print("Last predicted:", pred[-1].tolist())
    print("Actual change:", (true[-1] - true[0]).tolist())
    print("Predicted change:", (pred[-1] - pred[0]).tolist())

    mse = torch.mean((prediction - targets) ** 2).item()
    change_error = torch.max(
        torch.abs((pred[-1] - pred[0]) - (true[-1] - true[0]))
    ).item()

    print(f"\nFinal MSE: {mse:.8f}")
    print(f"Maximum change error: {change_error:.8f}")

    if mse < 0.001 and change_error < 0.05:
        print("PASS: Transformer can learn a non-flat forecast.")
    else:
        print("INCONCLUSIVE: Investigate optimization or temporal outputs.")


if __name__ == "__main__":
    main()
