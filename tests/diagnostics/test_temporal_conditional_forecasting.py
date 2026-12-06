"""Test whether the shared Transformer predicts different futures from different histories."""
import torch
from torch import nn
from models.temporal.transformer_ed import TransformerEncoderDecoder

torch.manual_seed(42)
torch.set_num_threads(2)

T, H, D = 20, 10, 32
N = 128

model = TransformerEncoderDecoder(
    d_model=D,
    nhead=4,
    num_encoder_layers=1,
    num_decoder_layers=1,
    dim_feedforward=64,
    dropout=0.0,
    forecast_horizon=H,
    history_dim=0,
)

head = nn.Linear(D, 2)
optimizer = torch.optim.Adam(
    list(model.parameters()) + list(head.parameters()), lr=0.002
)

# Each sequence has a different slope and offset.
# Future is mathematically predictable from the observed history.
slope = torch.linspace(-0.04, 0.04, N)
offset = torch.linspace(-0.3, 0.3, N).flip(0)

time = torch.arange(T + H).float()

valence = offset[:, None] + slope[:, None] * time
arousal = -0.5 * offset[:, None] - 0.8 * slope[:, None] * time

values = torch.stack([valence, arousal], dim=-1)

x = torch.zeros(N, T, D)
x[:, :, :2] = values[:, :T]
y = values[:, T:]

# Train on one subset; test on separate unseen slopes/offsets.
train_idx = torch.arange(N) % 4 != 0
test_idx = ~train_idx

for step in range(501):
    model.train()
    optimizer.zero_grad()

    _, decoded = model(x[train_idx])
    pred = head(decoded)

    loss = ((pred - y[train_idx]) ** 2).mean()
    loss.backward()
    optimizer.step()

    if step % 100 == 0:
        print(f"Step {step}: train MSE={loss.item():.6f}", flush=True)

model.eval()
with torch.no_grad():
    _, decoded = model(x[test_idx])
    pred = head(decoded)
    truth = y[test_idx]

    mse = ((pred - truth) ** 2).mean().item()
    hold = x[test_idx, -1, :2].unsqueeze(1).expand_as(truth)
    hold_mse = ((hold - truth) ** 2).mean().item()

    pred_change = pred[:, -1] - pred[:, 0]
    true_change = truth[:, -1] - truth[:, 0]

    change_mae = (pred_change - true_change).abs().mean().item()

print("\n=== UNSEEN SYNTHETIC TRAJECTORIES ===")
print(f"Forecast MSE: {mse:.6f}")
print(f"Persistence MSE: {hold_mse:.6f}")
print(f"Change MAE: {change_mae:.6f}")
print(f"Beats persistence: {mse < hold_mse}")
