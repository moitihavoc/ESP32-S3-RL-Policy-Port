"""Step 1: export the actor's weights and 1,000 real observations.

Run from the repo root:  python python/export.py
Writes to artifacts/:
  weights_fp32.npz   actor weights (value head left out)
  obs.npy            (1000, 9, 10, 10) float32 observations
  logits_fp32.npy    (1000, 5) fp32 actor outputs
  actions_fp32.npy   (1000,) fp32 actor actions (argmax)
"""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = Path("/home/moiti/Personal_Projects/PycharmProjects/Dynamic_Models/adleap-mas-urop1010")
CKPT = ROOT / "trace_cnn_weights.pth"
DATA = RESEARCH / "src/Training_Data/training_data_l1.pt"
OUT = ROOT / "artifacts"
N_OBS = 1000


class Actor(nn.Module):
    """TraceCNN from src/models/cnn_policy.py, without the value head."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(9, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 10 * 10, 256), nn.ReLU(),
        )
        self.policy_head = nn.Linear(256, 5)

    def forward(self, x):
        return self.policy_head(self.conv(x))


# 1. Load the checkpoint into the actor (strict: every shape must match).
sd = torch.load(CKPT, map_location="cpu", weights_only=True)
actor = Actor()
actor.load_state_dict({k: v for k, v in sd.items() if not k.startswith("value_head")})
actor.eval()

# 2. Save the weights as plain NumPy arrays.
OUT.mkdir(exist_ok=True)
np.savez(OUT / "weights_fp32.npz", **{k: v.numpy() for k, v in actor.state_dict().items()})

# 3. Take observations from the validation episodes (same split as train_cnn.py).
episodes = torch.load(DATA, weights_only=False)
random.seed(37)
random.shuffle(episodes)
val = episodes[int((len(episodes) * 80) / 100):]
steps = [t for ep in val for t in ep][:N_OBS]
obs = torch.stack([t["obs"] for t in steps]).float()
teacher = np.array([t["action"] for t in steps])

# 4. Run the fp32 actor and save its outputs as the reference for later steps.
with torch.no_grad():
    logits = actor(obs).numpy()
actions = logits.argmax(1)
np.save(OUT / "obs.npy", obs.numpy())
np.save(OUT / "logits_fp32.npy", logits)
np.save(OUT / "actions_fp32.npy", actions)

print("weights:", {k: tuple(v.shape) for k, v in actor.state_dict().items()})
print("obs:", tuple(obs.shape), "values in", [float(obs.min()), float(obs.max())])
print("actor action counts:", np.bincount(actions, minlength=5))
print("teacher action counts:", np.bincount(teacher, minlength=5))
print(f"actor agrees with teacher on {(actions == teacher).mean():.1%} of these states")
