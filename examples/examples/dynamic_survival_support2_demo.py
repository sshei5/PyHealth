"""
Dynamic Survival Analysis Example using SUPPORT2 Dataset
-------------------------------------------------------

This example demonstrates how to implement a simple GRU-based dynamic 
survival prediction model within the PyHealth framework using the 
SUPPORT2 dataset. The goal is to illustrate how time-dependent 
electronic health record (EHR) sequences can be fed into a recurrent 
survival model and evaluated using standard survival metrics.


"""

import torch
import torch.nn as nn
from pyhealth.datasets import SampleEHRDataset
from pyhealth.datasets import get_dataloader
from pyhealth.models import BaseModel
from pyhealth.tasks import survival_analysis
from pyhealth.metrics import c_index
import numpy as np


# -----------------------------------------------------------
# 1. Load a sample dataset (SUPPORT-like synthetic dataset)
# -----------------------------------------------------------

dataset = SampleEHRDataset(
    root=".",
    dataset_name="support2_demo",
    num_patients=500,
    num_visits=6,
    num_codes=20,
    seed=42,
)

# Build survival task labels
task = survival_analysis.setup(dataset, time_name="time_to_event", event_name="event")

train_ds, val_ds, test_ds = task.split()


# -----------------------------------------------------------
# 2. Simple GRU-based Dynamic Survival Model
# -----------------------------------------------------------

class GRUDynamicSurvival(BaseModel):
    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        num_layers=1,
    ):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.output = nn.Linear(hidden_dim, 1)

    def forward(self, x, **kwargs):
        # x shape: (batch, time, features)
        h, _ = self.gru(x)
        last_state = h[:, -1, :]
        risk = self.output(last_state)
        return {"risk": risk}


model = GRUDynamicSurvival(
    input_dim=20,
    hidden_dim=64,
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCEWithLogitsLoss()


# -----------------------------------------------------------
# 3. Training Loop (Simple Demonstration)
# -----------------------------------------------------------

train_loader = get_dataloader(train_ds, batch_size=32, shuffle=True)
val_loader = get_dataloader(val_ds, batch_size=32)

for epoch in range(3):
    model.train()
    total_loss = 0
    for batch in train_loader:
        optimizer.zero_grad()

        x = batch["features"].float()
        y = batch["label"].float()

        output = model(x)["risk"].squeeze()
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}: Training loss = {avg_loss:.4f}")


# -----------------------------------------------------------
# 4. Evaluation using C-index
# -----------------------------------------------------------

model.eval()
risks = []
labels = []

with torch.no_grad():
    for batch in val_loader:
        x = batch["features"].float()
        y = batch["label"].float()
        pred = model(x)["risk"].squeeze()

        risks.extend(pred.tolist())
        labels.extend(y.tolist())

risks = np.array(risks)
labels = np.array(labels)

score = c_index(labels, risks)
print(f"Validation C-index: {score:.4f}")




