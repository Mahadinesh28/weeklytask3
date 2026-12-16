import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from copy import deepcopy

# 1. Load Dataset
data = load_breast_cancer()

X = data.data
y = data.target

# 2. Split Dataset
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Scale Features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# 4. Custom Dataset
class CancerDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


train_data = CancerDataset(X_train, y_train)
val_data = CancerDataset(X_val, y_val)

# 5. DataLoader
train_loader = DataLoader(
    train_data, batch_size=32, shuffle=True
)

val_loader = DataLoader(
    val_data, batch_size=32, shuffle=False
)

# 6. Build MLP Model
class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(30, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


model = MLP()

# Print Parameters
params = sum(p.numel() for p in model.parameters())

print("Total Parameters:", params)

# 7. Loss and Optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(), lr=0.001
)

# 8. Training Function
def accuracy(loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for X_batch, y_batch in loader:

            output = model(X_batch)

            predictions = torch.argmax(output, dim=1)

            correct += (predictions == y_batch).sum().item()
            total += y_batch.size(0)

    return correct / total


# 9. Training Loop with Early Stopping

best_accuracy = 0
best_loss = float("inf")
patience = 6
counter = 0

for epoch in range(40):

    model.train()

    total_loss = 0

    for X_batch, y_batch in train_loader:

        optimizer.zero_grad()

        output = model(X_batch)

        loss = criterion(output, y_batch)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    val_accuracy = accuracy(val_loader)

    print(
        f"Epoch {epoch+1}, "
        f"Loss: {train_loss:.4f}, "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_accuracy:
        best_accuracy = val_accuracy
        best_loss = train_loss
        counter = 0

        torch.save(model.state_dict(), "best_model.pth")

    else:
        counter += 1

    if counter >= patience:
        print("Early Stopping!")
        break


# 10. Load Saved Model
model2 = MLP()

model2.load_state_dict(
    torch.load("best_model.pth", weights_only=True)
)

model2.eval()

# 11. Check Reloaded Model Accuracy
correct = 0
total = 0

with torch.no_grad():

    for X_batch, y_batch in val_loader:

        output = model2(X_batch)

        predictions = torch.argmax(output, dim=1)

        correct += (predictions == y_batch).sum().item()
        total += y_batch.size(0)

reloaded_accuracy = correct / total

print("\nBest Validation Accuracy:", round(best_accuracy, 4))
print("Reloaded Model Accuracy:", round(reloaded_accuracy, 4))

# 12. Compare with Logistic Regression
log_model = LogisticRegression(max_iter=1000)

log_model.fit(X_train, y_train)

log_accuracy = log_model.score(X_val, y_val)

print("\nLogistic Regression Accuracy:", round(log_accuracy, 4))

print("PyTorch Accuracy:", round(reloaded_accuracy, 4))