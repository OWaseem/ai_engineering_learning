import torch
from torch import nn
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

torch.manual_seed(0)

# 1. Data: 1,797 handwritten digits, each 8x8 pixels = 64 features, label 0-9
X, y = load_digits(return_X_y=True)
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)
images_val = X_val.reshape(-1, 8, 8)   # keep the pictures for later
print(f"Loaded {len(X)} images: {len(X_train)} to train, {len(X_val)} to check")

# 1b. Look at the data before training: 10 training images with their labels
fig, axes = plt.subplots(2, 5, figsize=(8, 4))
for ax, image, label in zip(axes.ravel(), X_train.reshape(-1, 8, 8), y_train):
    ax.imshow(image, cmap="gray_r")
    ax.set_title(f"label: {label}")
    ax.axis("off")
plt.tight_layout()
plt.show(block=False)   # show the window without pausing the script
plt.pause(1)

scaler = StandardScaler().fit(X_train)
X_train = torch.tensor(scaler.transform(X_train), dtype=torch.float32)
X_val = torch.tensor(scaler.transform(X_val), dtype=torch.float32)
y_train = torch.tensor(y_train)
y_val = torch.tensor(y_val)

# 2. Model: 64 inputs -> 64 hidden neurons (ReLU) -> 10 outputs, one per digit
model = nn.Sequential(
    nn.Linear(64, 64),
    nn.ReLU(),
    nn.Linear(64, 10),
)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

# 3. Training loop
train_losses, val_losses = [], []
print("Training for 30 epochs...")
for epoch in range(30):
    model.train()
    order = torch.randperm(len(X_train))
    for start in range(0, len(X_train), 32):          # batches of 32
        idx = order[start:start + 32]
        pred = model(X_train[idx])                    # predict
        loss = loss_fn(pred, y_train[idx])            # measure loss
        optimizer.zero_grad()                         # clear old gradients
        loss.backward()                               # backpropagation
        optimizer.step()                              # adjust weights

    # 4. After each epoch, check loss and accuracy on both sets
    model.eval()
    with torch.no_grad():
        train_losses.append(loss_fn(model(X_train), y_train).item())
        val_out = model(X_val)
        val_losses.append(loss_fn(val_out, y_val).item())
        val_acc = (val_out.argmax(dim=1) == y_val).float().mean().item()
    print(f"epoch {epoch + 1:2d}  train loss {train_losses[-1]:.3f}  "
          f"val loss {val_losses[-1]:.3f}  val accuracy {val_acc:.3f}")

# 5. The loss curve
plt.figure()
plt.plot(train_losses, label="training loss")
plt.plot(val_losses, label="validation loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.show(block=False)
plt.pause(1)

# 6. Predictions on images the model never trained on (wrong ones in red)
preds = val_out.argmax(dim=1).numpy()
true = y_val.numpy()
fig, axes = plt.subplots(3, 6, figsize=(10, 5.5))
for ax, image, pred, t in zip(axes.ravel(), images_val, preds, true):
    ax.imshow(image, cmap="gray_r")
    ax.set_title(f"predicted {pred}\n(true {t})",
                 color="black" if pred == t else "red")
    ax.axis("off")
plt.tight_layout()
plt.show(block=False)
plt.pause(1)

# 7. Only the mistakes: what did the network get wrong?
wrong = (preds != true).nonzero()[0]
print(len(wrong), "mistakes out of", len(preds))
if len(wrong) > 0:
    shown = wrong[:8]
    fig, axes = plt.subplots(1, len(shown), figsize=(2 * len(shown), 2.6),
                             squeeze=False)
    for ax, i in zip(axes.ravel(), shown):
        ax.imshow(images_val[i], cmap="gray_r")
        ax.set_title(f"predicted {preds[i]}\n(true {true[i]})", color="red")
        ax.axis("off")
    plt.tight_layout()

print("Done. Close the plot windows to finish.")
plt.show()   # keeps every plot window open until you close them