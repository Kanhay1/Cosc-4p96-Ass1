import time
import numpy as np
import torch


def set_seed(seed: int):
    # Reproducibility
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, X, y, batch_size=256, device="cpu"):
    model.eval()
    loss_fn = torch.nn.CrossEntropyLoss()

    n = X.shape[0]
    total_loss = 0.0
    total_correct = 0

    for start in range(0, n, batch_size):
        xb = X[start:start + batch_size].to(device)
        yb = y[start:start + batch_size].to(device)

        logits = model(xb)
        loss = loss_fn(logits, yb)

        total_loss += loss.item() * xb.size(0)
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == yb).sum().item()

    avg_loss = total_loss / n
    acc = total_correct / n
    return avg_loss, acc


def train_supervised(
    model,
    X_train, y_train,
    X_val, y_val,
    lr=0.01,
    momentum=0.9,
    batch_size=128,
    max_epochs=50,
    early_stop_window=10,
    seed=123,
    device="cpu",
):
    # Manual training loop with SGD + momentum, and early stopping based on val_loss.
    set_seed(seed)
    model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss()

    # velocities for momentum
    velocities = {}
    for name, p in model.named_parameters():
        velocities[name] = torch.zeros_like(p.data)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epochs": 0,
        "time_sec": 0.0,
        "early_stopped": False,
    }

    best_state = None
    best_val_loss = float("inf")

    n = X_train.shape[0]
    start_time = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()

        # shuffle indices for minibatches
        perm = torch.randperm(n)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = X_train[idx].to(device)
            yb = y_train[idx].to(device)

            logits = model(xb)
            loss = loss_fn(logits, yb)

            # backprop
            model.zero_grad(set_to_none=True)
            loss.backward()

            # manual SGD + momentum
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.grad is None:
                        continue
                    v = velocities[name]
                    v.mul_(momentum).add_(p.grad, alpha=-lr)  
                    p.add_(v)                               

        # end epoch: evaluate
        tr_loss, tr_acc = evaluate(model, X_train, y_train, device=device)
        va_loss, va_acc = evaluate(model, X_val, y_val, device=device)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["epochs"] = epoch

        # track best model by val_loss 
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # early stopping
        if len(history["val_loss"]) >= early_stop_window:
            recent = np.array(history["val_loss"][-early_stop_window:], dtype=np.float32)
            mean_ev = float(recent.mean())
            std_ev = float(recent.std())
            if va_loss > mean_ev + std_ev:
                history["early_stopped"] = True
                break

    history["time_sec"] = time.time() - start_time
    
    # Load best state before returning
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, history