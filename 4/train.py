import time
import numpy as np
import torch
import torch.nn.functional as F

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

    return total_loss / n, total_correct / n


def l2_penalty(model):
    s = torch.zeros((), device=next(model.parameters()).device)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bias" in name:
            continue
        s = s + (p ** 2).sum()
    return s


@torch.no_grad()
def weight_l2_norm(model):
    s = 0.0
    for name, p in model.named_parameters():
        if "bias" in name:
            continue
        s += float((p.detach() ** 2).sum().cpu())
    return float(np.sqrt(s))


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
    weight_decay_lambda=1e-4,   # Stage 3 (Option A)
    dropout_p=0.25,  # Stage 3 (Option B)
):
    """
    Manual training loop:
      - mini-batch SGD + momentum
      - CE + (lambda/2)*sum(w^2)
      - early stopping on val loss window rule
    """
    set_seed(seed)
    model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss()

    # Initialize velocities for momentum
    velocities = {name: torch.zeros_like(p.data) for name, p in model.named_parameters()}

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "weight_l2": [],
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
            ce_loss = loss_fn(logits, yb)

            # Option A: L2 regularization added to loss
            if weight_decay_lambda and weight_decay_lambda > 0.0:
                penalty = 0.5 * weight_decay_lambda * l2_penalty(model)
                loss = ce_loss + penalty
            else:
                loss = ce_loss
            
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
        history["weight_l2"].append(weight_l2_norm(model))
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

def augment_batch(x_flat, img_hw=(28, 28), max_shift=2, noise_std=0.15):
    """
    Data augmentation for Fashion-MNIST batches.

    Input:
      x_flat: (B, 784) tensor in [0,1] 
    Output:
      x_aug:  (B, 784) tensor in [0,1]

    Augmentations used (Stage 1 compatible):
      1) random translation/shift
      2) random noise injection
    """
    B = x_flat.size(0)
    x = x_flat.view(B, 1, img_hw[0], img_hw[1])

    # Random shift
    if max_shift > 0:
        dy = torch.randint(-max_shift, max_shift + 1, (B,), device=x.device)
        dx = torch.randint(-max_shift, max_shift + 1, (B,), device=x.device)

        x_shifted = torch.empty_like(x)
        for i in range(B):
            x_shifted[i] = torch.roll(x[i], shifts=(int(dy[i]), int(dx[i])), dims=(1, 2))
        x = x_shifted

    # Noise injection
    if noise_std > 0:
        x = x + noise_std * torch.randn_like(x)

    # Clamp back to valid range
    x = torch.clamp(x, 0.0, 1.0)
    return x.view(B, -1)

def train_semi_supervised_consistency(
    model,
    X_l, y_l,          # labeled subset (10% of train pool, in your setup)
    X_u,               # unlabeled subset (rest of train pool, labels hidden)
    X_val, y_val,      # validation (labeled)
    lr=0.01,
    momentum=0.9,
    batch_size_l=128,
    batch_size_u=256,
    max_epochs=50,
    early_stop_window=10,
    seed=123,
    device="cpu",
    lambda_max=1.0,
    warmup_epochs=10,
    max_shift=2,
    noise_std=0.15,
    weight_decay_lambda=0.0,
):
    """
    Stage 4 Method C (Consistency Regularization):
      L = supervised_CE(labeled) + λ(t) * || p(y|x_u) - p(y|x'_u) ||^2
    """
    set_seed(seed)
    model.to(device)
    ce = torch.nn.CrossEntropyLoss()

    velocities = {name: torch.zeros_like(p.data) for name, p in model.named_parameters()}

    history = {
        "train_sup_loss": [],
        "train_cons_loss": [],
        "train_total_loss": [],
        "val_loss": [],
        "val_acc": [],
        "weight_l2": [],
        "lambda_t": [],
        "epochs": 0,
        "time_sec": 0.0,
        "early_stopped": False,
    }

    best_state = None
    best_val_loss = float("inf")

    n_l = X_l.shape[0]
    n_u = X_u.shape[0]
    start_time = time.time()

    steps_per_epoch = max(1, int(np.ceil(n_l / batch_size_l)))

    for epoch in range(1, max_epochs + 1):
        model.train()

        # lambda warm-up schedule (linear)
        if warmup_epochs <= 0:
            lam_t = float(lambda_max)
        else:
            lam_t = float(lambda_max) * min(1.0, epoch / float(warmup_epochs))
        history["lambda_t"].append(lam_t)

        # shuffle labeled and unlabeled indices
        perm_l = torch.randperm(n_l)
        perm_u = torch.randperm(n_u)

        sup_loss_sum = 0.0
        cons_loss_sum = 0.0
        total_loss_sum = 0.0

        u_ptr = 0

        for step in range(steps_per_epoch):
            # labeled batch
            l_start = step * batch_size_l
            l_idx = perm_l[l_start:l_start + batch_size_l]
            xb_l = X_l[l_idx].to(device)
            yb_l = y_l[l_idx].to(device)

            # unlabeled batch
            if u_ptr + batch_size_u > n_u:
                perm_u = torch.randperm(n_u)
                u_ptr = 0
            u_idx = perm_u[u_ptr:u_ptr + batch_size_u]
            u_ptr += batch_size_u

            xb_u = X_u[u_idx].to(device)

            # supervised loss on labeled
            logits_l = model(xb_l)
            loss_sup = ce(logits_l, yb_l)

            # consistency loss on unlabeled
            # target = p(y|x_u) with stop-grad
            probs_u = F.softmax(model(xb_u), dim=1).detach()

            xb_u_aug = augment_batch(
                xb_u,
                img_hw=(28, 28),
                max_shift=max_shift,
                noise_std=noise_std
            )
            probs_u_aug = F.softmax(model(xb_u_aug), dim=1)

            loss_cons = F.mse_loss(probs_u_aug, probs_u, reduction="mean")

            # total
            loss = loss_sup + lam_t * loss_cons

            # L2 penalty
            if weight_decay_lambda and weight_decay_lambda > 0.0:
                loss = loss + 0.5 * weight_decay_lambda * l2_penalty(model)

            # backprop + manual SGD momentum
            model.zero_grad(set_to_none=True)
            loss.backward()

            with torch.no_grad():
                for name, p in model.named_parameters():
                    if p.grad is None:
                        continue
                    v = velocities[name]
                    v.mul_(momentum).add_(p.grad, alpha=-lr)
                    p.add_(v)

            sup_loss_sum += float(loss_sup.detach().cpu())
            cons_loss_sum += float(loss_cons.detach().cpu())
            total_loss_sum += float(loss.detach().cpu())

        # end epoch
        va_loss, va_acc = evaluate(model, X_val, y_val, device=device)

        history["train_sup_loss"].append(sup_loss_sum / steps_per_epoch)
        history["train_cons_loss"].append(cons_loss_sum / steps_per_epoch)
        history["train_total_loss"].append(total_loss_sum / steps_per_epoch)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["weight_l2"].append(weight_l2_norm(model))
        history["epochs"] = epoch

        # best by val loss
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        # early stop
        if len(history["val_loss"]) >= early_stop_window:
            recent = np.array(history["val_loss"][-early_stop_window:], dtype=np.float32)
            if va_loss > float(recent.mean()) + float(recent.std()):
                history["early_stopped"] = True
                break

    history["time_sec"] = time.time() - start_time
    
    # Load best state before returning
    if best_state is not None:
        model.load_state_dict(best_state)
    
    return model, history