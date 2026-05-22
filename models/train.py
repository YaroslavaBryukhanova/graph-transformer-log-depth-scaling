import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.config import VALUE_VOCAB, D_MODEL, NHEAD
from dataset_generation.dataset import GraphRetrievalDataset
from models.transformer import GraphRetrievalTransformer


def save_checkpoint(model, optimizer, scheduler, epoch, val_acc, D, num_layers,
                    path, train_acc_hist=None, val_acc_hist=None,
                    path_acc_hist=None, ic_step_hist=None, best_epoch=None,
                    train_loss_hist=None, val_loss_hist=None):
    """Save model checkpoint with training history."""
    payload = {
        'epoch'       : epoch,
        'D'           : D,
        'num_layers'  : num_layers,
        'model_state' : model.state_dict(),
        'optim_state' : optimizer.state_dict(),
        'sched_state' : scheduler.state_dict(),
        'val_acc'     : val_acc,
    }
    if train_acc_hist is not None:
        payload['train_acc_hist'] = list(train_acc_hist)
    if val_acc_hist is not None:
        payload['val_acc_hist'] = list(val_acc_hist)
    if path_acc_hist is not None:
        payload['path_acc_hist'] = list(path_acc_hist)
    if ic_step_hist is not None:
        payload['ic_step_hist'] = ic_step_hist
    if best_epoch is not None:
        payload['best_epoch'] = best_epoch
    if train_loss_hist is not None:
        payload['train_loss_hist'] = list(train_loss_hist)
    if val_loss_hist is not None:
        payload['val_loss_hist'] = list(val_loss_hist)
    torch.save(payload, path)


def train_retrieval_model(
    D,
    instances               = None,
    dataset                 = None,
    num_layers              = None,
    use_adj_mask            = False,
    use_edge_proj           = True,
    epochs                  = 30,
    d_model                 = D_MODEL,
    nhead                   = NHEAD,
    lr                      = 1e-3,
    batch_size              = 512,
    aux_weight              = 0.3,
    val_split               = 0.1,
    checkpoint_dir          = "checkpoints",
    dropout                 = 0.0,
    weight_decay            = 0.1,
    label_smoothing         = 0.0,
    early_stopping_patience = 10,
    use_amp                 = True,
):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if num_layers is None:
        num_layers = D

    if dataset is None:
        dataset = GraphRetrievalDataset(instances)
    num_nodes = dataset.N
    n_val     = max(1, int(val_split * len(dataset)))
    n_train   = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              pin_memory=(device.type == 'cuda'))
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              pin_memory=(device.type == 'cuda'))

    model = GraphRetrievalTransformer(
        VALUE_VOCAB, num_nodes,
        d_model=d_model, nhead=nhead,
        num_layers=num_layers,
        use_adj_mask=use_adj_mask,
        use_edge_proj=use_edge_proj,
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    warmup_epochs = max(2, epochs // 10)
    warmup_sched  = optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
    cosine_sched  = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup_epochs))
    scheduler = optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_sched, cosine_sched],
        milestones=[warmup_epochs])
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # Mixed precision
    amp_enabled = use_amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler(enabled=amp_enabled)

    best_val_acc      = 0.0
    best_epoch        = 0
    epochs_no_improve = 0
    edge_tag = 'edge' if use_edge_proj else 'noedge'
    tag = f"D{D}_L{num_layers}_{'mask' if use_adj_mask else 'full'}_{edge_tag}_aux{aux_weight}"
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(exist_ok=True)
    best_ckpt_path  = checkpoint_dir / f"best_{tag}.pt"
    final_ckpt_path = checkpoint_dir / f"final_{tag}.pt"

    train_acc_hist, val_acc_hist, path_acc_hist = [], [], []
    train_loss_hist, val_loss_hist = [], []
    ic_step_hist = {i: [] for i in range(min(num_layers, D))}

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pbar = tqdm(range(1, epochs + 1), desc=f"D={D},L={num_layers}", leave=True)

    for epoch in pbar:
        # Training
        model.train()
        correct = total = 0
        train_loss_sum = 0.0
        for adj_mask_t, node_vals, start_nodes, depths, targets, curriculum in train_loader:
            adj_mask_t  = adj_mask_t.to(device, non_blocking=True)
            node_vals   = node_vals.to(device, non_blocking=True)
            start_nodes = start_nodes.to(device, non_blocking=True)
            targets     = targets.to(device, non_blocking=True)
            curriculum  = curriculum.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits, aux_logits = model(node_vals, adj_mask_t, start_nodes)
                loss = criterion(logits, targets)
                if aux_weight > 0:
                    for i, aux in enumerate(aux_logits):
                        if i < curriculum.shape[1]:
                            loss = loss + aux_weight * criterion(aux, curriculum[:, i])

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            batch_size_cur = targets.size(0)
            train_loss_sum += loss.detach().item() * batch_size_cur
            correct += (logits.argmax(-1) == targets).sum().item()
            total   += batch_size_cur

        train_acc = correct / total
        train_loss = train_loss_sum / total
        train_acc_hist.append(train_acc)
        train_loss_hist.append(train_loss)

        # Validation with path accuracy + per-step IC
        model.eval()
        vcorrect = vtotal = vpath_correct = 0
        val_loss_sum = 0.0
        step_correct = [0] * min(num_layers, D)
        with torch.no_grad():
            for adj_mask_t, node_vals, start_nodes, depths, targets, curriculum in val_loader:
                adj_mask_t  = adj_mask_t.to(device, non_blocking=True)
                node_vals   = node_vals.to(device, non_blocking=True)
                start_nodes = start_nodes.to(device, non_blocking=True)
                targets     = targets.to(device, non_blocking=True)
                curriculum  = curriculum.to(device, non_blocking=True)

                with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                    logits, aux_logits = model(node_vals, adj_mask_t, start_nodes)
                    val_loss = criterion(logits, targets)
                    if aux_weight > 0:
                        for i, aux in enumerate(aux_logits):
                            if i < curriculum.shape[1]:
                                val_loss = val_loss + aux_weight * criterion(aux, curriculum[:, i])

                batch_size_cur = targets.size(0)
                val_loss_sum += val_loss.detach().item() * batch_size_cur
                final_ok = (logits.argmax(-1) == targets)
                vcorrect += final_ok.sum().item()

                chain_ok = final_ok.clone()
                for i, aux in enumerate(aux_logits):
                    if i < curriculum.shape[1]:
                        ok = (aux.argmax(-1) == curriculum[:, i])
                        step_correct[i] += ok.sum().item()
                        chain_ok = chain_ok & ok
                vpath_correct += chain_ok.sum().item()
                vtotal += batch_size_cur

        val_acc  = vcorrect / vtotal
        val_loss = val_loss_sum / vtotal
        path_acc = vpath_correct / vtotal
        val_acc_hist.append(val_acc)
        val_loss_hist.append(val_loss)
        path_acc_hist.append(path_acc)
        for i in range(min(num_layers, D)):
            ic_step_hist[i].append(step_correct[i] / vtotal)
        scheduler.step()

        if val_acc > best_val_acc:
            best_val_acc      = val_acc
            best_epoch        = epoch
            epochs_no_improve = 0
            save_checkpoint(
                model, optimizer, scheduler, epoch, val_acc, D, num_layers,
                best_ckpt_path,
                train_acc_hist=train_acc_hist,
                val_acc_hist=val_acc_hist,
                path_acc_hist=path_acc_hist,
                ic_step_hist={k: list(v) for k, v in ic_step_hist.items()},
                best_epoch=best_epoch,
                train_loss_hist=train_loss_hist,
                val_loss_hist=val_loss_hist,
            )
        else:
            epochs_no_improve += 1

        pbar.set_postfix({
            'loss': f'{train_loss:.4f}',
            'val_loss': f'{val_loss:.4f}',
        })

        if early_stopping_patience > 0 and epochs_no_improve >= early_stopping_patience:
            pbar.set_description(f"D={D},L={num_layers} [early stop]")
            break

    pbar.close()

    # Reload best checkpoint
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt['model_state'])
    best_val_acc = best_ckpt['val_acc']

    save_checkpoint(
        model, optimizer, scheduler, epochs, val_acc_hist[-1], D, num_layers,
        final_ckpt_path,
        train_acc_hist=train_acc_hist,
        val_acc_hist=val_acc_hist,
        path_acc_hist=path_acc_hist,
        ic_step_hist={k: list(v) for k, v in ic_step_hist.items()},
        best_epoch=best_epoch,
        train_loss_hist=train_loss_hist,
        val_loss_hist=val_loss_hist,
    )

    model.train_loss_hist = list(train_loss_hist)
    model.val_loss_hist = list(val_loss_hist)

    print(
        f"  Done D={D}, L={num_layers}: best_val={best_val_acc:.3f}  "
        f"best_path={max(path_acc_hist):.3f} @ epoch {best_epoch}  ({n_params:,} params)"
    )

    return model, train_acc_hist, val_acc_hist, path_acc_hist, ic_step_hist, best_epoch
