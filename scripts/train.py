import gc
import torch
import torch.nn as nn
import torch.optim as optim

gc.collect()
torch.cuda.empty_cache()

BATCH_SIZE = 8  # recreate train_loader and val_loader with BATCH_SIZE = 16 if needed

vit_model = VisionTransformerModel(
    img_size=IMG_SIZE,
    patch_size=16,  # 8 causes 1025x1025 attention maps at 256x256; 16 is much safer
    in_channels=3,
    num_classes=len(CLASSES),
    embed_dim=384,
    depth=6,
    num_heads=6,
    mlp_ratio=4.0,
    drop_rate=0.1,
).to(DEVICE)


def train_model_amp(model, model_name, train_loader, val_loader, epochs=25, lr=3e-4, weight_decay=5e-2):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE.type == "cuda"))

    best_val_acc = 0.0
    best_weights_path = f"{model_name}_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for images, targets in train_loader:
            images, targets = images.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * targets.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == targets).sum().item()
            train_total += targets.size(0)

        scheduler.step()

        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, targets in val_loader:
                images, targets = images.to(DEVICE), targets.to(DEVICE)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda")):
                    outputs = model(images)
                    loss = criterion(outputs, targets)

                val_loss += loss.item() * targets.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == targets).sum().item()
                val_total += targets.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total
        val_loss /= val_total
        val_acc = val_correct / val_total

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_weights_path)

        print(
            f"[{model_name}] Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

    model.load_state_dict(torch.load(best_weights_path, map_location=DEVICE))
    return model, best_val_acc


vit_model, best_acc = train_model_amp(
    vit_model,
    model_name="vit_full",
    train_loader=train_loader,
    val_loader=val_loader,
    epochs=25,
    lr=3e-4,
)
print("full model best val acc:", round(best_acc, 4))
