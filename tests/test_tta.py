import numpy as np
import torch
import torch.nn.functional as F


def predict_probs(model, loader, use_amp=True):
    model.eval()
    all_probs = []
    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda" and use_amp)):
                logits = model(images)
                probs = F.softmax(logits.float(), dim=1)
            all_probs.append(probs.cpu().numpy())
    return np.vstack(all_probs)


def predict_probs_tta(model, loader, use_amp=True):
    model.eval()
    all_probs = []

    with torch.no_grad():
        for batch in loader:
            images = batch[0].to(DEVICE)

            # 4 orientation views: original, h-flip, v-flip, 90-deg rot
            views = [
                images,
                torch.flip(images, dims=[3]),
                torch.flip(images, dims=[2]),
                torch.rot90(images, k=1, dims=[2, 3]),
            ]

            batch_probs = 0.0
            for view in views:
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(DEVICE.type == "cuda" and use_amp)):
                    logits = model(view)
                    batch_probs = batch_probs + F.softmax(logits.float(), dim=1)

            batch_probs = batch_probs / len(views)
            all_probs.append(batch_probs.cpu().numpy())

    return np.vstack(all_probs)


# 1. Reload best 0.9351 checkpoint into vit_model
vit_model.load_state_dict(torch.load("vit_full_best.pt", map_location=DEVICE))
vit_model.eval()

# 2. Collect ground-truth validation labels
y_true = []
with torch.no_grad():
    for _, targets in val_loader:
        y_true.extend(targets.numpy())
y_true = np.array(y_true)

# 3. Standard validation & test probabilities
val_probs_vit_hybrid = predict_probs(vit_model, val_loader, use_amp=True)
test_probs_vit_hybrid = predict_probs(vit_model, test_loader, use_amp=True)

base_val_acc = (val_probs_vit_hybrid.argmax(axis=1) == y_true).mean()

# 4. TTA validation & test probabilities (4 orientation views)
val_probs_vit_hybrid_tta = predict_probs_tta(vit_model, val_loader, use_amp=True)
test_probs_vit_hybrid_tta = predict_probs_tta(vit_model, test_loader, use_amp=True)

tta_val_acc = (val_probs_vit_hybrid_tta.argmax(axis=1) == y_true).mean()

print(f"Hybrid ViT Standard Val Acc : {base_val_acc:.4f}")
print(f"Hybrid ViT TTA Val Acc      : {tta_val_acc:.4f} (diff: {tta_val_acc - base_val_acc:+.4f})")

# 5. Save both sets of probability arrays
np.save("val_probs_vit_2_hybrid.npy", val_probs_vit_hybrid)
np.save("test_probs_vit_2_hybrid.npy", test_probs_vit_hybrid)
np.save("val_probs_vit_2_hybrid_tta.npy", val_probs_vit_hybrid_tta)
np.save("test_probs_vit_2_hybrid_tta.npy", test_probs_vit_hybrid_tta)
