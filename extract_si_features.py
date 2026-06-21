"""
Signer-Independent feature extraction for KArSL using VideoSwin Transformer.

Key fix: loads pretrained Kinetics-400 weights into the backbone before extraction.
Without this, the backbone produces random, non-discriminative features.
"""

import os
import glob
import numpy as np
import torch
from video_swin_transformer import SwinTransformer3D

# ─── Configuration ───────────────────────────────────────────────────────────
CHECKPOINT_PATH = "swin_base_patch244_window877_kinetics400_22k.pth"  # adjust to your actual checkpoint path
DATA_ROOT = "data/KArSL"  # root containing signer folders
SIGNERS = ["sign1", "sign2", "sign3"]
OUTPUT_DIR = "features_si"
NUM_CLASSES = 502
BATCH_SIZE = 16
NUM_FRAMES = 32
FRAME_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone(checkpoint_path):
    """Instantiate SwinTransformer3D and load pretrained weights."""
    backbone = SwinTransformer3D(
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        window_size=(8, 7, 7),
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_path_rate=0.2,
        patch_norm=True,
    )

    # *** THIS IS THE CRITICAL FIX ***
    # Load pretrained weights — without this, features are random garbage.
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))

    # Strip "backbone." prefix if present (common in mmaction2 checkpoints)
    cleaned = {}
    for k, v in state_dict.items():
        k = k.replace("backbone.", "").replace("model.", "")
        if k.startswith("cls_head") or k.startswith("head"):
            continue
        cleaned[k] = v

    missing, unexpected = backbone.load_state_dict(cleaned, strict=False)
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"  Missing keys:    {len(missing)}")
    print(f"  Unexpected keys: {len(unexpected)}")
    if missing:
        print(f"  Missing: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    backbone.to(DEVICE)
    backbone.eval()
    for param in backbone.parameters():
        param.requires_grad = False

    return backbone


def load_video(video_path, num_frames=NUM_FRAMES, size=FRAME_SIZE):
    """Load and preprocess video frames. Adapt this to match your original loader."""
    # Placeholder — replace with your actual frame-loading logic
    # Should return a tensor of shape (3, num_frames, size, size)
    raise NotImplementedError(
        "Replace this with your actual frame-loading function "
        "(the same one used for SD extraction)."
    )


def extract_features_for_signer(backbone, signer, data_root):
    """Extract 768-dim features for all samples of a given signer."""
    signer_dir = os.path.join(data_root, signer)
    class_dirs = sorted(glob.glob(os.path.join(signer_dir, "*")))

    all_feats = []
    all_labels = []

    for class_dir in class_dirs:
        class_label = int(os.path.basename(class_dir)) - 1  # adjust indexing as needed
        sample_paths = sorted(glob.glob(os.path.join(class_dir, "*")))

        for sample_path in sample_paths:
            video_tensor = load_video(sample_path)  # (3, T, H, W)
            all_feats_batch = []
            all_feats_batch.append(video_tensor)
            all_labels.append(class_label)

            if len(all_feats_batch) == BATCH_SIZE:
                batch = torch.stack(all_feats_batch).to(DEVICE)
                with torch.no_grad():
                    out = backbone(batch)          # (B, 768, t, h, w)
                    feat = out.mean(dim=[2, 3, 4]) # (B, 768)
                all_feats.append(feat.cpu().numpy())
                all_feats_batch = []

        # Process remaining samples
        if all_feats_batch:
            batch = torch.stack(all_feats_batch).to(DEVICE)
            with torch.no_grad():
                out = backbone(batch)
                feat = out.mean(dim=[2, 3, 4])
            all_feats.append(feat.cpu().numpy())

    feats = np.concatenate(all_feats, axis=0).astype(np.float32)  # float32 not float16
    labels = np.array(all_labels, dtype=np.int64)
    return feats, labels


def verify_features(feats, labels, signer_name):
    """Quick sanity check: between-class similarity should be LOW."""
    from sklearn.metrics.pairwise import cosine_similarity

    classes = np.unique(labels)[:10]
    class_means = []
    for c in classes:
        class_means.append(feats[labels == c].mean(axis=0))
    class_means = np.stack(class_means)
    sim = cosine_similarity(class_means)
    off_diag = sim[np.triu_indices_from(sim, k=1)]
    print(f"\n  {signer_name} sanity check (10 classes):")
    print(f"    Off-diagonal mean cosine similarity: {off_diag.mean():.4f}")
    print(f"    (Should be well below 0.99 — if ~0.99, weights were NOT loaded)")


def main():
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"ERROR: Checkpoint not found at {CHECKPOINT_PATH}")
        print("Download Kinetics-400 pretrained weights or point to your fine-tuned checkpoint.")
        print("Common sources:")
        print("  - https://github.com/SwinTransformer/Video-Swin-Transformer")
        print("  - Your SD training run's best checkpoint")
        return

    backbone = load_backbone(CHECKPOINT_PATH)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for signer in SIGNERS:
        print(f"\nExtracting features for {signer}...")
        feats, labels = extract_features_for_signer(backbone, signer, DATA_ROOT)
        print(f"  Shape: {feats.shape}, Labels: {labels.shape}")
        print(f"  Stats: mean={feats.mean():.4f}  std={feats.std():.4f}")

        verify_features(feats, labels, signer)

        np.save(os.path.join(OUTPUT_DIR, f"{signer}_feats.npy"), feats)
        np.save(os.path.join(OUTPUT_DIR, f"{signer}_labels.npy"), labels)
        print(f"  Saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
