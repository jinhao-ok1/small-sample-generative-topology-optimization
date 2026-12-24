from pathlib import Path
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from wgan_topo import Config, generator, wth_to_index

ROOT = Path(__file__).resolve().parent
WGAN_DATA = ROOT / "dataset_wgan" / "all_data.npy"
WGAN_DIR = ROOT / "outputs" / "wgan"

CHECKPOINT_PATH = WGAN_DIR / "cwgan_epoch_400.pth"
OUTPUT_BASE = WGAN_DIR / "generated"
def load_generator(checkpoint_path, config, device='cpu'):
    gen = generator(config).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    gen.load_state_dict(checkpoint['generator_state_dict'])
    gen.eval()
    print(f"✓ 成功加载生成器 state_dict 从: {checkpoint_path}")
    return gen


def load_geom_raw(npy_path):
    data = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    geom = data[:, 5:5 + Config.n_geom_flat]
    unique = {}
    for row in geom:
        unique.setdefault(row.tobytes(), row)
    if len(unique) != 3:
        raise ValueError(f"Expected three inlet/outlet configurations, found {len(unique)}")
    return {f"geometry_labels_{i}": row for i, row in enumerate(unique.values(), 1)}


def preprocess_geom(geom_flat, cfg):
    lo = getattr(cfg, "geom_min", geom_flat.min())
    hi = getattr(cfg, "geom_max", geom_flat.max())
    geom_norm = (geom_flat - lo) / (hi - lo + 1e-8)

    geom_reshaped = geom_norm.reshape(
        cfg.img_size_W,
        cfg.img_size_H,
        order='F'
    ).T

    geom_final = geom_reshaped[np.newaxis, :, :]

    assert geom_final.shape == (1, cfg.img_size_H, cfg.img_size_W), \
        f"geom变形后维度错误! 期望(1,{cfg.img_size_H},{cfg.img_size_W}), 实际{geom_final.shape}"

    return geom_final.astype(np.float32)


def generate_conditional_samples(gen, config, geom_cond, wth_val, n_samples=100):

    gen.eval()
    model_device = next(gen.parameters()).device
    with torch.no_grad():

        noise = torch.randn(n_samples,100 ,device=model_device)
        geom_processed = preprocess_geom(geom_cond, config)
        geom_batch = torch.tensor(geom_processed, dtype=torch.float32).to(model_device)
        geom_batch = geom_batch.repeat(n_samples, 1, 1, 1)

        wth = torch.full((n_samples,), wth_val, dtype=torch.float32, device=model_device)
        wth_label = wth_to_index(wth)
        samples = gen(geom_batch, noise, wth_label)
    return (
        samples.detach().cpu().numpy()
    )


def save_samples(samples, prefix, output_dir, cfg):
    os.makedirs(output_dir, exist_ok=True)
    csv_dir = os.path.join(output_dir, "csv_files")
    os.makedirs(csv_dir, exist_ok=True)
    if len(samples) > 0:
        s0 = samples[0]
        original_shape = s0.shape
        total_elements = s0.size
    else:
        original_shape, total_elements = "N/A", 0

    for i, s in enumerate(samples):
        s_flattened = s.flatten()  
        csv_path = os.path.join(csv_dir, f"{prefix}_sample_{i:03d}.csv")
        pd.DataFrame(s_flattened).to_csv(
            csv_path, 
            index=False,
            header=False
        )

    print(f"  ✓ CSV: {csv_dir} ({len(samples)}个文件) | 原始形状: {original_shape} → 每文件 {total_elements} 行")

    img_dir = os.path.join(output_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    for i, s in enumerate(samples):

        plt.figure(figsize=(5, 5))
        plt.imshow(s[0] if s.ndim == 3 else s, cmap='viridis')
        plt.title(
            f"{prefix}_{i:03d}\n"
        )
        plt.colorbar()
        plt.tight_layout()
        plt.savefig(os.path.join( img_dir,  f"{prefix}_{i:03d}.png"), dpi=600)
        plt.close()
    print(f"  ✓ PNG: {img_dir} ({len(samples)}张)")

def main():
    cfg = Config()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    print("Loading generator...")
    gen = load_generator(CHECKPOINT_PATH, cfg, device=device)
    print("Generator loaded successfully")

    geom_raw_dict = load_geom_raw(WGAN_DATA)
    cfg.geom_min = min(row.min() for row in geom_raw_dict.values())
    cfg.geom_max = max(row.max() for row in geom_raw_dict.values())

    WTH_VALUES = [0.4, 0.5, 0.6]
    N_SAMPLES = 200
    os.makedirs(OUTPUT_BASE, exist_ok=True)
    total = len(geom_raw_dict) * len(WTH_VALUES)
    count = 0

    for geom_name, geom_cond in geom_raw_dict.items():
        for wth_name  in WTH_VALUES:
            count += 1
            prefix = f"{geom_name}_wth{wth_name}"
            print(f"\n[{count}/{total}] 生成: {prefix}")

            samples = generate_conditional_samples(gen, cfg, geom_cond, wth_name,n_samples=N_SAMPLES)

            save_samples(samples, prefix, os.path.join(OUTPUT_BASE, prefix), cfg)

    print(f"\n{'='*60}")
    print(f"✓✓✓ 生成完成！")
    print(f"✓ 条件组合: {len(geom_raw_dict)} geom × {len(WTH_VALUES)} wth")
    print(f"✓ 每条件样本: {N_SAMPLES}")
    print(f"✓ 保存路径: {OUTPUT_BASE}")

if __name__ == "__main__":
    main()