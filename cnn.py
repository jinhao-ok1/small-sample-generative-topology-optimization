from pathlib import Path
import os
from pytorch_msssim import ssim
import json
import torch
import datetime 
import pandas as pd
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import numpy as np
import csv
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from typing import List, Dict

ROOT = Path(__file__).resolve().parent
PRETRAIN_DATA = ROOT / "dataset_arrange_cnn" / "all_meta.npy"
TEST_DATA = ROOT / "dataset_test" / "all_data.npy"
PRETRAIN_DIR = ROOT / "outputs" / "pretrain"
STATS = PRETRAIN_DIR / "stats.json"

class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 1
    batch_size = 8
    lr_g = 1e-4
    lr_d = 1e-4
    n_critic = 3
    gp_lambda = 10
    img_size_H = 192
    img_size_W = 256
    n_geom_flat = 1 * img_size_H * img_size_W
    n_theta_flat = 1 * img_size_H * img_size_W
    input_channels = 4
    theta_channels = 1

    se_reduction = 16
    dropout_rate = 0.15
    ag_inter_channels = 64
    val_npy=TEST_DATA
    npy_path=PRETRAIN_DATA
    loss_dict_path =PRETRAIN_DIR / "loss_curve.png"
    mse_loss_dict_path =PRETRAIN_DIR / "loss_curve2.png"
    freeze_layers = ["inc", "down1", "down1_conv", "down2", "down2_conv", "down3", "down3_conv", "down4", "down4_conv"]
    unfreeze_epoch = 50
    unfreeze_lr_scale = 0.1
    vgg_layers = [0, 5, 10]

    w_adv = 1
    w_mse = 100
    w_local = 1
    s_mse =0.2

    train_avg_scalar_losses = []
    train_avg_d_losses = []
    train_avg_d_losses_r = []
    train_avg_d_losses_f = []
    train_gp_loss = []
    train_avg_g_losses = []
    train_avg_g_adv_losses = []
    train_avg_g_mse_losses = [] 
    train_local_losses = []
cfg = Config()


class FlowDataset(Dataset):
    def __init__(self, cfg, npy_path, stats_path=None):
        super().__init__()
        self.cfg = cfg

        self.data = np.load(npy_path, mmap_mode='r').astype(np.float32)

        self.n_geom_flat = self.cfg.n_geom_flat
        self.img_size_H = self.cfg.img_size_H
        self.img_size_W = self.cfg.img_size_W

        all_wth = self.data[:, 0:1]
        all_geom_flat = self.data[:, 5 : 5 + self.n_geom_flat]
        all_Re = self.data[:, 1:2]
        all_Nu = self.data[:, 2:3]
        all_theta_flat = self.data[:, 5 + self.n_geom_flat :]
        all_jth = self.data[:, 3:4]
        all_jf = self.data[:, 4:5]

        if stats_path is not None:
            stats = self._load_stats(stats_path)
            self.geom_min = stats['geom_min']
            self.geom_max = stats['geom_max']
            self.Re_min = stats['Re_min']
            self.Re_max = stats['Re_max']
            self.Nu_min = stats['Nu_min']
            self.Nu_max = stats['Nu_max']
            self.wth_min = stats['wth_min']
            self.wth_max = stats['wth_max']
            self.jth_min = stats['jth_min']
            self.jth_max = stats['jth_max']
            self.jf_min = stats['jf_min']
            self.jf_max = stats['jf_max']
        else:
            self.geom_min = float(all_geom_flat.min())
            self.geom_max = float(all_geom_flat.max())
            self.Re_min = float(all_Re.min())
            self.Re_max = float(all_Re.max())
            self.Nu_min = float(all_Nu.min())
            self.Nu_max = float(all_Nu.max())
            self.wth_min = float(all_wth.min())
            self.wth_max = float(all_wth.max())
            self.jth_min = float(all_jth.min())
            self.jth_max = float(all_jth.max())
            self.jf_min = float(all_jf.min())
            self.jf_max = float(all_jf.max())

    @staticmethod
    def _load_stats(stats_path):
        ext = os.path.splitext(stats_path)[1].lower()
        if ext == '.npy':
            stats = np.load(stats_path, allow_pickle=True).item()
        elif ext == '.pkl' or ext == '.pickle':
            import pickle
            with open(stats_path, 'rb') as f:
                stats = pickle.load(f)
        elif ext == '.json':
            import json
            with open(stats_path, 'r') as f:
                stats = json.load(f)
        else:
            raise ValueError(f"Unsupported stats file format: {ext}")
        return stats

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        Re = sample[1]
        Nu = sample[2]
        jth = sample[3]
        jf = sample[4]
        geom_flat = sample[5 : 5 + self.n_geom_flat]
        theta_flat = sample[5 + self.n_geom_flat :]
        wth = sample[0]

        Re_norm = (Re - self.Re_min) / (self.Re_max - self.Re_min + 1e-8)
        Nu_norm = (Nu - self.Nu_min) / (self.Nu_max - self.Nu_min + 1e-8)
        jth_norm = (jth - self.jth_min) / (self.jth_max - self.jth_min + 1e-8)
        jf_norm = (jf - self.jf_min) / (self.jf_max - self.jf_min + 1e-8)
        geom_norm = (geom_flat - self.geom_min) / (self.geom_max - self.geom_min + 1e-8)
        cond_scalars = np.array([wth, Re_norm, Nu_norm], dtype=np.float32)
        target_j = np.array([jth_norm, jf_norm], dtype=np.float32)

        geom = geom_norm
        geom = geom.reshape(self.cfg.img_size_W, self.cfg.img_size_H, order='F')
        geom = geom.T
        geom = geom[np.newaxis, :, :]

        theta = theta_flat.reshape(self.cfg.img_size_W, self.cfg.img_size_H, order='F')
        theta = theta.T
        theta = theta[np.newaxis, :, :]

        return (
            torch.tensor(geom, dtype=torch.float32),
            torch.tensor(cond_scalars, dtype=torch.float32),
            torch.tensor(theta, dtype=torch.float32),
            torch.tensor(target_j, dtype=torch.float32),
        )


class SEResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, se_reduction=16, dropout_rate=0.15):
        super().__init__()
        self.res_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_rate),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.AvgPool2d(3, 1, 1),
                nn.Conv2d(in_channels, out_channels, 1, bias=False)
            )
        else:
            self.shortcut = nn.AvgPool2d(3, 1, 1)
        self.se_block  = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, out_channels//se_reduction),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels//se_reduction, out_channels),
            nn.Sigmoid()
        )
        self.final_relu = nn.ReLU(inplace=True)
    def forward(self, x):
        res = self.res_path(x)
        shortcut = self.shortcut(x)
        se_weights = self.se_block(res).view(-1, res.size(1), 1, 1)
        res_weighted = res * se_weights
        return self.final_relu(res_weighted + shortcut)

class AttentionGate(nn.Module):
    def __init__(self, g_channels, x_channels, inter_channels):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv2d(g_channels, inter_channels, 1, bias=False), nn.BatchNorm2d(inter_channels))
        self.W_x = nn.Sequential(nn.Conv2d(x_channels, inter_channels, 1, bias=False), nn.BatchNorm2d(inter_channels))
        self.psi = nn.Sequential(nn.Conv2d(inter_channels, 1, 1, bias=False), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
    def forward(self, g, x):
        psi = self.relu(self.W_g(g) + self.W_x(x))
        return x * self.psi(psi)

class TopoNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.inc = SEResidualBlock(cfg.input_channels, 64, cfg.se_reduction, cfg.dropout_rate)
        self.down1 = nn.MaxPool2d(2)
        self.down1_conv = SEResidualBlock(64, 128, cfg.se_reduction, cfg.dropout_rate)
        self.down2 = nn.MaxPool2d(2)
        self.down2_conv = SEResidualBlock(128, 256, cfg.se_reduction, cfg.dropout_rate)
        self.down3 = nn.MaxPool2d(2)
        self.down3_conv = SEResidualBlock(256, 512, cfg.se_reduction, cfg.dropout_rate)
        self.down4 = nn.MaxPool2d(2)
        self.down4_conv = SEResidualBlock(512, 1024, cfg.se_reduction, cfg.dropout_rate)

        self.up1 = nn.Sequential(
            nn.Conv2d(1024, 512 * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(upscale_factor=2),
            )
        self.ag1 = AttentionGate(512, 512, cfg.ag_inter_channels)
        self.up1_conv = SEResidualBlock(1024, 512, cfg.se_reduction, cfg.dropout_rate)

        self.up2 = nn.Sequential(
            nn.Conv2d(512, 256 * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(upscale_factor=2),
            )
        self.ag2 = AttentionGate(256, 256, cfg.ag_inter_channels//2)
        self.up2_conv = SEResidualBlock(512, 256, cfg.se_reduction, cfg.dropout_rate)

        self.up3 = nn.Sequential(
            nn.Conv2d(256, 128 * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(upscale_factor=2),
            )
        self.ag3 = AttentionGate(128, 128, cfg.ag_inter_channels//4)
        self.up3_conv = SEResidualBlock(256, 128, cfg.se_reduction, cfg.dropout_rate)

        self.up4 = nn.Sequential(
            nn.Conv2d(128, 64 * 4, kernel_size=3, padding=1, bias=False),
            nn.PixelShuffle(upscale_factor=2),
            )
        self.ag4 = AttentionGate(64, 64, cfg.ag_inter_channels//8)
        self.up4_conv = SEResidualBlock(128, 64, cfg.se_reduction, cfg.dropout_rate)

        self.outc = nn.Conv2d(64, cfg.theta_channels, kernel_size=1)

        self.global_fc = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True))

        self.global_to_spatial = nn.Sequential(
            nn.Linear(128, (16 * 8) * (192 // 16) * (256 // 16)),
            nn.ReLU(inplace=True))

        self.perf_conv = nn.Sequential(
            nn.Conv2d(16 * 8 +1024, 16*4, 4, stride=2, padding=1),
            nn.BatchNorm2d(16*4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)))
        self.perf_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16*4, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2))

    def forward(self, geom, cond_scalars):

        B, _, H, W = geom.shape

        wth = cond_scalars[:, 0].view(B, 1, 1, 1)
        Re = cond_scalars[:, 1].view(B, 1, 1, 1)
        Nu = cond_scalars[:, 2].view(B, 1, 1, 1)

        wth_spatial = wth.expand(B, 1, H, W)
        Re_spatial = Re.expand(B, 1, H, W)
        Nu_spatial = Nu.expand(B, 1, H, W)
        x = torch.cat([geom, wth_spatial, Re_spatial, Nu_spatial], dim=1)

        x1 = self.inc(x)
        x2 = self.down1_conv(self.down1(x1))
        x3 = self.down2_conv(self.down2(x2))
        x4 = self.down3_conv(self.down3(x3))
        x5 = self.down4_conv(self.down4(x4))

        g = self.global_fc(cond_scalars)
        g_spatial = self.global_to_spatial(g)
        g_spatial = g_spatial.view(-1, 16 * 8, 192 // 16, 256 // 16) 

        fused = torch.cat([x5, g_spatial], dim=1)

        perf_feat = self.perf_conv(fused)
        scalar_out = self.perf_fc(perf_feat)

        d1 = self.up1(x5)
        x4_att = self.ag1(d1, x4)
        d1 = self.up1_conv(torch.cat([d1, x4_att], dim=1))

        d2 = self.up2(d1)
        x3_att = self.ag2(d2, x3)
        d2 = self.up2_conv(torch.cat([d2, x3_att], dim=1))

        d3 = self.up3(d2)
        x2_att = self.ag3(d3, x2)
        d3 = self.up3_conv(torch.cat([d3, x2_att], dim=1))

        d4 = self.up4(d3)
        x1_att = self.ag4(d4, x1)
        d4 = self.up4_conv(torch.cat([d4, x1_att], dim=1))

        theta = self.outc(d4)
        return theta, scalar_out

def train_cwgan_gp( cfg , model, num_epochs=400, device='cuda'):
    start_time = datetime.datetime.now()
    print("\n" + "="*60)
    print(f"⏰ 【训练开始时间】 {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60 + "\n")

    model = model.to(cfg.device)
    PRETRAIN_DIR.mkdir(parents=True, exist_ok=True)
    dataset = FlowDataset(cfg, cfg.npy_path)

    stats = {
        "geom_min": float(dataset.geom_min), "geom_max": float(dataset.geom_max),
        "Re_min":   float(dataset.Re_min),   "Re_max":   float(dataset.Re_max),
        "Nu_min":   float(dataset.Nu_min),   "Nu_max":   float(dataset.Nu_max),
        "jth_min":  float(dataset.jth_min),  "jth_max":  float(dataset.jth_max),
        "jf_min":   float(dataset.jf_min),   "jf_max":   float(dataset.jf_max),
        "wth_min":  float(dataset.wth_min),  "wth_max":  float(dataset.wth_max),
    }
    with open(STATS, 'w') as f:
        json.dump(stats, f)
    print("归一化参数已保存到 stats.json")
    val_dataset = FlowDataset(cfg,cfg.val_npy, stats_path=STATS)
    print(f"训练集样本数: {len(dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=2, pin_memory=True, drop_last=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.5, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    criterion_mse  = nn.MSELoss()
    train_perf_loss, train_mse_loss, train_ssim_loss = [], [], []
    val_mse_loss_list, val_perf_loss_list, val_ssim_loss_list = [], [], []
    for epoch in range(num_epochs):
        model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        num_batches = len(dataloader)
        total_loss = 0.0
        total_mse_loss = 0.0
        total_perf_loss = 0.0
        total_ssim_loss = 0.0
        for i, (geom, cond_scalars, theta_real,target_j) in enumerate(pbar):
            geom = geom.to(device)
            cond_scalars = cond_scalars.to(device)
            theta_real = theta_real.to(device)
            target_j = target_j.to(device)
            batch_size = geom.size(0)
            optimizer.zero_grad()
            out_img, out_perf = model(geom, cond_scalars)
            mse_loss=criterion_mse (theta_real, out_img)
            loss_perf = criterion_mse(out_perf, target_j)
            loss_ssim = 1 - ssim(out_img, theta_real, data_range=1.0, size_average=True)
            total_loss = mse_loss + 0.1*loss_perf + loss_ssim
            total_loss.backward()
            optimizer.step()
            total_mse_loss += mse_loss.item() 
            total_perf_loss += loss_perf.item() 
            total_ssim_loss += loss_ssim.item() 
            log_info = {
                "mse_loss": round(mse_loss.item(), 4),
            }
            pbar.set_postfix(log_info)
        avg_mse_loss = total_mse_loss / num_batches
        avg_perf_loss = total_perf_loss / num_batches
        avg_ssim_loss = total_ssim_loss / num_batches

        train_mse_loss.append(avg_mse_loss)
        train_perf_loss.append(avg_perf_loss)
        train_ssim_loss.append(avg_ssim_loss)
        if (epoch + 1) % 5 == 0:
            save_checkpoint(model,  epoch+1)
            print(f"Epoch {epoch+1} | Loss: {avg_mse_loss:.7f} ")
            visualize_samples(model, geom[:2],cond_scalars[:2], device, epoch+1, save_prefix="train")
        model.eval()
        val_num_batches = len(val_loader)
        val_total_mse = 0.0
        val_total_perf = 0.0
        val_total_ssim = 0.0
        val_geom_vis = None
        val_cond_vis = None
        with torch.no_grad():
            for geom, cond_scalars, theta_real, target_j in val_loader:
                geom = geom.to(device)
                cond_scalars = cond_scalars.to(device)
                theta_real = theta_real.to(device)
                target_j = target_j.to(device)

                out_img, out_perf = model(geom, cond_scalars)

                v_mse_loss = criterion_mse(theta_real, out_img)
                v_loss_perf = criterion_mse(out_perf, target_j)
                v_loss_ssim = 1 - ssim(out_img, theta_real, data_range=1.0, size_average=True)

                val_total_mse += v_mse_loss.item()
                val_total_perf += v_loss_perf.item()
                val_total_ssim += v_loss_ssim.item()
                val_geom_vis = geom
                val_cond_vis = cond_scalars
        avg_val_mse = val_total_mse / val_num_batches
        avg_val_perf = val_total_perf / val_num_batches
        avg_val_ssim = val_total_ssim / val_num_batches

        val_mse_loss_list.append(avg_val_mse)
        val_perf_loss_list.append(avg_val_perf)
        val_ssim_loss_list.append(avg_val_ssim)
        scheduler.step()
        print(f"\nEpoch {epoch+1} 平均损失 | "
            f"model: {avg_mse_loss:.7f} {avg_perf_loss:.7f} {avg_ssim_loss:.7f}\n"
             f"Val: {avg_val_mse:.7f} {avg_val_perf:.7f} {avg_val_ssim:.7f}\n"
            )
        if (epoch + 1) % 5 == 0:
            if val_geom_vis is not None:
                visualize_samples(model, val_geom_vis[:2], val_cond_vis[:2], device, epoch+1, save_prefix="val")
    loss_dict = {
        "train_mse_loss": train_mse_loss,
        "train_perf_loss": train_perf_loss,
        "train_ssim_loss": train_ssim_loss,
        "val_mse_loss": val_mse_loss_list,
        "val_perf_loss": val_perf_loss_list,
        "val_ssim_loss": val_ssim_loss_list
    }
    num_epochs = len(loss_dict["train_mse_loss"])
    with open(PRETRAIN_DIR / "training_loss.csv", 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Epoch', 
            'Train_MSE', 'Train_Perf', 'Train_SSIM',
            'Val_MSE', 'Val_Perf', 'Val_SSIM'
        ])
        for i in range(num_epochs):
            writer.writerow([
                i + 1,
                f"{loss_dict['train_mse_loss'][i]:.7f}",
                f"{loss_dict['train_perf_loss'][i]:.7f}",
                f"{loss_dict['train_ssim_loss'][i]:.7f}",
                f"{loss_dict['val_mse_loss'][i]:.7f}",
                f"{loss_dict['val_perf_loss'][i]:.7f}",
                f"{loss_dict['val_ssim_loss'][i]:.7f}",
            ])
    print("损失数据已保存")
    end_time = datetime.datetime.now()
    total_duration = end_time - start_time
    total_seconds = total_duration.total_seconds()
    total_minutes = total_seconds / 60
    print("\n" + "="*60)
    print(f"🎉 【训练结束时间】 {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"⌛ 【总训练时长】 {total_duration} (≈ {total_minutes:.2f} 分钟)")
    print("="*60 + "\n")
    print("训练完成！")
    return loss_dict

def save_checkpoint(model, epoch):
    torch.save({
        'model_state_dict': model.state_dict(),
    }, PRETRAIN_DIR / f"cwgan_epoch_{epoch}.pth")

def visualize_samples(model, geometry_batch, cond_scalars, device, epoch, save_prefix="train"):
    model.eval()
    with torch.no_grad():
        fake_flows,_ = model(geometry_batch, cond_scalars)

    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    for i in range(2):
        geo = geometry_batch[i, 0].cpu().numpy()
        axes[0, i].imshow(geo, cmap='gray')
        axes[0, i].axis('off')

        flow = fake_flows[i, 0].cpu().numpy()
        axes[1, i].imshow(flow, cmap='viridis')
        axes[1, i].set_title('Generated Flow')
        axes[1, i].axis('off')

    plt.tight_layout()
    save_dir = PRETRAIN_DIR / "samples"
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, f'{save_prefix}_epoch_{epoch}.png'), dpi=600)
    plt.close()

def plot_loss1(
    loss_data: Dict[str, List[float]],
    save_path: str = "train_loss_curve.png",
    title: str = "Training Loss Curve",
    dpi: int = 600
):
    plt.figure(figsize=(12, 7))

    colors = ['#1f77b4', '#ff7f0e', "#bf0eff", '#2ca02c', '#d62728']
    labels = [
            "train_mse_losses","train_pref_losses","train_ssim_losses"
    ]
    linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':']
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

    first_key = next(iter(loss_data.keys()))
    epochs = range(1, len(loss_data[first_key]) + 1)

    keys = ["train_loss","train_perf_loss","train_ssim_loss"]
    for i, key in enumerate(keys):
        if key in loss_data:
            plt.plot(epochs, loss_data[key], 
                     label=labels[i],
                     color=colors[i],
                     linestyle=linestyles[i],
                     marker=markers[i],
                     markersize=4,
                     linewidth=1.5)

    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(title, fontsize=14, pad=20)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()

    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    print(f"\n📊 Loss curve saved to: {save_path}")
    plt.close()


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = TopoNet(cfg).to(cfg.device)  

    print("🚀 开始训练 CWGAN-GP (单通道流道拓扑优化)...")
    loss_dict= train_cwgan_gp(cfg,model, num_epochs=300, device='cuda')
    print("✅ 训练完成!")
    plot_loss1(
        loss_data=loss_dict,
        save_path=cfg.loss_dict_path,
        title="Training Loss"
    )