from pathlib import Path
import os
import datetime 
import torch
import csv
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
from typing import List, Dict

ROOT = Path(__file__).resolve().parent
WGAN_DATA = ROOT / "dataset_wgan" / "all_data.npy"
WGAN_DIR = ROOT / "outputs" / "wgan"

class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 400
    batch_size = 8
    lr_g = 1e-4
    lr_d = 1e-4
    n_critic = 3
    gp_lambda = 10
    img_size_H = 192
    img_size_W = 256
    n_geom_flat = 1 * img_size_H * img_size_W
    n_theta_flat = 1 * img_size_H * img_size_W
    input_channels = 1
    theta_channels = 1

    se_reduction = 16
    dropout_rate = 0.15
    ag_inter_channels = 64
    npy_path=WGAN_DATA
    best_train_path =WGAN_DIR / "generator_best.pth"
    loss_dict_path =WGAN_DIR / "loss_curve1.png"
    mse_loss_dict_path =WGAN_DIR / "loss_curve2.png"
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
    def __init__(self,cfg):
        super().__init__()
        self.cfg = cfg
        self.npy_path = self.cfg.npy_path

        self.data = np.load(self.npy_path, mmap_mode='r').astype(np.float32)
        self.n_geom_flat = self.cfg.n_geom_flat
        self.img_size_H = self.cfg.img_size_H
        self.img_size_W = self.cfg.img_size_W
        all_wth = self.data[:, 0:1]
        all_geom_flat = self.data[:, 5 : 5 + self.n_geom_flat]
        all_theta_flat = self.data[:, 5 + self.n_geom_flat :]
        all_jth = self.data[:, 3:4]
        all_jf = self.data[:, 4:5]

        self.geom_min = all_geom_flat.min()
        self.geom_max = all_geom_flat.max()
        self.theta_min = all_theta_flat.min()
        self.theta_max = all_theta_flat.max()
        self.wth_min = all_wth.min()
        self.wth_max = all_wth.max()
        self.jth_min = all_jth.min()
        self.jth_max = all_jth.max()
        self.jf_min = all_jf.min()
        self.jf_max = all_jf.max()
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        geom_flat = sample[5 : 5 + self.n_geom_flat]
        theta_flat = sample[5 + self.n_geom_flat :]
        wth = sample[0]

        geom_norm = (geom_flat - self.geom_min) / (self.geom_max - self.geom_min + 1e-8)
        geom = geom_norm
        geom = geom.reshape(cfg.img_size_W, cfg.img_size_H, order='F')
        geom = geom.T
        geom = geom[np.newaxis, :, :]

        theta = theta_flat.reshape(cfg.img_size_W, cfg.img_size_H, order='F')
        theta = theta.T
        theta = theta[np.newaxis, :, :]

        return (
            torch.tensor(geom, dtype=torch.float32), 
            torch.tensor(wth, dtype=torch.float32), 
            torch.tensor(theta, dtype=torch.float32), 
        )


def wth_to_index(wth):
    return (wth * 10).round().long() - 4


class generator(nn.Module):
    def __init__(self, cfg, num_classes=3, embed_dim=2):
        super().__init__()
        self.class_embed = nn.Embedding(num_classes, embed_dim)

        self.cond_encoder = nn.Sequential(
            nn.Conv2d(1+embed_dim , 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.InstanceNorm2d(64),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.InstanceNorm2d(128),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.InstanceNorm2d(256),

            nn.Conv2d(256, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )

        self.noise_fc = nn.Sequential(
            nn.Linear(100,4 * 3 * 256),
            nn.ReLU()
        )

        self.decoder = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.InstanceNorm2d(256),

            nn.ConvTranspose2d(256, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.InstanceNorm2d(256),

            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.InstanceNorm2d(128),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.InstanceNorm2d(64),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.InstanceNorm2d(32),

            nn.ConvTranspose2d(32, 1, kernel_size=3, stride=1, padding=1),
             nn.Sigmoid()
        )

    def forward(self,geom, z,wth):
        class_emb = self.class_embed(wth) 
        class_map = class_emb.unsqueeze(-1).unsqueeze(-1)
        class_map = F.interpolate(class_map, size=(192, 256), mode='nearest') 

        cond_input = torch.cat([geom, class_map], dim=1)
        cond_feat = self.cond_encoder(cond_input)

        noise_feat = self.noise_fc(z).view(-1, 256, 4, 3) 
        noise_up = F.interpolate(noise_feat, size=(cond_feat.shape[2], cond_feat.shape[3]), mode='nearest')

        fused = torch.cat([cond_feat, noise_up], dim=1) 
        output = self.decoder(fused) 

        return output


class discriminator(nn.Module):
    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels, base_channels*2, kernel_size=4, stride=2, padding=1, bias=True),
            nn.InstanceNorm2d(base_channels*2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels*2, base_channels*4, kernel_size=4, stride=2, padding=1, bias=True),
            nn.InstanceNorm2d(base_channels*4),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels*4, base_channels*8, kernel_size=4, stride=2, padding=1, bias=True),
            nn.InstanceNorm2d(base_channels*8),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(base_channels*8, 1, kernel_size=3, padding=1, bias=True)
        )

    def forward(self, theta, geom,wth):
        B, _, H, W = geom.shape
        wth = wth.view(B, 1, 1, 1)
        wth_spatial = wth.expand(B, 1, H, W)
        x = torch.cat([ geom, theta,wth_spatial], dim=1) 
        out = self.conv_blocks(x)
        return out.mean(dim=[2,3])


def compute_gradient_penalty(D, real_theta, fake_theta, geometry,wth, device):
    alpha = torch.rand(real_theta.size(0), 1, 1, 1, device=device)
    interpolates = (alpha * real_theta + ((1 - alpha) * fake_theta)).requires_grad_(True)

    d_interpolates = D(interpolates, geometry,wth)
    fake = torch.ones(d_interpolates.size(), device=device)

    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=fake,
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]

    gradients = gradients.view(gradients.size(0), -1)
    gradient_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean()
    return gradient_penalty


def train_cwgan_gp( cfg , generator, discriminator, num_epochs=300, device='cuda'):
    best_avg_g_loss = float('inf')
    start_time = datetime.datetime.now()
    print("\n" + "="*60)
    print(f"⏰ 【训练开始时间】 {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60 + "\n")

    generator = generator.to(cfg.device)
    discriminator = discriminator.to(cfg.device)
    s_mse=10
    (WGAN_DIR / "samples").mkdir(parents=True, exist_ok=True)
    dataset = FlowDataset(cfg)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=2)

    g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.0001, betas=(0.5, 0.999))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.0001, betas=(0.5, 0.999))
    mse_loss = nn.MSELoss()
    lambda_gp = 15.0
    n_critic = 5
    train_d_loss, train_d_loss_r, train_d_loss_d, train_d_loss_gp, train_g_loss, train_mse_loss = [], [], [], [], [], []

    for epoch in range(num_epochs):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.epochs}")
        num_batches = len(dataloader)
        total_g_loss = 0.0
        total_d_loss = 0.0
        total_d_loss_r = 0.0
        total_d_loss_f = 0.0
        total_g_adv_loss = 0.0
        total_g_mse_loss = 0.0
        total_gp_loss = 0.0
        for i, (geom, wth, theta_real) in enumerate(pbar):
            geom = geom.to(device)
            theta_real = theta_real.to(device)
            wth = wth.to(device)
            wth_idx = wth_to_index(wth)
            batch_size = geom.size(0)
            total_d_loss_out = 0
            total_real_out = 0
            total_fake_out = 0
            total_gp_out = 0
            for _ in range(n_critic):
                d_optimizer.zero_grad()

                z = torch.randn(batch_size, 100, device=device)
                theta_fake = generator(geom, z, wth_idx).detach()

                real_validity = discriminator(theta_real, geom,wth)
                fake_validity = discriminator(theta_fake, geom,wth)
                gp = compute_gradient_penalty(discriminator, theta_real, theta_fake, 
                                             geom,wth, device)

                d_loss = -torch.mean(real_validity) + torch.mean(fake_validity) + lambda_gp * gp
                d_loss.backward()
                d_optimizer.step()
                total_d_loss_out += d_loss.item()
                total_real_out += real_validity.mean().item()
                total_fake_out += fake_validity.mean().item()
                total_gp_out += gp.item()

            total_d_loss = total_d_loss_out / n_critic
            total_d_loss_r = total_real_out / n_critic
            total_d_loss_f = total_fake_out / n_critic
            total_gp_loss = total_gp_out / n_critic
            g_optimizer.zero_grad()

            z = torch.randn(batch_size, 100, device=device)
            theta_fake = generator(geom, z, wth_idx)

            fake_validity = discriminator(theta_fake, geom,wth)
            g_mse_loss=mse_loss(theta_real, theta_fake)
            g_loss = -torch.mean(fake_validity)+s_mse*g_mse_loss
            g_loss.backward()
            g_optimizer.step()

            total_g_loss += g_loss.item()
            total_g_mse_loss += g_mse_loss.item() 

            log_info = {
                "D_loss": round(d_loss.item(), 4),
                "g_loss": round(g_loss.item(), 4),
                "G_mse_loss": round(g_mse_loss.item(), 4),
            }
            pbar.set_postfix(log_info)


        avg_d_loss = total_d_loss / num_batches
        avg_d_loss_r = total_d_loss_r / num_batches
        avg_d_loss_f = total_d_loss_f / num_batches
        gp_loss = total_gp_loss / num_batches

        avg_g_loss = total_g_loss / num_batches
        avg_g_mse_loss = total_g_mse_loss / num_batches
        print(f"\nEpoch {epoch+1} 平均损失 | "
            f"D: {avg_d_loss:.4f} (r:{avg_d_loss_r:.4f}, f:{avg_d_loss_f:.4f}), GP: {gp_loss:.4f} | "
            f"G: {avg_g_loss:.4f} ( mse:{avg_g_mse_loss:.4f})\n")

        train_d_loss.append(avg_d_loss)
        train_d_loss_r.append(avg_d_loss_r)
        train_d_loss_d.append(avg_d_loss_f)
        train_d_loss_gp.append(gp_loss)
        train_g_loss.append(avg_g_loss)
        train_mse_loss.append(avg_g_mse_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1} | D Loss: {d_loss.mean().item():.4f} | G Loss: {g_loss.item():.4f}")
            save_checkpoint(generator, discriminator, epoch+1)
            visualize_samples(generator, geom[:2],wth[:2], device, epoch+1)

        if avg_g_loss  < best_avg_g_loss:
            best_avg_g_loss  = avg_g_loss
            torch.save(generator.state_dict(), cfg.best_train_path)
            print(f"✓ 保存最佳模型！最佳平均生成器损失更新为: {best_avg_g_loss:.4f}")

    loss_dict = {
                "train_g_loss": train_g_loss,
                "train_avg_d_losses": train_d_loss,
                "train_avg_d_losses_r": train_d_loss_r,
                "train_avg_d_losses_f": train_d_loss_d

                }
    mse_loss_dict = {
                "train_d_loss_gp": train_d_loss_gp,
                "train_mse_loss": train_mse_loss
    }

    num_epochs = len(loss_dict["train_g_loss"])
    with open(WGAN_DIR / "training_loss.csv", 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)

        writer.writerow([
            'Epoch', 
            'D_loss', 
            'D_loss_r', 
            'D_loss_f', 
            'd_gp',
            'G_loss',
            'G_mse_loss'
        ])

        for i in range(num_epochs):
            writer.writerow([
                i + 1,
                f"{loss_dict['train_avg_d_losses'][i]:.6f}",
                f"{loss_dict['train_avg_d_losses_r'][i]:.6f}",
                f"{loss_dict['train_avg_d_losses_f'][i]:.6f}",
                f"{mse_loss_dict['train_d_loss_gp'][i]:.6f}",
                f"{loss_dict['train_g_loss'][i]:.6f}",
                f"{mse_loss_dict['train_mse_loss'][i]:.6f}",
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

    return loss_dict,mse_loss_dict


def save_checkpoint(generator, discriminator, epoch):
    torch.save({
        'epoch': epoch,
        'generator_state_dict': generator.state_dict(),
    }, WGAN_DIR / f"cwgan_epoch_{epoch}.pth")


def visualize_samples(generator, geometry_batch,wth, device, epoch):
    generator.eval()
    with torch.no_grad():
        batch_size = geometry_batch.size(0)
        z = torch.randn(batch_size, 100, device=device)
        fake_flows = generator(geometry_batch, z, wth_to_index(wth))

    fig, axes = plt.subplots(2, batch_size, figsize=(12, 6))
    for i in range(batch_size):
        geo = geometry_batch[i, 0].cpu().numpy()
        axes[0, i].imshow(geo, cmap='gray')
        axes[0, i].axis('off')

        flow = fake_flows[i, 0].cpu().numpy()
        axes[1, i].imshow(flow, cmap='viridis')
        axes[1, i].set_title('Generated Flow')
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig(WGAN_DIR / "samples" / f"epoch_{epoch}.png", dpi=600)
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
            "train_avg_g_losses",
            "train_avg_d_losses",
            "train_avg_d_losses_r",
            "train_avg_d_losses_f"
    ]
    linestyles = ['-', '--', '-.', ':', '-', '--', '-.', ':']
    markers = ['o', 's', '^', 'D', 'v', '<', '>', 'p']

    first_key = next(iter(loss_data.keys()))
    epochs = range(1, len(loss_data[first_key]) + 1)

    keys = ["train_g_loss", "train_avg_d_losses", "train_avg_d_losses_r", "train_avg_d_losses_f"]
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

    generator = generator(cfg).to(cfg.device)
    discriminator = discriminator(in_channels=3).to(cfg.device)

    print("🚀 开始训练 CWGAN-GP (单通道流道拓扑优化)...")
    loss_dict, mse_loss_dict= train_cwgan_gp(cfg,generator, discriminator, num_epochs=400, device='cuda')
    print("✅ 训练完成!")
    plot_loss1(
        loss_data=loss_dict,
        save_path=cfg.loss_dict_path,
        title="Training Loss"
    )