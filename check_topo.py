from pathlib import Path
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
WGAN_DATA = ROOT / "dataset_wgan" / "all_data.npy"
REGRESSION_DIR = ROOT / "outputs" / "regression"

class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 500
    batch_size = 8
    lr = 1e-4
    decay_epochs = 50
    decay_rate = 0.5

    img_size_H = 192
    img_size_W = 256
    n_geom_flat = 1 * img_size_H * img_size_W 
    n_theta_flat = 1 * img_size_H * img_size_W
    input_channels = 3 
    theta_channels = 1 

    se_reduction = 16
    dropout_rate = 0.15

    npy_path = WGAN_DATA
    best_train_path = REGRESSION_DIR / "regression_3ch_best.pth"
    loss_curve_path = REGRESSION_DIR / "regression_3ch_loss.png"

    train_avg_mse_losses = []

cfg = Config()

class FlowDataset(Dataset):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.data = np.load(self.cfg.npy_path, mmap_mode='r').astype(np.float32)
        self.n_geom_flat = self.cfg.n_geom_flat
        self.img_size_H = self.cfg.img_size_H
        self.img_size_W = self.cfg.img_size_W
        all_Re = self.data[:, 1:2]
        all_Nu = self.data[:, 2:3]
        all_wth = self.data[:, 0:1]
        all_theta_flat = self.data[:, 5 + self.n_geom_flat :]
        all_geom_flat = self.data[:, 5 : 5 + self.n_geom_flat]
        all_jth = self.data[:, 3:4]
        all_jf = self.data[:, 4:5]
        self.geom_min = all_geom_flat.min()
        self.geom_max = all_geom_flat.max()
        self.wth_min, self.wth_max = all_wth.min(), all_wth.max()
        self.theta_min, self.theta_max = all_theta_flat.min(), all_theta_flat.max()
        self.jth_min, self.jth_max = all_jth.min(), all_jth.max()
        self.jf_min, self.jf_max = all_jf.min(), all_jf.max()
        self.Re_min, self.Re_max = all_Re.min(), all_Re.max()
        self.Nu_min, self.Nu_max = all_Nu.min(), all_Nu.max()
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        wth = sample[0]
        Re= sample[1]
        Nu= sample[2]
        jth, jf = sample[3], sample[4]
        theta_flat = sample[5 + self.n_geom_flat :]
        geom_flat = sample[5 : 5 + self.n_geom_flat]
        jth_norm = (jth - self.jth_min) / (self.jth_max - self.jth_min + 1e-8)
        jf_norm = (jf - self.jf_min) / (self.jf_max - self.jf_min + 1e-8)
        target_j = np.array([jth_norm, jf_norm], dtype=np.float32)
        Re_norm = (Re - self.Re_min) / (self.Re_max - self.Re_min + 1e-8)
        Nu_norm = (Nu - self.Nu_min) / (self.Nu_max - self.Nu_min + 1e-8)
        target_cond = np.array([Re_norm, Nu_norm], dtype=np.float32)
        theta = theta_flat.reshape(self.img_size_W, self.img_size_H, order='F')
        theta = theta.T  
        theta = theta[np.newaxis, :, :] 
        geom_norm = (geom_flat - self.geom_min) / (self.geom_max - self.geom_min + 1e-8)
        geom = geom_norm
        geom = geom.reshape(cfg.img_size_W, cfg.img_size_H, order='F')
        geom = geom.T
        geom = geom[np.newaxis, :, :]  
        wth_broadcast = np.full((1, self.img_size_H, self.img_size_W), wth, dtype=np.float32)
        input_2ch = np.concatenate([geom, wth_broadcast,theta], axis=0)

        return (
            torch.tensor(input_2ch, dtype=torch.float32),  
            torch.tensor(target_j, dtype=torch.float32),     
            torch.tensor(target_cond, dtype=torch.float32)     
        )

class LightSERegressionCNN(nn.Module):
    def __init__(self, in_channels=cfg.input_channels, out_channels=4, se_reduction=cfg.se_reduction, dropout_rate=cfg.dropout_rate):
        super().__init__()

        class SEBlock(nn.Module):
            def __init__(self, channels, reduction):
                super().__init__()
                self.avg_pool = nn.AdaptiveAvgPool2d(1)
                self.fc = nn.Sequential(
                    nn.Linear(channels, channels // reduction, bias=False),
                    nn.ReLU(inplace=True),
                    nn.Linear(channels // reduction, channels, bias=False),
                    nn.Sigmoid()
                )
            def forward(self, x):
                b, c, _, _ = x.size()
                y = self.avg_pool(x).view(b, c)
                y = self.fc(y).view(b, c, 1, 1)
                return x * y.expand_as(x)

        def conv_block(in_c, out_c, kernel=3, stride=1, pad=1, pool=True):
            layers = [
                nn.Conv2d(in_c, out_c, kernel_size=kernel, stride=stride, padding=pad, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                SEBlock(out_c, se_reduction)
            ]
            if pool:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            return nn.Sequential(*layers)

        self.backbone = nn.Sequential(
            conv_block(in_channels, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
            conv_block(256, 512, pool=False)
        )

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.head_perf = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 2)   
        )

        self.head_cond = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 2)   
        )

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x)
        x = self.flatten(x)

        pred_perf = self.head_perf(x)
        pred_cond = self.head_cond(x)
        return pred_perf, pred_cond

lambda_perf=0.5
lambda_cond=0.5
def train():
    REGRESSION_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading 2-channel dataset...")
    dataset = FlowDataset(cfg)
    dataloader = DataLoader(
        dataset, batch_size=cfg.batch_size, shuffle=True, num_workers=2, pin_memory=True
    )

    print("Building non-simplified 2-channel regression model...")
    model = LightSERegressionCNN().to(cfg.device)
    criterion = nn.MSELoss() 
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg.decay_epochs, gamma=cfg.decay_rate)

    best_train_mse = float('inf')

    print(f"Training on {cfg.device}...")
    for epoch in range(cfg.epochs):
        model.train()
        total_mse = 0.0
        total_Re_mse = 0.0
        total_Nu_mse = 0.0
        total_jth_mse = 0.0
        total_jf_mse = 0.0
        num_samples = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.epochs}")
        for input_2ch, target_j, target_cond in pbar:
            input_2ch, target_j, target_cond = input_2ch.to(cfg.device), target_j.to(cfg.device), target_cond.to(cfg.device)

            pred_perf, pred_cond = model(input_2ch)

            pred_jth = pred_perf[:, 0:1]
            pred_jf  = pred_perf[:, 1:2]
            pred_Re  = pred_cond[:, 0:1]
            pred_Nu  = pred_cond[:, 1:2]

            target_jth = target_j[:, 0:1]
            target_jf  = target_j[:, 1:2]
            target_Re  = target_cond[:, 0:1]
            target_Nu  = target_cond[:, 1:2]

            loss_jth = criterion(pred_jth, target_jth)
            loss_jf  = criterion(pred_jf, target_jf)
            loss_Re  = criterion(pred_Re, target_Re)
            loss_Nu  = criterion(pred_Nu, target_Nu)

            loss = (loss_jth + loss_jf + 1.5*loss_Re + loss_Nu) / 4.
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_mse += loss.item() * input_2ch.size(0)
            total_Re_mse += loss_Re.item() * input_2ch.size(0)
            total_Nu_mse += loss_Nu.item() * input_2ch.size(0)
            total_jth_mse += loss_jth.item() * input_2ch.size(0)
            total_jf_mse += loss_jf.item() * input_2ch.size(0)
            num_samples += input_2ch.size(0)
            current_mse = total_mse / num_samples
            pbar.set_postfix({"Train MSE": f"{current_mse:.6f}", "LR": f"{optimizer.param_groups[0]['lr']:.6f}"})

        avg_train_mse = total_mse / num_samples
        avg_train_Re_mse = total_Re_mse / num_samples
        avg_train_Nu_mse = total_Nu_mse / num_samples
        avg_train_jth_mse = total_jth_mse / num_samples
        avg_train_jf_mse = total_jf_mse / num_samples
        cfg.train_avg_mse_losses.append(avg_train_mse)
        print(f"\nEpoch {epoch+1} 平均损失 | "
            f"model: {avg_train_mse:.7f} {avg_train_Re_mse:.7f} {avg_train_Nu_mse:.7f} {avg_train_jth_mse:.7f} {avg_train_jf_mse:.7f}\n"
            )
        scheduler.step()
        if (epoch + 1) % 10 == 0:
            save_checkpoint(model, epoch+1)
        if avg_train_mse < best_train_mse:
            print(f"Best Train MSE updated: {best_train_mse:.6f} → {avg_train_mse:.6f} (saved!)")
            best_train_mse = avg_train_mse
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_train_mse': best_train_mse
            }, cfg.best_train_path)
    print(f"Training complete! Best Train MSE: {best_train_mse:.6f}")

    print("Plotting loss curve...")
    plt.figure(figsize=(10, 5))
    plt.plot(cfg.train_avg_mse_losses, label="Train MSE", color="tab:blue")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Non-Simplified 2-Channel Regression Training Loss")
    plt.legend()
    plt.grid(True)
    plt.savefig(cfg.loss_curve_path)
    plt.show()
def save_checkpoint(model, epoch):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
    }, REGRESSION_DIR / f"check_epoch_{epoch}.pth")
def predict(best_model_path, new_wth_list, new_theta_flat_list, dataset):
    model = LightSERegressionCNN().to(cfg.device)
    checkpoint = torch.load(best_model_path, map_location=cfg.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    new_wth = np.array(new_wth_list, dtype=np.float32)
    new_theta_flat = np.array(new_theta_flat_list, dtype=np.float32)
    assert len(new_wth) == len(new_theta_flat)

    input_2ch_list = []
    for w, tf in zip(new_wth, new_theta_flat):
        tf_norm = (tf - dataset.theta_min) / (dataset.theta_max - dataset.theta_min + 1e-8)
        theta = tf_norm.reshape(cfg.img_size_W, cfg.img_size_H, order='F').T
        theta = theta[np.newaxis, :, :]
        w_broad = np.full((1, cfg.img_size_H, cfg.img_size_W), w, dtype=np.float32)
        input_2ch = np.concatenate([theta, w_broad], axis=0)
        input_2ch_list.append(input_2ch)

    input_2ch_tensor = torch.tensor(np.array(input_2ch_list), dtype=torch.float32).to(cfg.device)

    with torch.no_grad():
        preds_norm = model(input_2ch_tensor).cpu().numpy()

    preds_jth = preds_norm[:, 0] * (dataset.jth_max - dataset.jth_min + 1e-8) + dataset.jth_min
    preds_jf = preds_norm[:, 1] * (dataset.jf_max - dataset.jf_min + 1e-8) + dataset.jf_min

    return np.column_stack((preds_jth, preds_jf))

if __name__ == "__main__":
    train()