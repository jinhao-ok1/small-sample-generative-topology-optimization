from pathlib import Path
import os
import sys
import time
import logging
import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent
TRANSFER_DATA = ROOT / "dataset_tranfer" / "all_data.npy"
TEST_DATA = ROOT / "dataset_test" / "all_data.npy"
PRETRAIN_DIR = ROOT / "outputs" / "pretrain"
TRANSFER_DIR = ROOT / "outputs" / "finetune"
STATS = PRETRAIN_DIR / "stats.json"

def parse_args():
    parser = argparse.ArgumentParser(description='TopoNet Transfer Learning Fine-tuning')
    parser.add_argument('--train_npy',       type=str, default=str(TRANSFER_DATA))
    parser.add_argument('--val_npy',         type=str, default=str(TEST_DATA))
    parser.add_argument('--pretrained_ckpt', type=str, default=str(PRETRAIN_DIR / "cwgan_epoch_80.pth"))
    parser.add_argument('--stats_path',      type=str, default=str(STATS))

    parser.add_argument('--input_channels',    type=int,   default=4)
    parser.add_argument('--theta_channels',    type=int,   default=1)
    parser.add_argument('--se_reduction',      type=int,   default=16)
    parser.add_argument('--dropout_rate',      type=float, default=0.15)
    parser.add_argument('--ag_inter_channels', type=int,   default=64)
    parser.add_argument('--n_geom_flat',       type=int,   default=49152)
    parser.add_argument('--img_size_H',        type=int,   default=192)
    parser.add_argument('--img_size_W',        type=int,   default=256)

    parser.add_argument('--batch_size',    type=int,   default=8)
    parser.add_argument('--epochs',        type=int,   default=200)
    parser.add_argument('--lr',            type=float, default=5e-6)
    parser.add_argument('--weight_decay',  type=float, default=1e-5)
    parser.add_argument('--grad_clip',     type=float, default=1.0)

    parser.add_argument('--w_ssim',   type=float, default=1)
    parser.add_argument('--w_mse',    type=float, default=10)
    parser.add_argument('--w_sobel',  type=float, default=0.8)
    parser.add_argument('--w_scalar', type=float, default=0.1)

    parser.add_argument('--freeze_level', type=int, default=1, choices=[0, 1, 2, 3])
    parser.add_argument('--freeze_bn',    type=bool, default=True)

    parser.add_argument('--png_dir', type=str, default=str(TRANSFER_DIR / "pictures"))
    parser.add_argument('--checkpoint_dir', type=str, default=str(TRANSFER_DIR / "checkpoints"))
    parser.add_argument('--output_dir', type=str, default=str(TRANSFER_DIR))
    parser.add_argument('--workers',    type=int, default=0)
    parser.add_argument('--seed',       type=int, default=42)
    return parser.parse_args()


class Cfg:
    def __init__(self, args):
        self.input_channels    = args.input_channels
        self.theta_channels    = args.theta_channels
        self.se_reduction      = args.se_reduction
        self.dropout_rate      = args.dropout_rate
        self.ag_inter_channels = args.ag_inter_channels
        self.n_geom_flat       = args.n_geom_flat
        self.img_size_H        = args.img_size_H
        self.img_size_W        = args.img_size_W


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

        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(out_channels, out_channels // se_reduction),
            nn.ReLU(inplace=True),
            nn.Linear(out_channels // se_reduction, out_channels),
            nn.Sigmoid()
        )
        self.final_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        res = self.res_path(x)
        shortcut = self.shortcut(x)
        se_weights = self.se_block(res).view(-1, res.size(1), 1, 1)
        return self.final_relu(res * se_weights + shortcut)


class AttentionGate(nn.Module):
    def __init__(self, g_channels, x_channels, inter_channels):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(g_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(x_channels, inter_channels, 1, bias=False),
            nn.BatchNorm2d(inter_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        psi = self.relu(self.W_g(g) + self.W_x(x))
        return x * self.psi(psi)


class TopoNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.inc = SEResidualBlock(cfg.input_channels, 64, cfg.se_reduction, cfg.dropout_rate)
        self.down1 = nn.MaxPool2d(2)
        self.down1_conv = SEResidualBlock(64, 128, cfg.se_reduction, cfg.dropout_rate)
        self.down2 = nn.MaxPool2d(2)
        self.down2_conv = SEResidualBlock(128, 256, cfg.se_reduction, cfg.dropout_rate)
        self.down3 = nn.MaxPool2d(2)
        self.down3_conv = SEResidualBlock(256, 512, cfg.se_reduction, cfg.dropout_rate)
        self.down4 = nn.MaxPool2d(2)
        self.down4_conv = SEResidualBlock(512, 1024, cfg.se_reduction, cfg.dropout_rate)

        self.up1 = nn.Sequential(nn.Conv2d(1024, 512*4, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.ag1 = AttentionGate(512, 512, cfg.ag_inter_channels)
        self.up1_conv = SEResidualBlock(1024, 512, cfg.se_reduction, cfg.dropout_rate)

        self.up2 = nn.Sequential(nn.Conv2d(512, 256*4, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.ag2 = AttentionGate(256, 256, cfg.ag_inter_channels//2)
        self.up2_conv = SEResidualBlock(512, 256, cfg.se_reduction, cfg.dropout_rate)

        self.up3 = nn.Sequential(nn.Conv2d(256, 128*4, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.ag3 = AttentionGate(128, 128, cfg.ag_inter_channels//4)
        self.up3_conv = SEResidualBlock(256, 128, cfg.se_reduction, cfg.dropout_rate)

        self.up4 = nn.Sequential(nn.Conv2d(128, 64*4, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.ag4 = AttentionGate(64, 64, cfg.ag_inter_channels//8)
        self.up4_conv = SEResidualBlock(128, 64, cfg.se_reduction, cfg.dropout_rate)

        self.outc = nn.Conv2d(64, cfg.theta_channels, 1)

        self.global_fc = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 128), nn.ReLU(inplace=True)
        )
        self.global_to_spatial = nn.Sequential(
            nn.Linear(128, (16*8)*(cfg.img_size_H//16)*(cfg.img_size_W//16)),
            nn.ReLU(inplace=True)
        )
        self.perf_conv = nn.Sequential(
            nn.Conv2d(16*8+1024, 16*4, 4, stride=2, padding=1),
            nn.BatchNorm2d(16*4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.perf_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16*4, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 2)
        )

    def forward(self, geom, cond_scalars):
        B, _, H, W = geom.shape
        wth = cond_scalars[:, 0].view(B, 1, 1, 1)
        Re  = cond_scalars[:, 1].view(B, 1, 1, 1)
        Nu  = cond_scalars[:, 2].view(B, 1, 1, 1)
        x = torch.cat([geom, wth.expand(B,1,H,W), Re.expand(B,1,H,W), Nu.expand(B,1,H,W)], dim=1)

        x1 = self.inc(x)
        x2 = self.down1_conv(self.down1(x1))
        x3 = self.down2_conv(self.down2(x2))
        x4 = self.down3_conv(self.down3(x3))
        x5 = self.down4_conv(self.down4(x4))

        g_spatial = self.global_to_spatial(self.global_fc(cond_scalars)).view(-1, 16*8, H//16, W//16)
        scalar_out = self.perf_fc(self.perf_conv(torch.cat([x5, g_spatial], dim=1)))

        d1 = self.up1_conv(torch.cat([self.up1(x5), self.ag1(self.up1(x5), x4)], dim=1))
        d2 = self.up2_conv(torch.cat([self.up2(d1), self.ag2(self.up2(d1), x3)], dim=1))
        d3 = self.up3_conv(torch.cat([self.up3(d2), self.ag3(self.up3(d2), x2)], dim=1))
        d4 = self.up4_conv(torch.cat([self.up4(d3), self.ag4(self.up4(d3), x1)], dim=1))

        theta = self.outc(d4)
        theta = torch.clamp(theta, 0.0, 1.0)
        return theta, scalar_out


class FlowDataset(Dataset):
    def __init__(self, npy_path, cfg, stats):
        self.data = np.load(npy_path).astype(np.float32)
        self.stats = stats
        self.n_geom_flat = cfg.n_geom_flat
        self.img_size_H = cfg.img_size_H
        self.img_size_W = cfg.img_size_W

    def __len__(self): 
        return len(self.data)

    def __getitem__(self, idx):
        s = self.data[idx]
        eps = 1e-8
        st = self.stats

        Re_norm = (s[1] - st["Re_min"]) / (st["Re_max"] - st["Re_min"] + eps)
        Nu_norm = (s[2] - st["Nu_min"]) / (st["Nu_max"] - st["Nu_min"] + eps)
        jth_norm = (s[3] - st["jth_min"]) / (st["jth_max"] - st["jth_min"] + eps)
        jf_norm = (s[4] - st["jf_min"]) / (st["jf_max"] - st["jf_min"] + eps)

        geom_norm = (s[5:5+self.n_geom_flat] - st["geom_min"]) / (st["geom_max"] - st["geom_min"] + eps)
        geom_norm = geom_norm.reshape(self.img_size_W, self.img_size_H, order='F').T[np.newaxis, :, :]
        theta = s[5+self.n_geom_flat:].reshape(self.img_size_W, self.img_size_H, order='F').T[np.newaxis, :, :]

        return (torch.tensor(geom_norm, dtype=torch.float32),
                torch.tensor([s[0], Re_norm, Nu_norm], dtype=torch.float32), 
                torch.tensor(theta, dtype=torch.float32), 
                torch.tensor([jth_norm, jf_norm], dtype=torch.float32))


def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed_all(args.seed)

    logging.basicConfig(level=logging.INFO, format='%(asctime)s  %(message)s')
    for directory in (args.output_dir, args.png_dir, args.checkpoint_dir):
        os.makedirs(directory, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(args.stats_path, 'r') as f: 
        stats = json.load(f)
    loss_dict = {
        "train_total": [], "train_ssim": [], "train_mse": [], "train_sobel": [], "train_scalar": [],
        "val_total": [], "val_ssim_value": [], "val_mse": [], "val_sobel": [], "val_scalar": []
    }
    cfg = Cfg(args)
    train_dataset = FlowDataset(args.train_npy, cfg, stats)
    val_dataset = FlowDataset(args.val_npy, cfg, stats)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                              num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, 
                            num_workers=args.workers, pin_memory=True, drop_last=False)
    logging.info(f"训练集: {len(train_loader.dataset)} 样本, 验证集: {len(val_loader.dataset)} 样本")

    model = TopoNet(cfg).to(device)
    if os.path.isfile(args.pretrained_ckpt):
        ckpt = torch.load(args.pretrained_ckpt, map_location=device)
        state_dict = ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt
        model.load_state_dict(state_dict, strict=False)
        logging.info("预训练权重已加载")

    if args.freeze_level > 0:
        if args.freeze_level >= 2:
            prefixes = ['inc', 'down1', 'down1_conv', 'down2', 'down2_conv', 
                        'down3', 'down3_conv', 'down4', 'down4_conv']
        else:
            prefixes = ['inc', 'down1', 'down1_conv', 'down2', 'down2_conv']

        if args.freeze_level >= 3:
            prefixes += ['global_fc', 'global_to_spatial', 'perf_conv', 'perf_fc']

        for name, param in model.named_parameters():
            if any(name.startswith(p) for p in prefixes): 
                param.requires_grad = False

        if args.freeze_bn:
            for name, m in model.named_modules():
                if isinstance(m, nn.BatchNorm2d): 
                    m.eval()
                    m.weight.requires_grad = False 
                    m.bias.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"冻结级别 {args.freeze_level}：可训练 {trainable/1e6:.2f}M / 总 {total_params/1e6:.2f}M")

    class SSIMLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.C1 = 0.01 ** 2
            self.C2 = 0.03 ** 2
            self.C3 = self.C2 / 2

            coords = torch.arange(11, dtype=torch.float32) - 5
            g1d = torch.exp(-coords**2 / 4.5)
            g1d = g1d / g1d.sum()
            g2d = g1d.unsqueeze(1) * g1d.unsqueeze(0)
            self.register_buffer('window_1ch', g2d.unsqueeze(0).unsqueeze(0).contiguous())

        def forward(self, pred, target):
            C = pred.size(1)
            win = self.window_1ch.expand(C, 1, 11, 11).contiguous()

            mu1 = F.conv2d(pred, win, padding=5, groups=C)
            mu2 = F.conv2d(target, win, padding=5, groups=C)

            s1 = F.conv2d(pred*pred, win, padding=5, groups=C) - mu1**2
            s2 = F.conv2d(target*target, win, padding=5, groups=C) - mu2**2
            s12 = F.conv2d(pred*target, win, padding=5, groups=C) - mu1*mu2

            L = (2*mu1*mu2 + self.C1) / (mu1**2 + mu2**2 + self.C1)
            sig1 = torch.sqrt(torch.clamp(s1, min=1e-10))
            sig2 = torch.sqrt(torch.clamp(s2, min=1e-10))

            C_contrast = (2*sig1*sig2 + self.C2) / (s1 + s2 + self.C2)
            S = (s12 + self.C3) / (sig1*sig2 + self.C3)

            ssim_map = L * C_contrast * S
            return 1.0 - ssim_map.mean()

    ssim_loss_fn = SSIMLoss().to(device)
    mse_loss_fn = nn.MSELoss()
    scalar_loss_fn = nn.MSELoss()

    sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)

    def calc_loss(theta_pred, theta_gt, scalar_pred, scalar_gt):
        l_ssim = ssim_loss_fn(theta_pred, theta_gt)
        l_mse = mse_loss_fn(theta_pred, theta_gt)

        pred_sobel_x = F.conv2d(theta_pred, sobel_x, padding=1)
        gt_sobel_x = F.conv2d(theta_gt, sobel_x, padding=1)
        pred_sobel_y = F.conv2d(theta_pred, sobel_y, padding=1)
        gt_sobel_y = F.conv2d(theta_gt, sobel_y, padding=1)
        l_sobel = F.mse_loss(pred_sobel_x, gt_sobel_x) + F.mse_loss(pred_sobel_y, gt_sobel_y)

        l_scalar = scalar_loss_fn(scalar_pred, scalar_gt)

        total = args.w_ssim*l_ssim + args.w_mse*l_mse + args.w_sobel*l_sobel + args.w_scalar*l_scalar
        return total, {
            'ssim': l_ssim.item(), 
            'mse': l_mse.item(), 
            'sobel': l_sobel.item(), 
            'scalar': l_scalar.item(), 
            'total': total.item()
        }

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    vis_geom, vis_cond, vis_gt, _ = next(iter(val_loader))
    vis_geom, vis_cond, vis_gt = vis_geom.to(device), vis_cond.to(device), vis_gt.to(device)
    train_vis_geom, train_vis_cond, train_vis_gt, _ = next(iter(train_loader))
    train_vis_geom, train_vis_cond, train_vis_gt = train_vis_geom.to(device), train_vis_cond.to(device), train_vis_gt.to(device)
    model.eval()
    init_ssim_vals = []
    with torch.no_grad():
        for geom, cond, theta_gt, scalar_gt in val_loader:
            geom, cond, theta_gt, scalar_gt = geom.to(device), cond.to(device), theta_gt.to(device), scalar_gt.to(device)
            theta_pred, scalar_pred = model(geom, cond)
            init_ssim_vals.append((1.0 - ssim_loss_fn(theta_pred, theta_gt)).item())
    init_ssim = np.mean(init_ssim_vals)
    logging.info(f"初始验证 SSIM（训练前）: {init_ssim:.5f}")

    for epoch in range(args.epochs):
        t0 = time.time()
        logging.info(f"\nEpoch {epoch+1}/{args.epochs}  LR: {args.lr:.2e}")

        model.eval()
        with torch.no_grad():
            val_fake_flows, _ = model(vis_geom, vis_cond)
            train_fake_flows, _ = model(train_vis_geom, train_vis_cond)

        fig, axes = plt.subplots(2, 2, figsize=(12, 6))
        for i in range(2):
            axes[0, i].imshow(train_vis_gt[i, 0].cpu().numpy(), cmap='viridis')
            axes[0, i].set_title('Real Flow (Train)')
            axes[0, i].axis('off')
            axes[1, i].imshow(train_fake_flows[i, 0].cpu().numpy(), cmap='viridis')
            axes[1, i].set_title('Generated Flow (Train)')
            axes[1, i].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(args.png_dir, f'epoch_{epoch+1}_train.png'), dpi=600)
        plt.close()
        fig, axes = plt.subplots(2, 2, figsize=(12, 6))
        for i in range(2):
            axes[0, i].imshow(vis_gt[i, 0].cpu().numpy(), cmap='viridis')
            axes[0, i].set_title('Real Flow (Val)')
            axes[0, i].axis('off')
            axes[1, i].imshow(val_fake_flows[i, 0].cpu().numpy(), cmap='viridis')
            axes[1, i].set_title('Generated Flow (Val)')
            axes[1, i].axis('off')
        plt.tight_layout()
        plt.savefig(os.path.join(args.png_dir, f'epoch_{epoch+1}_val.png'), dpi=600)
        plt.close()

        model.train()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d) and not m.weight.requires_grad: 
                m.eval()

        run = {'total': 0, 'ssim': 0, 'mse': 0, 'sobel': 0, 'scalar': 0}
        for geom, cond, theta_gt, scalar_gt in train_loader:
            geom, cond, theta_gt, scalar_gt = geom.to(device), cond.to(device), theta_gt.to(device), scalar_gt.to(device)

            optimizer.zero_grad(set_to_none=True)
            theta_pred, scalar_pred = model(geom, cond)
            loss, detail = calc_loss(theta_pred, theta_gt, scalar_pred, scalar_gt)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            for k in run: run[k] += detail[k]

        train_avg = {k: run[k]/len(train_loader) for k in run}
        logging.info(f"  训练 Loss: {train_avg['total']:.5f}  SSIM: {train_avg['ssim']:.5f}  MSE: {train_avg['mse']:.5f}  Sobel: {train_avg['sobel']:.5f}  Scalar: {train_avg['scalar']:.5f}")

        model.eval()
        run_val = {'total': 0, 'ssim': 0, 'mse': 0, 'sobel': 0, 'scalar': 0}
        ssim_vals = []

        with torch.no_grad():
            for geom, cond, theta_gt, scalar_gt in val_loader:
                geom, cond, theta_gt, scalar_gt = geom.to(device), cond.to(device), theta_gt.to(device), scalar_gt.to(device)
                theta_pred, scalar_pred = model(geom, cond)
                loss, detail = calc_loss(theta_pred, theta_gt, scalar_pred, scalar_gt)

                for k in run_val: run_val[k] += detail[k]
                ssim_vals.append((1.0 - ssim_loss_fn(theta_pred, theta_gt)).item())

        val_avg = {k: run_val[k]/len(val_loader) for k in run_val}
        val_ssim = np.mean(ssim_vals)
        logging.info(f"  验证 Loss: {val_avg['total']:.5f}  SSIM值: {val_ssim:.5f}  MSE: {val_avg['mse']:.5f}  耗时 {time.time()-t0:.1f}s")
        loss_dict["train_total"].append(train_avg['total'])
        loss_dict["train_ssim"].append(train_avg['ssim'])
        loss_dict["train_mse"].append(train_avg['mse'])
        loss_dict["train_sobel"].append(train_avg['sobel'])
        loss_dict["train_scalar"].append(train_avg['scalar'])

        loss_dict["val_total"].append(val_avg['total'])
        loss_dict["val_ssim_value"].append(val_ssim)
        loss_dict["val_mse"].append(val_avg['mse'])
        loss_dict["val_sobel"].append(val_avg['sobel'])
        loss_dict["val_scalar"].append(val_avg['scalar'])

        if (epoch + 1) % 5 == 0:
            epoch_path = os.path.join(args.checkpoint_dir, f'finetune_epoch_{epoch+1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
            }, epoch_path)

    csv_path = os.path.join(args.output_dir, 'training_loss.csv')
    num_epochs = len(loss_dict["train_total"])
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Epoch', 
            'Train_Total', 'Train_SSIM', 'Train_MSE', 'Train_Sobel', 'Train_Scalar',
            'Val_Total', 'Val_SSIM_Value', 'Val_MSE', 'Val_Sobel', 'Val_Scalar'
        ])
        for i in range(num_epochs):
            writer.writerow([
                i + 1,
                f"{loss_dict['train_total'][i]:.7f}",
                f"{loss_dict['train_ssim'][i]:.7f}",
                f"{loss_dict['train_mse'][i]:.7f}",
                f"{loss_dict['train_sobel'][i]:.7f}",
                f"{loss_dict['train_scalar'][i]:.7f}",
                f"{loss_dict['val_total'][i]:.7f}",
                f"{loss_dict['val_ssim_value'][i]:.7f}",
                f"{loss_dict['val_mse'][i]:.7f}",
                f"{loss_dict['val_sobel'][i]:.7f}",
                f"{loss_dict['val_scalar'][i]:.7f}"
            ])
    logging.info(f"训练日志已保存至: {csv_path}")
    logging.info(f"训练结束！最终验证 SSIM={val_ssim:.5f}")

if __name__ == '__main__':
    main()