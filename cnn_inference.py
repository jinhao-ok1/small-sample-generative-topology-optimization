from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import os
import csv
import argparse
import json
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from torch.utils.data import Dataset, DataLoader

ROOT = Path(__file__).resolve().parent
TEST_DATA = ROOT / "dataset_test" / "all_data.npy"
PRETRAIN_DIR = ROOT / "outputs" / "pretrain"
STATS = PRETRAIN_DIR / "stats.json"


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

        self.up1 = nn.Sequential(nn.Conv2d(1024, 512 * 4, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.ag1 = AttentionGate(512, 512, cfg.ag_inter_channels)
        self.up1_conv = SEResidualBlock(1024, 512, cfg.se_reduction, cfg.dropout_rate)

        self.up2 = nn.Sequential(nn.Conv2d(512, 256 * 4, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.ag2 = AttentionGate(256, 256, cfg.ag_inter_channels // 2)
        self.up2_conv = SEResidualBlock(512, 256, cfg.se_reduction, cfg.dropout_rate)

        self.up3 = nn.Sequential(nn.Conv2d(256, 128 * 4, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.ag3 = AttentionGate(128, 128, cfg.ag_inter_channels // 4)
        self.up3_conv = SEResidualBlock(256, 128, cfg.se_reduction, cfg.dropout_rate)

        self.up4 = nn.Sequential(nn.Conv2d(128, 64 * 4, 3, padding=1, bias=False), nn.PixelShuffle(2))
        self.ag4 = AttentionGate(64, 64, cfg.ag_inter_channels // 8)
        self.up4_conv = SEResidualBlock(128, 64, cfg.se_reduction, cfg.dropout_rate)

        self.outc = nn.Conv2d(64, cfg.theta_channels, 1)

        self.global_fc = nn.Sequential(
            nn.Linear(3, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 128), nn.ReLU(inplace=True)
        )
        self.global_to_spatial = nn.Sequential(
            nn.Linear(128, (16 * 8) * (cfg.img_size_H // 16) * (cfg.img_size_W // 16)),
            nn.ReLU(inplace=True)
        )
        self.perf_conv = nn.Sequential(
            nn.Conv2d(16 * 8 + 1024, 16 * 4, 4, stride=2, padding=1),
            nn.BatchNorm2d(16 * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.perf_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 4, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 2)
        )

    def forward(self, geom, cond_scalars):
        B, _, H, W = geom.shape
        wth = cond_scalars[:, 0].view(B, 1, 1, 1)
        Re = cond_scalars[:, 1].view(B, 1, 1, 1)
        Nu = cond_scalars[:, 2].view(B, 1, 1, 1)
        x = torch.cat([geom, wth.expand(B, 1, H, W), Re.expand(B, 1, H, W), Nu.expand(B, 1, H, W)], dim=1)

        x1 = self.inc(x)
        x2 = self.down1_conv(self.down1(x1))
        x3 = self.down2_conv(self.down2(x2))
        x4 = self.down3_conv(self.down3(x3))
        x5 = self.down4_conv(self.down4(x4))

        g_spatial = self.global_to_spatial(self.global_fc(cond_scalars)).view(-1, 16 * 8, H // 16, W // 16)
        scalar_out = self.perf_fc(self.perf_conv(torch.cat([x5, g_spatial], dim=1)))

        d1 = self.up1_conv(torch.cat([self.up1(x5), self.ag1(self.up1(x5), x4)], dim=1))
        d2 = self.up2_conv(torch.cat([self.up2(d1), self.ag2(self.up2(d1), x3)], dim=1))
        d3 = self.up3_conv(torch.cat([self.up3(d2), self.ag3(self.up3(d2), x2)], dim=1))
        d4 = self.up4_conv(torch.cat([self.up4(d3), self.ag4(self.up4(d3), x1)], dim=1))

        theta = self.outc(d4)
        theta = torch.clamp(theta, 0.0, 1.0)
        return theta, scalar_out


class Config:
    input_channels = 4
    se_reduction = 16
    dropout_rate = 0.15
    ag_inter_channels = 64
    theta_channels = 1
    img_size_H = 80
    img_size_W = 160

    @property
    def n_geom_flat(self):
        return self.img_size_H * self.img_size_W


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

        geom_norm = (s[5:5 + self.n_geom_flat] - st["geom_min"]) / (st["geom_max"] - st["geom_min"] + eps)
        geom_norm = geom_norm.reshape(self.img_size_W, self.img_size_H, order='F').T[np.newaxis, :, :]
        theta = s[5 + self.n_geom_flat:].reshape(self.img_size_W, self.img_size_H, order='F').T[np.newaxis, :, :]

        return (torch.tensor(geom_norm, dtype=torch.float32),
                torch.tensor([s[0], Re_norm, Nu_norm], dtype=torch.float32),
                torch.tensor(theta, dtype=torch.float32),
                torch.tensor([jth_norm, jf_norm], dtype=torch.float32))


def load_stats(stats_path):
    if stats_path.endswith('.json'):
        with open(stats_path, 'r') as f:
            stats = json.load(f)
    elif stats_path.endswith('.pkl') or stats_path.endswith('.pickle'):
        with open(stats_path, 'rb') as f:
            stats = pickle.load(f)
    elif stats_path.endswith('.npy'):
        stats = np.load(stats_path, allow_pickle=True).item()
    else:
        raise ValueError(f"不支持的统计量文件格式: {stats_path}")

    for key, val in stats.items():
        if isinstance(val, (np.floating, np.integer)):
            stats[key] = float(val)
    return stats


def denormalize_scalar(value_norm, key_prefix, stats, eps=1e-8):
    vmin = stats[f"{key_prefix}_min"]
    vmax = stats[f"{key_prefix}_max"]
    return value_norm * (vmax - vmin + eps) + vmin


def main():
    parser = argparse.ArgumentParser(description='TopoNet 推理脚本')
    parser.add_argument('--val_npy', type=str,
                        default=str(TEST_DATA),
                        help='测试数据 .npy 路径')
    parser.add_argument('--model_path', type=str,default=str(PRETRAIN_DIR / "cwgan_epoch_300.pth"),
                        help='训练好的模型权重路径 (.pth)')
    parser.add_argument('--stats_path', type=str, default=str(STATS),
                        help='归一化统计量文件路径 (.json/.pkl/.npy)')
    parser.add_argument('--output_dir', type=str, default=str(PRETRAIN_DIR / "inference"),
                        help='输出目录')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='推理批大小')
    parser.add_argument('--device', type=str, default=None,
                        help='推理设备 (cuda/cpu, 不指定则自动检测)')
    parser.add_argument('--img_size_H', type=int, default=192, help='图像高度')
    parser.add_argument('--img_size_W', type=int, default=256, help='图像宽度')
    parser.add_argument('--se_reduction', type=int, default=16)
    parser.add_argument('--dropout_rate', type=float, default=0.15)
    parser.add_argument('--ag_inter_channels', type=int, default=64)
    parser.add_argument('--theta_channels', type=int, default=1)
    parser.add_argument('--save_overlay', action='store_true',
                        help='是否同时保存输入几何与theta的叠加图')
    parser.add_argument('--dpi', type=int, default=300, help='图片DPI')
    args = parser.parse_args()

    if args.device is None:
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] 使用设备: {args.device}")

    cfg = Config()
    cfg.img_size_H = args.img_size_H
    cfg.img_size_W = args.img_size_W
    cfg.se_reduction = args.se_reduction
    cfg.dropout_rate = args.dropout_rate
    cfg.ag_inter_channels = args.ag_inter_channels
    cfg.theta_channels = args.theta_channels
    print(f"[INFO] 图像尺寸: {cfg.img_size_H}x{cfg.img_size_W}, "
          f"n_geom_flat={cfg.n_geom_flat}, input_channels={cfg.input_channels}")

    os.makedirs(args.output_dir, exist_ok=True)
    compare_dir = os.path.join(args.output_dir, 'comparison')
    pred_dir = os.path.join(args.output_dir, 'predicted_theta')
    gt_dir = os.path.join(args.output_dir, 'gt_theta')
    err_dir = os.path.join(args.output_dir, 'error_map')
    csv_dir = os.path.join(args.output_dir, 'pred_theta_csv')
    for d in [compare_dir, pred_dir, gt_dir, err_dir, csv_dir]:
        os.makedirs(d, exist_ok=True)

    stats = load_stats(args.stats_path)
    print(f"[INFO] 统计量加载完成，keys: {list(stats.keys())}")

    model = TopoNet(cfg)
    checkpoint = torch.load(args.model_path, map_location=args.device, weights_only=False)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch_info = checkpoint.get('epoch', 'N/A')
        loss_info = checkpoint.get('val_loss', 'N/A')
        print(f"[INFO] 加载模型 checkpoint: epoch={epoch_info}, val_loss={loss_info}")
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(args.device)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] 模型参数量: {total_params:,}")

    dataset = FlowDataset(args.val_npy, cfg, stats)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"[INFO] 测试集样本数: {len(dataset)}")

    all_results = []
    total_samples = 0

    with torch.no_grad():
        for batch_idx, (geom, cond_scalars, theta_gt, scalar_gt) in enumerate(dataloader):
            geom = geom.to(args.device)
            cond_scalars = cond_scalars.to(args.device)

            theta_pred, scalar_pred = model(geom, cond_scalars)

            theta_pred_np = theta_pred.cpu().numpy()
            scalar_pred_np = scalar_pred.cpu().numpy()
            theta_gt_np = theta_gt.numpy()
            scalar_gt_np = scalar_gt.numpy()
            geom_np = geom.cpu().numpy()

            for i in range(geom.size(0)):
                global_idx = batch_idx * args.batch_size + i
                total_samples += 1

                gt_slice = theta_gt_np[i, 0]
                pred_slice = theta_pred_np[i, 0]
                geom_slice = geom_np[i, 0]
                error_map = np.abs(gt_slice - pred_slice)
                squared_error_map = (gt_slice - pred_slice) ** 2 
                eps = 1e-8
                Re_real  = denormalize_scalar(cond_scalars[i, 1].item(), 'Re', stats, eps)
                Nu_real  = denormalize_scalar(cond_scalars[i, 2].item(), 'Nu', stats, eps)
                jth_gt_real    = denormalize_scalar(scalar_gt_np[i, 0],   'jth', stats, eps)
                jf_gt_real     = denormalize_scalar(scalar_gt_np[i, 1],   'jf',  stats, eps)
                jth_pred_real  = denormalize_scalar(scalar_pred_np[i, 0],  'jth', stats, eps)
                jf_pred_real   = denormalize_scalar(scalar_pred_np[i, 1],  'jf',  stats, eps)
                all_results.append({
                    'sample_idx':    global_idx,
                    'wth':           float(cond_scalars[i, 0].cpu().numpy()), 
                    'Re':            float(Re_real),
                    'Nu':            float(Nu_real),
                    'jth_gt':        float(jth_gt_real),
                    'jf_gt':         float(jf_gt_real),
                    'jth_pred':      float(jth_pred_real),
                    'jf_pred':       float(jf_pred_real),
                    'jth_abs_err':   float(abs(jth_gt_real - jth_pred_real)),
                    'jf_abs_err':    float(abs(jf_gt_real - jf_pred_real)),
                    'jth_rel_err':   float(abs(jth_gt_real - jth_pred_real) / (abs(jth_gt_real) + eps)),
                    'jf_rel_err':    float(abs(jf_gt_real - jf_pred_real) / (abs(jf_gt_real) + eps)),
                    'theta_mae':     float(error_map.mean()),
                    'theta_mse':     float(squared_error_map.mean()),
                    'theta_max_err': float(error_map.max()),
                })

                wth_val = cond_scalars[i, 0].item()
                Re_val = denormalize_scalar(cond_scalars[i, 1].item(), 'Re', stats, eps)
                Nu_val = denormalize_scalar(cond_scalars[i, 2].item(), 'Nu', stats, eps)
                jth_val = denormalize_scalar(scalar_pred_np[i, 0], 'jth', stats, eps)
                jf_val = denormalize_scalar(scalar_pred_np[i, 1], 'jf', stats, eps)
                csv_filename = (f"target_data_wth{wth_val:.4g}_Re{Re_val:.4g}_H{Nu_val:.4g}"
                                f"_jth_val{jth_val:.2E}_jf_val{jf_val:.2E}.csv")
                csv_filepath = os.path.join(csv_dir, csv_filename)
                pred_flatten = pred_slice.T.flatten(order='F')
                np.savetxt(csv_filepath, pred_flatten, delimiter=',', fmt='%.8f')

                fig, axes = plt.subplots(2, 2, figsize=(14, 10))

                im0 = axes[0, 0].imshow(geom_slice, cmap='gray', vmin=0, vmax=1)
                axes[0, 0].set_title(f'Input Geometry (wth={cond_scalars[i,0].item():.3f})')
                plt.colorbar(im0, ax=axes[0, 0])

                im1 = axes[0, 1].imshow(gt_slice, cmap='jet', vmin=0, vmax=1)
                axes[0, 1].set_title('Ground Truth θ')
                plt.colorbar(im1, ax=axes[0, 1])

                im2 = axes[1, 0].imshow(pred_slice, cmap='jet', vmin=0, vmax=1)
                axes[1, 0].set_title('Predicted θ')
                plt.colorbar(im2, ax=axes[1, 0])

                im3 = axes[1, 1].imshow(error_map, cmap='hot')
                axes[1, 1].set_title(f'Abs Error (MAE={error_map.mean():.6f}, MSE={squared_error_map.mean():.6f})')
                plt.colorbar(im3, ax=axes[1, 1])

                jth_p = denormalize_scalar(scalar_pred_np[i, 0], 'jth', stats)
                jf_p = denormalize_scalar(scalar_pred_np[i, 1], 'jf', stats)
                jth_g = denormalize_scalar(scalar_gt_np[i, 0], 'jth', stats)
                jf_g = denormalize_scalar(scalar_gt_np[i, 1], 'jf', stats)
                plt.suptitle(
                    f'Sample {global_idx}  |  '
                    f'jth: GT={jth_g:.4f} Pred={jth_p:.4f}  |  '
                    f'jf: GT={jf_g:.4f} Pred={jf_p:.4f}',
                    fontsize=12)

                plt.tight_layout()
                plt.savefig(os.path.join(compare_dir, f'sample_{global_idx:04d}.png'),
                            dpi=args.dpi, bbox_inches='tight')
                plt.close()

                fig_pred, ax_pred = plt.subplots(1, 1, figsize=(8, 5))
                im_pred = ax_pred.imshow(pred_slice, cmap='viridis', vmin=0, vmax=1)
                ax_pred.set_title(f'Predicted θ (Sample {global_idx})')
                ax_pred.axis('off')
                plt.colorbar(im_pred, ax=ax_pred, label='θ')
                plt.savefig(os.path.join(pred_dir, f'pred_theta_{global_idx:04d}.png'),
                            dpi=args.dpi, bbox_inches='tight')
                plt.close()

                fig_gt, ax_gt = plt.subplots(1, 1, figsize=(8, 5))
                im_gt = ax_gt.imshow(gt_slice, cmap='viridis', vmin=0, vmax=1)
                ax_gt.set_title(f'Ground Truth θ (Sample {global_idx})')
                ax_gt.axis('off')
                plt.colorbar(im_gt, ax=ax_gt, label='θ')
                plt.savefig(os.path.join(gt_dir, f'gt_theta_{global_idx:04d}.png'),
                            dpi=args.dpi, bbox_inches='tight')
                plt.close()

                if total_samples % 50 == 0 or total_samples == len(dataset):
                    print(f"  [进度] {total_samples}/{len(dataset)} 已推理完成")

    csv_path = os.path.join(args.output_dir, 'scalar_predictions.csv')
    if all_results:
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=all_results[0].keys())
            writer.writeheader()
            writer.writerows(all_results)
        print(f"[INFO] CSV已保存: {csv_path}")

    if all_results:
        arr = np.array([[r['jth_abs_err'], r['jf_abs_err'],
                         r['jth_rel_err'], r['jf_rel_err'],
                         r['theta_mae'],r['theta_mse'], r['theta_max_err']] for r in all_results])

        print("\n" + "=" * 65)
        print("                      推理结果汇总")
        print("=" * 65)
        print(f"  总样本数:         {total_samples}")
        print("-" * 65)
        print(f"  jth 平均绝对误差:  {arr[:, 0].mean():.6f}")
        print(f"  jf  平均绝对误差:  {arr[:, 1].mean():.6f}")
        print(f"  jth 平均相对误差:  {arr[:, 2].mean():.6f}")
        print(f"  jf  平均相对误差:  {arr[:, 3].mean():.6f}")
        print(f"  theta 平均MAE:     {arr[:, 4].mean():.6f}")
        print(f"  theta 平均MSE:     {arr[:, 5].mean():.6f}")
        print(f"  theta 平均最大误差:{arr[:, 5].mean():.6f}")
        print("-" * 65)
        print(f"  jth 中位绝对误差:  {np.median(arr[:, 0]):.6f}")
        print(f"  jf  中位绝对误差:  {np.median(arr[:, 1]):.6f}")
        print(f"  theta 中位MAE:     {np.median(arr[:, 4]):.6f}")
        print(f"  theta 中位MSE:     {np.median(arr[:, 5]):.6f}")
        print("=" * 65)

        summary_path = os.path.join(args.output_dir, 'summary.txt')
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("TopoNet 推理结果汇总\n")
            f.write("=" * 50 + "\n")
            f.write(f"总样本数: {total_samples}\n")
            f.write(f"jth 平均绝对误差: {arr[:, 0].mean():.6f}\n")
            f.write(f"jf  平均绝对误差: {arr[:, 1].mean():.6f}\n")
            f.write(f"jth 平均相对误差: {arr[:, 2].mean():.6f}\n")
            f.write(f"jf  平均相对误差: {arr[:, 3].mean():.6f}\n")
            f.write(f"theta 平均MAE:    {arr[:, 4].mean():.6f}\n")
            f.write(f"theta 平均MSE:    {arr[:, 5].mean():.6f}\n")
            f.write(f"theta 平均最大误差:{arr[:, 5].mean():.6f}\n")
            f.write(f"theta 中位MAE:    {np.median(arr[:, 4]):.6f}\n")
            f.write(f"theta 中位MSE:    {np.median(arr[:, 5]):.6f}\n")
        print(f"[INFO] 汇总文件已保存: {summary_path}")

    print(f"\n[INFO] 所有结果保存在: {args.output_dir}")
    print(f"       ├── comparison/    对比图(GT vs Pred vs Error)")
    print(f"       ├── predicted_theta/ 预测θ灰度PNG")
    print(f"       ├── gt_theta/      真实θ灰度PNG")
    print(f"       ├── error_map/     误差热力图PNG")
    print(f"       ├── scalar_predictions.csv  标量预测结果")
    print(f"       └── summary.txt    汇总统计")


if __name__ == '__main__':
    main()