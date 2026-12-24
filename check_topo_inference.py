from pathlib import Path
import os
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
WGAN_DATA = ROOT / "dataset_wgan" / "all_data.npy"
TEST_DATA = ROOT / "dataset_test" / "all_data.npy"
REGRESSION_DIR = ROOT / "outputs" / "regression"

class Config:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size_H = 192
    img_size_W = 256
    n_theta_flat = 1 * img_size_H * img_size_W
    input_channels = 3
    se_reduction = 16
    dropout_rate = 0.15
    train_npy_path = WGAN_DATA  
    model_path = REGRESSION_DIR / "regression_3ch_best.pth"
    test_npy_path = TEST_DATA  
    output_csv = REGRESSION_DIR / "predictions3.csv"    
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
    input_channels = 3  
    theta_channels = 1

    se_reduction = 16
    dropout_rate = 0.15
    ag_inter_channels = 64
    freeze_layers = ["inc", "down1", "down1_conv", "down2", "down2_conv", "down3", "down3_conv", "down4", "down4_conv"]
    unfreeze_epoch = 50 
    unfreeze_lr_scale = 0.1 
    vgg_layers = [0, 5, 10]

    w_adv = 1  
    w_mse = 100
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

class FlowDataset:
    def __init__(self, npy_path):
        print(f"→ 从训练数据加载归一化参数: {npy_path}")
        data = np.load(npy_path, mmap_mode='r')
        n_geom_flat = 1 * cfg.img_size_H * cfg.img_size_W

        all_wth = data[:, 0:1]
        all_theta_flat = data[:, 5 + n_geom_flat :]
        all_jth = data[:, 3:4]
        all_jf = data[:, 4:5]
        all_Re = data[:, 1:2]
        all_H = data[:, 2:3]
        geom_flat = data[:, 5 : 5 + n_geom_flat]
        self.geom_min, self.geom_max = float(geom_flat.min()), float(geom_flat.max())
        self.wth_min, self.wth_max = float(all_wth.min()), float(all_wth.max())
        self.theta_min, self.theta_max = float(all_theta_flat.min()), float(all_theta_flat.max())
        self.Re_min, self.Re_max = float(all_Re.min()), float(all_Re.max())
        self.H_min, self.H_max = float(all_H.min()), float(all_H.max())
        self.jth_min, self.jth_max = float(all_jth.min()), float(all_jth.max())
        self.jf_min, self.jf_max = float(all_jf.min()), float(all_jf.max())
        print(f"✓ 归一化参数加载完成 | wth: [{self.wth_min:.2f}, {self.wth_max:.2f}] | theta: [{self.theta_min:.4f}, {self.theta_max:.4f}]")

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

def predict_from_npy(model_path, test_npy_path, dataset, batch_size=16):
    print(f"→ 加载模型: {model_path}")
    model = LightSERegressionCNN().to(cfg.device)
    checkpoint = torch.load(model_path, map_location=cfg.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("模型加载成功")

    print(f"→ 读取测试数据: {test_npy_path}")
    test_data = np.load(test_npy_path).astype(np.float32)
    expected_cols = 1 + cfg.n_theta_flat


    n_flat = 49152
    gt_wth  = test_data[:, 0]
    gt_Re   = test_data[:, 1]
    gt_H   = test_data[:, 2]
    gt_jth  = test_data[:, 3]
    gt_jf   = test_data[:, 4] 
    geom_flat_raw = test_data[:, 5 : 5 + n_flat]
    theta_flat_raw = test_data[:, 5 + n_flat : 5 + 2*n_flat] 
    n_samples = len(test_data)
    print(f"加载 {n_samples} 个测试样本")

    all_preds = []
    print("→ 开始预测...")
    for i in tqdm(range(0, n_samples, batch_size), desc="预测进度"):
        idx = slice(i, i + batch_size)
        batch_wth   = gt_wth[i:idx.stop]
        batch_gt_Re = gt_Re[i:idx.stop]
        batch_gt_H = gt_H[i:idx.stop]
        batch_gt_jth = gt_jth[i:idx.stop]
        batch_gt_jf  = gt_jf[i:idx.stop]
        batch_theta = theta_flat_raw[i:idx.stop]
        batch_geom  = geom_flat_raw[i:idx.stop]
        geom_norm = (batch_geom - dataset.geom_min) / (dataset.geom_max - dataset.geom_min + 1e-8)
        theta_imgs = batch_theta.reshape(-1, cfg.img_size_W, cfg.img_size_H, order='F').transpose(0, 2, 1)
        theta_imgs = theta_imgs[:, np.newaxis, :, :]
        geom_imgs = geom_norm.reshape(-1, cfg.img_size_W, cfg.img_size_H, order='F').transpose(0, 2, 1)
        geom_imgs = geom_imgs[:, np.newaxis, :, :]
        wth_imgs = np.zeros((len(batch_wth), 1, cfg.img_size_H, cfg.img_size_W), dtype=np.float32)
        wth_imgs[:, 0, :, :] = batch_wth[:, np.newaxis, np.newaxis]
        inputs = np.concatenate([geom_imgs, wth_imgs, theta_imgs], axis=1)
        inputs_tensor = torch.tensor(inputs, dtype=torch.float32).to(cfg.device)
        with torch.no_grad():
            pred_perf,pred_cond= model(inputs_tensor)
            pred_perf = pred_perf.detach().cpu().numpy()
            pred_cond = pred_cond.detach().cpu().numpy()
        jth_pred = pred_perf[:, 0] * (dataset.jth_max - dataset.jth_min + 1e-8) + dataset.jth_min
        jf_pred  = pred_perf[:, 1] * (dataset.jf_max - dataset.jf_min + 1e-8) + dataset.jf_min
        Re_pred  = pred_cond[:, 0] * (dataset.Re_max - dataset.Re_min + 1e-8) + dataset.Re_min
        H_pred  = pred_cond[:, 1] * (dataset.H_max - dataset.H_min + 1e-8) + dataset.H_min
        batch_results = np.column_stack([
            batch_wth,      
            batch_gt_Re,    
            batch_gt_H,     
            batch_gt_jth,   
            batch_gt_jf,    
            Re_pred,       
            H_pred,        
            jth_pred,      
            jf_pred,      
        ])
        all_preds.append(batch_results)
    predictions = np.vstack(all_preds)
    return pd.DataFrame(predictions, columns=[
        'wth', 'Re_true', 'H_true', 'jth_true', 'jf_true',
        'Re_pred', 'H_pred', 'jth_pred', 'jf_pred'
    ])

if __name__ == "__main__":
    for path, name in [(cfg.train_npy_path, "训练数据"), (cfg.model_path, "模型"), (cfg.test_npy_path, "测试数据")]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name}文件不存在: {path}")

    dataset = FlowDataset(cfg.train_npy_path)

    result_df = predict_from_npy(
        model_path=cfg.model_path,
        test_npy_path=cfg.test_npy_path,
        dataset=dataset,
        batch_size=16 
    )

    result_df.to_csv(cfg.output_csv, index=False, float_format='%.6f')
    print(f"\n预测完成！结果已保存至:\n   {cfg.output_csv}")
    print(f"预测样本数: {len(result_df)} | 列: {list(result_df.columns)}")
    print(result_df.head().to_string(index=False))