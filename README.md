# Liquid Cold Plate Channel Design with Deep Learning

This repository contains Python code and datasets for designing liquid cooling plate channels. The models learn from channel layouts obtained through topology optimization. The datasets cover three inlet and outlet configurations and three thermal objective weights (0.4, 0.5, and 0.6).

## Models

- A conditional Wasserstein GAN with gradient penalty (WGAN-GP) generates candidate channel layouts.
- A regression network estimates operating conditions and objective values from channel layouts. Use `check_topo.py` for training and `check_topo_inference.py` for prediction.
- A multitask U-Net predicts channel layouts and both thermal and flow objectives. Transfer learning adapts the pretrained model to a smaller numerical dataset.

### Scripts

- `wgan_topo.py`: Trains the conditional WGAN-GP layout generator.
- `wgan_topo_inference.py`: Generates channel layouts using the trained WGAN-GP.
- `check_topo.py`: Trains the regression network.
- `check_topo_inference.py`: Runs inference with the trained regression model.
- `cnn.py`: Pretrains the multitask U-Net.
- `cnn_inference.py`: Runs inference with the pretrained U-Net and saves results.
- `cnn_transfer.py`: Fine-tunes the U-Net on the transfer dataset.

## Extract the datasets

1. If you downloaded the repository as a ZIP file, extract it first. Find the folder containing this README and the seven Python scripts. This is the project root.
2. Open each of the four dataset folders listed below. Keep the `.zip` file and all of its numbered volumes (`.z01`, `.z02`, etc.) together.
3. In each folder, right-click the `.zip` file and choose **WinRAR → Extract Here**. WinRAR reads the numbered volumes automatically and places one `.npy` file next to the archive.

| Dataset folder | Archive to open | Numbered volumes | Use |
| --- | --- | --- | --- |
| `dataset_wgan` | `dataset_wgan.zip` | `.z01` and `.z02` | WGAN-GP and regression training |
| `dataset_arrange_cnn` | `dataset_arrange_cnn.zip` | `.z01` through `.z11` | U-Net pretraining |
| `dataset_tranfer` | `dataset_tranfer.zip` | `.z01` | U-Net fine-tuning |
| `dataset_test` | `dataset_test.zip` | None | Evaluation |

