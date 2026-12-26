# Thermal Infrared Image Super-Resolution and Colorization

A two-stage deep learning pipeline that upscales 200 m Landsat-9 thermal images to 100 m, then predicts an RGB image from them, to make thermal data easier to interpret.

Interdisciplinary Project (DATA802), B.Tech (Hons.) CSE (Data Science), Vidyashilp University, 2026.
Based on Problem Statement 10 of the ISRO Bharatiya Antariksh Hackathon 2026.

**Author:** Raju (2023UG000147)  
**Guide:** Saroj Snehal Shivagunde, Assistant Professor

> **Project status: research prototype.** The pipeline runs end to end, but output quality is not yet usable. See [Results](#results) and [Known issues](#known-issues).

## Project workflow

```mermaid
flowchart LR
  A["1. Data ingestion<br/>Landsat-9 bands 10, 4, 3, 2<br/>200 m and 100 m grids"] --> B["2. Dataset and split<br/>5 scenes, 180 patches<br/>split by scene"]
  B --> C["3. Training<br/>LISN-SR, then cGAN<br/>50 epochs each"]
  C --> D["4. Evaluation<br/>PSNR, SSIM, LPIPS,<br/>color rules, mIoU"]
  D --> E["5. Deployment<br/>tiled inference, GeoTIFF,<br/>Flask dashboard"]
```

## Pipeline

```mermaid
flowchart TD
  I["200 m thermal, Band 10"] --> S1
  subgraph A["Stage A: LISN-SR"]
    S1["Feature extraction, 48 channels"] --> S2["6 information split blocks"] --> S3["PixelShuffle 2x"]
  end
  S3 --> T["100 m thermal GeoTIFF"]
  T --> G
  subgraph B["Stage B: cGAN"]
    G["Attention U-Net generator with SE blocks"] --> R["100 m RGB GeoTIFF"]
    G --> H["3-class land-cover head"]
    R -. training only .-> P["70x70 PatchGAN discriminator"]
  end
```

| | Stage A | Stage B |
|---|---|---|
| Model | Lightweight Information Split Network, 48 channels, 6 blocks | U-Net with Squeeze-and-Excitation blocks, 70x70 PatchGAN, 3-class auxiliary head |
| Parameters | 164,881 | 7,790,022 (generator), 2,770,049 (discriminator) |
| Loss | L1 + Sobel edge + SSIM | L1, LSGAN, LPIPS, semantic with color rules, edge consistency |
| Training | 50 epochs, AdamW, cosine annealing | 50 epochs, Adam |

Full scenes are processed in 256x256 tiles with 32 px overlap and Hann-window blending. The colorized GeoTIFF band order is Blue, Green, Red.

## Web dashboard

![Flask web dashboard](assets/gui_dashboard.png)

Dashboard view of scene 031038, which is part of the training set, so it does not show performance on unseen data.

## Dataset

Five Landsat-9 Collection 2 Level-2 scenes (bands 10, 4, 3, 2), split by scene to limit spatial leakage.

| Split | Scenes (path/row) | Patches |
|---|---|---|
| Train | 031034, 031036, 031038 | 108 |
| Validation | 031041 | 36 |
| Test | 047031 | 36 |

Raw scenes are not included. Download them from [USGS EarthExplorer](https://earthexplorer.usgs.gov/) and arrange them as:

```
input/<product_id>/<product_id>_B10.TIF   (also _B4, _B3, _B2)
```

## Results

Held-out test scene (047031).

| Stage A: super-resolution | LISN-SR | Bicubic |
|---|---|---|
| PSNR (dB) | 28.83 | 58.94 |
| SSIM | 0.852 | 0.999 |

| Stage B: colorization | Value |
|---|---|
| PSNR (dB) | 6.16 |
| SSIM | 0.109 |
| LPIPS (lower is better) | 0.744 |

| Land-cover mIoU (pseudo-labels) | Value |
|---|---|
| Grayscale thermal | 6.56% |
| Colorized RGB | 30.38% |

![Pipeline results on a test patch](assets/pipeline_results.png)

## Known issues

- **Super-resolution does not beat bicubic interpolation** on PSNR or SSIM. The sample output is also much darker than the ground truth, which suggests a normalization or scaling error.
- **Colorization fails on the test scene.** The sample output is a nearly uniform grey-blue image.
- **The mIoU gain and color-rule scores are not reliable evidence of quality** while the output is nearly uniform.
- **The evaluation needs rechecking.** Stage A baseline figures differ between the training log, notebook tables and test summary.
- **The report and slides in `docs/` contain figures that differ from the notebooks.** This README follows the notebooks and the test-set values.

## Repository structure

```
configs/     settings
data/        dataset loading code
losses/      loss functions
models/      LISN-SR, generator, discriminator
notebooks/   five phases: data, Stage A, Stage B, inference and evaluation, GUI
scripts/     helper scripts
templates/   web dashboard page
utils/       geospatial and tiling utilities
docs/        report and presentation
train_sr.py, train_color.py, evaluate.py, infer.py, app.py
```

## Getting started

Developed on Windows with Python 3.12, PyTorch 2.6 (CUDA 12.4) and an NVIDIA RTX 2050 (4 GB).

```bash
git clone https://github.com/<your-username>/thermal-ir-sr-colorization.git
cd thermal-ir-sr-colorization
pip install -r requirements.txt
```

Run the notebooks in order (Phase 1 to 5), or use the scripts: `train_sr.py`, `train_color.py`, `evaluate.py`, `infer.py`.

Start the web dashboard, then open http://localhost:5000:

```bash
python app.py
```

## Future work

- Fix Stage A scaling and compare against bicubic with one shared evaluation script
- Diagnose the colorizer collapse (input normalization, loss balance, checkpoint choice)
- Train on many more scenes and patches
- Evaluate land cover against independent labels
