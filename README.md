# Brain Tumor MRI Denoising & Artifact Restoration

A complete classical image-processing pipeline for **2D Brain Tumor MRI** datasets, covering:
1. **Multi-algorithm denoising benchmarking** (`denoise_dataset.py`)
2. **Noise-specific MRI denoising** (`mri_noise_specific_denoising.py`) for Gaussian, Multiplicative Speckle, and Salt-and-Pepper (Impulse) noise
3. **Artifact-specific deblurring & motion restoration** (`mri_deblur_restoration.py`) for Gaussian blur, Bilateral/Median blur, and Patient Motion Artifacts (PMA)

---

## 1. Repository & Workspace Structure

```text
brain_tumor/
├── BT-MRI Dataset/BT-MRI Dataset/             # Clean baseline MRI dataset (7,023 images)
│   ├── Training/                              # 5,712 images across 4 classes
│   └── Testing/                               # 1,311 images across 4 classes
├── Challenging Datasets/Challenging Datasets/ # Corrupted MRI datasets (3,913 images)
│   ├── Noisy Dataset/                         # 1,677 images (Gaussian, Impulse, Speckle)
│   ├── Blurred Dataset/                       # 1,677 images (Bilateral, Gaussian, Median)
│   └── Patient Motion Artifact Dataset/       # 559 images (PMA motion artifacts)
├── denoise_dataset.py                         # Pipeline v1: 5-algorithm benchmark
├── mri_noise_specific_denoising.py            # Pipeline v2: Noise-specific denoising
├── mri_deblur_restoration.py                  # Pipeline v2: Blur & motion restoration
├── denoising_results/noisy_test/              # Pipeline v1 outputs (20 images × 5 methods)
├── denoising_results_v2/                      # Pipeline v2 outputs on Noisy Dataset (1,677 images)
├── blurred_results_v2/                        # Restoration outputs on Blurred Dataset (1,677 images)
├── motion_results_v2/                         # Restoration outputs on Motion Dataset (559 images)
└── README.md
```

---

## 2. Dataset Details

The workspace contains **10,936 total images** across **4 brain tumor classes** (`Glioma`, `Meningioma`, `No-tumor`, `Pituitary`).

### 2.1 `BT-MRI Dataset` (7,023 images)

| Split | Glioma | Meningioma | No-tumor | Pituitary | Total |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Training** | 1,321 | 1,339 | 1,595 | 1,457 | **5,712** |
| **Testing** | 300 | 306 | 405 | 300 | **1,311** |
| **Total** | **1,621** | **1,645** | **2,000** | **1,757** | **7,023** |

### 2.2 `Challenging Datasets` (3,913 images)

All challenging dataset images inspected are `224 × 224` resolution (stored as JPEG).

| Dataset | Glioma | Meningioma | No-tumor | Pituitary | Total | Corruption Breakdown |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Noisy Dataset** | 342 | 399 | 537 | 399 | **1,677** | 559 `gaussian_*`, 559 `salt_pepper` / `impulse`, 559 `speckle_*` |
| **Blurred Dataset** | 342 | 399 | 537 | 399 | **1,677** | 559 `bilateral_*`, 559 `gaussian_*`, 559 `median_*` |
| **Patient Motion Artifact Dataset** | 114 | 133 | 179 | 133 | **559** | 559 `PMA *` (motion ghosting / ringing) |
| **Total** | **798** | **931** | **1,253** | **931** | **3,913** | — |

---

## 3. Shared Preprocessing & Noise Estimation

### 3.1 Image Normalization
8-bit pixel values $I_{\text{8-bit}}(x,y) \in \{0, \dots, 255\}$ are normalized to $[0, 1]$ `float32` for processing and clamped/rounded back to 8-bit PNG on save:

$$I(x,y) = \frac{I_{\text{8-bit}}(x,y)}{255.0}, \qquad I_{\text{out}}(x,y) = \text{round}\big(\text{clip}(\hat{I}(x,y), 0, 1) \times 255\big)$$

### 3.2 Wavelet MAD Noise Estimation (`estimate_sigma`)
Both denoising pipelines estimate additive noise scale $\hat{\sigma}$ via `skimage.restoration.estimate_sigma`, which applies the **Donoho–Johnstone Median Absolute Deviation (MAD)** estimator to the finest diagonal wavelet detail subband ($HH_1$):

$$\hat{\sigma} = \frac{\text{median}(|d_{HH_1}|)}{0.6745}$$

In `mri_noise_specific_denoising.py`, this is scaled (default `sigma_scale = 0.9`) and clipped to $[0.003, 0.25]$.

---

## 4. Pipelines & Algorithms Used

### 4.1 Pipeline v1 — Multi-Algorithm Benchmark (`denoise_dataset.py`)
Applies **5 classical denoisers** uniformly to every image (preserving grayscale or RGB channels) and logs input-vs-output statistics:

| Algorithm | Key Parameters | Mathematical Formulation |
| :--- | :--- | :--- |
| **Gaussian Filter** | `sigma = 0.7` | $\hat{I}(p) = \sum_{q \in \Omega} \frac{1}{2\pi\sigma^2} \exp\!\left(-\frac{\|p-q\|^2}{2\sigma^2}\right) I(q)$ |
| **Median Filter** | `size = 3` ($3\times 3$) | $\hat{I}(p) = \text{median}\{I(q) : q \in \mathcal{N}_{3\times 3}(p)\}$ |
| **Bilateral Filter** | `sigma_spatial = 3`, `sigma_color = max(1.5*sigma, 0.02)` | $\hat{I}(p) = \frac{1}{W_p}\sum_{q \in \Omega} I(q)\exp\!\left(-\frac{\|p-q\|^2}{2\sigma_s^2}\right)\exp\!\left(-\frac{|I(p)-I(q)|^2}{2\sigma_r^2}\right)$ |
| **Non-Local Means (NLM)** | `h = max(0.8*sigma, 0.005)`, `patch_size = 5`, `patch_distance = 6` | $\hat{I}(p) = \frac{1}{C(p)}\sum_{q \in \mathcal{S}_p} w(p,q)I(q)$, where $w(p,q)$ measures $5\times 5$ patch similarity |
| **Wavelet (BayesShrink)** | `wavelet = "db1"`, `levels = 3`, `mode = "soft"` | $\eta_{\text{soft}}(d, T_B) = \text{sign}(d)\max(|d| - T_B, 0)$, with $T_B = \frac{\hat{\sigma}^2}{\sqrt{\max(\hat{\sigma}_Y^2 - \hat{\sigma}^2, 0)}}$ |

**Evaluation Metrics Logged:**
- `original_std`, `processed_std`, and `difference_std` ($\text{std}(I - \hat{I})$)
- `ssim_input_output` (`data_range = 1.0`):

$$\text{SSIM}(I, \hat{I}) = \frac{(2\mu_I \mu_{\hat{I}} + C_1)(2\sigma_{I\hat{I}} + C_2)}{(\mu_I^2 + \mu_{\hat{I}}^2 + C_1)(\sigma_I^2 + \sigma_{\hat{I}}^2 + C_2)}$$

*(Note: compares noisy input against denoised output to measure filter alteration rather than clean ground-truth accuracy.)*

---

### 4.2 Pipeline v2 — Noise-Specific MRI Denoising (`mri_noise_specific_denoising.py`)
Converts images to 2D grayscale (`L` mode) and routes each image based on its noise physics (explicitly rejecting `blur` and `motion` paths as unsuitable for spatial denoisers):

1. **Gaussian Noise (`gaussian` / `gauss`) → BM3D**
   - **Model:** $Y(p) = X(p) + \eta(p),\; \eta(p) \sim \mathcal{N}(0, \sigma^2)$
   - **Method:** 2-stage Block-Matching and 3D Filtering (`bm3d`, `sigma_scale = 0.9`). Stacks similar 2D patches into 3D groups, applies 3D collaborative hard-thresholding, then re-groups and applies empirical 3D Wiener filtering:
     $$W(\xi) = \frac{|\mathcal{T}_{3D}(\mathbf{G}^{\text{basic}}_P)(\xi)|^2}{|\mathcal{T}_{3D}(\mathbf{G}^{\text{basic}}_P)(\xi)|^2 + \sigma^2}$$

2. **Multiplicative Speckle Noise (`speckle`) → Adaptive Lee Filter**
   - **Model:** $Y(p) = X(p)\cdot u(p),\; \mathbb{E}[u]=1,\; \text{Var}(u)=\sigma_u^2$
   - **Method:** Computes $7\times 7$ local mean $\bar{Y}$, local variance $\text{Var}(Y)$, and local $\text{CV}_{\text{local}}^2 = \frac{\text{Var}(Y)}{\bar{Y}^2 + \epsilon}$. Estimates noise $\sigma_u^2$ (`estimated_speckle_cv2`) as the 20th percentile of $\text{CV}_{\text{local}}^2$ across non-background pixels (clipped to $[0.005, 1.0]$), then applies the adaptive MMSE update:
     $$W = \frac{\text{Var}(Y)}{\text{Var}(Y) + \sigma_u^2 \bar{Y}^2 + \epsilon}, \qquad \hat{X} = \bar{Y} + W(Y - \bar{Y})$$

3. **Salt-and-Pepper / Impulse Noise (`impulse`) → Switching Median Filter**
   - **Model:** Pixels corrupted to extreme values ($0$ or $1$) with probability $p_s + p_p$.
   - **Method:** Replaces a pixel with its $3\times 3$ local median $M(p)$ **only if** it is near black/white **and** differs from the local median by at least `35.0` (on a 0–255 scale), preserving genuine dark background and bright anatomical features:
     $$\text{Mask}(p) = \Big(Y(p) \le \tfrac{2}{255} \;\lor\; Y(p) \ge \tfrac{253}{255}\Big) \;\land\; \Big(255\,|Y(p) - M(p)| \ge 35.0\Big)$$

---

### 4.3 Pipeline v2 — Deblurring & Motion Restoration (`mri_deblur_restoration.py`)
Designed specifically for `Blurred Dataset` and `Patient Motion Artifact Dataset`, routing each artifact type to an appropriate restoration method and measuring sharpness via **Laplacian variance** ($\text{Var}(\nabla^2 I)$):

1. **Gaussian Blur (`gaussian_blur`) → Richardson–Lucy Deconvolution**
   - Iterative Maximum-Likelihood deconvolution (`num_iter = 12`) using a normalized $5\times 5$ Gaussian PSF ($\sigma = 1.2$).
2. **Bilateral & Median Blur (`bilateral_blur`, `median_blur`) → Unsharp Masking**
   - Restores edge contrast attenuated by nonlinear smoothing ($\sigma = 1.2$, $\alpha = 0.8$):
     $$\hat{X} = \text{clip}\big(I + \alpha(I - G_\sigma * I),\, 0,\, 1\big)$$
3. **Patient Motion Artifact (`motion`) → Wiener Deconvolution**
   - Frequency-domain regularized deconvolution (`balance = 0.08`, $5\times 5$ Gaussian PSF with $\sigma = 1.2$) to suppress high-frequency motion ghosting/ringing stripes.

---

## 5. Experimental Results

### 5.1 Pipeline v1 Results (`denoising_results/noisy_test/`)
- **Scope:** 20 images from `Noisy Dataset` × 5 algorithms = **100 runs** (`0` failed in `reports/failed_images.csv`).
- **Report:** `denoising_results/noisy_test/reports/denoising_metrics.csv`

| Algorithm | Mean `estimated_sigma` | Mean `original_std` | Mean `processed_std` | Mean `difference_std` | Mean `ssim_input_output` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gaussian** | 0.0494 | 0.1419 | 0.1276 | 0.0420 | **0.7517** |
| **Wavelet (`db1`)** | 0.0494 | 0.1419 | 0.1307 | 0.0389 | **0.7476** |
| **NLM** | 0.0494 | 0.1419 | 0.1328 | 0.0365 | **0.6880** |
| **Bilateral** | 0.0494 | 0.1419 | 0.1182 | 0.0549 | **0.5643** |
| **Median** | 0.0494 | 0.1419 | 0.1308 | 0.0554 | **0.5495** |

---

### 5.2 Pipeline v2 — `Noisy Dataset` Results (`denoising_results_v2/`)
- **Scope:** **1,677 / 1,677 images** processed (`100% ok`, 0 failures).
- **Report:** `denoising_results_v2/denoising_report.csv` (plus side-by-side comparisons in `denoising_results_v2/comparisons/`).

| Noise Type | Method | Images | Observed Metric Summary |
| :--- | :--- | :---: | :--- |
| `gaussian` | `BM3D` | 559 | `estimated_sigma`: mean **0.0465** (min `0.0351`, max `0.0773`) |
| `speckle` | `Adaptive_Lee` | 559 | `estimated_speckle_cv2`: mean **0.0145** (min `0.0050`, max `0.1672`) |
| `impulse` | `Switching_Median` | 559 | `replaced_pixel_fraction`: mean **6.61%** (min `5.20%`, max `9.10%`); mean **3,315.3** pixels/image |

---

### 5.3 Pipeline v2 — `Blurred Dataset` Results (`blurred_results_v2/`)
- **Scope:** **1,677 / 1,677 images** processed (`100% ok`, 0 failures).
- **Report:** `blurred_results_v2/restoration_report.csv` (plus side-by-side comparisons in `blurred_results_v2/comparisons/`).

| Artifact Type | Method | Images | Mean Original Laplacian Var | Mean Restored Laplacian Var | Sharpness Change |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `gaussian_blur` | `Richardson_Lucy` | 559 | `0.001261` | `0.005578` | **+342% (4.42×)** |
| `bilateral_blur` | `Unsharp_Mask` | 559 | `0.009911` | `0.024809` | **+150% (2.50×)** |
| `median_blur` | `Unsharp_Mask` | 559 | `0.003618` | `0.009533` | **+164% (2.64×)** |

---

### 5.4 Pipeline v2 — `Patient Motion Artifact Dataset` Results (`motion_results_v2/`)
- **Scope:** **559 / 559 images** processed (`100% ok`, 0 failures).
- **Report:** `motion_results_v2/restoration_report.csv` (plus side-by-side comparisons in `motion_results_v2/comparisons/`).

| Artifact Type | Method | Images | Mean Original Laplacian Var | Mean Restored Laplacian Var | Effect |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `motion` | `Wiener_Deconvolution` | 559 | `0.289513` | `0.001245` | Suppresses high-frequency motion ghosting/ringing |

---

## 6. How to Run the Pipelines

Activate the virtual environment or call `.venv\Scripts\python.exe` directly:

### Pipeline v1 (Benchmark)
```powershell
.venv\Scripts\python.exe denoise_dataset.py --input "Challenging Datasets\Challenging Datasets\Noisy Dataset" --output "denoising_results\noisy_test" --max-images 20
```

### Pipeline v2 (Noise-Specific Denoising)
```powershell
.venv\Scripts\python.exe mri_noise_specific_denoising.py --input "Challenging Datasets\Challenging Datasets\Noisy Dataset" --output "denoising_results_v2"
```

### Pipeline v2 (Blurred & Motion Artifact Restoration)
```powershell
.venv\Scripts\python.exe mri_deblur_restoration.py --input "Challenging Datasets\Challenging Datasets\Blurred Dataset" --output "blurred_results_v2"
.venv\Scripts\python.exe mri_deblur_restoration.py --input "Challenging Datasets\Challenging Datasets\Patient Motion Artifact Dataset" --output "motion_results_v2"
```
