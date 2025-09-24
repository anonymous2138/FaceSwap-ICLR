# <div align="center">FACEPARTS: SEGMENTATION AND EDITING OF GAUSSIAN SPLATTING AVATARS</div>



<div align="center">FACEPARTS: SEGMENTATION AND EDITING OF GAUSSIAN SPLATTING AVATARS</div>

<p align="center">
  <img src="resources/302%20avatar.gif" alt="FacePart demo" width="920"><br>
  <sub><i>Examples of FacePart. The GIF represents the avatar with ID 302 from NeRSemble with transferred face elements (moustache, eyes, eyebrows, beard) from avatar with ID 218.</i></sub>
</p>

## ABSTRACT

Facial editing is an important task with applications in entertainment, virtual reality, and digital avatars.
Most existing approaches rely on generative models in the 2D image domain, while 3D the task is typically performed through labor-intensive manual editing.
We propose FaceParts, a framework for unsupervised segmentation and editing of Gaussian Splatting avatars. Unlike existing 2D or mesh-assisted methods, our approach operates directly in the Gaussian domain, decomposing avatars into semantically coherent facial parts without supervision. The method integrates feature disentanglement, density-based clustering, and FLAME-anchored part transfer, enabling precise editing and cross-avatar part swapping. Experiments on the NeRSemble dataset with 11 subjects demonstrate robust isolation of features such as beards, eyebrows, eyes, and mustaches. Quantitative evaluation confirms that transferred segments adapt to pose and expression, while maintaining identity consistency (ID = 0.943), low Average Expression Distance (AED = 0.021), and low Average Pose Distance (APD = 0.004).

---

<p align="center">
  <img src="resources/schemat_model_avatars.png" alt="FaceParts overview diagram" width="960">
</p>

This repository builds on the original **[Gaussian Avatars](https://github.com/ShenhanQian/GaussianAvatars)** project, adding tools for **Gaussian disentanglement** and **FaceParts swapping**.

## 1) Environment Setup

Follow the environment setup instructions from the original Gaussian Avatars repository.

Then install the additional dependencies from:

```
requirements_dis.txt
```

Example:

```bash
pip install -r requirements_dis.txt
```

---

## 2) Dataset

We use the **NeRSemble** dataset, available here:
[https://syncandshare.lrz.de/getlink/fiRXRYvdGQoC162RZDDaZc/release](https://syncandshare.lrz.de/getlink/fiRXRYvdGQoC162RZDDaZc/release)

---

## 3) Use Cases

### 3.1 — Convert Gaussian avatar from local (FLAME) to global

Converts a local FLAME-anchored CSV to global coordinates and writes all global artifacts into a folder.

```bash
PYTHONPATH=. python disentanglement/scripts/local_to_global.py \
  --global_dir path/to/folder/global \
  --npz_file path/to/flame_param.npz \
  --local_csv path/to/local_avatar.csv
```

### 3.2 — Train Segmentation Network

Trains the bottleneck MLP with a hashgrid encoder for unsupervised segmentation.

```bash
PYTHONPATH=. python disentanglement/scripts/train_MLP_hashgrid_bottleneck.py \
  --config path/to/segmentation_network.yaml
```

**Artifacts saved in the experiment folder:**

* Best model checkpoint
* Per-epoch metrics
* CSVs at the end of training:

  * `output_gaussian.csv` — reconstructed Gaussian data
  * `test_bottleneck_activations.csv` — bottleneck layer activations
  * `gauss_segment.csv` — original input Gaussian avatar with segment activations from the bottleneck

---

### 3.3 — Swap Segment

Transfers a segmented facial part from one avatar to another (FLAME-anchored swap).

```bash
PYTHONPATH=. python disentanglement/scripts/transplant_segment.py \
  --config path/to/transplant_segment.yaml
```

---

### 3.4 — Metrics

We follow the evaluation methodology from **EGG3D**
[https://github.com/liguohao96/EGG3D](https://github.com/liguohao96/EGG3D)

Example:

```bash
PYTHONPATH=. python EGG3D/calculate_metrics.py
```

**Results (example):**

| Segment        | AED ↓             | APD ↓             | ID ↑              | FID ↓     |
| -------------- | ----------------- | ----------------- | ----------------- | --------- |
| Beard          | 0.037 (0.015)     | 0.007 (0.006)     | 0.905 (0.011)     | —         |
| Eyebrows       | 0.014 (0.006)     | 0.004 (0.003)     | 0.927 (0.007)     | —         |
| Eyes           | 0.004 (0.002)     | 0.001 (0.001)     | 0.986 (0.003)     | —         |
| Moustache      | 0.029 (0.014)     | 0.005 (0.004)     | 0.952 (0.010)     | —         |
| **Global Avg** | **0.021 (0.009)** | **0.004 (0.003)** | **0.943 (0.008)** | **5.872** |

