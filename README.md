# Edge-AI: Multimodal Emotion Detection (Transformers, On-Device)

**Authors:** Shreyas Parimi & Jacqueline Chew  
**Date:** October 15, 2025  
**Target submission:** Dec 5

This repo trains **Vision Transformer (ViT)** and **Audio Spectrogram Transformer (AST)** baselines, then fuses them via a **multimodal transformer with cross‑attention**, and finally exports to **CoreML / TFLite** for edge devices.

## Quick Start (Google Colab, GPU)

1. Open a new **Colab** notebook (GPU runtime).
2. Mount Google Drive (for datasets/checkpoints):
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !mkdir -p /content/drive/MyDrive/emotion_data
   ```
3. Install dependencies:
   ```python
   !pip install torch torchvision torchaudio timm transformers==4.* librosa==0.10.* soundfile onnx onnxruntime scikit-learn matplotlib coremltools
   ```
4. Clone your GitHub repo or upload this folder into `/content/` or Drive. Example:
   ```bash
   %cd /content
   !git clone <YOUR_REPO_URL> emotion-transformers
   %cd emotion-transformers
   ```

## Data setup

**Datasets:**  
- **RAVDESS** (audio‑visual emotion)  
- **FER‑2013** (facial expressions)

Recommended layout in Drive:
```
/content/drive/MyDrive/emotion_data/
  ravdess/
    video/ ... mp4
    audio/ ... wav
  fer2013/
    train/ ... images
    val/   ... images
    test/  ... images
  manifests/
    vision_train.csv
    vision_val.csv
    vision_test.csv
    audio_train.csv
    audio_val.csv
    audio_test.csv
```

Each `*_*.csv` should have headers, for example:
```
filepath,label
/content/drive/MyDrive/emotion_data/fer2013/train/0001.png,happy
...
```

For audio, `filepath` points to `.wav` (or you can precompute and point to `.npy`/`.pt` mel-spectrograms).

> Tip: Use a small EDA notebook to visualize face crops and mel‑spectrograms before training.

## Training

**Vision baseline (ViT‑tiny):**
```bash
python src/train.py --config configs/vision_vit_tiny.yaml
```

**Audio baseline (AST‑tiny):**
```bash
python src/train.py --config configs/audio_ast_tiny.yaml
```

**Multimodal fusion (cross‑attention):**
```bash
python src/train.py --config configs/fusion_mm.yaml
```

Results and plots will be saved under `experiments/<run_name>/` as configured.

## Inference / Demo

Single example (image + audio):
```bash
python src/infer.py   --image /path/to/frame.jpg   --audio /path/to/clip.wav   --checkpoint experiments/fusion/best.pt
```

## Edge Deployment

### CoreML (macOS, optional in Colab if you only convert)
- Convert the best checkpoint:
  ```python
  import coremltools as ct
  # Load/trace your torch model then:
  # mlmodel = ct.convert(traced_model, inputs=[...])
  # mlmodel.save("deployment/coreml/best_model.mlmodel")
  ```

### TFLite (post‑training quantization)
- Export ONNX or TF graph, then convert to TFLite:
  ```python
  # Sketch; adapt to your export path
  import tensorflow as tf
  converter = tf.lite.TFLiteConverter.from_saved_model("exported_tf_model_dir")
  converter.optimizations = [tf.lite.Optimize.DEFAULT]
  tflite_model = converter.convert()
  open("deployment/tflite/best_model.tflite", "wb").write(tflite_model)
  ```

Measure:
- **Size (MB)**, **Latency (ms)** with batch=1 (CPU).
- Compare FP32 vs quantized (Dynamic / Full‑INT8).

## Repo Structure (suggested)

```
emotion-transformers/
  configs/
    vision_vit_tiny.yaml
    audio_ast_tiny.yaml
    fusion_mm.yaml
  deployment/
    coreml/    # .mlmodel
    tflite/    # .tflite
  experiments/ # results, plots
  notebooks/   # EDA and trials
  src/
    audio/       # AST dataloader/model
    vision/      # ViT dataloader/model
    multimodal/  # fusion w/ cross-attn
    utils/       # seeds, metrics, io
    train.py
    infer.py
  README.md
```

## Reproducibility

- Set `seed: 42` in configs and call a shared seeding utility.
- Log **accuracy**, **macro‑F1**, and **confusion matrices**.
- Save exact configs + checkpoint with best **val macro‑F1**.

## Reporting Checklist

Include in your final report:
- Dataset details & splits (speaker‑wise for RAVDESS to avoid leakage).
- Training hyperparams and schedules.
- Single‑modality vs Fusion **tables**.
- **Edge** results: size/latency/accuracy after quantization.
- Ablations: concat vs cross‑attention; freeze vs partial unfreeze; modality dropout.
- Privacy discussion (all on‑device, no cloud).

---

**Authors:** Shreyas Parimi & Jacqueline Chew  
**License:** Academic use for course submission.
