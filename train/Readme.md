### 1. Environment

```bash
cd DiffSynth-Studio
pip install -e .
pip install diffusers matplotlib
```
### 2. Training and Inference
```bash
cd DiffSynth-Studio
bash examples/flux2/model_training/lora/train.sh
python examples/flux2/model_training/inference_single.py
```
### 4. Key Modules

This section highlights the core architectural components discussed in the paper:

- Color Prediction Model
    - Implementation: Implemented in the change_text_encoder function within train_all_MMColor.py.

    - Requirement: A trained checkpoint (.ckpt) must be provided.

- LAM (Local Aggregation Module)
    - Path: models/modules/lam.py

- Asymmetric Attention Mechanism and KVCache
    - Path: diffsynth_mmcolor/models/flux2_dit.py and diffsynth_mmcolor/pipelines/flux2_image.py