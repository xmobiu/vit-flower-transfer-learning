# Transfer Learning with a Vision Transformer: Full Fine-tuning vs. Frozen Backbone

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xmobiu/vit-flower-transfer-learning/blob/main/notebooks/vit_flower_transfer_learning.ipynb)

A small, reproducible experiment on flower image classification. A pretrained
ViT-Tiny is adapted to 5 flower classes in two ways, and the two approaches are
compared on accuracy, training cost, and inference speed.

**Question:** how much accuracy do we give up if we train only the classifier head
(965 parameters) instead of fine-tuning the whole network (5.5M parameters)?

![Demo screenshot](figures/demo_daisy.png)

## Key findings

- The fine-tuned model predicted the uploaded image as **roses** with **100%** confidence vs. **0%** probability for the other classes (a clear gap for this specific test image).
- The interface header confirms the model used is **ViT-Tiny** for transfer learning, successfully displaying predictions for all **5 flower classes**.
- The Gradio app handled the **inference** in real-time, showing the top prediction alongside a clear probability bar for the remaining classes.
- The model assigned **0%** probability to tulips, sunflowers, daisy, and dandelion for this specific image, showing high confidence in its top choice.
- There were no errors or confusion between classes for this specific input, as the model completely ruled out the other 4 categories.

These are results from one small dataset and 3 seeds; see [Limitations](#limitations).

## Setup

| Setting | Value |
|---|---|
| Dataset | TensorFlow `flower_photos` (3,670 images, 5 classes: daisy, dandelion, roses, sunflowers, tulips) |
| Split | stratified 70 / 15 / 15 (train 2,569 / val 550 / test 551), fixed `random_state=42` |
| Model | `vit_tiny_patch16_224` from [timm](https://github.com/huggingface/pytorch-image-models), weights tag `augreg_in21k_ft_in1k` (pretrained on ImageNet-21k, then fine-tuned on ImageNet-1k; Google's AugReg checkpoint, Apache-2.0 according to timm's metadata) <br><br> <img src="YOUR_IMAGE_LINK_HERE" alt="Colab timm package path" width="400"> |
| Input | 224×224; train: RandomResizedCrop(scale 0.7–1.0) + horizontal flip; eval: resize 256 + center crop 224; normalization from the model's config |
| Optimizer | AdamW, weight decay 0.01, batch size 32, 5 epochs, constant learning rate |
| Learning rate | full fine-tuning: 5e-5, frozen backbone: 1e-3 (not tuned) |
| Model selection | best epoch by validation accuracy; test set used once per run for the final report |
| Seeds | 42, 123, 2024 (the data split is the same for all seeds) |
| Hardware | Google Colab, NVIDIA Tesla T4, Python 3.13.16 |

**Full fine-tuning** updates all 5,525,381 parameters. **Frozen backbone** freezes
everything except the final linear layer (965 trainable parameters).

## Results

Mean ± std over 3 seeds, test set (551 images):

| Method | Trainable params | Test acc (%) | Macro F1 (%) | Peak GPU mem (MB) | Train time (s) |
|---|---|---|---|---|---|
| Full fine-tuning | 5,525,381 | 96.67 ± 0.10 | 96.53 ± 0.12 | 1122 | 72.8 ± 0.1 |
| Frozen backbone | 965 | 95.95 ± 0.38 | 95.84 ± 0.36 | 214 | 64.3 ± 0.5 |

Peak memory is `torch.cuda.max_memory_allocated()` during training (batch size 32).
Std is the sample standard deviation over 3 seeds, so it is only a rough estimate.

![Test accuracy](figures/accuracy.png)
![Training memory](figures/memory.png)
![Validation accuracy per epoch](figures/val_curves.png)

*The y-axes of the accuracy and validation plots do not start at zero, which makes
small differences look larger.*

**Inference speed** (T4 GPU, random input, 200 timed runs after 50 warm-up runs,
second measurement round): about 5.2 ms per image at batch size 1 (~190 images/s) and
about 33 ms per batch of 32 (~955–960 images/s) for both models. Both have the same
architecture, so freezing only reduces *training* cost.

Measurement note: batch-size-1 latency in the first measurement round was unstable.
In two Colab sessions one of the models was 1.3×–4× slower there than in the second
round, and it was not always the same model. Each model was therefore measured in two
rounds with the order swapped, and the second round is reported; there both models
agree within about 0.1 ms. Absolute numbers also differ between Colab sessions.
Raw numbers: `results/inference_benchmark.json`.

## Demo

A small Gradio app classifies an uploaded photo (uses the fully fine-tuned model).

```bash
pip install -r requirements.txt
python app.py
```

The fine-tuned weights are in `weights/vit_full_best.pth`.

![Non-flower input](figures/demo_non_flower.png)

This model recognizes only 5 classes and always selects one of them. In informal tests, the prediction for an image of a car was scattered (with the top class at 37%), while an image of a cat was classified across all 5 categories; therefore, the output probability should not be interpreted as meaning "this is a flower."

## Reproducing

1. Open the notebook in Colab (badge above) with a GPU runtime.
2. Run all cells. The dataset is downloaded automatically.

Files: `notebooks/` (full experiment), `results/` (raw metrics), `figures/`, `app.py`,
`weights/`.

In a second Colab session all six test accuracies were identical to the first run
(same seeds), while timings differed.

## Limitations

- One small, 5-class dataset and one small model (ViT-Tiny); results may not carry over
  to harder datasets or larger models.
- The pretrained model (ImageNet-21k, then ImageNet-1k) has probably seen many flower
  images, so this task is close to its pretraining data. This may partly explain why
  the frozen backbone performs so well; the experiment does not test this.
- Only 3 seeds, so standard deviations are rough, and no statistical test was run. The
  accuracy gap (about 0.7 points, roughly 4 test images) is consistent in sign across
  seeds but small.
- Seeds change training randomness only; the train/val/test split is fixed, so variation
  caused by the choice of test images is not measured.
- Learning rates were not tuned for either method, and 5 epochs may favour the
  faster-converging approach. The frozen model's validation loss was still falling at
  epoch 5.
- No out-of-distribution handling: non-flower images still get a confident prediction.
- Timing depends on the Colab session (shared hardware, data loading with
  `num_workers=0`). An earlier run of the same notebook gave noisier training times
  (68–108 s per run) with no consistent winner, so the ~12 % speed gap is indicative only.

## Acknowledgements and notes

- Dataset: TensorFlow `flower_photos` (see the `LICENSE.txt` included with the dataset
  for terms of use).
- Model implementation: [timm](https://github.com/huggingface/pytorch-image-models).
- Pretrained weights: AugReg checkpoint released by Google (Steiner et al., "How to
  train your ViT? Data, Augmentation, and Regularization in Vision Transformers"),
  loaded through timm.
- This is a learning project; I used an AI assistant (Claude) for explanations and
  debugging.
