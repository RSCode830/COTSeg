# COTSeg

Compact PyTorch companion for the unpublished draft **COTSeg: Overlap-Anchored Semantic Transfer for Multimodal Remote Sensing Segmentation with Incomplete Spatial Coverage**.

The code follows three components: coverage topology modeling (**CTM**), overlap-anchored semantic transfer (**OAST**) and evidence-constrained adaptive decoding (**ECAD**). See [cotseg/model.py](cotseg/model.py) for the network and [cotseg/losses.py](cotseg/losses.py) for the four training objectives.

## Setup

Use Python 3.11 and a matching CUDA build of torch 2.6.0 / torchvision 0.21.0. Install that pair using the [official instructions](https://pytorch.org/get-started/previous-versions/), then:

~~~bash
python -m pip install -r requirements.txt
~~~

The default configuration uses Potsdam RGB/NIR/DSM inputs, six classes, 256 feature channels and two eight-head CTM layers. Batch size is 2 for convenience; the draft states 8. Training uses FP32, AdamW, 150 epochs and cosine learning-rate decay.

Set model.pretrained to true to initialize the separate encoders from official ImageNet weights on the training machine; this may download weights. The default false performs no download and starts from random weights. Checkpoint evaluation/resume never downloads encoder weights.

## Data

Prepare aligned NumPy patches. Use 512x512 for Potsdam or 256x256 for Hunan/C2Seg. Evaluation uses the supplied patch dimensions without random masks or resizing; prepare manageable patches rather than loading an entire large satellite tile.

| File | Array |
|---|---|
| Observation | float32, C x H x W |
| Availability | H x W, binary 0/1 |
| Label | integer, H x W, classes 0..K-1; 255 ignored |

Each JSON manifest is a list of samples; paths resolve relative to the manifest. See [manifest.example.json](manifest.example.json).

~~~json
[
  {
    "id": "tile01_patch00",
    "group": "tile01",
    "modalities": ["rgb.npy", "nir.npy", null],
    "masks": ["rgb_valid.npy", "nir_valid.npy", null],
    "label": "label.npy"
  }
]
~~~

A null modality is completely missing. A present modality's mask indicates its actual coverage; invalid values are discarded before normalization or encoding. Validation/prediction requires fixed masks unless full_coverage is explicitly true. Labels are optional for prediction; a completely missing prediction sample also needs shape: [H,W].

Edit train/val/test paths and per-modality mean/std in [config.json](config.json). RGB defaults assume values already scaled to 0..1; NIR/DSM mean 0/std 1 are placeholders for your prepared sensor units. Use training-only statistics. For other datasets change channel counts, class names and normalization explicitly; the draft does not state every sensor's retained band count.

Keep original scene groups disjoint across splits. Training adds paired crop/flip/quarter rotations and rectangular, coarse irregular or stripe coverage masks, intersected with actual availability. Validation masks must be fixed and shared when comparing methods.

## Train, evaluate and predict

Run commands from this folder:

~~~bash
python run.py train --config config.json --device cuda:0
python run.py train --config config.json --resume artifacts/cotseg/last.pt --device cuda:0
python run.py evaluate --checkpoint artifacts/cotseg/best.pt --manifest data/val.json --output artifacts/metrics.json --device cuda:0
python run.py predict --checkpoint artifacts/cotseg/best.pt --manifest data/predict.json --index 0 --output artifacts/prediction --device cuda:0
~~~

Best checkpoints use validation mIoU; test data never select an epoch. Resume restores model/optimizer/scheduler/RNG state at epoch boundaries and requires unchanged settings and split membership.

Evaluation reports mIoU, mF1 and overall accuracy over observed labelled pixels, plus coverage-specific results for n=1..M. Values are fractions; undefined regions/classes are null. Prediction exports indexed labels, class probabilities, coverage counts and metadata. Completely unobserved pixels use ignore_index, never a fabricated semantic class.

## Files and status

~~~text
cotseg/model.py     Masked encoders, CTM, OAST and ECAD
cotseg/losses.py    Segmentation, anchor, modality and reliability losses
cotseg/data.py      NumPy inputs and coverage augmentation
cotseg/metrics.py   Observed-domain and coverage-specific metrics
run.py             Training, evaluation and prediction
config.json        Editable example configuration
~~~

[NOTES.md](NOTES.md) briefly lists choices not fixed by the draft. Torchvision is an external BSD dependency; its notice is retained in [LICENSE.torchvision](LICENSE.torchvision).

Source checks: python check.py. No model import/execution, training, inference or CUDA probing was performed during preparation. Numerical correctness and GPU memory use require validation on the target machine. This draft package includes no manuscript PDF, dataset, trained checkpoint or reproduced benchmark result.
