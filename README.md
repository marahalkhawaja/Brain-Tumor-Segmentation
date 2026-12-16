# Brain Tumor Segmentation Using U-Net

A deep-learning project for binary brain-tumor segmentation from brain MRI scans using a 2D U-Net architecture.

The project uses FLAIR MRI slices and their segmentation masks from the BraTS 2021 dataset. It includes data loading, model training, evaluation, and prediction visualization.

## Results

The pretrained model was evaluated on the test set. Evaluation was performed on test slices containing tumor pixels.

| Metric                       |  Score |
| ---------------------------- | -----: |
| Test slices containing tumor |    308 |
| Mean Dice Score              | 0.6761 |
| Mean IoU Score               | 0.6079 |

### Prediction Visualization

The figure below shows an example test slice, its ground-truth mask, the model prediction, and the prediction overlay.

![U-Net brain tumor segmentation prediction](results/prediction_visualization.png)

## Project Structure

```text
Brain-Tumor-Segmentation/
├── data/
│   └── processed/
│       ├── train.npz
│       ├── val.npz
│       └── test.npz
├── models/
│   └── unet_checkpoint.pth
├── results/
│   ├── evaluation_results.txt
│   └── prediction_visualization.png
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── losses.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── visualization.py
├── requirements.txt
├── .gitignore
└── README.md
```

> The processed dataset files are not included in this repository. Place `train.npz`, `val.npz`, and `test.npz` inside `data/processed/` before running the training or evaluation scripts.

## Requirements

- Python
- PyTorch
- NumPy
- Matplotlib
- scikit-learn (if required by the installed project dependencies)

Install the project dependencies:

```bash
pip install -r requirements.txt
```

## Usage

Run commands from the project root directory.

### 1. Evaluate the pretrained model

The evaluation script uses `models/best_model.pth` when it exists. Otherwise, it falls back to `models/unet_checkpoint.pth`.

```bash
python -m src.evaluate
```

The evaluation reports the mean Dice Score and mean IoU Score for test slices containing tumor pixels. Results are saved to:

```text
results/evaluation_results.txt
```

### 2. Visualize a prediction

```bash
python -m src.visualization
```

If no sample index is specified, the script randomly selects a test slice containing tumor. The visualization is saved to:

```text
results/prediction_visualization.png
```

Each visualization contains:

1. Original MRI (FLAIR)
2. Ground Truth
3. Predicted Mask
4. Prediction Overlay

### 3. Train the model

Make sure the processed training and validation datasets are available in `data/processed/`, then run:

```bash
python -m src.train
```

Training starts with a newly initialized U-Net and saves the best model to:

```text
models/best_model.pth
```

The original pretrained checkpoint, `models/unet_checkpoint.pth`, is kept separately.

## Dataset and Preprocessing

The project was developed using the BraTS 2021 brain MRI dataset. The experiment used:

- FLAIR modality for input images.
- Segmentation masks converted to binary tumor masks.
- 2D slices resized to `128 × 128`.
- Patient-level separation into training, validation, and test sets.

The processed `.npz` files are required to run the scripts but are not distributed in this repository.

## Model

The project uses a 2D U-Net with:

- Encoder and decoder paths.
- Skip connections.
- Double convolution blocks with ReLU activations.
- A single-channel output for binary segmentation.

## Notes

- The reported metrics correspond to the included pretrained checkpoint and the test split used in the original experiment.
- Training a new model may produce different evaluation metrics.
- The evaluation and visualization scripts automatically prefer `models/best_model.pth` when it is available; otherwise, they use `models/unet_checkpoint.pth`.

## Repository

[Brain Tumor Segmentation on GitHub](https://github.com/marahalkhawaja/Brain-Tumor-Segmentation)
