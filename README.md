# Handwritten Character Recognition using CNN-BiLSTM

A deep-learning project that recognizes handwritten English characters
from image files. It preprocesses labeled character images, trains
convolutional and recurrent neural-network models, evaluates their
performance, and predicts the character shown in a user-provided image.

## Highlights

-   Preprocesses handwritten character images into normalized 64 × 64
    grayscale arrays.
-   Encodes character labels into numeric class IDs and saves the label
    mapping.
-   Uses CNN layers to learn visual features and LSTM/BiLSTM layers to
    process extracted feature sequences.
-   Applies data augmentation during training.
-   Compares multiple model experiments.
-   Evaluates models using test accuracy, loss, confusion matrices, and
    classification reports.
-   Predicts a character from an image and displays top candidate
    classes with confidence scores.

## Model results

  Experiment      Model          Test accuracy   Target
  --------------- ------------ --------------- --------
  Experiment 9    CNN-LSTM              81.09%      80%
  Experiment 10   CNN-BiLSTM        **83.87%**      85%
  Experiment 11   CNN-BiLSTM            83.43%      85%

**Best reported result:** Experiment 10, with 83.87% test accuracy. It
did not reach the 85% target.

These figures are from the reported test runs and are not a guarantee of
performance on every external image.

### Example prediction

A sample prediction from the trained model:

    Rank  Character    Confidence
  ------ ----------- ------------
       1    **A**      **93.03%**
       2      n             1.68%
       3      M             1.30%
       4      R             1.11%
       5      h             0.41%

This is one example prediction, not the model's overall test accuracy.

## Technologies

-   Python
-   TensorFlow / Keras
-   NumPy and Pandas
-   Pillow (PIL)
-   scikit-learn
-   Matplotlib and Seaborn
-   tqdm

## Project structure

``` text
handwritten-text-generation/
├── dataset/
│   ├── Img/
│   └── english.csv
├── experiments/
│   ├── experiments_3/
│   ├── experiments_4/
│   ├── ...
│   ├── experiments_9/
│   ├── experiments_10/
│   └── experiments_11/
├── models/
│   ├── best_model.keras
│   └── handwriting_model.keras
├── outputs/
│   ├── processed_dataset.npz
│   ├── label_mapping.json
│   ├── class_distribution.png
│   ├── sample_visualization.png
│   ├── training_accuracy.png
│   ├── training_loss.png
│   └── confusion-matrix and classification-report files
├── src/
│   ├── analyze_dataset.py
│   ├── confusion_analysis.py
│   ├── model.py
│   ├── predict.py
│   ├── preprocess.py
│   ├── train.py
│   └── visualize.py
├── README.md
└── requirements.txt
```

The exact files inside experiment folders may vary. Each experiment
folder stores its own model and training outputs.

## Dataset

The project uses a labeled handwritten-character image dataset.

Expected layout:

``` text
dataset/
├── Img/
│   ├── img001.png
│   ├── img002.png
│   └── ...
└── english.csv
```

The CSV must contain columns named `image` and `label` (matching is
case-insensitive). The `image` column identifies the image file and the
`label` column contains its character class.

The preprocessing script:

1.  Reads the CSV.
2.  Locates each image inside the dataset directory.
3.  Converts the image to grayscale.
4.  Resizes it while preserving aspect ratio.
5.  Centers it on a 64 × 64 white canvas.
6.  Normalizes pixel values to the range 0--1.
7.  Encodes the character labels.
8.  Saves the processed images, labels, and label mapping.

Generated files:

-   `outputs/processed_dataset.npz`
-   `outputs/label_mapping.json`

The original dataset is not included. Add it locally in the expected
`dataset/` structure and follow the dataset provider's license and usage
terms.

## Installation

### Requirements

-   Python 3.10 or newer recommended
-   pip
-   Visual Studio Code or another Python editor
-   Sufficient RAM and disk space for the dataset and TensorFlow model

### Create a virtual environment

From the project root on Windows PowerShell:

``` powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Or from Windows Command Prompt:

``` bat
.venv\Scripts\activate.bat
```

### Install dependencies

``` bash
pip install -r requirements.txt
```

If you need to install the main packages manually:

``` bash
pip install tensorflow numpy matplotlib seaborn pandas pillow scikit-learn tqdm
```

## Running the project

Run commands from the project root (`handwritten-text-generation/`).

### 1. Preprocess the dataset

``` bash
python src/preprocess.py
```

Creates the normalized dataset and label mapping in `outputs/`.

### 2. Analyze the dataset

``` bash
python src/analyze_dataset.py
```

Analyzes the processed dataset and can generate class-distribution
information.

### 3. Visualize sample images

``` bash
python src/visualize.py
```

Displays sample handwritten characters and saves a visualization under
`outputs/`.

### 4. Build the model

``` bash
python src/model.py
```

Builds and displays the configured neural-network architecture. The
model definition is in `src/model.py`.

### 5. Train the model

``` bash
python src/train.py
```

Runs the configured training experiment, evaluates the trained model on
the held-out test set, and saves model and training-history outputs in
the experiment directory. Check the script configuration and terminal
output for the experiment number and exact output paths.

### 6. Run confusion-matrix analysis

``` bash
python src/confusion_analysis.py
```

Generates confusion-matrix and classification-report outputs. The
analysis script may also compare saved experiment results, depending on
its current configuration.

### 7. Predict a handwritten character

``` bash
python src/predict.py
```

When prompted, enter the path to an image. Example:

``` text
D:\New folder (5)\handwritten-text-generation\dataset\Img\img011-033.png
```

The program loads the trained model, preprocesses the supplied image,
and prints the highest-ranked character predictions with confidence
scores.

Use a model and label mapping created with the same class ordering. If
you change the dataset or label mapping, retrain the model and use the
matching mapping file.

## Training approach

The training workflow includes:

-   Stratified train/validation/test splitting.
-   One-hot encoding of class labels.
-   Mini-batch training.
-   Random rotation, translation, and zoom augmentation.
-   Model checkpointing based on validation accuracy.
-   Early stopping based on validation loss.
-   Learning-rate reduction when validation loss stops improving.
-   Final evaluation on the held-out test dataset.

CNN layers learn local visual features such as strokes, edges, and
curves. LSTM or Bidirectional LSTM layers process the extracted feature
sequence before the final classification layer predicts a character
class.

## Evaluation

The project uses:

-   **Accuracy:** proportion of test images classified correctly.
-   **Loss:** prediction error measured by the configured loss function.
-   **Confusion matrix:** shows which characters are correctly and
    incorrectly classified.
-   **Precision, recall, and F1-score:** class-level performance
    measures.
-   **Training and validation graphs:** show learning behavior over
    epochs.

## Notes and limitations

-   The model recognizes classes represented in the training dataset.
-   Prediction quality depends on image clarity, character centering,
    handwriting style, and similarity to training samples.
-   A high confidence score for one image does not mean the model has
    the same accuracy across the full dataset.
-   The current model performs character-level classification; it does
    not automatically recognize complete words or sentences.
-   Keep the model file and `label_mapping.json` from the same training
    run together.

## Future improvements

-   Improve accuracy through further architecture and hyperparameter
    experiments.
-   Add more diverse handwriting samples to improve generalization.
-   Analyze frequently confused character pairs and add targeted
    training data.
-   Build a web or desktop interface for image upload and prediction.
-   Extend character classification into word- and line-level
    handwriting recognition.

## License

Add the license that applies to your source code. Verify the dataset's
original terms before redistributing the dataset or trained artifacts.
