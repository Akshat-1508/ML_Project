# Plastic Waste Image Classifier

This project uses a deep-learning image classifier to decide whether an image contains plastic waste. It predicts one of two classes:

- `Waste` — plastic waste is present.
- `No_Waste` — plastic waste is not present.

The notebook trains and evaluates the model, saves the best model, and includes a function for making a prediction on a new image. This is an image-level classifier: it does **not** locate waste within an image or draw bounding boxes.

## Project overview

The goal is to provide a practical first step toward recognizing plastic waste in images. A user supplies an image, and the trained model predicts whether the image belongs to the `Waste` or `No_Waste` class. The notebook covers the complete experimental workflow: loading and checking the dataset, preparing image batches, training the model, measuring its performance, saving model files, and trying a prediction on a new image.

The project is intended for learning and experimentation, not as a production waste-monitoring system. Its predictions depend on the size, quality, and variety of the available dataset. In particular, this model answers **“Does this image contain waste?”**; it does not answer **“Where is the waste?”** or identify multiple objects separately.

### Main features

- **Two-class image prediction:** distinguishes `Waste` from `No_Waste`.
- **Dataset validation:** checks that the expected class folders exist and that class ordering is consistent across the train, validation, and test splits.
- **Transfer learning:** reuses visual features learned by MobileNetV2 rather than training every layer from scratch.
- **Training safeguards:** uses early stopping, a best-validation-loss checkpoint, and automatic learning-rate reduction.
- **Evaluation:** reports test metrics, per-class results, and a confusion matrix to help inspect errors.
- **Reusable model files:** saves the trained model and its class-name mapping for later use.
- **Single-image demo:** displays an image with its predicted class and confidence.

### Project workflow

```mermaid
flowchart TD
    A[Collect and organize images] --> B[Train / validation / test folders]
    B --> C[Load and resize images to 224 x 224]
    C --> D[Augment training images]
    D --> E[Train MobileNetV2 classifier]
    E --> F[Select best checkpoint using validation loss]
    F --> G[Evaluate on held-out test images]
    G --> H[Save model and class names]
    H --> I[Predict class for a new image]
```

The validation set helps monitor training and choose a checkpoint; the test set is used for a final evaluation after training. Keeping these image splits separate gives a more useful estimate of how the model handles images it did not train on.

## Model

The project uses **transfer learning with MobileNetV2**, a convolutional neural network pretrained on ImageNet:

1. The MobileNetV2 convolutional base is loaded without its original classification head (`include_top=False`) and with ImageNet weights.
2. Its pretrained layers are frozen during training.
3. A classification head is added: global average pooling, dropout, a 128-unit ReLU dense layer, additional dropout, and a one-unit sigmoid output.
4. Images are resized to 224 × 224 pixels. The model rescales pixel values to the range expected by MobileNetV2 (−1 to 1). Random horizontal flips, small rotations, and zooms augment training images.

### Model architecture

```mermaid
flowchart LR
    A[Input image<br/>224 x 224 x 3] --> B[Training augmentation<br/>flip, rotate, zoom]
    B --> C[Rescale pixels<br/>range -1 to 1]
    C --> D[MobileNetV2 feature extractor<br/>ImageNet weights, frozen]
    D --> E[Global average pooling]
    E --> F[Dropout 0.3]
    F --> G[Dense 128<br/>ReLU]
    G --> H[Dropout 0.2]
    H --> I[Dense 1<br/>sigmoid]
    I --> J[Probability and class<br/>No_Waste or Waste]
```

MobileNetV2 acts as a **feature extractor**: its pretrained convolutional layers turn an image into useful visual features, while the new dense layers learn how those features relate to the two project classes. Because the base is frozen, training updates the added classification layers rather than fine-tuning the entire pretrained network.

The final sigmoid layer returns a value between 0 and 1. With the notebook's alphabetical class ordering, `No_Waste` is encoded as 0 and `Waste` as 1. A value of 0.5 or greater is interpreted as `Waste`; a lower value is interpreted as `No_Waste`. The demo reports the probability associated with the selected class as its confidence. This score should not be treated as a guarantee that a prediction is correct.

Training uses Adam (learning rate 0.001), binary cross-entropy, and accuracy, precision, and recall metrics. Training is configured for up to 20 epochs. Early stopping, best-model checkpointing, and learning-rate reduction on a plateau are used to help training. A probability threshold of 0.5 selects the predicted class.

The notebook also evaluates the saved best model on the test set and displays a classification report and confusion matrix. Results depend on the dataset and training run; no fixed accuracy is promised.

### Training and evaluation, in plain language

- **Training images** are used to update the classifier's weights. Augmentation creates modest variations (horizontal flips, rotations, and zooms) from these images while training.
- **Validation images** are not used to update weights. Their loss is monitored to help detect when training stops improving and to save the best checkpoint.
- **Test images** are held back from training and validation. They are used to calculate the final metrics and inspect which classes are confused.
- **Precision** describes how often predictions for a class are correct; **recall** describes how much of that class the model finds. The confusion matrix shows correct and incorrect predictions for both classes.
- **Early stopping** ends training if validation loss does not improve for five epochs and restores the best weights. **ReduceLROnPlateau** lowers the learning rate when validation loss stalls.

## Dataset

Suitable datasets for this project were difficult to obtain. Many available datasets are paid, and free datasets we found did not have the class labels and folder structure this notebook requires. We therefore created a dataset through web scraping. It is not a large dataset, but it is a project-sized collection intended to let the model train and run.

The dataset folder is available here:

[Open the project dataset on Google Drive](https://drive.google.com/drive/folders/1v-XflYX_NHTqt5qnhVbTZoRlSfCEBM7-?usp=sharing)

The dataset should be arranged as follows. The folder names and capitalization matter:

```text
Plastic_Waste_Project/
└── dataset/
    ├── train/
    │   ├── No_Waste/
    │   └── Waste/
    ├── validation/
    │   ├── No_Waste/
    │   └── Waste/
    └── test/
        ├── No_Waste/
        └── Waste/
```

Place image files inside their corresponding class folders. The notebook reads JPG, JPEG, PNG, BMP, and WebP files when counting images; TensorFlow's directory loader reads supported image formats from these folders. Keep the classes consistent across all three splits. The notebook checks that their class ordering matches.

The class labels are inferred from the folder names in alphabetical order, so `No_Waste` is label 0 and `Waste` is label 1. Keep the test split separate from training so it remains an independent evaluation set.

The dataset was collected by web scraping. Before redistributing or reusing it, check the source websites' terms and the rights associated with the images.

## Run in Google Colab

The notebook is designed primarily for Google Colab and mounts Google Drive at `/content/drive`. Upload or copy the **`Plastic_Waste_Project` folder** from the dataset Drive link into the root of your own Google Drive (`My Drive`), so the dataset is at:

```text
My Drive/
└── Plastic_Waste_Project/
    └── dataset/
        ├── train/
        ├── validation/
        └── test/
```

The folder should be named exactly `Plastic_Waste_Project`; the notebook uses this path:

```text
/content/drive/MyDrive/Plastic_Waste_Project
```

Then:

1. Open `Plastic_Waste_Project.ipynb` in Google Colab.
2. In Colab, select **Runtime → Run all** (or run the cells in order).
3. Approve the Google Drive access prompt when the notebook mounts Drive.
4. Check the printed folder checks and image counts. Fix any missing folders before training.
5. Let training and evaluation finish. The notebook saves model files and class names under the project's `models/` folder in Drive.
6. To try an image, run the final upload/prediction cell and select an image when prompted.

The notebook installs TensorFlow, scikit-learn, Matplotlib, Seaborn, and pandas in its first cell. It also uses Pillow for image loading. A GPU is optional, but training may take longer without one.

## Run in local Jupyter Notebook

The notebook imports `google.colab` and uses Colab's Drive mount and upload helpers, so it will **not** run unchanged in a local Jupyter installation. To run it on your desktop:

1. Download the `Plastic_Waste_Project` dataset folder from the Drive link above and place it somewhere on your computer, preserving the folder structure shown above.
2. Install the dependencies in the Python environment used by Jupyter:

   ```bash
   pip install tensorflow scikit-learn matplotlib seaborn pandas pillow
   ```

3. In the notebook, replace the `from google.colab import drive, files` import and the `drive.mount('/content/drive')` cell with a local `BASE_PATH`, for example:

   ```python
   BASE_PATH = r"C:\path\to\Plastic_Waste_Project"
   ```

   Keep the existing `TRAIN_DIR`, `VAL_DIR`, `TEST_DIR`, `MODEL_DIR`, and `RESULT_DIR` definitions that follow it.
4. In the final prediction section, replace the Colab `files.upload()` cell with a path to a local image, then call:

   ```python
   predict_waste(r"C:\path\to\image.jpg")
   ```

5. Run the notebook cells in order.

Use the actual location of the downloaded folder and image in place of the example paths.

## Outputs

The notebook saves its files under `Plastic_Waste_Project/models/`:

- `best_model.keras` — the best checkpoint selected using validation loss.
- `plastic_waste_classifier.keras` — the final saved classifier.
- `class_names.json` — the class names in the order used by the model.

Training-loss plots and other results are saved or displayed by the notebook. The prediction helper displays the selected image, prints the predicted class and confidence, and returns both values.

### Example notebook outputs

The following screenshots show outputs from one notebook run; results may differ with another dataset or training run.

**Model summary**

![MobileNetV2 classifier model summary](assets/outputs/model-summary.png)

**Training and validation loss**

![Training and validation loss across epochs](assets/outputs/training-loss.png)

**Test-set confusion matrix**

![Confusion matrix for the test-set evaluation](assets/outputs/confusion-matrix.png)

**Single-image prediction**

![Example image prediction with class and confidence](assets/outputs/sample-prediction.png)

## Possible improvements

- **Add object detection:** train or fine-tune an object-detection model with bounding-box annotations so it can locate waste and draw boxes, rather than only classifying the whole image.
- **Build and compare a model from scratch:** replace the pretrained MobileNetV2 base with a custom CNN, then compare its results, training time, and generalization with transfer learning.
- **Improve and expand the dataset:** collect more diverse, correctly labeled images; balance the classes; check for duplicates and mislabeled images; and keep train, validation, and test images distinct.
- **Evaluate more thoroughly:** report per-class precision and recall, inspect mistakes, and compare performance across different confidence thresholds.
- **Make it easier to use:** add a simple web or mobile interface, batch image prediction, or model export for edge devices.
