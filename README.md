# Prodigy InfoTech ML Internship - Task 04

## Hand Gesture Recognition using Deep Learning

### Project Overview

This project develops a real-time hand gesture recognition system using a deep learning model. The model is built with TensorFlow and Keras and leverages transfer learning with the MobileNetV2 architecture to classify 10 different hand gestures from images. This repository contains the solution for **Task 04** of the Prodigy InfoTec Machine Learning Internship.

---

### Workflow

1.  **Data Organization:** The script begins by reorganizing the raw `leapGestRecog` dataset, which is structured by subject, into a clean, class-based directory structure. This makes it compatible with Keras's data generators.

2.  **Data Augmentation & Generators:** Keras's `ImageDataGenerator` is used to create training and validation data streams. The training data undergoes on-the-fly augmentation (rotation, shifting, zooming) to create a more robust model and prevent overfitting.

3.  **Model Architecture (Transfer Learning):**
    *   The model uses **MobileNetV2**, pre-trained on the ImageNet dataset, as its base feature extractor.
    *   The pre-trained layers are frozen to retain their learned features.
    *   A custom classification head is added on top, consisting of a `GlobalAveragePooling2D` layer, a `Dense` layer with ReLU activation, a `Dropout` layer for regularization, and a final `Dense` layer with `softmax` activation for 10-class classification.

4.  **Training & Callbacks:**
    *   The model is compiled with the Adam optimizer and categorical cross-entropy loss function.
    *   Several callbacks are used during training:
        *   `ModelCheckpoint`: Saves the best-performing model based on validation accuracy.
        *   `EarlyStopping`: Halts training if the validation loss does not improve, preventing overfitting.
        *   `ReduceLROnPlateau`: Reduces the learning rate if the model's performance plateaus.

5.  **Evaluation:** After training, the model is evaluated on the validation dataset. A detailed classification report and a confusion matrix are generated to assess its performance across all 10 gesture classes.

---

### Performance & Results

The model performs exceptionally well, achieving an overall validation accuracy of **93%**. The training history shows stable learning, and the confusion matrix highlights high accuracy for most gestures.

#### Training History
The plots show the model's accuracy and loss on both training and validation sets over the training epochs.


#### Classification Report
The report provides a detailed breakdown of precision, recall, and f1-score for each gesture class.


#### Confusion Matrix
The matrix visually confirms the model's high accuracy, with most predictions falling along the main diagonal.


---

### How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/prime-programmer-ar/PRODIGY_ML_04
    cd PRODIGY_ML_04
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Prepare the dataset:**
    *   Create a `dataset` directory in the project root.
    *   Place the `leapGestRecog` dataset folder inside the `dataset` directory.

4.  **Execute the script:**
    ```bash
    python your_script_name.py
    ```
    *   The first time you run it, the script will organize the dataset and begin training.
    *   On subsequent runs, it will prompt you to either **retrain the model** or **load and evaluate the saved model**.

---

### Libraries Used
- TensorFlow / Keras
- Scikit-learn
- Matplotlib
- Seaborn
- NumPy
- tqdm

### Dataset Used
- https://www.kaggle.com/datasets/gti-upm/leapgestrecog

### Important Note:
The dataset used in this project is too large and that's why not added in the repository.
Please download the dataset from the above link in order to run the code perfectly.


         
