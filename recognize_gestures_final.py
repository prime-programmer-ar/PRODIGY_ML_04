import os
import shutil
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tqdm import tqdm
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# ==============================================================================
# --- 1. CONFIGURATION ---
# ==============================================================================
ROOT_DATA_DIR = 'dataset/leapGestRecog'
ORGANIZED_DATA_PATH = 'dataset_organized'
SAVED_MODEL_PATH = 'best_gesture_model.h5'

# --- THE CRITICAL FIX: Define the EXACT 10 classes we want ---
VALID_CLASSES = [
    '01_palm', '02_l', '03_fist', '04_fist_moved', '05_thumb',
    '06_index', '07_ok', '08_palm_moved', '09_c', '10_down'
]

IMG_WIDTH, IMG_HEIGHT = 128, 128
BATCH_SIZE = 32
EPOCHS = 20
VALIDATION_SPLIT = 0.2

# ==============================================================================
# --- 2. DATA PREPARATION AND ORGANIZATION (REVISED AND STRICT) ---
# ==============================================================================
def organize_dataset(root_data_path, new_path, valid_classes):
    """
    Restructures the dataset STRICTLY based on the valid_classes list.
    This prevents accidental creation of extra class folders.
    """
    if os.path.exists(new_path):
        # Optional: could add a check here to see if the folder count is correct
        print(f"[INFO] Organized dataset already exists at '{new_path}'. Skipping organization.")
        return

    print(f"[INFO] Organizing dataset from '{root_data_path}' into '{new_path}'...")
    if not os.path.exists(root_data_path):
        raise FileNotFoundError(f"The specified `ROOT_DATA_DIR` was not found: '{root_data_path}'.")
    
    # Create the root folder and the 10 valid class folders beforehand
    os.makedirs(new_path, exist_ok=True)
    for class_name in valid_classes:
        os.makedirs(os.path.join(new_path, class_name), exist_ok=True)

    files_to_copy = []
    for subject_folder in os.listdir(root_data_path):
        subject_path = os.path.join(root_data_path, subject_folder)
        if not os.path.isdir(subject_path): continue
        for gesture_folder in os.listdir(subject_path):
            # --- STRICT CHECK ---
            # If the folder name is not in our approved list, skip it entirely.
            if gesture_folder not in valid_classes:
                continue # This is the key fix

            gesture_path = os.path.join(subject_path, gesture_folder)
            if not os.path.isdir(gesture_path): continue
            
            for img_file in os.listdir(gesture_path):
                src_img_path = os.path.join(gesture_path, img_file)
                if not os.path.isfile(src_img_path) or not img_file.lower().endswith('.png'): continue
                
                dest_img_name = f"{subject_folder}_{img_file}"
                dest_img_path = os.path.join(new_path, gesture_folder, dest_img_name)
                files_to_copy.append((src_img_path, dest_img_path))
    
    if not files_to_copy: raise FileNotFoundError(f"No valid .png images found in '{root_data_path}'.")
    print(f"[INFO] Found {len(files_to_copy)} images belonging to {len(valid_classes)} valid classes.")
    
    for src, dest in tqdm(files_to_copy, desc="Copying images", unit="file"):
        shutil.copy(src, dest)
    
    print(f"[SUCCESS] Dataset successfully organized with exactly {len(valid_classes)} classes.")

# ==============================================================================
# --- (Sections 3, 4, and 5: No Changes Needed) ---
# ==============================================================================

def create_data_generators(base_dir, img_height, img_width, batch_size, validation_split):
    """
    This function now uses the CORRECT syntax for creating train/validation generators.
    """
    # Generator for the TRAINING data - includes augmentation and splitting
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='nearest',
        validation_split=validation_split
    )

    # Generator for the VALIDATION data - ONLY rescaling, also splits
    validation_datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=validation_split
    )

    # Create the training generator using the 'training' subset
    train_generator = train_datagen.flow_from_directory(
        base_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='training',
        color_mode='rgb',
        shuffle=True
    )

    # Create the validation generator using the 'validation' subset
    validation_generator = validation_datagen.flow_from_directory(
        base_dir,
        target_size=(img_height, img_width),
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation',
        color_mode='rgb',
        shuffle=False
    )

    print(f"Found {train_generator.samples} images for training, belonging to {len(train_generator.class_indices)} classes.")
    print(f"Found {validation_generator.samples} images for validation/testing, belonging to {len(validation_generator.class_indices)} classes.")
    if train_generator.samples == 0:
        raise ValueError("No training images found by the data generator.")
    return train_generator, validation_generator


def build_model(input_shape, num_classes):
    base_model = MobileNetV2(input_shape=input_shape, include_top=False, weights='imagenet')
    base_model.trainable = False
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    return Model(inputs=base_model.input, outputs=predictions)

def plot_training_history(history):
    acc, val_acc = history.history['accuracy'], history.history['val_accuracy']
    loss, val_loss = history.history['loss'], history.history['val_loss']
    epochs_range = range(len(acc))
    plt.figure(figsize=(14, 6))
    plt.subplot(1, 2, 1); plt.plot(epochs_range, acc, label='Training Accuracy'); plt.plot(epochs_range, val_acc, label='Validation Accuracy'); plt.legend(loc='lower right'); plt.title('Training and Validation Accuracy')
    plt.subplot(1, 2, 2); plt.plot(epochs_range, loss, label='Training Loss'); plt.plot(epochs_range, val_loss, label='Validation Loss'); plt.legend(loc='upper right'); plt.title('Training and Validation Loss')
    plt.savefig('training_history.png'); plt.show()

def evaluate_model(model, validation_generator):
    print("\n--- Evaluating Model on the Test Set ---")
    y_pred_probs = model.predict(validation_generator, verbose=1)
    y_pred_classes = np.argmax(y_pred_probs, axis=1)
    y_true = validation_generator.classes
    class_labels = list(validation_generator.class_indices.keys())
    cm = confusion_matrix(y_true, y_pred_classes)
    plt.figure(figsize=(10, 8)); sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels); plt.title('Confusion Matrix'); plt.ylabel('Actual Label'); plt.xlabel('Predicted Label'); plt.savefig('confusion_matrix.png'); plt.show()
    print("\n--- Classification Report ---")
    print(classification_report(y_true, y_pred_classes, target_names=class_labels))

# ==============================================================================
# --- 6. MAIN EXECUTION SCRIPT (Updated function calls) ---
# ==============================================================================
if __name__ == '__main__':
    user_choice = ''
    if os.path.exists(SAVED_MODEL_PATH):
        print("-" * 60)
        print(f"Found an existing trained model: '{SAVED_MODEL_PATH}'")
        print("  [1] Retrain the model from scratch.\n  [2] Load and evaluate the existing model.")
        user_choice = input("Please enter your choice (1 or 2): ")
        print("-" * 60)

    if user_choice == '1' or not os.path.exists(SAVED_MODEL_PATH):
        try:
            # --- ACTION: RETRAIN THE MODEL ---
            if os.path.exists(SAVED_MODEL_PATH): print("[INFO] Proceeding with retraining...")
            else: print("[INFO] No existing model found. Starting training process...")
            
            print("\n[INFO] Step 1/6: Organizing dataset...")
            organize_dataset(ROOT_DATA_DIR, ORGANIZED_DATA_PATH, VALID_CLASSES) # Pass the list
            
            print("\n[INFO] Step 2/6: Creating data generators...")
            train_gen, val_gen = create_data_generators(ORGANIZED_DATA_PATH, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE, VALIDATION_SPLIT)
            
            print("\n[INFO] Step 3/6: Building the model...")
            model = build_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3), num_classes=len(train_gen.class_indices))
            model.compile(optimizer=Adam(learning_rate=0.0001), loss='categorical_crossentropy', metrics=['accuracy'])
            model.summary()
            
            callbacks = [ ModelCheckpoint(SAVED_MODEL_PATH, save_best_only=True, monitor='val_accuracy', mode='max'), EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True), ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6) ]
            
            print("\n[INFO] Step 4/6: Starting model training...")
            history = model.fit(train_gen, epochs=EPOCHS, validation_data=val_gen, callbacks=callbacks)
            
            print("\n[INFO] Step 5/6: Plotting training history...")
            plot_training_history(history)
            
            print("\n[INFO] Step 6/6: Evaluating final model...")
            evaluate_model(model, val_gen)
            
            print(f"\n[SUCCESS] All steps completed! Best model saved as '{SAVED_MODEL_PATH}'")

        except (FileNotFoundError, ValueError, Exception) as e:
            print(f"\n[ERROR] An error occurred during training: {e}")

    elif user_choice == '2':
        try:
            # --- ACTION: EVALUATE EXISTING MODEL ---
            print(f"[INFO] Loading model from '{SAVED_MODEL_PATH}'...")
            model = tf.keras.models.load_model(SAVED_MODEL_PATH)
            
            print("\n[INFO] Preparing data for evaluation...")
            organize_dataset(ROOT_DATA_DIR, ORGANIZED_DATA_PATH, VALID_CLASSES) # Pass the list
            _, val_gen = create_data_generators(ORGANIZED_DATA_PATH, IMG_HEIGHT, IMG_WIDTH, BATCH_SIZE, VALIDATION_SPLIT)

            evaluate_model(model, val_gen)
            print("\n[SUCCESS] Evaluation complete.")

        except Exception as e:
            print(f"\n[ERROR] An error occurred during evaluation: {e}")

    else:
        if os.path.exists(SAVED_MODEL_PATH):
            print("[INFO] Invalid choice. Exiting script.")