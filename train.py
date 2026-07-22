import os
import sys

# Ensure root project path is in sys.path for IDE import resolution
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

import numpy as np  # type: ignore # pyrefly: ignore [missing-import]
from tensorflow.keras.preprocessing.image import ImageDataGenerator  # type: ignore # pyrefly: ignore [missing-import]
from tensorflow.keras import Sequential  # type: ignore # pyrefly: ignore [missing-import]
from tensorflow.keras.layers import Input, Dense, Conv2D, MaxPooling2D, Flatten, Dropout  # type: ignore # pyrefly: ignore [missing-import]
from tensorflow.keras.optimizers import Adam  # type: ignore # pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt  # type: ignore # pyrefly: ignore [missing-import]


class NeuroScanTrainer:
    """
    Pipeline trainer for multi-class brain tumor classification using Convolutional Neural Networks.
    """
    def __init__(self, dataset_path: str, img_size: int = 300, batch_size: int = 32):
        self.dataset_path = dataset_path
        self.img_size = img_size
        self.batch_size = batch_size
        self.model = None
        self.history = None
        self.class_dict = None
        self.class_names = None
        self.train_data = None
        self.validation_data = None
        
        # Configure image augmentation & normalization pipelines
        self.train_datagen = ImageDataGenerator(
            rescale=1/255.0,
            brightness_range=(0.8, 1.2),
            validation_split=0.2
        )
        self.test_datagen = ImageDataGenerator(
            rescale=1/255.0,
            validation_split=0.2
        )

    def initialize_data_generators(self):
        """
        Creates directory flow generators for training and validation subsets.
        """
        try: 
            self.train_data = self.train_datagen.flow_from_directory(
                self.dataset_path,
                target_size=(self.img_size, self.img_size),
                batch_size=self.batch_size,
                class_mode='categorical',
                color_mode='grayscale',
                subset='training'
            )
            self.validation_data = self.test_datagen.flow_from_directory(
                self.dataset_path,
                target_size=(self.img_size, self.img_size),
                batch_size=self.batch_size,
                class_mode='categorical',
                color_mode='grayscale',
                subset='validation'
            )
            
            self.class_dict = self.train_data.class_indices
            self.class_names = {v: k for k, v in self.class_dict.items()}
            
        except FileNotFoundError as err:
            print(f"Error: Dataset directory path '{self.dataset_path}' not found. {err}")
        except Exception as err:
            print(f"Failed to load dataset: {err}")

    # Compatibility alias
    def load_data(self):
        self.initialize_data_generators()

    def display_sample_batch(self):
        """
        Displays a 4x4 grid of sample images with their assigned ground-truth labels.
        """
        try:
            images, labels = next(self.validation_data)
            plt.figure(figsize=(10, 10))
            for idx in range(min(16, len(images))):
                plt.subplot(4, 4, idx + 1)
                plt.axis('off')
                class_idx = np.argmax(labels[idx])
                plt.title(self.class_names[class_idx])
                plt.imshow(images[idx].squeeze(), cmap='gray')
            plt.tight_layout()
            plt.show()
        except Exception as err:
            print(f"Error displaying batch preview: {err}")

    # Compatibility alias
    def visualize_sample_images(self):
        self.display_sample_batch()

    def build_network_architecture(self):
        """
        Constructs and compiles the Sequential CNN model.
        """
        try:
            self.model = Sequential([
                Input(shape=(self.img_size, self.img_size, 1)),
                Conv2D(32, kernel_size=(3, 3), strides=1, padding='same', activation='relu'),
                MaxPooling2D(pool_size=(2, 2), strides=2),

                Conv2D(64, kernel_size=(3, 3), strides=1, padding='same', activation='relu'),
                MaxPooling2D(pool_size=(2, 2), strides=2),

                Conv2D(128, kernel_size=(3, 3), strides=1, padding='same', activation='relu'),
                MaxPooling2D(pool_size=(2, 2), strides=2),

                Flatten(),
                Dense(128, activation='relu'),
                Dropout(0.5),

                Dense(4, activation='softmax')
            ])
            self.model.summary()
            self.model.compile(
                optimizer=Adam(learning_rate=0.001),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
        except Exception as err:
            print(f"Model construction error: {err}")

    # Compatibility alias
    def create_model(self):
        self.build_network_architecture()

    def execute_training_loop(self, num_epochs: int = 10):
        """
        Executes model fitting over the specified number of epochs.
        """
        try:
            self.history = self.model.fit(
                self.train_data,
                epochs=num_epochs,
                validation_data=self.validation_data,
                batch_size=self.batch_size
            )
        except Exception as err:
            print(f"Error during model training: {err}")

    # Compatibility alias
    def train_model(self, epochs=10):
        self.execute_training_loop(num_epochs=epochs)

    def export_weights(self, export_path: str = 'brain-tumor-model.h5'):
        """
        Saves trained model weights to disk.
        """
        try:
            if self.model:
                self.model.save(export_path)
                print(f"Successfully exported model weights to: {export_path}")
            else:
                print("Error: Model has not been instantiated.")
        except Exception as err:
            print(f"Error saving model file: {err}")

    # Compatibility alias
    def save_model(self, model_filename='brain-tumor-model.h5'):
        self.export_weights(export_path=model_filename)

    def render_history_plots(self):
        """
        Plots loss and accuracy trajectories for training and validation metrics.
        """
        try:
            if self.history:
                plt.figure(figsize=(12, 4))
                plt.subplot(1, 2, 1)
                plt.plot(self.history.history['accuracy'], label='Train Acc')
                plt.plot(self.history.history['val_accuracy'], label='Val Acc')
                plt.title('Accuracy Trajectory')
                plt.xlabel('Epoch')
                plt.ylabel('Accuracy')
                plt.legend()

                plt.subplot(1, 2, 2)
                plt.plot(self.history.history['loss'], label='Train Loss')
                plt.plot(self.history.history['val_loss'], label='Val Loss')
                plt.title('Loss Trajectory')
                plt.xlabel('Epoch')
                plt.ylabel('Loss')
                plt.legend()

                plt.tight_layout()
                plt.show()
        except Exception as err:
            print(f"Error plotting history: {err}")

    # Compatibility alias
    def plot_training_history(self):
        self.render_history_plots()

    def compute_test_metrics(self):
        """
        Evaluates final loss and accuracy on the validation set.
        """
        try:
            if self.model:
                loss_val, acc_val = self.model.evaluate(self.validation_data)
                print(f"Validation Loss: {loss_val:.4f}")
                print(f"Validation Accuracy: {acc_val:.4f}")
        except Exception as err:
            print(f"Error evaluating model: {err}")

    # Compatibility alias
    def evaluate_model(self):
        self.compute_test_metrics()


# Backward compatibility alias
BrainTumorClassifier = NeuroScanTrainer


if __name__ == "__main__":
    data_dir = './brain-tumor-dataset'
    trainer = NeuroScanTrainer(dataset_path=data_dir)
    trainer.initialize_data_generators()
    trainer.build_network_architecture()
    trainer.execute_training_loop(num_epochs=10)
    trainer.export_weights('brain-tumor-model.h5')
    trainer.render_history_plots()
    trainer.compute_test_metrics()

