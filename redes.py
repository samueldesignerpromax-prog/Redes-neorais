# ============================================
# TRANSFER LEARNING - CATS vs DOGS
# Google Colab | TensorFlow | Keras
# ============================================

# 1. IMPORTAÇÕES
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import os

# 2. VERIFICAR GPU
print("GPU disponível:", tf.config.list_physical_devices('GPU'))

# 3. CAMINHO DO DATASET
# Estrutura esperada:
# dataset/
# ├── train/
# │   ├── cats/
# │   └── dogs/
# └── validation/
#     ├── cats/
#     └── dogs/

dataset_dir = "/content/dataset"

# 4. PRÉ-PROCESSAMENTO E AUMENTO DE DADOS
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    os.path.join(dataset_dir, "train"),
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary"
)

validation_generator = val_datagen.flow_from_directory(
    os.path.join(dataset_dir, "validation"),
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary"
)

# 5. MODELO PRÉ-TREINADO (TRANSFER LEARNING)
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Congelar camadas do modelo base
base_model.trainable = False

# 6. CONSTRUÇÃO DO MODELO FINAL
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(1, activation="sigmoid")
])

# 7. COMPILAÇÃO
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# 8. RESUMO DO MODELO
model.summary()

# 9. TREINAMENTO
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=10
)

# 10. AVALIAÇÃO
loss, accuracy = model.evaluate(validation_generator)
print(f"Acurácia no conjunto de validação: {accuracy:.2f}")

# 11. GRÁFICOS DE RESULTADO
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Treino")
plt.plot(history.history["val_accuracy"], label="Validação")
plt.title("Acurácia")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Treino")
plt.plot(history.history["val_loss"], label="Validação")
plt.title("Loss")
plt.legend()

plt.show()

# 12. SALVAR MODELO
model.save("modelo_transfer_learning_cats_vs_dogs.h5")

print("Modelo salvo com sucesso!")
