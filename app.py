import os
import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ==========================================
# 1. DIREKTORI DATASET LOKAL
# ==========================================
base_dir = './dataset_kesegaran' 

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# ==========================================
# 2. LOAD DATASET FROM DIRECTORY
# ==========================================
train_ds = tf.keras.utils.image_dataset_from_directory(
    base_dir,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    base_dir,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("Kelas ditemukan:", class_names)

# Layer Augmentasi Gambar otomatis
data_augmentation = tf.keras.Sequential([
  tf.keras.layers.RandomFlip("horizontal_and_vertical"),
  tf.keras.layers.RandomRotation(0.2),
  tf.keras.layers.RandomZoom(0.2), # Menghadapi jarak foto yang berbeda
  tf.keras.layers.RandomBrightness(0.2) # Menghadapi pencahayaan redup/terang
])

# Optimasi memori
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ==========================================
# 3. BUILD MODEL EFFICIENTNETB0
# ==========================================
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(224, 224, 3)
)
base_model.trainable = False

model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),
    data_augmentation,
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.4),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==========================================
# 4. TRAINING MODEL
# ==========================================
EPOCHS = 5
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS
)

# ==========================================
# 5. VISUALISASI GRAFIK
# ==========================================
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(EPOCHS)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Training Accuracy')
plt.plot(epochs_range, val_acc, label='Validation Accuracy')
plt.legend()
plt.title('Akurasi')

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Training Loss')
plt.plot(epochs_range, val_loss, label='Validation Loss')
plt.legend()
plt.title('Loss')
plt.show()

# ==========================================
# 6. FUNGSI UJI GAMBAR BARU
# ==========================================
def uji_gambar_lokal(path_gambar):
    img = Image.open(path_gambar).resize(IMAGE_SIZE)
    plt.imshow(img)
    plt.axis('off')
    plt.show()
    
    x = tf.keras.utils.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    
    prediction = model.predict(x)
    if prediction[0][0] > 0.5:
        print(f"Hasil Analisis AI: Bahan Pangan Cenderung **{class_names[1].upper()}**")
    else:
        print(f"Hasil Analisis AI: Bahan Pangan Cenderung **{class_names[0].upper()}**")

# Silakan taruh sebuah foto buah untuk tes di folder proyekmu, 
# lalu hapus tanda pagar (#) di bawah ini untuk mencobanya setelah training selesai:
# uji_gambar_lokal('test_buah.jpg')
# Tambahkan ini di bagian paling bawah app.py Anda

print("Menyimpan model ke lokal...")
model.save('model_freshness_guard.keras')
print("Model berhasil disimpan!")