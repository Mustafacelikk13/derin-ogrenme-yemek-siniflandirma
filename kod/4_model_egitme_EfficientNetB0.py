"""
4. ADIM: MODEL EĞİTİMİ (Transfer Learning + Fine-Tuning)

Strateji:
  AŞAMA 1 -> EfficientNetB0'ın ImageNet ağırlıkları dondurulur, sadece
             yeni eklenen sınıflandırma katmanı eğitilir (hızlı, kaba ayar).
  AŞAMA 2 -> Tüm ağ çözülür ve çok düşük learning rate ile ince ayar yapılır.
             BatchNormalization katmanları dondurulmuş bırakılır (kritik!).
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, BatchNormalization
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ================== 1. AYARLAR ==================
# Proje kök klasörü (bu dosyanın bir üst dizini)
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_YOLU = os.path.join(PROJE_KOKU, "veri_setim")
MODEL_KAYIT_KLASORU = os.path.join(PROJE_KOKU, "egitilmis_modeller")

MODEL_DOSYA_ADI = "yemek_modeli_10sinif_efficientnetB0.keras"
TAM_KAYIT_YOLU = os.path.join(MODEL_KAYIT_KLASORU, MODEL_DOSYA_ADI)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 10   # İlk kaba eğitim
EPOCHS_FINE = 40   # İnce ayar eğitimi
SEED = 123
VALIDATION_SPLIT = 0.20

if not os.path.exists(MODEL_KAYIT_KLASORU):
    os.makedirs(MODEL_KAYIT_KLASORU)

print("🚀 10 Sınıflı Eğitim Başlıyor...")
print(f"📂 Veri Seti: {DATASET_YOLU}")

# ================== 2. VERİ YÜKLEME ==================
# Eğitim Seti
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_YOLU,
    validation_split=VALIDATION_SPLIT,
    subset='training',
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

# Doğrulama (Validation) Seti
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_YOLU,
    validation_split=VALIDATION_SPLIT,
    subset='validation',
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

class_names = train_ds.class_names
num_classes = len(class_names)
print(f"✅ Tespit Edilen Sınıflar ({num_classes} adet): {class_names}")

# ================== 3. DATA AUGMENTATION ==================
data_augmentation = Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
    tf.keras.layers.RandomZoom(0.2),
    tf.keras.layers.RandomContrast(0.2),
    tf.keras.layers.RandomBrightness(0.2)
])

# Sadece eğitim setine augmentation uygula
train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y))

# Performans için önbellekleme
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# ================== 4. MODEL MİMARİSİ ==================
print("\n🏗️ EfficientNetB0 Modeli Hazırlanıyor...")

base_model = EfficientNetB0(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
base_model.trainable = False  # İlk aşamada donduruyoruz

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = BatchNormalization()(x)
x = Dense(256, activation='relu')(x)
x = Dropout(0.4)(x)
predictions = Dense(num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# ================== 5. AŞAMA 1: KABA EĞİTİM ==================
print(f"\n⏳ AŞAMA 1: Sadece son katman eğitiliyor ({EPOCHS_HEAD} Epoch)...")

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='categorical_crossentropy',
              metrics=['accuracy'])

history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_HEAD,
    callbacks=[ModelCheckpoint(TAM_KAYIT_YOLU, save_best_only=True, monitor='val_loss', verbose=1)]
)

# ================== 6. AŞAMA 2: FINE-TUNING ==================
print("\n🔓 AŞAMA 2: İnce Ayar (Fine-Tuning) Başlıyor...")

base_model.trainable = True

# BatchNormalization katmanlarını dondurulmuş tutmak ÖNEMLİDİR.
# Aksi halde küçük batch'lerde istatistikler bozulur ve model çöker.
for layer in base_model.layers:
    if isinstance(layer, BatchNormalization):
        layer.trainable = False

model.compile(optimizer=Adam(learning_rate=1e-5),  # Çok düşük LR
              loss='categorical_crossentropy',
              metrics=['accuracy'])

callbacks = [
    EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True, verbose=1),
    ModelCheckpoint(TAM_KAYIT_YOLU, monitor='val_loss', save_best_only=True, verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-7, verbose=1)
]

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    initial_epoch=history1.epoch[-1] + 1,
    callbacks=callbacks
)

# ================== 7. GRAFİKLER ==================
acc = history1.history['accuracy'] + history2.history['accuracy']
val_acc = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss = history1.history['loss'] + history2.history['loss']
val_loss = history1.history['val_loss'] + history2.history['val_loss']

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(acc, label='Eğitim Başarısı')
plt.plot(val_acc, label='Test Başarısı')
plt.plot([EPOCHS_HEAD - 1, EPOCHS_HEAD - 1], plt.ylim(), label='Fine-Tuning Başlangıcı', linestyle='--')
plt.legend(loc='lower right')
plt.title(f'Doğruluk (Max: %{max(val_acc) * 100:.2f})')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(loss, label='Eğitim Hatası')
plt.plot(val_loss, label='Test Hatası')
plt.plot([EPOCHS_HEAD - 1, EPOCHS_HEAD - 1], plt.ylim(), label='Fine-Tuning Başlangıcı', linestyle='--')
plt.legend(loc='upper right')
plt.title('Hata (Loss)')
plt.grid(True)
plt.show()

# ================== 8. DETAYLI RAPOR VE CONFUSION MATRIX ==================
print("\n📊 Rapor Oluşturuluyor... (Lütfen Bekleyiniz)")

# ÖNEMLİ NOT:
# Doğrulama setini "shuffle=False" ile yeniden yüklemek YANLIŞ sonuç verir.
# Çünkü dosyalar karıştırılmadığında son %20'lik dilim sadece alfabetik olarak
# en sondaki sınıflara denk gelir; rapor tek/iki sınıftan ibaret kalır.
#
# Doğrusu: eğitimdeki ile AYNI seed'i kullanıp veri setini tek turda gezmek ve
# her batch'in tahminini kendi etiketiyle eşleştirerek toplamaktır.
val_ds_eval = tf.keras.utils.image_dataset_from_directory(
    DATASET_YOLU,
    validation_split=VALIDATION_SPLIT,
    subset='validation',
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical'
)

y_true_list = []
y_pred_list = []

for batch_images, batch_labels in val_ds_eval:
    batch_preds = model.predict(batch_images, verbose=0)
    y_pred_list.append(np.argmax(batch_preds, axis=1))
    y_true_list.append(np.argmax(batch_labels.numpy(), axis=1))

y_pred = np.concatenate(y_pred_list)
y_true = np.concatenate(y_true_list)

# Classification Report
print("\n--- SINIFLANDIRMA RAPORU ---")
print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

# Confusion Matrix Görselleştirme
fig, ax = plt.subplots(figsize=(12, 10))
cm = confusion_matrix(y_true, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(cmap=plt.cm.Blues, ax=ax, xticks_rotation=45)
plt.title("Confusion Matrix (Hangi yemek neyle karışıyor?)")
plt.tight_layout()
plt.show()

print("\n✅ EĞİTİM BAŞARIYLA TAMAMLANDI!")
print(f"💾 Model kaydedildi: {TAM_KAYIT_YOLU}")
