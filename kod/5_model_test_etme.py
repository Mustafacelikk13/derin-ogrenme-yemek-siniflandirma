"""
5. ADIM: TOPLU TEST
Bir klasördeki tüm resimleri modele sokar ve sonuçları ızgara halinde çizer.

Temperature (Sıcaklık) Ölçekleme:
Fine-tuning sonrası model çok "kendinden emin" hale gelir ve neredeyse her
tahmine %99.9 verir. Bu, gerçek güveni yansıtmaz. Temperature ölçekleme
olasılıkları matematiksel olarak yumuşatarak daha okunabilir bir dağılım verir.
"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing import image

# ================== AYARLAR ==================
# Proje kök klasörü (bu dosyanın bir üst dizini)
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Test etmek istediğin resimleri bu klasöre at
TEST_KLASORU = os.path.join(PROJE_KOKU, "test")
MODEL_YOLU = os.path.join(
    PROJE_KOKU, "egitilmis_modeller", "yemek_modeli_10sinif_efficientnetB0.keras"
)

SINIFLAR = [
    'Hamburger', 'Ice_Cream', 'Pizza', 'Sushi', 'baklava',
    'cup_cakes', 'french_fries', 'hot_dog', 'onion_rings', 'waffles'
]

# --- SICAKLIK AYARI ---
# 1.0 = Modelin orijinal hali (%99 - %1)
# 1.5 = Biraz yumuşatır (%90 - %10)
# 2.0 = Bayağı yumuşatır (%80 - %20)   <- varsayılan
# 3.0 = Çok düzleştirir (%60 - %40)
TEMPERATURE = 2.0


# ================== YARDIMCI FONKSİYONLAR ==================

def yumusat(predictions, temp):
    """Modelin %100'e yakın çıktılarını matematiksel olarak dağıtır."""
    # log(0) hatası almamak için çok küçük bir alt sınır (epsilon)
    predictions = np.clip(predictions, 1e-7, 1.0)

    # Olasılıkları logaritmaya alıp ham puana (logit) çeviriyoruz
    logits = np.log(predictions)

    # Sıcaklık değerine bölüyoruz (yumuşatma işlemi)
    scaled_logits = logits / temp

    # Tekrar olasılığa çeviriyoruz (softmax)
    exp_logits = np.exp(scaled_logits)
    return exp_logits / np.sum(exp_logits)


# ================== ANA TEST KODU ==================

def tum_resimleri_test_et(klasor_yolu):
    if not os.path.exists(klasor_yolu):
        print(f"❌ Klasör bulunamadı: {klasor_yolu}")
        print("   İpucu: Proje kökünde 'test' klasörü oluşturup içine resim atın.")
        return

    dosyalar = [
        f for f in os.listdir(klasor_yolu)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp'))
    ]
    toplam_resim = len(dosyalar)

    if toplam_resim == 0:
        print("❌ Klasörde hiç resim bulunamadı.")
        return

    print(f"🚀 Toplam {toplam_resim} resim analiz ediliyor...")
    print(f"🌡️ Temperature (Yumuşatma) Değeri: {TEMPERATURE}")

    model = tf.keras.models.load_model(MODEL_YOLU)

    cols = 5
    rows = math.ceil(toplam_resim / cols)
    plt.figure(figsize=(20, 4.5 * rows))

    for i, dosya_adi in enumerate(dosyalar):
        dosya_yolu = os.path.join(klasor_yolu, dosya_adi)

        try:
            img_org = image.load_img(dosya_yolu)
            img = image.load_img(dosya_yolu, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)

            # Orijinal tahmin (%99.9 veren)
            raw_predictions = model.predict(img_array, verbose=0)[0]

            # --- BURADA YUMUŞATIYORUZ ---
            soft_predictions = yumusat(raw_predictions, TEMPERATURE)

            en_yuksek_index = np.argmax(soft_predictions)
            kazanan_sinif = SINIFLAR[en_yuksek_index]
            guven_orani = soft_predictions[en_yuksek_index] * 100

            # İkinci en yüksek ihtimali de gösterelim ki dağılım belli olsun
            sirali_indexler = np.argsort(soft_predictions)[::-1]
            ikinci_sinif = SINIFLAR[sirali_indexler[1]]
            ikinci_oran = soft_predictions[sirali_indexler[1]] * 100

            print(f"[{i+1}] {dosya_adi:<15} -> {kazanan_sinif} (%{guven_orani:.1f}) "
                  f"| 2. {ikinci_sinif} (%{ikinci_oran:.1f})")

            # Grafiğe ekle
            plt.subplot(rows, cols, i + 1)
            plt.imshow(img_org)
            plt.axis("off")

            renk = 'darkgreen' if guven_orani > 60 else 'firebrick'
            baslik = f"1. {kazanan_sinif} (%{guven_orani:.1f})\n2. {ikinci_sinif} (%{ikinci_oran:.1f})"
            plt.title(baslik, color=renk, fontsize=11, fontweight='bold')

        except Exception as e:
            print(f"⚠️ Hata: {dosya_adi} - {e}")

    plt.suptitle(f"Test Sonuçları (Yumuşatma Faktörü: {TEMPERATURE})", fontsize=20, y=1.005)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    tum_resimleri_test_et(TEST_KLASORU)
