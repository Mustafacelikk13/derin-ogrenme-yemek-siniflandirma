"""
6. ADIM: MASAÜSTÜ ARAYÜZÜ
CustomTkinter ile yazılmış koyu temalı bir masaüstü uygulaması.
Resim seçilir, "Analiz Et" denir ve tüm sınıflar için güven oranları
ilerleme çubuklarıyla listelenir.

Model, arayüz donmasın diye ayrı bir thread'de yüklenir.
"""

import os
import threading
import numpy as np
import tensorflow as tf
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image

# ================== AYARLAR ==================
# Proje kök klasörü (bu dosyanın bir üst dizini)
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_YOLU = os.path.join(
    PROJE_KOKU, "egitilmis_modeller", "yemek_modeli_10sinif_efficientnetB0.keras"
)

SINIFLAR = [
    'Hamburger', 'Ice_Cream', 'Pizza', 'Sushi', 'baklava',
    'cup_cakes', 'french_fries', 'hot_dog', 'onion_rings', 'waffles'
]

IMG_SIZE = (224, 224)
TEMPERATURE = 2.0

# ================== MODERN ARAYÜZ AYARLARI ==================

ctk.set_appearance_mode("Dark")           # "System", "Dark", "Light"
ctk.set_default_color_theme("dark-blue")  # "blue", "green", "dark-blue"


class YemekTanimaUygulamasi(ctk.CTk):
    def __init__(self):
        super().__init__()

        # Pencere Ayarları
        self.title("AI Yemek Gurmesi")
        self.geometry("900x600")

        # Grid Sistemi (2 sütunlu yapı: Sol Menü, Sağ İçerik)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Değişkenler
        self.model = None
        self.secilen_resim_yolu = None

        # --- SOL MENÜ (SIDEBAR) ---
        self.sidebar_frame = ctk.CTkFrame(self, width=200, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_rowconfigure(4, weight=1)

        # Başlık
        self.logo_label = ctk.CTkLabel(
            self.sidebar_frame, text="YEMEK TANIMA\nASİSTANI",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        self.logo_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        # Buton: Resim Seç
        self.btn_resim_sec = ctk.CTkButton(
            self.sidebar_frame, text="Resim Yükle", command=self.resim_sec_olayi
        )
        self.btn_resim_sec.grid(row=1, column=0, padx=20, pady=10)

        # Buton: Analiz Et (başta pasif)
        self.btn_analiz = ctk.CTkButton(
            self.sidebar_frame, text="Analiz Et", command=self.analiz_baslat,
            state="disabled", fg_color="transparent", border_width=2
        )
        self.btn_analiz.grid(row=2, column=0, padx=20, pady=10)

        # Durum Bilgisi
        self.lbl_durum = ctk.CTkLabel(
            self.sidebar_frame, text="Sistem Başlatılıyor...",
            font=ctk.CTkFont(size=12), text_color="gray"
        )
        self.lbl_durum.grid(row=5, column=0, padx=20, pady=20)

        # --- SAĞ TARAF (ANA İÇERİK) ---
        self.main_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)

        # Resim Gösterme Alanı
        self.resim_kutusu = ctk.CTkLabel(
            self.main_frame, text="Resim Seçilmedi", width=300, height=300,
            corner_radius=20, fg_color="#2b2b2b"
        )
        self.resim_kutusu.pack(pady=(0, 20))

        # Sonuç Alanı (kaydırılabilir)
        self.sonuc_paneli = ctk.CTkScrollableFrame(
            self.main_frame, label_text="Analiz Sonuçları", height=200
        )
        self.sonuc_paneli.pack(fill="both", expand=True)

        self.lbl_bos_sonuc = ctk.CTkLabel(self.sonuc_paneli, text="Henüz analiz yapılmadı.")
        self.lbl_bos_sonuc.pack(pady=20)

        # --- MODELİ ARKA PLANDA YÜKLE ---
        # Arayüz donmasın diye thread açıyoruz
        threading.Thread(target=self.modeli_yukle, daemon=True).start()

    def modeli_yukle(self):
        try:
            if not os.path.exists(MODEL_YOLU):
                self.lbl_durum.configure(text="HATA: Model Yok!", text_color="red")
                return

            self.lbl_durum.configure(text="Model Yükleniyor...")
            self.model = tf.keras.models.load_model(MODEL_YOLU)
            self.lbl_durum.configure(text="Sistem Hazır ✅", text_color="#00FF00")
        except Exception as e:
            self.lbl_durum.configure(text="Model Hatası!", text_color="red")
            print(e)

    def resim_sec_olayi(self):
        dosya_yolu = filedialog.askopenfilename(
            filetypes=[("Resimler", "*.jpg *.jpeg *.png *.bmp")]
        )
        if dosya_yolu:
            self.secilen_resim_yolu = dosya_yolu

            # Resmi arayüzde göster (CTkImage ile yüksek kalite)
            img_pil = Image.open(dosya_yolu)

            # En-boy oranını koruyarak göster
            oran = img_pil.width / img_pil.height
            yeni_h = 300
            yeni_w = int(yeni_h * oran)

            my_image = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=(yeni_w, yeni_h))
            self.resim_kutusu.configure(image=my_image, text="")  # Texti sil, resmi koy

            # Analiz butonunu aktifleştir
            if self.model:
                self.btn_analiz.configure(state="normal", fg_color=["#3B8ED0", "#1F6AA5"])

    def analiz_baslat(self):
        if not self.model or not self.secilen_resim_yolu:
            return

        self.lbl_durum.configure(text="Analiz Ediliyor...", text_color="yellow")
        self.update()  # Arayüzü tazele

        try:
            # 1. Resim hazırlığı
            img = Image.open(self.secilen_resim_yolu).convert("RGB").resize(IMG_SIZE)
            img_array = tf.keras.preprocessing.image.img_to_array(img)
            img_array = tf.expand_dims(img_array, axis=0)

            # 2. Tahmin
            preds = self.model.predict(img_array, verbose=0)[0]

            # 3. Yumuşatma (temperature)
            soft_preds = self.oranlari_yumusat(preds, TEMPERATURE)

            # 4. Sonuçları göster
            self.sonuclari_listele(soft_preds)
            self.lbl_durum.configure(text="Analiz Tamamlandı ✅", text_color="#00FF00")

        except Exception as e:
            messagebox.showerror("Hata", str(e))
            self.lbl_durum.configure(text="Hata Oluştu", text_color="red")

    def oranlari_yumusat(self, predictions, temp):
        predictions = np.clip(predictions, 1e-7, 1.0)
        logits = np.log(predictions)
        scaled_logits = logits / temp
        exp_logits = np.exp(scaled_logits)
        return exp_logits / np.sum(exp_logits)

    def sonuclari_listele(self, predictions):
        # Önce eski sonuçları temizle
        for widget in self.sonuc_paneli.winfo_children():
            widget.destroy()

        # Yüksekten düşüğe sırala
        sirali_indexler = np.argsort(predictions)[::-1]

        for i in sirali_indexler:
            sinif_adi = SINIFLAR[i]
            oran = predictions[i]
            yuzde = oran * 100

            # Kalabalık olmasın diye %1'in altındakileri gizle (kazanan hariç)
            if yuzde < 1.0 and i != sirali_indexler[0]:
                continue

            # Her sonuç için bir satır
            satir_frame = ctk.CTkFrame(self.sonuc_paneli, fg_color="transparent")
            satir_frame.pack(fill="x", pady=5)

            lbl_isim = ctk.CTkLabel(
                satir_frame, text=f"{sinif_adi}", width=100,
                anchor="w", font=("Arial", 14, "bold")
            )
            lbl_isim.pack(side="left", padx=10)

            # İlerleme çubuğu
            progress = ctk.CTkProgressBar(satir_frame, width=200)
            progress.pack(side="left", padx=10)
            progress.set(oran)  # 0.0 - 1.0 arası değer alır

            # Renk: en yüksek oran yeşil, diğerleri mavi
            if i == sirali_indexler[0]:
                progress.configure(progress_color="#00D158")
                lbl_isim.configure(text_color="#00D158")
            else:
                progress.configure(progress_color="#1F6AA5")

            lbl_yuzde = ctk.CTkLabel(satir_frame, text=f"%{yuzde:.1f}", width=50, anchor="e")
            lbl_yuzde.pack(side="left", padx=10)


if __name__ == "__main__":
    app = YemekTanimaUygulamasi()
    app.mainloop()
