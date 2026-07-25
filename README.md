<h1 align="center">🍔 Derin Öğrenme ile Yemek Sınıflandırma</h1>

<p align="center">
  <b>EfficientNetB0 tabanlı, 10 sınıflı yemek tanıma sistemi</b><br>
  Veri toplamadan masaüstü uygulamasına kadar uçtan uca bir bilgisayarlı görü projesi.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Model-EfficientNetB0-4285F4?style=flat-square" alt="Model">
  <img src="https://img.shields.io/badge/Do%C4%9Fruluk-%2594.26-brightgreen?style=flat-square" alt="Doğruluk">
  <img src="https://img.shields.io/badge/Lisans-MIT-yellow?style=flat-square" alt="Lisans">
</p>

---

## 📖 Proje Hakkında

Bir yemek fotoğrafı verildiğinde bunun **hangi yemek olduğunu** tahmin eden bir yapay zekâ modeli.

Proje sadece "model eğitmek"ten ibaret değil; gerçek bir makine öğrenmesi projesinin
tüm aşamalarını içeriyor:

> **Veri toplama → Veri temizleme → Kopya ayıklama → Model eğitimi → Test → Masaüstü uygulaması**

Sıfırdan veri seti oluşturuldu, internetten inen ~15.000 görsel elden geçirilerek
bozuk, formatı hatalı ve birbirinin kopyası olan görseller ayıklandı. Kalan temiz veriyle
**transfer learning** ve **fine-tuning** yapılarak %94'ün üzerinde doğruluğa ulaşıldı.

---

## 🍽️ Tanınan Sınıflar

| | Sınıf | Türkçe | Görsel Sayısı |
|:--:|:--|:--|--:|
| 🍔 | `Hamburger` | Hamburger | 1.028 |
| 🍦 | `Ice_Cream` | Dondurma | 990 |
| 🍕 | `Pizza` | Pizza | 1.018 |
| 🍣 | `Sushi` | Suşi | 901 |
| 🍯 | `baklava` | Baklava | 962 |
| 🧁 | `cup_cakes` | Kapkek | 993 |
| 🍟 | `french_fries` | Patates Kızartması | 996 |
| 🌭 | `hot_dog` | Sosisli Sandviç | 983 |
| 🧅 | `onion_rings` | Soğan Halkası | 998 |
| 🧇 | `waffles` | Waffle | 994 |

> Eğitim anında veri seti **9.930 görselden** oluşuyordu → **7.944 eğitim** / **1.986 doğrulama** (%80 / %20).

---

## 📊 Sonuçlar

<p align="center">
  <img src="egitim_ciktilari/egitim_grafikleri.png" alt="Eğitim grafikleri" width="100%">
</p>

| Metrik | Değer |
|:--|:--|
| 🎯 **En iyi doğrulama doğruluğu** | **%94,26** |
| 📉 En iyi doğrulama kaybı (`val_loss`) | 0,2772 |
| 🏋️ Eğitim doğruluğu | %99,47 |
| ⏱️ Toplam epoch | 29 (Early Stopping ile durdu) |
| 💾 En iyi ağırlıkların alındığı epoch | 23 |
| 🧠 Model boyutu | ~50 MB |

Soldaki grafikte turuncu çizginin (doğrulama başarısı) yeşil kesikli çizgiden
(fine-tuning başlangıcı) sonra yükselmesi, ince ayar aşamasının işe yaradığını gösteriyor.

---

## 🏗️ Model Mimarisi ve Eğitim Stratejisi

Model, ImageNet üzerinde önceden eğitilmiş **EfficientNetB0** üzerine kuruldu:

```
EfficientNetB0 (ImageNet ağırlıkları, include_top=False)
        ↓
GlobalAveragePooling2D
        ↓
BatchNormalization
        ↓
Dense(256, relu)
        ↓
Dropout(0.4)
        ↓
Dense(10, softmax)
```

Eğitim **iki aşamada** yapıldı:

### 🔒 Aşama 1 — Kaba Eğitim (10 epoch)
EfficientNetB0'ın tüm katmanları **donduruldu**, sadece yeni eklenen sınıflandırma
başlığı `learning_rate=0.001` ile eğitildi. Böylece rastgele başlatılmış katmanın
büyük gradyanları, hazır öğrenilmiş özellikleri bozmadan oturdu.

### 🔓 Aşama 2 — İnce Ayar / Fine-Tuning (19 epoch)
Tüm ağ çözüldü ve `learning_rate=1e-5` gibi çok düşük bir değerle eğitime devam edildi.

> ⚠️ **Kritik detay:** Fine-tuning sırasında `BatchNormalization` katmanları
> **dondurulmuş bırakıldı**. Aksi hâlde küçük batch'lerde hareketli ortalama
> istatistikleri bozulur ve model çöker. Bu, EfficientNet ailesinde en sık yapılan hatadır.

### 🎛️ Kullanılan Teknikler

| Teknik | Amaç |
|:--|:--|
| **Data Augmentation** | Flip, döndürme, zoom, kontrast, parlaklık — ezberi (overfitting) azaltır |
| **EarlyStopping** (patience=6) | Model iyileşmeyi bırakınca eğitimi durdurur, en iyi ağırlıkları geri yükler |
| **ReduceLROnPlateau** | Gelişme durunca öğrenme oranını 1/5'e düşürür |
| **ModelCheckpoint** | Sadece en iyi `val_loss` değerini veren modeli diske yazar |
| **Temperature Scaling** | Modelin aşırı özgüvenli (%99,9) çıktılarını okunabilir oranlara yumuşatır |

---

## 🌡️ Temperature Scaling Nedir?

Fine-tuning sonrası model neredeyse her tahmine **%99,9** verir. Bu sayı gerçek
güveni yansıtmaz, sadece "kazananı" gösterir. Sıcaklık ölçekleme, olasılıkları
logaritmaya alıp bir `T` katsayısına bölerek dağılımı yumuşatır:

```
softmax( log(p) / T )
```

| Sıcaklık (T) | Örnek Çıktı |
|:--:|:--|
| 1.0 | Pizza %99,9 · Hamburger %0,1 |
| **2.0** | **Pizza %82,4 · Hamburger %11,3** ← *projede kullanılan* |
| 3.0 | Pizza %61,8 · Hamburger %24,7 |

Böylece arayüzde "model bu ikisi arasında kararsız kalmış" bilgisi görülebiliyor.

---

## 🖥️ Masaüstü Uygulaması

`CustomTkinter` ile yazılmış koyu temalı bir arayüz:

- 📁 Bilgisayardan resim seçme
- 🖼️ Seçilen resmi en-boy oranını koruyarak önizleme
- 📊 Tüm sınıflar için renkli ilerleme çubuklarıyla güven oranları
- 🟢 En yüksek tahmin yeşil, diğerleri mavi
- ⚡ Model arka planda ayrı bir thread'de yüklenir → arayüz donmaz

---

## 📂 Proje Yapısı

```
derin-ogrenme-yemek-siniflandirma/
│
├── kod/
│   ├── 1_veri_cekme.py                  # Bing'den otomatik görsel indirme
│   ├── 2_veri_temizleme.py              # RGB'ye çevirme + bozuk dosya temizliği
│   ├── 3_benzerlik_yakalama.py          # pHash ile kopya görsel ayıklama
│   ├── 4_model_egitme_EfficientNetB0.py # Transfer learning + fine-tuning
│   ├── 5_model_test_etme.py             # Klasördeki resimleri toplu test etme
│   └── 6_arayuz.py                      # CustomTkinter masaüstü uygulaması
│
├── egitilmis_modeller/
│   └── yemek_modeli_10sinif_efficientnetB0.keras   # Eğitilmiş model (~50 MB)
│
├── egitim_ciktilari/
│   ├── egitim_grafikleri.png            # Doğruluk / kayıp grafikleri
│   ├── egitim_logu.txt                  # Ham eğitim konsol çıktısı
│   └── benzerlik_temizleme_logu.txt     # Kopya ayıklama çıktısı
│
├── requirements.txt
├── .gitignore
└── README.md
```

> 📌 **Veri seti repoda yok.** ~800 MB boyutunda olması ve görsellerin telif
> durumunun belirsiz olması nedeniyle dahil edilmedi. `kod/1_veri_cekme.py`
> ile kendi veri setinizi oluşturabilirsiniz.

---

## 🚀 Kurulum ve Kullanım

### 1️⃣ Depoyu klonlayın

```bash
git clone https://github.com/Mustafacelikk13/derin-ogrenme-yemek-siniflandirma.git
cd derin-ogrenme-yemek-siniflandirma
```

### 2️⃣ Sanal ortam oluşturun (önerilir)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3️⃣ Gereksinimleri kurun

```bash
pip install -r requirements.txt
```

### 4️⃣ Uygulamayı çalıştırın

```bash
python kod/6_arayuz.py
```

Model dosyası depoda hazır geldiği için **eğitim yapmanıza gerek yok** — resim seçip
"Analiz Et" demeniz yeterli. ✅

---

## 🔁 Modeli Sıfırdan Eğitmek İsterseniz

Aşağıdaki adımları **sırasıyla** çalıştırın:

```bash
# 1. Görselleri indir (uzun sürer)
python kod/1_veri_cekme.py

# 2. Bozuk / hatalı formatlı görselleri temizle
python kod/2_veri_temizleme.py

# 3. Birbirinin kopyası olan görselleri ayıkla
python kod/3_benzerlik_yakalama.py

# 4. Modeli eğit
python kod/4_model_egitme_EfficientNetB0.py
```

Veri seti şu yapıda olmalıdır — klasör isimleri otomatik olarak sınıf isimleri olur:

```
veri_setim/
├── Hamburger/
├── Ice_Cream/
├── Pizza/
└── ... (her sınıf için bir klasör)
```

Toplu test için proje kökünde bir `test/` klasörü oluşturup içine resim atın:

```bash
python kod/5_model_test_etme.py
```

---

## 🧪 Neler Öğrenildi?

- 🧹 **Veri kalitesi, model mimarisinden önce gelir.** İnternetten inen görsellerin
  önemli bir kısmı bozuk, tekrarlı veya alakasızdı. Kopyaları ayıklamak doğrulama
  başarısını gerçekçi hâle getirdi.
- 🔒 Fine-tuning sırasında `BatchNormalization` katmanlarını dondurmak şart.
- 📈 Eğitim doğruluğu %99'a çıkarken doğrulama doğruluğunun %94'te sabitlenmesi,
  augmentation'a rağmen bir miktar ezber olduğunu gösteriyor — daha çeşitli veriyle
  bu fark kapatılabilir.
- 🌡️ Yüksek softmax değeri, yüksek güven anlamına gelmez. Temperature scaling
  sonuçları kullanıcıya çok daha dürüst bir şekilde sunuyor.

---

## 🛣️ Gelecek Planları

- [ ] Sınıf sayısını artırmak (özellikle Türk mutfağı: kebap, lahmacun, mantı, künefe)
- [ ] EfficientNetB1 / B2 ve ConvNeXt ile karşılaştırma
- [ ] Web arayüzü (Flask / Streamlit)
- [ ] Mobil için TensorFlow Lite dönüşümü
- [ ] Tahmin edilen yemeğin kalori bilgisini gösterme

---

## ⚖️ Lisans

Bu proje **MIT Lisansı** ile yayınlanmıştır — bkz. [LICENSE](LICENSE).

Veri seti arama motoru üzerinden toplanmış görsellerden oluştuğu için depoya dahil
edilmemiştir. Görsellerin telif hakları ilgili sahiplerine aittir ve proje yalnızca
**eğitim ve araştırma** amaçlıdır.

---

<p align="center">
  ⭐ Proje işine yaradıysa yıldız vermeyi unutma!
</p>
