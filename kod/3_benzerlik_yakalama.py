"""
3. ADIM: TEKRAR EDEN RESİMLERİ AYIKLAMA
Arama motorundan inen resimlerin çoğu birbirinin aynısı ya da çok benzeri çıkar.
Aynı resmin eğitim setinde defalarca bulunması modeli ezberlemeye iter (overfitting).

Bu script perceptual hash (pHash) kullanarak görsel olarak benzer resimleri bulur,
kopyaları siler ve kalan resimleri 1'den başlayarak yeniden numaralandırır.
"""

import os
import uuid
import imagehash
from PIL import Image

# ================== AYARLAR ==================
# Proje kök klasörü (bu dosyanın bir üst dizini)
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANA_KLASOR_YOLU = os.path.join(PROJE_KOKU, "veri_setim")

# Hash farkı bu değerin altındaysa "aynı resim" kabul edilir.
# Düşük değer = daha katı (sadece birebir kopyalar silinir)
# Yüksek değer = daha agresif (benzer resimler de silinir)
BENZERLIK_ESIGI = 5


def benzerleri_temizle(klasor_yolu):
    print(f"\n📂 İşleniyor: {klasor_yolu}")

    resimler = sorted([
        f for f in os.listdir(klasor_yolu)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))
    ])

    if not resimler:
        print("   ⚠️ Bu klasörde resim yok.")
        return

    tutulacak_resimler = {}  # {dosya_adi: hash_degeri}
    silinecekler = []

    print("   🔍 Benzerlik taraması yapılıyor...")
    for resim_adi in resimler:
        dosya_yolu = os.path.join(klasor_yolu, resim_adi)
        try:
            with Image.open(dosya_yolu) as img:
                resim_hash = imagehash.phash(img)

            is_duplicate = False
            for mevcut_ad, mevcut_hash in tutulacak_resimler.items():
                fark = resim_hash - mevcut_hash
                if fark <= BENZERLIK_ESIGI:
                    print(f"   ❌ Siliniyor (Benzer): {resim_adi} <--> {mevcut_ad} (Fark: {fark})")
                    silinecekler.append(dosya_yolu)
                    is_duplicate = True
                    break

            if not is_duplicate:
                tutulacak_resimler[resim_adi] = resim_hash

        except Exception as e:
            print(f"   ⚠️ Hata (Okunamadı): {resim_adi} -> {e}")

    for sil_yolu in silinecekler:
        try:
            os.remove(sil_yolu)
        except Exception as e:
            print(f"   Silinemedi: {e}")

    print(f"   ✅ Toplam {len(silinecekler)} benzer resim silindi.")


def yeniden_isimlendir(klasor_yolu):
    """Silme işleminden sonra kalan resimleri 1.jpg, 2.jpg ... şeklinde sıralar."""
    print("   🏷️  Yeniden isimlendiriliyor...")

    resimler = sorted([
        f for f in os.listdir(klasor_yolu)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ])

    # Önce geçici isimler veriyoruz ki "2.jpg zaten var" çakışması olmasın
    temp_names = []
    for resim in resimler:
        eski_yol = os.path.join(klasor_yolu, resim)
        uzanti = os.path.splitext(resim)[1]
        yeni_gecici_isim = f"temp_{uuid.uuid4()}{uzanti}"
        yeni_yol = os.path.join(klasor_yolu, yeni_gecici_isim)
        os.rename(eski_yol, yeni_yol)
        temp_names.append(yeni_yol)

    sayac = 1
    for temp_yol in temp_names:
        uzanti = os.path.splitext(temp_yol)[1]
        final_isim = f"{sayac}{uzanti}"
        final_yol = os.path.join(klasor_yolu, final_isim)
        os.rename(temp_yol, final_yol)
        sayac += 1

    print(f"   ✅ İsimlendirme tamamlandı. Son dosya: {sayac - 1}")


if __name__ == "__main__":
    if not os.path.exists(ANA_KLASOR_YOLU):
        print(f"❌ HATA: Klasör bulunamadı -> {ANA_KLASOR_YOLU}")
    else:
        alt_klasorler = [f.path for f in os.scandir(ANA_KLASOR_YOLU) if f.is_dir()]
        print(f"🚀 Toplam {len(alt_klasorler)} klasör işlenecek...")

        for klasor in alt_klasorler:
            benzerleri_temizle(klasor)
            yeniden_isimlendir(klasor)

        print("\n🏁 TÜM İŞLEMLER BİTTİ!")
