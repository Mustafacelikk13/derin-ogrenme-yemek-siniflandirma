"""
2. ADIM: VERİ TEMİZLEME
İnternetten inen resimler her zaman temiz gelmez. Bu script:
  - RGB olmayan resimleri (RGBA, Grayscale, CMYK) RGB'ye çevirir
  - Şeffaf (transparan) resimleri beyaz arka plana yapıştırır
  - Açılamayan / bozuk dosyaları siler
"""

import os
from PIL import Image
from PIL import ImageFile

# Büyük veya yarım kalmış dosyalar hata vermesin diye ayar
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ================== AYARLAR ==================
# Proje kök klasörü (bu dosyanın bir üst dizini)
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERI_SETI_YOLU = os.path.join(PROJE_KOKU, "veri_setim")


def veriyi_rgb_yap_ve_temizle(ana_klasor):
    print(f"🧹 Temizlik Başlıyor: {ana_klasor}")

    duzeltilen = 0
    silinen = 0
    toplam = 0

    # Tüm alt klasörleri gez
    for root, dirs, files in os.walk(ana_klasor):
        for file in files:
            if not file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp')):
                continue

            dosya_yolu = os.path.join(root, file)
            toplam += 1

            try:
                img = Image.open(dosya_yolu)

                # 1. Durum: Resim RGB değilse (Örn: RGBA, Grayscale, CMYK)
                if img.mode != 'RGB':
                    print(f"   🛠️ Düzeltiliyor ({img.mode} -> RGB): {file}")

                    # Şeffaf resimleri beyaz arka plana yapıştırarak RGB yap
                    rgb_img = Image.new("RGB", img.size, (255, 255, 255))
                    if img.mode == 'RGBA':
                        rgb_img.paste(img, mask=img.split()[3])  # Şeffaflığı maske olarak kullan
                    else:
                        rgb_img.paste(img)

                    # Eski dosyayı RGB olarak üzerine kaydet (JPG formatında)
                    # Dosya uzantısını da .jpg yapalım ki standart olsun
                    yeni_isim = os.path.splitext(dosya_yolu)[0] + ".jpg"
                    rgb_img.save(yeni_isim, 'JPEG', quality=95)

                    # Eğer uzantı değiştiyse eskisini sil (örn: .png idi .jpg oldu)
                    if dosya_yolu != yeni_isim:
                        os.remove(dosya_yolu)

                    duzeltilen += 1

                # 2. Durum: Resim RGB ama dosya bozuk mu diye force load yapalım
                else:
                    img.load()

            except Exception as e:
                print(f"   ❌ BOZUK DOSYA SİLİNİYOR: {file} - Hata: {e}")
                try:
                    img.close()  # Dosyayı serbest bırak
                    os.remove(dosya_yolu)
                    silinen += 1
                except Exception:
                    print("   ⚠️ Dosya silinemedi (Kullanımda olabilir).")

    print("\n" + "=" * 30)
    print("🏁 İŞLEM TAMAMLANDI")
    print(f"📂 Toplam Taranan    : {toplam}")
    print(f"✅ Formatı Düzeltilen: {duzeltilen}")
    print(f"🗑️ Bozuk Silinen     : {silinen}")
    print("=" * 30)


if __name__ == "__main__":
    veriyi_rgb_yap_ve_temizle(VERI_SETI_YOLU)
