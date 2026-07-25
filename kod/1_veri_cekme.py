"""
1. ADIM: VERİ TOPLAMA
Bing Görseller üzerinden belirtilen kategoriler için otomatik resim indirir.
İndirilen resimler proje kökündeki 'veri_setim' klasörüne kaydedilir.
"""

from bing_image_downloader import downloader
import os

# ================== AYARLAR ==================
# Proje kök klasörü (bu dosyanın bir üst dizini)
PROJE_KOKU = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CIKTI_KLASORU = os.path.join(PROJE_KOKU, "veri_setim")


def dataset_olustur():
    # İndirilecek kategoriler ve her biri için limit
    kategoriler = [
        "hamburger", "pizza", "ice cream", "sushi", "baklava",
        "cup cakes", "french fries", "hot dog", "onion rings", "waffles"
    ]
    limit_sayisi = 1500  # Her kategori için hedef resim sayısı

    print(f"İşlem başlıyor... Her kategori için {limit_sayisi} resim indirilecek.")

    for kategori in kategoriler:
        print(f"\n--- {kategori} indiriliyor ---")

        try:
            downloader.download(
                query=kategori,                # Aranacak kelime
                limit=limit_sayisi,            # İndirilecek resim sayısı
                output_dir=CIKTI_KLASORU,      # Kaydedilecek ana klasör
                adult_filter_off=True,         # Yetişkin içerik filtresi (veriyi kısıtlamasın diye kapalı)
                force_replace=False,           # Aynı dosya varsa üzerine yazma
                timeout=60,                    # Bağlantı zaman aşımı süresi
                verbose=True                   # İndirme detaylarını ekrana yaz
            )
            print(f"Tamamlandı: {kategori}")

        except Exception as e:
            print(f"Hata oluştu ({kategori}): {e}")

    print("\n\nTüm indirme işlemleri tamamlandı!")
    print(f"Dosyalar '{CIKTI_KLASORU}' klasöründe bulunabilir.")


if __name__ == "__main__":
    dataset_olustur()
