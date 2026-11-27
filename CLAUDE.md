# CLAUDE.md — mamo-density

## Kullanıcı
- Kaan, ITU–Binghamton çift diploma, Bilişim Sistemleri Mühendisliği 3. sınıf.
- ITU–Acıbadem mamografi AI araştırma grubu (meme tarafı).

## İletişim
- Türkçe yanıt ver. Çok kısa, adım adım, kısa açıklamalar.
- Gereksiz övgü yok. Dürüst ol.
- Her kısaltma/teknik terimi ilk kullanımda sade dille açıkla.

## Kurallar
1. Her yanıta `pwd` kontrolüyle başla.
2. Kod yazmadan veya bir şey kurmadan önce plan göster, onay bekle.
3. Testler/kontroller geçmeden git commit yok.
4. DICOM dosyaları ve `data/` asla commit edilmez.
5. VLM prompt'u / değerlendirme listeleri dondurulduktan sonra asla değiştirilmez; her sapma gerekçesiyle `DEVIATIONS.md`'ye yazılır.

## Proje özeti
- Görev 1: CBIS-DDSM (Mass-Training + Mass-Test, full mammogram, sadece CC) üzerinde ResNet-18 (ImageNet, sadece head eğitimi) ile yoğunluk sınıflandırma: 1–2 → 0 (düşük), 3–4 → 1 (yüksek). `breast_density` alanı kullanılır (BI-RADS/patoloji değil).
- Görev 2: Qwen3-VL-2B-Instruct, fine-tuning yok; 40 görüntü (20/20), gri görüntü kontrolü, 20 çift × 2 sıra testi.
- Ham DICOM'lar repo DIŞINDA (ayrı indirme klasörü).

## Donanım
- Windows 11, RTX 5070 12 GB. PyTorch cu128 build gerekli (eski build'ler "no kernel image" hatası verir).

## Takvim
- Başlangıç: Cuma 2026-11-27. Sunum + teslim: Çarşamba 2026-12-02.
- Gün kayarsa hemen söyle ve neyin sıkıştırılacağını öner.
- Tek yedek plan: VLM çalışmazsa Görev 1 tam teslim + denenenlerin dokümantasyonu.
