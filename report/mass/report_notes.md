# Rapor için notlar

Rapora girecek gözlemler. Kilitli kural değildir; `LOCKED_RULES.md` ve kilitli değerler değişmedi.

## Bayesçi model (2026-12-21, yalnızca val, test açılmadan önce)

- **Eşik kararsız.** Kilitli eşik 0.619: dengeli doğruluk 0.714, duyarlılık 0.556, özgüllük 0.872. Buna 0.01'den yakın bir aday daha var, 0.513: dengeli doğruluk 0.706, duyarlılık 0.667, özgüllük 0.745. Yani dengeli doğruluk neredeyse aynıyken duyarlılık 11 puan değişiyor. Kaçan malign sayısı bu seçime bağlı okunmalı. (92 kitle, 45 malign.)
- **Epoch seçimi gürültülü.** Seçilen epoch 116'nın val NLL'i 0.573; 50. epoch ve sonrasında ortalama 0.591, std 0.008. Komşu epoch 115 ve 117'de 0.587 ve 0.584. 116, gürültülü eğride tek bir dip olabilir.
