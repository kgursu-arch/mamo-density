# Görev 1: Bozuk görüntüde kitle sınıflandırma ve insan incelemesi

Kaan Gürsu · ITU–ACU Mamo Akademik · TASLAK

**Model gerçekten zor vakaları mı seçiyor?** Temiz görüntülerde bunu gösteremedik. En belirsiz %20 (35 vaka) incelemeye bırakıldığında kalan vakalardaki hata oranı 0.322'den 0.289'a indi. Aynı sayıda vakayı rastgele ayırınca aralık 0.289–0.352 oldu. Sonucumuz bu aralığın alt sınırına tam eşit, altında değil; önceden koyduğumuz ölçüte göre "rastgeleden iyi" diyemiyoruz. Bu, fayda olmadığını da kanıtlamaz: azalma 0.033, %95 güven aralığı (GA) −0.011 ile 0.067.

**İkinci ana bulgu:** görüntü bozulunca kaçan malign kitleler artıyor, yanlış alarmlar azalıyor. İki değişim birbirini götürdüğü için toplam hata oranı sorunu gizliyor. Blur sigma 2'de kaçan malign 18'den 51'e çıkarken toplam hata yalnızca 0.322'den 0.345'e değişiyor.

## 1. Yöntem

**Veri.** CBIS-DDSM'deki işaretlenmiş kitlelerin gri seviyeli kırpımları, yalnızca CC (yukarıdan aşağı) görüntüler. `MALIGNANT` pozitif, `BENIGN` ve `BENIGN_WITHOUT_CALLBACK` negatif. Resmi eğitim bölümü hasta bazında ayrıldı: train 425, val (doğrulama) 92, Görev 2'ye saklanan kalibrasyon 90 kitle. Resmi test: 177 kitle, 67 malign, 162 hasta. Kümeler arasında ortak hasta yok. Çalışma lezyon tespiti veya tarama performansı ölçmüyor.

**Model.** ImageNet ağırlıklı, dondurulmuş ResNet-18; yalnızca son doğrusal katman eğitildi (dropout 0.3). Epoch, karar eşiği (0.489) ve temperature scaling katsayısı (olasılıkları kalibre eden tek sayı, T = 0.670) val'de belirlendi ve test açılmadan kilitlendi. Test her koşulda bir kez değerlendirildi.

**Bozulmalar.** 224×224 girişte, normalizasyondan önce: Gaussian blur (sigma 1 ve 2 piksel) ve çözünürlük kaybı (112 veya 56 piksele indirip 224'e geri büyütme). Model yeniden eğitilmedi, eşik değişmedi.

**İncelemeye bırakma.** Kalibre olasılığı eşiğe en yakın vakalar en belirsiz sayıldı. En belirsiz %10 (18) ve %20 (35) ayrıldı; ayrılanlar doğru sayılmadı, kalanlardan çıkarıldı. Karşılaştırma: 1000 rastgele ayırma, %2.5–97.5 aralığı. "Rastgeleden iyi" ancak kalan hata bu aralığın altındaysa denir. Ana karşılaştırma önceden temiz + %20 olarak seçildi; diğer koşul ve oranlar ikincildir. GA'lar 2000 tekrarlı, hasta bazlı bootstrap (hastaları yeniden örnekleme) ile hesaplandı.

## 2. Ana sonuçlar

| Koşul | AUROC (%95 GA) | Dengeli doğruluk (%95 GA) | Duyarlılık (%95 GA) | Kaçan malign /67 | Yanlış alarm /110 | Hata, tümü | Hata, %10 | Hata, %20 | Rastgele %20 | Kaçan, %20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Temiz | 0.741 (0.660–0.816) | 0.688 (0.617–0.756) | 0.731 (0.618–0.833) | 18 | 39 | 0.322 | 0.327 | **0.289** | **0.289–0.352** | 12 |
| Sigma 1 | 0.700 (0.614–0.779) | 0.668 (0.599–0.732) | 0.463 (0.338–0.576) | 36 | 14 | 0.282 | 0.270 | 0.275 | 0.246–0.317 | 30 |
| Sigma 2 | 0.649 (0.566–0.728) | 0.574 (0.518–0.634) | 0.239 (0.136–0.348) | 51 | 10 | 0.345 | 0.333 | 0.303 | 0.310–0.380 | 40 |
| 112 | 0.681 (0.596–0.762) | 0.612 (0.543–0.678) | 0.388 (0.267–0.506) | 41 | 18 | 0.333 | 0.302 | 0.296 | 0.296–0.366 | 29 |
| 56 | 0.671 (0.591–0.748) | 0.547 (0.502–0.594) | 0.149 (0.069–0.232) | 57 | 6 | 0.356 | 0.346 | 0.324 | 0.324–0.387 | 44 |

"Hata, %10 / %20" ve "Kaçan, %20": o oran incelemeye bırakıldıktan sonra kalan vakalarda. AUROC: rastgele seçilen bir malign kitleye benign olandan yüksek skor verme olasılığı. Dengeli doğruluk: duyarlılık ile özgüllüğün ortalaması. Karar verilen vaka oranı %10'da 0.898, %20'de 0.802.

**Bozulmanın etkisi.** Temizde doğru bulunan 49 malign kitleden sigma 1'de 20'si, sigma 2'de 34'ü, 112'de 24'ü, 56'da 39'u kaçtı. Ters yönde, temizde kaçıp bozulmada bulunanlar sırasıyla 2, 1, 1 ve 0. Duyarlılık dört koşulda da düştü ve GA'ların hiçbiri 0'ı içermiyor. Yanlış alarmlar ise 39'dan 6–18'e indi. Bu yüzden toplam hatada hiçbir koşulda temize göre fark gösterilemedi. Kitlelerin çoğu benign olduğundan her kitleye "benign" diyen bir kural bile 67/177 = 0.379 hata yapar; toplam hata tek başına yeterli bir ölçüt değil. AUROC düşüşü yalnızca sigma 2'de gösterildi: −0.091 (−0.180 ile −0.003). Diğer üç koşulda düşüş gösterilemedi; bu, etkilenmediği anlamına gelmez.

## 3. İncelemeye bırakma

![Kalan vakalarda hata oranı](figs/review_curve.png)

**Şekil 1.** İncelemeye bırakılan oran arttıkça kalan vakalardaki hata oranı. Gri bant: rastgele ayırma. Dikey eksen 0'dan başlamıyor.

**Temizde.** Belirsizliğin hataları doğrulardan ayırma AUROC'u 0.580 (0.491–0.667); aralık 0.5'i, yani şans düzeyini içeriyor. Ayrılan 35 vakanın 16'sı gerçekten hataydı, 19'u zaten doğruydu. %10'da kalan hata azalmadı (0.327). İncelemeye bırakılmadan kaçan malign 18'den 12'ye indi; rastgele ayırmada ortalama 14.5.

**Bozulmada (ikincil).** Kalan hata sigma 2 + %20'de (0.303; rastgele 0.310–0.380) ve 112 + %10'da (0.302; rastgele 0.308–0.352) rastgele aralığın altında kaldı. Belirsizliğin hataları ayırma AUROC'u sigma 2'de 0.617, 112'de 0.647, 56'da 0.645; bu üç GA 0.5'in üstünde. Bunlar çok sayıda ikincil karşılaştırmadan birkaçı; genel bir "rastgeleden iyi" sonucu çıkarmıyoruz. Pratik katkı da sınırlı: sigma 2'de %20 ayrıldıktan sonra bile 40 malign kitle kaçıyor. Temizde fayda gösterilemediği için "avantaj bozulmada sürüyor" da diyemeyiz.

**Zorlukla ilişki.** CSV'deki `subtlety` (1 = zor görünür, 5 = belirgin) ile belirsizlik arasında hiçbir koşulda ilişki gösterilemedi. Temizde Spearman sıra korelasyonu −0.105 (−0.251 ile 0.036).

## 4. Yoğunluk grupları (betimsel)

Düşük (1–2): n = 100, malign 43. Yüksek (3–4): n = 77, malign 24.

| Koşul | Düşük: AUROC | Kaçan | Temizde doğru → kaçan | Hata / %20 sonrası | Yüksek: AUROC | Kaçan | Temizde doğru → kaçan | Hata / %20 sonrası |
|---|---|---|---|---|---|---|---|---|
| Temiz | 0.751 | 12 | – | 0.300 / 0.268 | 0.731 | 6 | – | 0.351 / 0.317 |
| Sigma 1 | 0.727 | 21 | 11/31 | 0.260 / 0.262 | 0.643 | 15 | 9/18 | 0.312 / 0.293 |
| Sigma 2 | 0.680 | 31 | 20/31 | 0.350 / 0.305 | 0.592 | 20 | 14/18 | 0.338 / 0.300 |
| 112 | 0.696 | 25 | 14/31 | 0.340 / 0.298 | 0.659 | 16 | 10/18 | 0.325 / 0.293 |
| 56 | 0.701 | 36 | 24/31 | 0.390 / 0.333 | 0.634 | 21 | 15/18 | 0.312 / 0.311 |

Yoğunluk modele girdi olarak verilmedi. Yüksek yoğunlukta yalnızca 24 malign kitle var; gruplar arasındaki farkları kesin sonuç saymıyoruz.

## 5. Yüksek güvenli üç hata

![Üç yüksek güvenli hata](figs/examples.png)

**Şekil 2.** Her türde eşiğe en uzak, yani en yüksek güvenli hata. p = kalibre malign olasılığı; kalibre eşik 0.484.

- **A. Temiz, yanlış pozitif** (P_00629, sağ): benign kitle, p = 0.93. Beş koşulun hepsinde malign dendi.
- **B. Temiz, yanlış negatif** (P_00636, sağ): malign kitle, p = 0.10. Beş koşulun hepsinde kaçtı.
- **C. Blur sigma 2, yanlış negatif** (P_01546, sol): malign kitle. Temizde p = 0.37 ile zaten kaçıyordu; bulanıklıkta p = 0.02'ye indi. Karar aynı kaldı, model yanlışından daha emin oldu.

Üçü de %20 incelemeye girmedi. Sigma 2 ve 56'da en yüksek güvenli beşer hatanın hepsi kaçan malign. Eşiğe uzaklığa dayanan sıralama, modelin en emin olduğu hataları incelemeye en son gönderir.

## 6. Sınırlılıklar

- **Ana sonuç tam sınırda.** Kalan hata rastgele aralığın alt sınırına eşit; tek bir vakanın farklı sınıflanması sonucu değiştirebilirdi. Güçlü bir olumlu ya da olumsuz kanıt sayılmamalı.
- Aynı 92 val kitlesi epoch, eşik ve T seçimi için kullanıldı; val sonuçları iyimser olabilir ve eşik bu küçük kümeye bağlı.
- Kırpımlar farklı ölçeklerle 224×224'e getirildi. Aynı bozulma her kitlede farklı fiziksel boyuta denk geliyor ve kitlenin gerçek boyutu bilgisi kayboluyor.
- Bozulmalar yapay; klinik görüntü kalitesi etiketi değiller.
- Tek veri kümesi, dijitalleştirilmiş film ve önceden işaretlenmiş kitleler kullanıldı; sonuçlar taramaya genellenemez.

Kurallar: `LOCKED_RULES.md`. Tablolar ve vaka bazında tahminler: `outputs/mass/task1/`. Çalıştırma adımları: `README.md`.
