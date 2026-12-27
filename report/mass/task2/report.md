# Görev 2: Belirsizlik yöntemleri zor vakaları ayırabiliyor mu?

Kaan Gürsu · ITU–ACU Mamo Akademik · TASLAK

**Hangi yöntem zor vakaları daha iyi ayırdı?** İncelemeden sonra kalan hata ve kaçan malign sayısı açısından yöntemler arasında fark gösteremedik; görüntü bozulduğunda bir avantajın sürdüğünü de gösteremedik. En belirsiz %20 (32 vaka) incelemeye bırakıldığında temiz testte yalnızca MC Dropout rastgele ayırmadan iyi çıktı: hata 0.383'ten 0.300'e indi, rastgele aralık 0.346–0.423. Ancak yakaladığı 23 hatanın hepsi yanlış alarmdı, kaçan malign sayısı azalmadı (13 → 13) ve kalan hata deterministik modelinkinden (0.292) düşük değildi. Bir ara ölçütte ise fark var: entropinin hataları ayırma AUROC'u MC Dropout'ta deterministikten yüksek (0.691'e karşı 0.607; fark 0.084, %95 güven aralığı (GA) 0.009 ile 0.162). Ancak bu ölçüt, MC Dropout'un düşük karar eşiğinin ürettiği hatalara dayanıyor ve kalan hataya yansımıyor (bölüm 3).

**İkinci ana bulgu:** %90 hedefli conformal kümeler temizde vakaların 0.889'unu kapsadı, ama 162 vakanın 93'ünde iki sınıfı birden verdi, yani karar vermedi. Bulanıklıkta kapsama 0.809'a düştü (fark −0.080, GA −0.154 ile −0.006) ve kümeler küçüldü: model daha çok yanılırken daha emin göründü.

## 1. Yöntem

**Veri.** Görev 1 ile aynı CBIS-DDSM kitle kırpımları, bölünme ve dondurulmuş ResNet-18 özellikleri. Hasta başına bir kırpım: kalibrasyonda 84, resmi testte 162 vaka (64 malign). Koşullar: temiz ve Gaussian blur sigma 2. Hiçbir model yeniden eğitilmedi.

**Modeller.** *Deterministik:* dropout (0.3) ve tek doğrusal katman, testte dropout kapalı. *MC Dropout:* aynı ağırlıklar, dropout açık 30 geçişin ortalaması. *Bayes:* ağırlıkları için Gauss dağılımı öğrenilen doğrusal katman (Bayes by Backprop), 30 ağırlık örneğinin ortalaması. Karar eşikleri (sırasıyla 0.489, 0.437 ve 0.619) aynı kuralla doğrulama kümesinden (val) seçilip test açılmadan kilitlendi.

**Belirsizlik ve inceleme.** Ana ölçüt, ortalama olasılığın entropisidir; olasılık 0.5 iken en yüksektir. En yüksek %20 ayrıldı; ayrılanlar doğru sayılmadı, kalanlardan çıkarıldı. "Rastgeleden iyi" ancak kalan hata, 1000 rastgele ayırmanın %2.5–97.5 aralığının altındaysa denir. Ana karşılaştırma temiz + %20'dir; diğerleri ikincildir. GA'lar 2000 tekrarlı, hasta bazlı bootstrap ile hesaplandı.

**Split conformal.** Deterministik modelde skor 1 − p(gerçek sınıf); eşik, 84 kalibrasyon skorunun küçükten büyüğe 77'ncisi: q = 0.679. Skoru q'yu aşmayan sınıflar kümeye girer. q testten önce kilitlendi ve bulanıklıkta değiştirilmedi.

## 2. Ana sonuçlar

| Koşul | Model | AUROC (%95 GA) | Dengeli doğruluk (%95 GA) | Brier (%95 GA) | Kaçan malign /64 | Yanlış alarm /98 | Hata, tümü | Hata, %20 | Rastgele %20 | Kaçan, %20 |
|---|---|---|---|---|---|---|---|---|---|---|
| Temiz | Deterministik | 0.734 (0.649–0.814) | 0.681 (0.605–0.753) | 0.214 (0.188–0.241) | 18 | 35 | 0.327 | 0.292 | 0.292–0.362 | 14 |
| Temiz | MC Dropout | 0.736 (0.653–0.815) | 0.648 (0.575–0.716) | 0.213 (0.188–0.239) | 13 | 49 | 0.383 | **0.300** | 0.346–0.423 | 13 |
| Temiz | Bayes | 0.739 (0.653–0.817) | 0.684 (0.612–0.751) | 0.207 (0.179–0.237) | 32 | 13 | 0.278 | 0.246 | 0.246–0.308 | 19 |
| Temiz | Deterministik (kalibre) | 0.734 (0.649–0.814) | 0.681 (0.605–0.753) | 0.219 (0.184–0.254) | 18 | 35 | 0.327 | – | – | – |
| Sigma 2 | Deterministik | 0.626 (0.534–0.710) | 0.556 (0.501–0.616) | 0.234 (0.199–0.273) | 51 | 9 | 0.370 | **0.323** | 0.331–0.408 | 39 |
| Sigma 2 | MC Dropout | 0.629 (0.541–0.714) | 0.587 (0.525–0.654) | 0.231 (0.197–0.268) | 45 | 12 | 0.352 | 0.331 | 0.315–0.385 | 41 |
| Sigma 2 | Bayes | 0.663 (0.576–0.747) | 0.573 (0.528–0.621) | 0.215 (0.191–0.240) | 54 | 1 | 0.340 | 0.323 | 0.300–0.377 | 41 |
| Sigma 2 | Deterministik (kalibre) | 0.626 (0.534–0.710) | 0.556 (0.501–0.616) | 0.252 (0.208–0.301) | 51 | 9 | 0.370 | – | – | – |

"Hata, %20" ve "Kaçan, %20": inceleme sonrası kalan vakalarda. Kalın: rastgele aralığın altında. Brier: olasılığın karesel hatası, düşük olması iyidir. AUROC: malign kitleye benign olandan yüksek skor verme olasılığı. Dengeli doğruluk: duyarlılık ile özgüllüğün ortalaması. Kalibre model aynı kararları verir; yalnızca olasılıkları farklıdır.

**Performans.** AUROC'ta yöntemler arasında fark gösterilemedi. Bulanıklıkta üçünün de AUROC'u düştü: deterministik −0.108, MC Dropout −0.107, Bayes −0.076; GA'ların hiçbiri 0'ı içermiyor.

**Bayes'in düşük hatası yanıltıcı olabilir.** Temizde en düşük hata 0.278 ile Bayes'te, ama 64 malign kitlenin 32'sini kaçırdı; deterministik 18, MC Dropout 13 kaçırdı. Bu, yüksek eşiğiyle (0.619) uyumlu ve o eşik val'de kararsızdı: 0.513 neredeyse aynı dengeli doğruluğu veriyordu (0.706'ya karşı 0.714), duyarlılık ise 0.556 yerine 0.667 oluyordu. Hata ve kaçan malign sayısı bu seçime bağlı okunmalı.

## 3. İncelemeye bırakma

**Temizde.** Deterministik ve Bayes'te kalan hata rastgele aralığın alt sınırına tam eşit; "rastgeleden iyi" diyemiyoruz, faydasız olduklarını da söyleyemeyiz. İnceleme sonrası hatada yöntemler arasında fark gösterilemedi: MC Dropout − deterministik 0.008 (−0.008 ile 0.038), Bayes − deterministik −0.046 (−0.123 ile 0.023).

**MC Dropout neden rastgeleden iyi çıktı?** Entropi sıralaması deterministikle neredeyse aynı (Spearman 0.992). Fark düşük karar eşiğinden (0.437) geliyor: model 0.5 civarındaki belirsiz vakalara "malign" diyor, bunların çoğu benign ve entropi tam bu bölgeyi ayırıyor. Entropinin hataları ayırma AUROC'u da MC Dropout'ta daha yüksekti (0.691'e karşı 0.607; fark 0.084, 0.009 ile 0.162); bu ölçüt de aynı eşiğin ürettiği hatalara dayanıyor. Eşiğe uzaklık veya geçişler arası standart sapma kullanılınca MC Dropout temizde rastgeleden iyi değildi.

**Test sonrası, keşif amaçlı (kilitli analizde yok).** Aynı MC olasılıklarına deterministik eşik uygulanınca hata 0.340'tan 0.292'ye iniyor, yani deterministiğe (0.327 → 0.292) çok yakın; bu, eşik açıklamasını destekliyor. İnceleme sonrası kaçan malign sayısında da yöntemler arasında fark gösterilemedi: temizde MC Dropout − deterministik −1 (−4 ile 2), Bayes − deterministik 5 (−1 ile 12), Bayes − MC Dropout 6 (0 ile 12; tam sınırda).

**Yakalanan hatanın türü.** Bayes'te durum tersti: yakalanan 13 hatanın hepsi kaçan maligndi (32 → 19). Entropi 0.5 civarını seçtiği için, hangi tür hatanın yakalanacağı büyük ölçüde modelin eşiğine bağlı.

**Bulanıklıkta (ikincil).** MC Dropout'un avantajının sürdüğü gösterilemedi: kalan hata 0.331, rastgele 0.315–0.385. Yalnızca deterministik model aralığın altında kaldı (0.323; 0.331–0.408), ama temizde avantajı gösterilemediği için "sürüyor" diyemeyiz. İncelemeden sonra bile üç yöntemde 39–41 malign kitle kaçıyor.

## 4. Conformal kümeler

| Koşul | Yoğunluk | n (malign) | Kapsama (%95 GA) | Ortalama küme | {benign} | {malign} | {benign, malign} | Boş |
|---|---|---|---|---|---|---|---|---|
| Temiz | Tümü | 162 (64) | 0.889 (0.840–0.932) | 1.57 | 29 | 40 | 93 | 0 |
| Temiz | Düşük | 92 (41) | 0.891 (0.824–0.951) | 1.55 | 17 | 24 | 51 | 0 |
| Temiz | Yüksek | 70 (23) | 0.886 (0.806–0.957) | 1.60 | 12 | 16 | 42 | 0 |
| Sigma 2 | Tümü | 162 (64) | 0.809 (0.747–0.864) | 1.36 | 99 | 4 | 59 | 0 |
| Sigma 2 | Düşük | 92 (41) | 0.826 (0.747–0.898) | 1.42 | 50 | 3 | 39 | 0 |
| Sigma 2 | Yüksek | 70 (23) | 0.786 (0.687–0.877) | 1.29 | 49 | 1 | 20 | 0 |

q ≥ 0.5 olduğu için boş küme matematiksel olarak imkansızdır. Bulanıklıkta ortalama küme 1.57'den 1.36'ya indi (fark −0.210, −0.321 ile −0.111); {malign} kümesi 40'tan 4'e düştü, {benign} 29'dan 99'a çıktı. %90 güvencesi, kalibrasyon ve test verisinin aynı dağılımdan gelmesine dayanır; bulanıklık bunu bozar. Yoğunluk grupları betimseldir, aralarındaki farkları kesin sonuç saymıyoruz. Aynı kural MC Dropout ortalamasına uygulanınca (ikincil) sonuç benzerdi: kapsama 0.907'den 0.815'e indi.

## 5. Üç örnek

![Üç örnek](figs/examples.png)

**Şekil 1.** Kilitli kurallarla seçilen vakalar. p = deterministik modelin ham malign olasılığı. Üçü de benign.

- **A. Belirsizlikle yakalanan hata** (P_00126, sağ): p = 0.508, yanlış alarm. Entropisi en yüksek hata; incelemeye ayrıldı.
- **B. Yüksek güvenli hata** (P_00629, sağ): p = 0.850, yanlış alarm. Entropisi en düşük hata; incelemeye ayrılmadı.
- **C. Kümesi değişen vaka** (P_00928, sağ): bulanıklıkta p 0.774'ten 0.097'ye, küme {malign}'den {benign}'e geçti. Burada küme doğru sınıfa döndü, ama bu bulanıklığın yararlı olduğunu göstermez. Kümesi değişen toplam 97 vaka var; testin genelinde 25 vaka gerçek sınıfını kümeden kaybetti, 12 vaka kazandı.

## 6. Sınırlılıklar

- **MC Dropout karşılaştırması dar.** Ara katman olmadığı için MC Dropout deterministik modele çok benziyor. Buradaki sonuç, yöntemin genel olarak yararsız olduğunu göstermez.
- **Kalibrasyon kümesi küçük (84).** Varsayımlar tutsa bile 162 vakada kapsama yaklaşık %82–97 arasında oynayabilir.
- **Üç eşik de aynı 92 val kitlesinden seçildi**; model seçimi ve sıcaklık da aynı kümeyi kullandı. Yöntemler arası hata farkları kısmen bu eşiklerin farkıdır.
- Ana karşılaştırma üç model için ayrı yapıldı; tek bir olumlu sonuç bu yüzden de temkinli okunmalı.
- Bozulma yapay ve her kitlede farklı fiziksel boyuta denk geliyor. Tek veri kümesi ve önceden işaretlenmiş kitleler kullanıldı; sonuçlar taramaya genellenemez.
- **Sapma kaydı** (`DEVIATIONS.md`): bu aşama, planlanan sıranın aksine Aşama 1 teslim edilmeden başlatıldı. Hiçbir kural, değer veya analiz değişmedi.

Kurallar: `LOCKED_RULES.md`. Tablolar ve vaka bazında tahminler: `outputs/mass/task2/test/`. Çalıştırma adımları: `README.md`.
