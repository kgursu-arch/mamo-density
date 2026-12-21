# LOCKED_RULES: CBIS-DDSM kitle sınıflandırma (Görev 1 ve Görev 2)

Yazım tarihi: 2026-12-21. Bu dosya, kitle modellerinin herhangi bir test sonucu görülmeden önce ayrı bir commit ile kilitlenir. Sonraki her sapma tarih ve gerekçesiyle `DEVIATIONS.md`'ye yazılır; bu dosya değiştirilmez.

**Kilitlemeden önce bilinenler:** test kümesinin kitle, hasta, malign ve yoğunluk sayıları ile kırpım boyutları. Doygun piksel oranına yalnızca resmi train'de bakıldı. Aynı hastaların tam mamogramları önceki yoğunluk projesinde test olarak kullanıldı; o projede kitle patolojisi tahmin edilmedi. Planlama sırasında kırpımın uzun kenarı ile malignite ilişkisine train ve testte bakıldı (yalnız boyutla AUROC: train 0.62, test 0.61). Testin subtlety dağılımı da görüldü. Hiçbir model, eşik veya kural bu bilgiye göre seçilmedi.

## 1. Veri ve etiket

- Birim: resmi CSV'lerdeki işaretlenmiş kitle, yalnızca CC (yukarıdan aşağı) görüntü, gri seviyeli kırpım. Maske modele verilmez. Bu çalışma lezyon tespiti veya tarama performansı ölçmez.
- Etiket: `MALIGNANT` = 1; `BENIGN` ve `BENIGN_WITHOUT_CALLBACK` = 0.
- Beklenen sayılar: train 607 kitle / 296 malign / 550 hasta; test 177 / 67 / 162; ortak hasta 0. Tutmazsa durulur.
- Yoğunluk model girdisi değildir. Gruplar: düşük = 1-2, yüksek = 3-4.

## 2. Bölünme

- Resmi train bir kez bölünür: `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`, tabaka = ikili etiket, grup = hasta. Satırlar CSV sırasındadır. Parça 0-2 = val, 3-5 = cal (conformal kalibrasyon), 6-19 = train.
- Beklenen: train 425 kitle (207 malign, 388 hasta); val 92 (45, 78); cal 90 (44, 84).
- Val'de 92 kitlenin tümü kullanılır. Cal hiçbir model, epoch, eşik, sıcaklık veya hiperparametre seçiminde kullanılmaz. Görev 1 cal'e dokunmaz.
- Görev 1 testi: 177 kitlenin tümü.
- Görev 2 ana cal/test analizi: hasta başına tek kırpım; en küçük `abnormality id`, eşitlikte CSV sırası. Beklenen: cal 84 (42 malign); test 162 (64 malign), düşük yoğunluk 92 (41), yüksek 70 (23).

## 3. Ön işleme ve bozulmalar

1. Kırpım içinde %0.5 ve %99.5 yüzdelikleri, doygun pikseller (65535) hariç hesaplanır; değerler [0,1]'e kırpılır, doygun pikseller 1 olur.
2. Siyah dolguyla, ortalanmış kare yapılır.
3. 224x224'e getirilir: kenar 224'ten büyükse BOX (alan ortalaması), küçükse BICUBIC. [0,1]'e kırpılır, 8 bit PNG olarak saklanır.
4. Bozulmalar bu 224x224 PNG'nin [0,1] kayan noktalı haline uygulanır. Araya yeni 8 bit yuvarlama girmez.

| Koşul | İşlem |
|---|---|
| `clean` | işlem yok |
| `blur1` | Gaussian blur, sigma 1, çekirdek 7x7, kenarda yansıtma |
| `blur2` | Gaussian blur, sigma 2, çekirdek 13x13, kenarda yansıtma |
| `res112` | BOX ile 112x112, BICUBIC ile 224x224, [0,1]'e kırpma |
| `res56` | BOX ile 56x56, BICUBIC ile 224x224, [0,1]'e kırpma |

5. Sonra 3 kanala kopyalama ve ImageNet normalizasyonu yapılır.
6. Özellik: dondurulmuş ResNet-18 (`IMAGENET1K_V1`), `eval` modu, son havuzlama çıktısı, 512 değer. Her koşul bir kez önbelleğe alınır.
7. Rastgele augmentation yoktur. Yalnızca train'in temiz görüntüleri için yatay çevrilmiş ikinci kopya kullanılır (425 + 425 satır).
8. Özellikler, 425 çevrilmemiş temiz train satırının ortalaması ve standart sapmasıyla ölçeklenir (std en az 1e-6). Aynı değerler bütün kümelere ve koşullara uygulanır.

Test özelliklerinin etiketsiz çıkarılması test değerlendirmesi sayılmaz.

## 4. Modeller

**Deterministik / MC Dropout (tek model, aynı ağırlıklar)**

- 512 ölçeklenmiş özellik -> dropout 0.3 -> tek doğrusal çıktı (logit). Ara katman yok.
- Kayıp: ağırlıksız ikili çapraz entropi (BCE). Sınıf ağırlığı yok.
- AdamW, lr 1e-3, weight decay 1e-2, batch 64, en fazla 200 epoch, sabır 20.
- Seçim: dropout kapalıyken en düşük val NLL (negatif log-olabilirlik) veren epoch.
- Deterministik tahmin: dropout kapalı, tek geçiş. MC Dropout: yalnızca dropout açık, 30 geçiş.

**Bayesçi katman (Bayes by Backprop)**

- 512 -> 1, dropout yok. Her ağırlık ve bias için bağımsız Gauss sonsalı (öğrenilen dağılım), std = softplus(rho).
- Önsel: ağırlıklar N(0, 0.088^2), bias N(0, 1). 0.088 = 2/sqrt(512); ölçekli özelliklerde başlangıç logit std'si yaklaşık 2.
- Başlangıç: sonsal ortalamalar 0, sonsal std'ler önsel std'nin yarısı.
- Kayıp: ortalama BCE + beta x KL / 425. KL kapalı formülle hesaplanır. Beta ilk 50 epoch'ta doğrusal olarak 0'dan 1'e çıkar.
- Her batch'te bir ağırlık örneği. Adam, lr 1e-3, weight decay yok, batch 64, en fazla 300 epoch, sabır 50.
- Seçim: 50. epoch'tan itibaren, sabit seed'li 30 ağırlık örneğinin ortalama olasılığıyla en düşük val NLL. Sabır da 50. epoch'tan sayılır.
- **Yedek kural:** seçilen modelin val NLL'i, bütün val'e train malign oranını veren sabit tahminin NLL'inden küçük değilse model beta üst sınırı 0.1 ile yeniden eğitilir. O zaman ana sonuç beta 0.1 modelidir, beta 1 modeli ikincil raporlanır. Karar yalnızca val ile verilir.
- Test: 30 ağırlık örneği; her örnek bütün vakalara uygulanır.

**Seed'ler:** ana eğitim ve bütün örneklemeler 42. MC maskeleri ve Bayes ağırlık örnekleri temiz ve bozuk koşulda aynı seed ile üretilir. Deterministik model ayrıca seed 0-4 ile eğitilir; bu yalnızca val'de duyarlılık kontrolüdür, bu modellerden seçim yapılmaz ve test edilmez.

## 5. Eşik ve sıcaklık

- Karar: olasılık >= t ise malign.
- t: val'deki ardışık farklı olasılıkların orta noktalarından dengeli doğruluğu (duyarlılık ve özgüllüğün ortalaması) en yüksek olan. Eşitlikte 0.5'e en yakın, yine eşitse küçük olan.
- Deterministik, MC Dropout ve Bayes için t ayrı ayrı, aynı kuralla, kendi ham ortalama olasılıklarından bulunur. Üçü de B aşamasında, test açılmadan kilitlenir.
- Temperature scaling (logit'i tek bir T sayısına bölerek kalibrasyon): deterministik modelde val NLL'i en küçük yapan T, 0.05-20 aralığında. Kalibre eşik: t_cal = sigmoid(logit(t) / T). Kararlar değişmez.
- Temperature scaling AUROC'u, kararları ve entropi sıralamasını değiştirmez. **Eşik 0.5'ten farklıysa Görev 1'deki olasılık uzaklığı sıralamasını değiştirebilir.** Görev 1'de kalibre olasılık uzaklığı ana ölçüt olarak kalır.

## 6. Görev 1 analizi

- Model: deterministik. Koşullar: beşi de. Yeniden eğitim ve yeni eşik yok.
- Ölçütler: AUROC, dengeli doğruluk, malign duyarlılığı; ayrıca özgüllük ve hata sayıları.
- Temizde doğru bulunan malign kitlelerin kaçının bozulmada yanlış negatif olduğu; ters yöndeki değişim de verilir.
- Belirsizlik: |p_cal - t_cal| küçüldükçe artar.
- İncelemeye ayrılan sayı: floor(n x oran + 0.5). 177 için %10 = 18, %20 = 35. Eşitlikte kitle anahtarının alfabetik sırası.
- Ayırma her koşulda o koşulun kendi olasılıklarıyla ve tüm testte yapılır; yoğunluk grupları bu tek seçimin dökümüdür.
- Raporlanan: karar verilen oran, kalanlarda hata oranı, incelemeye bırakılmadan yanlış negatif kalan malign sayısı. İncelemeye bırakılan vaka doğru sayılmaz.
- Rastgele karşılaştırma: aynı sayıda vaka, 1000 tekrar, ortalama ve %2.5-97.5 aralığı.
- Grafik: ayrılan oran %0-50, 5 puanlık adımlarla.
- "Zor vaka mı?": belirsizliğin hataları ayırma AUROC'u; ayrılanların kaçının gerçekten hata olduğu; belirsizlik ile CSV `subtlety` (1 = zor görünür, 5 = belirgin) arasında Spearman sıra korelasyonu; subtlety düzeyine göre hata oranı.
- Yüksek güvenli hatalar: `clean`, `blur2` ve `res56` için hatalar arasında |p_cal - t_cal| değeri en büyük 5 vaka.

## 7. Görev 2 analizi

**Aşama 1 (make_moons):** 500 nokta, gürültü 0.3, seed 42; MLP (küçük sinir ağı) 2 -> 64 -> 64 -> 1, ReLU, her ara katmandan sonra dropout 0.2; Adam, lr 1e-3, bütün veriyle 2000 adım. Dropout kapalı tek geçiş ve açık 30 geçiş. Izgara: x [-4, 5], y [-4, 4.5], adım 0.05.
- Karışma bölgesi: en yakın 20 eğitim noktasında azınlık sınıf payı >= %30 ve en yakın noktaya uzaklık <= 0.2.
- Uzak bölge: en yakın eğitim noktasına uzaklık >= 1.0.
- Ayarlar beklenen deseni elde etmek için değiştirilmez; desen çıkmazsa yazılır.

**Aşama 2 (mamografi)**

- Koşullar: `clean` ve `blur2`. Deterministik test tahminleri B'deki dosyadan okunur, yeniden çalıştırılmaz.
- Modeller: deterministik, MC Dropout, Bayes. Ana tabloda üçü de ham olasılıkla; kalibre deterministik ek satırdır.
- Ölçütler: AUROC, dengeli doğruluk, Brier skoru (olasılığın karesel hatası). Vaka bazında ortalama olasılık, entropi ve geçişler arası std kaydedilir.
- Ana belirsizlik: ortalama olasılığın entropisi. En yüksek %20 (162'de 32 vaka) incelemeye ayrılır; rastgele karşılaştırma ve eşitlik kuralı Görev 1 ile aynı.
- İkincil belirsizlikler: modelin kendi eşiğine uzaklık; geçişler arası std (MC ve Bayes). Yöntemlerin entropi sıralamaları arasındaki Spearman korelasyonu da verilir.
- **Split conformal:** deterministik modelin ham olasılığı, 84 cal vakası. Skor = 1 - p(gerçek sınıf). q = ceil((n+1) x 0.9)'uncu en küçük skor (n = 84 için 77'nci). Kümeye 1 - p(sınıf) <= q olan sınıflar girer. Temiz cal'de hesaplanan q, `blur2`'de değişmez.
- Raporlanan: kapsama (gerçek sınıfın kümede olma oranı), ortalama küme büyüklüğü, {benign}, {malign}, {benign, malign} ve boş küme sayıları; yoğunluk gruplarında örnek sayılarıyla.
- q >= 0.5 ise boş küme, q < 0.5 ise {benign, malign} matematiksel olarak imkansızdır; raporda belirtilir.
- Zaman kalırsa aynı conformal kuralı MC Dropout ortalamasına uygulanır (ikincil).
- Rapor örnekleri: (a) incelemeye ayrılan hatalardan entropisi en yüksek olan; (b) hatalardan entropisi en düşük olan; (c) conformal kümesi temizden `blur2`'ye değişenlerden malign olasılığı en çok değişen. (a) ve (b) temiz testte önce deterministik, yoksa MC, yoksa Bayes modelinden alınır. Hiç yoksa yazılır.

## 8. Güven aralıkları ve yorum

- **Ana karşılaştırma** Görev 1'de clean + %20, Görev 2'de clean + entropi %20'dir. Diğer koşul, oran ve ölçütler ikincildir. Bozulma altındaki sonuçlar "avantaj sürüyor mu" sorusu için ayrıca raporlanır, ama tek bir ikincil sonuçtan "rastgeleden iyi" genellemesi yapılmaz.
- Hasta bazlı bootstrap (hastaları yerine koyarak yeniden örnekleme), 2000 tekrar, seed 42, %2.5-97.5. Model, eşik, T ve q sabit tutulur. Temiz-bozuk ve yöntemler arası farklar eşleştirilmiş hesaplanır. Tek sınıflı örneklerde AUROC hesaplanmaz, sayısı kaydedilir.
- "Rastgeleden iyi" yalnızca kalan hata oranı rastgele aralığın %2.5 sınırının altındaysa denir.
- Farkın aralığı 0'ı içeriyorsa "fark gösterilemedi" yazılır; "fark yok" denmez.
- Yoğunluk grubu sonuçları betimseldir, kesin fark olarak yorumlanmaz.

## 9. Sıra ve test disiplini

1. A: bölünme, ön işleme, özellikler, testler.
2. make_moons notebook'u.
3. B: deterministik ve Bayes modelleri eğitilir; T ve üç eşik kilitlenir; ağırlık özetleri (SHA-256) ve değerler commit edilir. Test ancak bundan sonra açılır ve Görev 1 değerlendirilir.
4. D: cal ile q, sonra MC ve Bayes testi. Kaan, Aşama 1'i hocaya gönderdiğini söylemeden başlamaz.

- Test her model ve koşul için bir kez değerlendirilir. Test betikleri mevcut çıktının üzerine yazmayı reddeder. Hata nedeniyle tekrar gerekirse eski çıktı saklanır ve `DEVIATIONS.md`'ye yazılır.
- q hesaplanıp commit edilmeden MC, Bayes ve conformal test sonucu üretilmez.
- DICOM, PNG önbelleği, özellikler ve model ağırlıkları depoya girmez.

## 10. Baştan bilinen sınırlılıklar

- Aynı 92 val kitlesi model (epoch) seçimi, eşik ve sıcaklık için kullanılıyor; val sonuçları iyimser olabilir.
- Modelde ara katman olmadığından MC Dropout'un entropi sıralaması deterministik modele çok yakın çıkabilir. Bu durumda iki yöntem arasında fark görülmemesi, MC Dropout'un genel olarak yararsız olduğunu göstermez.
- Cal küçük (84). Varsayımlar tutsa bile 162 kişilik testte gözlenen kapsama yaklaşık %82-97 arasında oynayabilir. Dağılım değişince veya alt gruplarda %90 kapsama garanti değildir.
- Kırpımlar farklı ölçeklerle 224x224'e geldiği için aynı bozulma her kitlede farklı fiziksel boyuta denk gelir; kitlenin gerçek boyutu bilgisi de kaybolur.
- Bozulmalar yapaydır, klinik kalite etiketi değildir.
- Tek veri kümesi, dijitalleştirilmiş film ve işaretlenmiş kitleler kullanılıyor; sonuçlar taramaya genellenemez.
