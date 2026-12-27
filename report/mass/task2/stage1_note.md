# Görev 2, Aşama 1 — Belirsizlik Kavramları

Kaan Gürsu

## 1. Aleatorik ve epistemik belirsizlik

Aleatorik belirsizlik, verinin kendisinden kaynaklanan belirsizliktir (Kendall ve Gal, 2017). Bu belirsizlik, modelin eğitim verisinin çok ya da az olmasına bağlı değildir; doğrudan verideki bilginin yetersizliğinden kaynaklanır. Mamografide bunun bir örneği, bazı benign ve malign kitlelerin birbirinden ayırt edilememesidir. Kitlelerin şekil, kenar ve parlaklık bakımından birbirine çok benzemesi bu belirsizliğe yol açabilir; kesin sonuç ancak biyopsiyle ortaya konabilir. Model ne kadar çok veri görürse görsün, görüntüde bulunmayan bir bilgiyi çıkaramaz.

Epistemik belirsizlik ise modelin bilgisizliğinden kaynaklanan belirsizliktir. Model, belirli bir durumu eğitimde yeterince görmediğinde o durumda emin olamaz. Aleatorikten farkı, daha fazla ve çeşitli veriyle azaltılabilmesidir; çünkü sorun verideki bilgide değil, modelin bu bilgiyi henüz öğrenmemiş olmasındadır. Mamografide epistemik belirsizliğe örnek olarak nadir görülen kitle tipleri verilebilir. Eğitim verisinde çok az bulunan bir kitle türüyle karşılaşan model, onu tanıyacak kadar örnek görmemiş olduğu için emin olamaz. Bu tür kitlelerden daha fazla örnekle eğitildiğinde bu belirsizlik azalır.

Mamografideki bulanıklık, tek başına belirsizliğin türünü belirlemek için güvenilir bir ölçüt değildir; aynı bulanıklık iki tür belirsizliğe de yol açabilir. Bulanıklık, kitlenin kenarı gibi ayırt edici bir ayrıntıyı silmişse ve bu bilgi artık görüntüde bulunmuyorsa belirsizlik aleatoriktir; hiçbir model bu bilgiyi yoktan geri getiremez. Model eğitimde hiç bulanık görüntü görmemişse ise, bilgi hâlâ görüntüde olsa bile bu yeni durumda doğru çıkarım yapamayabilir. Bu belirsizlik epistemiktir ve model bulanık görüntülerle de eğitildiğinde azalır. Bu çalışmada test edilen model eğitimde hiç bulanık görüntü görmedi. Bu nedenle bulanık test görüntülerindeki hatalarda her iki tür belirsizlik de rol oynamış olabilir.

## 2. "%95 malign" ne anlama gelir?

Bir modelin bir kitle için verdiği "%95 malign" gibi bir olasılık, modelin kendi hesapladığı bir skordur. Bu skor, kitlenin gerçekten bu olasılıkla malign olduğunu garanti etmez; sayının ne kadar güvenilir olduğu, modelin ne kadar iyi kalibre edildiğine bağlıdır. Kalibrasyon, bir modelin verdiği olasılıkların gerçek sıklıklarla ne kadar uyuştuğunu ifade eder. Örneğin model 100 kitleye "%95 malign" dediyse ve bu kitlelerin yaklaşık %95'i gerçekten malign çıktıysa model iyi kalibre edilmiştir. Bu kitlelerin yalnızca %70'i malign çıktıysa model aşırı özgüvenlidir ve kalibrasyonu kötüdür.

Bu araştırma için önemli olan üç kavram, yani yüksek olasılık, kalibrasyon ve düşük hata oranı, farklı şeyleri ölçer. Model tek bir vakada yüksek olasılıkla emin görünse bile bu, modelin haklı olduğunu göstermez. Kalibrasyon, modelin olasılıklarının gerçek sıklıklarla uyuşup uyuşmadığını ölçer. Düşük hata oranı ise modelin genel olarak az yanlış karar verip vermediğini gösterir. Bir modelin hata oranının düşük olması, kötü kalibre edilmiş olma ihtimalini ortadan kaldırmaz; modelin kararlarının çoğu doğru olsa bile verdiği olasılıklar gerçeği yansıtmıyor olabilir.

Bu çalışmada söz konusu fark iki noktada gözlenmiştir. Birincisi, modelin olasılıklarını düzeltmek amacıyla doğrulama verisi üzerinde sıcaklıkla ölçekleme (temperature scaling) uygulanmış ve sıcaklık katsayısı T = 0,67 olarak bulunmuştur. T'nin 1'den küçük olması, modelin olasılıklarının gereğinden ılımlı, yani 0,5'e fazla yakın olduğunu göstermektedir; bu düzeltme kararları değiştirmeden yalnızca olasılıkları etkilemiştir. İkincisi, model temiz bir test görüntüsünde benign bir kitleye 0,93 kalibre edilmiş malign olasılığı atamıştır; yüksek güven düzeyine rağmen modelin çıkarımı yanlıştır.

## 3. MC Dropout, Bayes by Backprop ve conformal prediction

Dropout, eğitim sırasında nöronların rastgele bir kısmını geçici olarak devre dışı bırakarak aşırı öğrenmeyi (overfitting) azaltan bir yöntemdir. Normal koşullarda test aşamasında dropout kapatılır ve model tek bir deterministik tahmin üretir. Monte Carlo (MC) Dropout'ta ise dropout test sırasında da açık bırakılır; böylece her ileri geçişte farklı nöronlar devre dışı kalır. Aynı girdi için çok sayıda ileri geçiş yapılır (bu çalışmada 30). Tahminlerin ortalaması nihai olasılık olarak, geçişler arasındaki dağılım ise belirsizliğin ölçüsü olarak kullanılır (Gal ve Ghahramani, 2016).

Bayes by Backprop yaklaşımında her ağırlık sabit bir sayı yerine bir olasılık dağılımı olarak modellenir; bu çalışmada her ağırlık için bir ortalama ve bir standart sapmadan oluşan Gauss dağılımı öğrenilmiştir (Blundell vd., 2015). Eğitimde iki terimin toplamı en aza indirilir: tahmin hatası ve öğrenilen dağılımın önceden belirlenmiş önsel (prior) dağılımdan ne kadar uzaklaştığını ölçen Kullback-Leibler (KL) ıraksaması. Test aşamasında bu dağılımlardan ağırlık örnekleri çekilir (bu çalışmada 30) ve her örnek farklı bir tahmin üretir. Tahminlerin ortalaması nihai olasılığı, aralarındaki değişkenlik ise ağırlıklara ilişkin belirsizliği yansıtır. MC Dropout'tan farkı, belirsizliğin rastgele nöron kapatmayla değil, doğrudan ağırlıklar üzerinde öğrenilen bir dağılımla temsil edilmesidir.

MC Dropout ve Bayes by Backprop, aynı soruna farklı açılardan yaklaşan iki çözümdür: ikisi de model ağırlıklarının hangi değerleri alması gerektiğine ilişkin belirsizliği temsil etmeyi amaçlar. Her iki yaklaşım da test sırasında ağırlıkların farklı olası hâllerini örnekler ve bu hâllerin verdiği tahminlerin birbirinden ne kadar farklılaştığına bakar. Ağırlıklara ilişkin belirsizlik daha fazla veriyle azaldığından, bu iki yöntemin yakaladığı belirsizlik büyük ölçüde 1. bölümde tanımlanan epistemik belirsizliktir.

Split conformal prediction (bölünmüş uyumlu tahmin), MC Dropout ve Bayes by Backprop'tan temelden farklıdır. Bu yöntem modelin ağırlıklarına dokunmaz, örnekleme yapmaz ve modelin belirsizliğini temsil etmeye çalışmaz; bunun yerine eğitilmiş bir modelin çıktılarının üzerine eklenen bir son işlemdir (Angelopoulos ve Bates, 2021). Eğitimde ve model seçiminde kullanılmamış ayrı bir kalibrasyon kümesinde, modelin gerçek sınıfa verdiği olasılıktan bir uyumsuzluk skoru hesaplanır (bu çalışmada 1 − p(gerçek sınıf)). Bu skorlardan, hedef kapsama oranını sağlayacak bir eşik belirlenir. Test aşamasında model tek bir sınıf yerine bir tahmin kümesi döndürür: {benign}, {malign}, {benign, malign} ya da boş küme; model emin olmadığında küme büyür. Yöntemin güvencesi bir modelleme varsayımına değil, kalibrasyon ve test verisinin aynı dağılımdan geldiği varsayımına dayanır.

Bu nedenle %90 kapsama güvencesi, çok sayıda vakanın ortalaması üzerinden geçerlidir; tek bir hasta için böyle bir güvence yoktur ve söz konusu hasta, gerçek sınıfın kümede yer almadığı yaklaşık %10'luk kısma düşebilir. Güvence alt gruplar için de ayrı ayrı geçerli değildir; örneğin yüksek yoğunluklu memelerde kapsama %90'ın altında kalabilir. Ayrıca güvence, test verisinin kalibrasyon verisine benzemesine bağlıdır: görüntüler bulanıklaştığında bu varsayım bozulur ve %90 korunmayabilir. Son olarak, bu çalışmadaki kalibrasyon kümesi küçük olduğundan (84 vaka), varsayımlar sağlansa bile gözlenen kapsama %90'dan sapabilir.

## 4. make_moons deneyi

Kavramları küçük bir örnek üzerinde görmek için, iki iç içe hilal şeklinde 500 noktadan oluşan sentetik bir veri kümesi (make_moons, gürültü 0,3) kullanılmıştır. Bu veri üzerinde, ara katmanlarında 0,2 oranında dropout bulunan küçük bir sinir ağı eğitilmiştir. Eğitilen model testte önce dropout kapalı olarak tek geçişle, ardından dropout açık olarak 30 geçişle çalıştırılmış ve iki bölge karşılaştırılmıştır. Sonuçlar Şekil 1'de gösterilmiştir.

Dropout kapalı tek geçiş ile MC Dropout ortalaması neredeyse aynı karar sınırını vermiştir; MC ortalamasında sınır yalnızca biraz daha yumuşaktır. Sınıfların iç içe geçtiği karışma bölgesinde tahmin entropisi yüksek çıkmıştır (0,54; en fazla 0,69). Bu, beklendiği gibi, iki sınıfın aynı bölgede bulunmasından kaynaklanan aleatorik belirsizliğin yakalandığını gösterir.

Eğitim verisinden uzak bölgede ise 30 geçiş arasındaki fark (standart sapma) düşük kalmıştır (0,05; karışma bölgesinde 0,11). Bu bölgenin büyük kısmında model, hiç veri görmemesine rağmen hâlâ çok emin tahminler vermiş; geçişler arasındaki fark yalnızca karar sınırının uzantısı boyunca belirgin biçimde artmıştır. Beklenen, veriden uzaklaştıkça epistemik belirsizliğin artmasıydı; bu desen gözlenmemiştir. Dolayısıyla bu örnekte MC Dropout, modelin "veri görmediği" durumları güvenilir biçimde ayırt edememiştir.

![make_moons sonuçları](figs/make_moons.png)

**Şekil 1.** make_moons: dropout kapalı tahmin, MC Dropout ortalaması ve geçişler arası standart sapma.

## Kaynaklar

- Angelopoulos, A. N. ve Bates, S. (2021). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511.
- Blundell, C., Cornebise, J., Kavukcuoglu, K. ve Wierstra, D. (2015). Weight Uncertainty in Neural Networks. ICML.
- Gal, Y. ve Ghahramani, Z. (2016). Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning. ICML.
- Kendall, A. ve Gal, Y. (2017). What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision? NeurIPS.
