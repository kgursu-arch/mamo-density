# Notes (all detail lives here)

Hand-written notes are in Turkish; auto-generated sections (between `<!-- BEGIN/END -->`) are updated by `src/prepare_labels.py` and `src/preprocess.py`.

## Run details (step → outputs)

| # | Command (`venv\Scripts\python ...`) | Outputs |
|---|---|---|
| 1 | `src\prepare_labels.py` | `splits/split.csv`, `outputs/split_counts.csv`, `outputs/data_flow.csv`, `outputs/exclusions.csv` |
| 2 | `src\preprocess.py --raw C:\cbis-ddsm-raw` | `data/cache_224/`, `data/cache_512/` (git-ignored), `outputs/dicom_map.csv`, `outputs/preprocess_log.csv`; re-runnable, skips done images |
| 3 | `src\inspect_samples.py --splits train,val` and `... --n-per-class 20 --name inspect_text_40 --splits train,val` | `outputs/inspect/` |
| 4 | `src\train_cnn.py` | `outputs/checkpoints/` (git-ignored), `outputs/cnn_train_log.csv`, `cnn_config.json` (incl. checkpoint SHA-256), `cnn_val_predictions.csv`, `cnn_curves.png` |
| 5 | `src\eval_cnn.py` | **test, once**: `outputs/cnn_test_metrics.json` (bootstrap CIs, majority baseline), `cnn_test_predictions.csv`, `cnn_test_confusion_matrix.*`, `outputs/errors/` |
| 6 | `src\select_vlm_eval.py` | `splits/vlm_eval_40.csv`, `splits/pairs_20.csv` (from `split.csv` only) |
| 7 | `src\vlm_official_example.py`, `src\vlm_smoke.py` | `outputs/dev/vlm_smoke/` (validation only) |
| 8 | `src\run_vlm.py` | **test, once**: `outputs/vlm_test/single.jsonl`, `gray.jsonl`, `pairs.jsonl`, `run_meta.json` |
| 9 | `src\analyze_task2.py` | `outputs/vlm_test/task2_results.json`, `task2_summary.md`, `task2_per_image.csv`, `task2_pairs.csv` |
| 10 | `src\make_report_figs.py`, `src\report_to_pdf.py` | `report/figs/`, `report/report.pdf` |

- Steps 5 and 8 refuse to overwrite existing test outputs; a re-run needs `--force` and an entry in `DEVIATIONS.md`.
- `run_vlm.py --dryrun-val` writes a validation-only dry run to `outputs/dev/vlm_dryrun/` (not results).
- Frozen Task 2 settings: `src/vlm_config.py` (prompts + SHA-256, greedy decoding, 512 px, `PRIMARY_PARSE = "strict"`).
- Reproduce exact package versions: `pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128`.
- Raw data: NBIA Data Retriever with `manifests/*.tcia`, directory type **Descriptive**, ~49 GB, 1592 DICOMs (CC + MLO; MLO ignored). Description CSVs go in `data/csv/`.
- Determinism: seed 42 everywhere; `cudnn.deterministic=True`, `num_workers=0`; VLM greedy decoding, model revision pinned.

## Sunum notları (elle yazıldı)

**Veri akışı (sadece CC, Mass-Training / Mass-Test tam mamogramlar)**

| Adım | Train | Test |
|---|---|---|
| Ham CSV satırı (CC+MLO) | 1318 | 378 |
| Ham görüntü (CC+MLO) | 1231 | 361 |
| CC satırı | 607 | 177 |
| CC tekil görüntü | 573 | 170 |
| Hariç (tutarsız/eksik/geçersiz/çelişkili) | 0 | 0 |
| Hariç (train–test katılımcı çakışması) | 0 | – |
| **Son** | **573** | **170** |

Bir görüntüde birden çok lezyon olabildiği için satır sayısı > görüntü sayısı; her görüntüden tek satır tuttuk.

**Split (seed 42, StratifiedGroupKFold 5 kat, 1. kat = val)**

| Split | Düşük (1–2) görüntü / katılımcı | Yüksek (3–4) görüntü / katılımcı | Toplam görüntü / katılımcı |
|---|---|---|---|
| Train | 300 / 284 | 158 / 156 | 458 / 440 |
| Val | 75 / 71 | 40 / 39 | 115 / 110 |
| Test (resmi) | 95 / 92 | 75 / 70 | 170 / 162 |

**Neden katılımcıya göre ayırdık?** Aynı kişinin sağ ve sol memesi birbirine çok benzer (doku yapısı, yoğunluk, tarayıcı). Biri train'de diğeri val'de olursa model kişiyi "tanıyarak" iyi görünür; val skoru şişer. Gruplama bu sızıntıyı engeller. Resmi train ile test arasında ortak katılımcı yok (kontrol edildi: 0).

**Sınıf dengesizliği ve balanced accuracy.** Train'de düşük yoğunluk ~%65, yüksek ~%35. Düz doğruluk (accuracy) yanıltıcı olur: her zaman "düşük" diyen model test'te %55.9 doğruluk alır ama hiçbir şey öğrenmemiştir. Balanced accuracy = iki sınıfın ayrı ayrı doğru bilinme oranlarının ortalaması; bu "hep düşük" modeli için 0.50'dir. Bu yüzden ana metrik balanced accuracy, ek olarak AUROC (eşikten bağımsız sıralama başarısı) ve karışıklık matrisi.

**Test setinde yüksek yoğunluk oranı %44 (75/170), train'de %35.** Dağılım kayması var: test'te yüksek sınıf daha sık. Accuracy bu orana bağlı değişir; balanced accuracy ve AUROC sınıf oranından etkilenmez, bu yüzden karşılaştırma için daha adil. Eşik train/val dağılımına göre seçildiği için test'te yüksek sınıfı kaçırma eğilimi olabilir; karışıklık matrisinde buna bakacağız.

## İnceleme notları: inspect_10 (elle yazıldı, 2026-11-27, o anki ilk 107 görüntüden seed 42 ile 5+5; `outputs/inspect/inspect_10*.png` sonradan tam train+val'den yeniden üretildi, bu yüzden görüntüler farklı)

- Polarite: 10/10 doğru (meme açık renk, arka plan siyah). Örneklerin hepsi MONOCHROME2, ters çevirme yok.
- Geometri: 10/10'da en-boy oranı korunmuş, siyah dolgu yanlarda, gerilme yok.
- **Film etiketleri/yazılar** (kırpılmadı): okunabilir yazı ("RCC"/"LCC") 4/10, hepsi düşük yoğunluk satırında. Yüksek yoğunluklu 5 görüntünün hiçbirinde okunabilir yazı yok. Ayrıca 3/10'da küçük işaret var. 10 görüntülük örnek kesin bir şey söylemez, ama model yazının varlığını kısayol olarak kullanabilir; hata analizinde buna bakılacak.
- **Film kenarları/çerçeve** (parlak beyaz şerit veya blok): 7/10. Kenar piksellerinin bir kısmı doygun (en parlak değerde kalmış).
- Taraf ile etiket arasında ilişki yok: sol memede yüksek oranı %37, sağda %36 (split.csv).
- Normalizasyon uyarısı: 25/107 görüntüde piksellerin %0.5'ten fazlası doygun. Bu görüntülerde p99.5 = 65535, yani kırpma fiilen min-max'a dönüyor.

## Test hata notları (elle yazıldı, 2026-11-27, test değerlendirmesinden sonra; modelde ya da protokolde hiçbir değişiklik yapılmadı)

**CNN, `outputs/errors/`: sınıf başına en emin olunan 2 hata**

| Görüntü | Gerçek | p(high) | Gözlem |
|---|---|---|---|
| P_00662_LEFT_CC | d=2 | 0.93 | Dağınık, benekli fibroglandüler doku; görünüşte yoğun, 2/3 sınırında. Sağ üstte soluk "Lcc" yazısı, altta parlak film kenarı. |
| P_01351_LEFT_CC | d=2 | 0.92 | Meme ucu çevresinde parlak doku bandı. "CC" yazısı okunuyor, solda (göğüs duvarı tarafı) güçlü beyaz film kenarı. Sınır vakası. |
| P_01534_RIGHT_CC | d=3 | 0.05 | Bütün meme düzgün orta griye yakın, ince dağınık lifler var, yazı yok. Görüntü başına normalizasyon dokuyu düzleştirmiş olabilir. |
| P_01322_RIGHT_CC | d=4 | 0.16 | Gri zemin üzerinde belirgin damar ve lifler; görsel olarak az yoğun görünüyor (etiket gürültüsü olabilir). Sağ üstte metal işaretleyici, yazı yok. |

- **Yazı kısayolu açısından:** 2 FP'de yazı ya da işaret var, 2 FN'de yok. Kısayol yazıyı *düşük* sınıfla ilişkilendirir, oysa bu hatalar ters yönde. Yani bu dört hata yazı kısayoluyla açıklanmıyor.
- **Asıl örüntü** (düzeltildi, 2026-11-29): 4 hatanın 3'ü 2/3 sınırında (d=2, 2, 3); biri d=4 (P_01322).

**VLM / CNN, `report/figs/fig2_task2_failures.png`**

- **P_00951 (d=1) ve P_01787 (d=1):** CNN doğru (p=0.01), VLM HIGHER dedi.
  - Yağlı meme, normalizasyondan sonra bütünüyle açık gri görünüyor. VLM "parlak = yoğun" yorumu yapıyor olabilir.
  - İkisinde de "LCC" yazısı var.
- **P_01716 (d=3):** 40 görüntüde VLM'in **tek** LOWER cevabı ve yanlış; CNN doğru (0.85).
  - Sağ üstte büyük tarih/etiket şeridi ("NOV") var. Tek vaka olduğu için yorum yapılamaz.
- **P_00544, P_00636 (d=2):** CNN de VLM de yanlış (HIGHER). Heterojen fibroglandüler doku, 2/3 sınırında.
- **P_01257 (d=2):** ikisi de yanlış; CNN 0.54, eşiğin hemen üstünde. Büyük "R" işareti ve yazılı etiket şeridi var, meme homojen ve parlak.
- **P_00837 (d=4):** CNN yanlış (0.30), VLM HIGHER dediği için doğru. Küçük meme, merkezde parlak yoğun doku.
- **P_01322 (d=4):** CNN yanlış (0.16), VLM doğru. VLM'in buradaki "doğru" cevapları büyük olasılıkla neredeyse her görüntüye HIGHER demesinden geliyor (39/40); görüntüye bakarak verildiğini gösterecek bir işaret yok.

**Genel**

- VLM 40 görüntünün 39'una HIGHER dedi; gri görüntüye ise 40/40 UNSURE.
  - Yani "kanıt yok" durumunu ayırt edebiliyor: gri görüntüde kesin cevap vermiyor.
  - Ama gerçek mamogramlar arasında ayrım yapmıyor.
- Çift testinde 30/31 geçerli A/B cevabı "B" oldu; 9 çalıştırma MALFORMED (açıklama yazıp kesildi).

## Yazı/etiket sayımı: inspect_text_40 (`outputs/inspect/inspect_text_40_512.png`, elle sayıldı, 2026-11-27, yalnızca train+val, seed 42, sınıf başına 20)

- **Sayım kuralı:** 512'lik grid'de harf ya da rakam olarak okunabilen her film yazısı sayıldı ("RCC", "LCC", "R", rakamlar, el yazısı etiketler). Okunamayan küçük lekeler ve üçgen işaretler sayılmadı. "Net" ve "soluk ama okunabilir" ayrıca not edildi.

  | Sınıf | Okunabilir yazı (soluk dahil) | Yalnızca net okunan |
  |---|---|---|
  | Düşük (1–2) | **16/20** | 11/20 |
  | Yüksek (3–4) | **8/20** | 5/20 |

- **Yorum:** fark büyük (yaklaşık 2 kat). Model yazının varlığını ya da görünürlüğünü yoğunluk yerine kısayol olarak kullanabilir. Raporda "olası kısayol" olarak tartışılacak; kırpma yapılmıyor.
- **Doğrulanmamış hipotez** (test edilmedi): normalizasyon her görüntüde ayrı yapılıyor. Yoğun memede en parlak dokular üst sınırı yükseltiyor ve yazı görece sönük kalıyor; yağlı memede yazı daha parlak görünüyor. Yani bu fark kısmen ön işlemenin bir yan etkisi olabilir.
- **Sınırlılık:** sayımı tek kişi (Claude), görsel olarak ve 512 piksele küçültülmüş görüntüde yaptı. Soluk yazılarda sayım öznel. Kesin değil, bir gösterge.

## Ön işleme kararı: doygun pikseller (elle yazıldı, 2026-11-27, model eğitilmeden önce)

- **Karar:** p0.5 ve p99.5 yüzdelikleri artık doygun olmayan pikseller üzerinden hesaplanıyor (ham değer ≠ 2^BitsStored−1 = 65535). Doygun pikseller yine 1.0'a, yani beyaza kırpılıyor.
- **Gerekçe:** film kenarları ve etiketler 65535'te doygun. Görüntünün %0.5'inden fazlası doygunsa üst sınır 65535'e kayıyor ve normalizasyon fiilen min-max'a dönüyor; meme dokusu daha dar bir gri aralığına sıkışıyor.
- **Etki** (ilk 107 görüntü üzerinde ölçüldü):
  - 25 görüntü etkilendi (12'si düşük, 13'ü yüksek yoğunluk, yani sınıflar arasında dengeli).
  - Bu görüntülerde üst kesimin medyanı 65535'ten 51254'e indi.
  - Memeye ait pikselleri yaklaşık seçmek için 224'lük PNG'de 10–250 arası değerler alındı. Bu piksellerde ortalama 114'ten 140'a, standart sapma 43'ten 52'ye çıktı, yani doku daha parlak ve kontrastı daha yüksek.
  - Diğer görüntülerde üst kesim yalnızca küçük miktarlarda değişti.
- **Neden DEVIATIONS'a yazılmadı:** karar model eğitilmeden ve test seti görülmeden önce verildi, yalnızca train/val görüntülerine bakılarak. Dondurulmuş bir protokolden sapma değil.
- Cihaz etiketleri: Manufacturer ve ManufacturerModelName boş. Yalnızca dönüştürme yazılımı (MathWorks/MATLAB, ConversionType=WSD) kayıtlı; tarayıcı bilgisi DICOM'da yok. İşlenen 107 görüntünün hepsinde BitsStored=16.

## Task 2 protokolü (elle yazıldı, 2026-11-27, test'te VLM çalıştırılmadan önce dondurulmuş)

- **Model:** Qwen3-VL-2B-Instruct, revision `89644892…`, bf16. Decoding greedy: `do_sample=False`, `max_new_tokens=32`.
- **Görüntü:** 512×512. Piksel sınırlarıyla kilitlendi, görüntü başına 256 görsel token (doğrulandı: `image_grid_thw=[1,32,32]`).
- **Prompt:** görev metnindeki cümlenin aynısı (SHA-256 kontrollü, `src/vlm_config.py`).
- **Çift mesajı:** `"Mammogram A:" <görüntü> "Mammogram B:" <görüntü> <prompt>`.
- **Ana metrik STRICT parse.** Lenient parse yalnızca ikincil olarak raporlanır. UNSURE ve MALFORMED cevaplar yanlış sayılır; abstention (çekimser kalma) oranı ayrıca raporlanır.
- **Gri kontrol:** 512×512, tüm pikseller 128. Deterministik decoding ve birebir aynı görüntü nedeniyle 40 çalıştırma aynı cevabı vermeli. Görev 40 tekrar istediği için 40'ı da çalıştırılıp kaydedilecek. Raporda "tek kontrol görüntüsü, 40 tekrar" olarak açıklanacak. 40 cevaptan farklı olan çıkarsa bu deterministikliğin bozulduğunu gösterir ve ayrıca raporlanır.
- **max_new_tokens=32 değişmiyor:** açıklama yazıp 32 token'da kesilen cevaplar strict parse'ta zaten MALFORMED sayılıyor; modelin "tek etiket döndür" talimatına uymaması ayrı bir bulgu olarak raporlanacak.
- **Seçim:** 40 görüntü ve 20 çift yalnızca `split.csv`'den seçildi (seed 42, katılımcı başına 1 görüntü). Seçim VLM ya da CNN çalıştırılmadan commit edildi (`01a2c05`).
- **Val deneme çalıştırması** (`outputs/dev/vlm_smoke/`, sonuç olarak kullanılmaz): 5 tek görüntünün 5'i de HIGHER_DENSITY cevabı aldı (2'si yanlış). Çiftlerde 2 çiftten birinde iki sırada da "B" seçildi. Gri görüntü UNSURE aldı. 10 cevabın 10'u da strict parse edildi. Bu gözlemler yalnızca sezgi verir; test sonucu değildir.

<!-- BEGIN prepare_labels (auto-generated, do not edit) -->
## Auto: prepare_labels

- Seed 42, StratifiedGroupKFold(n_splits=5), fold 0 = validation (20.1% of the cleaned official training set).
- Participant overlap between official train and test: 0 participant(s); 0 train image(s) removed. The official test set was not changed.
- Participants whose two breasts have different labels: 0 (so per-class participant counts can add up to more than the total).
- Exclusions by reason: none
<!-- END prepare_labels -->

<!-- BEGIN preprocess (auto-generated, do not edit) -->
## Auto: preprocess

- Processed images: 743 / 743 (re-run as download completes).
- PhotometricInterpretation: MONOCHROME2=743. MONOCHROME1 images are inverted (2^BitsStored-1 - x).
- BitsStored: 16=743.
- Device tags: SecondaryCaptureDeviceManufacturer: MathWorks=743; SecondaryCaptureDeviceManufacturerModelName: MATLAB=743; ConversionType: WSD=743; Modality: MG=743.
- Normalization: per-image percentile clip [0.5, 99.5] -> [0,1], percentiles computed on non-saturated pixels only (raw != 2^bits-1); saturated pixels still clip to white. Min-max was rejected because digitized films contain saturated labels/markers/film edges that would compress breast contrast. Trade-off: per-image stretching weakens absolute brightness differences between images.
- Geometry: pad shorter side with black to a centered square (aspect ratio kept, no stretching), then area (BOX) downsampling. No cropping; film labels/markers are kept.
- Cache sizes: 224x224 for the CNN (ResNet-18 input). 512x512 for the VLM: Qwen3-VL encodes 32x32-pixel patches as one visual token, so 224 gives only 7x7=49 tokens (too coarse for tissue texture) while 512 gives 16x16=256 tokens, still cheap for a 2B model on 12 GB (512 tokens for a pair). The uniform-gray control image uses the same 512x512 size.
<!-- END preprocess -->
