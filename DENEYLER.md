# CAFNET deneylerini çalıştırma

Ana betik `run_all.py`. Proje dizininde çalıştırın. Kodlar Python 3.12 ile kontrol edildi. Git, ham veri arşivlerini ve deney çıktılarını taşımıyor. GPU makinesine `src/`, `main.py`, `prepare_diat.py`, `run_all.py`, `requirements.txt` ve on ZIP dosyasını içeren `DIAT-uSAT_dataset/` dizinini kopyalayın. Mac üzerindeki sanal ortamı taşımayın.

## Bir defalık kurulum

```sh
python -m venv .venv
```

Windows PowerShell için `.\.venv\Scripts\Activate.ps1`, Linux için `source .venv/bin/activate` çalıştırın. NVIDIA sürücünüz CUDA 12.8 ile uyumluysa [PyTorch 2.9.0 kurulum tablosundaki](https://pytorch.org/get-started/previous-versions/) paketlerle başlayabilirsiniz.

```sh
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Jetson gibi üreticiye özel sistemlerde cihazla uyumlu PyTorch ve torchvision paketlerini kullanın. CPU veya GPU ile yapılan ölçümleri kendi cihaz adıyla kaydedin.

## Ana deney

```sh
python run_all.py
```

Betik CUDA'yı kontrol eder. Hazırlanmış veri yoksa arşivleri okur, birebir aynı dosyaları ayıklar ve sınıf içi ardışık 40 dosya numarasını gruplar. 3.893 eğitim, 479 doğrulama ve 475 test görüntüsü oluşur. Bu gruplar gerçek radar kayıt kimliklerini doğrulamaz. Gerçek oturum bilgisi varsa `--root VERI --manifest split.csv` kullanın. CSV alanları `path,label,group,split` olmalı. Her oturum tek bölümde bulunmalı.

| Grup | Modeller | Varsayılan karşılaştırma |
|---|---|---|
| Büyük omurgalar | cpubone_b2_bfrobust, cpubone_b3, convnextv2_tiny, fastvit_sa24, repvit_m2_3 | Tam model ve CAFNET |
| Edge referansları | cpubone_nano, efficientvim_m1, ghostnetv3_050, repvit_m0_9, fastvit_t8, efficientvit_b0 | Tam model |
| Önceki çalışma | resnet18, mobilenet, shuffle, efficient | İsteğe bağlı |

Model uygulamaları [timm](https://github.com/huggingface/pytorch-image-models) kütüphanesinden gelir. [CPUBone](https://github.com/altair199797/CPUBone), [FastViT](https://arxiv.org/abs/2303.14189) ve [RepViT](https://github.com/THU-MIG/RepViT) için aynı aileden küçük ve büyük modeller karşılaştırmaya dahil edilmiştir.

Her yapılandırma için 11, 22, 33, 44 ve 55 tohumlarıyla 30'ar epoch çalışır. Varsayılan toplam 80 eğitimdir. Görüntüler 224 × 224, eğitim batch boyutu 16, değerlendirme batch boyutu 8. Tüm modeller sıfırdan eğitilir. Önbellek yaklaşık 2,72 GiB RAM kullanır. Kapatmak için `--no-cache` ekleyin.

Büyük modelin tam sürümü ile CAFNET ayrı eğitilir. CAFNET büyük modelin giriş katmanlarını ve ilk iki aşamasını tutar. İki aşamanın çıkışlarına SE ve eğitim sırasında 64 boyutlu projeksiyonlar ekler. İlk SE çıkışı sonraki aşamanın girdisidir. `--depth 3` ilk üç aşamayı tutar ve 2. ve 3. aşamaya SE ekler. Eğitilmiş tam modelden ağırlık aktarımı yapılmaz.

Aynı komutu yeniden çalıştırmak tamamlanan eğitimleri atlar. Kesilen eğitim son kaydedilen epoch'tan devam eder. Ayarlar, veri, donanım veya eğitim kodu değişince yeni bir `--out` dizini seçin. Aynı çıktı dizinine eşzamanlı iki süreç yazmayın.

## Geliştirme

```sh
# Hızlı kontrol, tek epoch, test verisiyle değerlendirme yapılmaz
python run_all.py --mode quick

# İki ve üç aşamalı modelleri doğrulama verisinde incele
python run_all.py --validation-only --depth 2 --seeds 11 --out runs/development
python run_all.py --validation-only --depth 3 --seeds 11 --out runs/development

# Kısaltma, SE ve kontrastif öğrenmenin ayrı etkilerini ölç
python run_all.py --backbones fastvit_sa24 --variants full cut se con cafnet eca eca-con --out runs/ablation

# Sadece doğrulamada 3 ağırlık ve 3 sıcaklık dene
python run_all.py --mode sweep --backbones fastvit_sa24 --seeds 11

# Görüntü çözünürlüğü farkını kontrol et
python run_all.py --common-resolution --validation-only
```

Test sonuçlarını model seçmek için kullanmayın. Önce doğrulama verisinde derinliği, sıcaklığı ve ağırlığı belirleyin. Son deneyi sabit ayarlarla yürütün. Farklı tohumlar aynı veri ayrımını kullanır.

## Cihaz ölçümü

[Apple M4 ön ölçümü](benchmarks/m4-cpu/README.md) 16 eğitimsiz yapılandırmanın yerel sonuçlarını gösterir.

```sh
# Veri kümesi olmadan rastgele ağırlıklarla ileri geçiş süresini ölç
python run_all.py --mode bench --device cpu --threads 1

# Eğitim sonuçlarını kullanarak hedef cihazda tekrar ölç
python run_all.py --mode bench --device cpu --results runs/suite-test-d2
```

İkinci komut için sonuç klasöründeki `config.json`, `summary.csv` ve her deneydeki ilk tohumun `inference.pt` dosyasını aynı dizin yapısıyla taşıyın. Özel bir eğitim planı kullandıysanız aynı model, derinlik, alfa ve sıcaklık seçeneklerini verin. GPU için `--device cuda`, Apple GPU için `--device mps` seçin. Karşılaştırma tablosundaki doğruluk eğitim makinesindeki test kayıtlarından gelir. Hedef cihazda tekrarlanan ölçüm ileri geçiş süresidir.

Maliyetler FP32, batch 1, 20 ısınma ve 100 zamanlanmış ileri geçişle ölçülür. Girdi cihaz belleğindedir. Dosya okuma, veri aktarımı ve ön işleme süreye dahil değildir. Projeksiyonlar atılır. timm'in desteklediği dallar birleştirilir ve örnek girdide çıktı eşitliği kontrol edilir. THOP bazı işlemleri saymayabilir. GMAC değerleri tahminidir. Depolama model tensörlerinin toplamıdır. CUDA sütunu ileri geçişteki ek tepe tahsisini gösterir. Çalışma zamanı toplam RAM'i ve enerji ölçülmez.

## Çıktılar

Varsayılan dizin `runs/suite-test-d2/`. Bağımsız ölçümler `runs/bench-d2-*/` altında saklanır.

- `summary.csv` her yapılandırmanın test veya doğrulama ortalamasını, örnek standart sapmasını ve tohum sayısını içerir.
- `profile.csv` parametre, boyut, MAC, medyan ve p95 gecikme, FPS ve varsa CUDA bellek ölçümünü verir.
- `edge_comparison.csv` her CAFNET ve edge çifti için medyan ve p95 süre oranlarını, depolama oranını ve yüzde puan cinsinden doğruluk farkını verir. Oran 1'den küçükse CAFNET daha düşük maliyetlidir. Varsayılan hedef her iki gecikme oranının en fazla 1,10 olması ve ortalama doğruluğun daha yüksek olmasıdır. Eşik deneysel bir tercihtir. `--tolerance 0` ile yavaşlamaya izin vermeyebilirsiniz. Eğitimsiz ölçümde doğruluk ve hedef hücreleri boş kalır.
- `mcnemar.csv` aynı test örnekleri için tohum bazında iki yönlü kesin McNemar sonuçlarını içerir. Çoklu karşılaştırmalar ve oturum bağımlılığı ayrıca değerlendirilmelidir. `meets_target` istatistiksel anlamlılık göstermez.
- Her tohumun klasöründe geçmiş, en iyi doğrulama kaydı ve model ağırlıkları bulunur. Test çalışmaları ayrıca çıkarım ağırlıkları, sınıf bazında metrikler, karışıklık matrisi ve örnek tahminlerini kaydeder.
