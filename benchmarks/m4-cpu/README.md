# Apple M4 CPU ön ölçümü

Bu oturumda tek işlemci iş parçacığı, 224 × 224 RGB, FP32 ve batch 1 kullanıldı. Her model için 20 ısınma turu ve 30 zamanlanmış çağrı yapıldı. Ağırlıklar rastgele başlatıldı. Bu ölçüm hedef cihazdaki gecikmeyi veya doğruluğu belirlemez. Eğitim çalıştırılmadı.

`python run_all.py --mode bench --device cpu --repeats 30`

| Model | Sürüm | Parametre | Medyan (ms) | p95 (ms) |
|---|---|---:|---:|---:|
| cpubone_b2_bfrobust | cafnet | 80,986 | 1.610 | 1.995 |
| cpubone_nano | full | 4,928,306 | 3.588 | 4.014 |
| efficientvim_m1 | full | 5,706,602 | 9.250 | 10.762 |
| efficientvit_b0 | full | 2,136,694 | 9.851 | 10.356 |
| cpubone_b3 | cafnet | 1,042,534 | 11.383 | 13.790 |
| repvit_m0_9 | full | 4,684,366 | 12.947 | 16.695 |
| repvit_m2_3 | cafnet | 1,015,798 | 18.959 | 22.115 |
| ghostnetv3_050 | full | 1,579,862 | 19.456 | 21.228 |
| cpubone_b2_bfrobust | full | 21,326,394 | 28.363 | 29.273 |
| fastvit_t8 | full | 3,231,654 | 28.655 | 30.193 |
| fastvit_sa24 | cafnet | 739,654 | 34.111 | 36.517 |
| repvit_m2_3 | full | 22,289,638 | 41.487 | 44.825 |
| cpubone_b3 | full | 39,150,950 | 77.734 | 79.648 |
| fastvit_sa24 | full | 20,482,438 | 82.627 | 83.789 |
| convnextv2_tiny | cafnet | 1,248,006 | 226.349 | 228.226 |
| convnextv2_tiny | full | 27,871,110 | 397.506 | 402.450 |

[Ölçüm ayrıntıları](profile.json) · [Model karşılaştırmaları](edge_comparison.csv)
