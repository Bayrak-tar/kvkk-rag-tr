# Pilot retrieval analizi

> `python -m eval.analyze` ile üretilmiştir. Etiketler uzman onaylı değilse sonuçlar keşifseldir.

## recall@5: `pilot-draft-hybrid-e5-article` deneyine göre fark

82 soru, eşleştirilmiş bootstrap (10000 örneklem, seed 42). Aralık 0'ı içeriyorsa fark bu sette kesin değildir.

| Deney | recall@5 | Fark | %95 aralık | 0'ı içeriyor mu? |
| --- | ---: | ---: | --- | --- |
| pilot-draft-bm25-e5-article | 0.7683 | -0.0894 | [-0.1707, -0.0122] | Hayır |
| pilot-draft-hybrid-bge-m3-article | 0.8577 | +0.0000 | [-0.0732, +0.0732] | Evet |
| pilot-draft-hybrid-e5-article | 0.8577 | baseline | — | — |
| pilot-draft-vector-bge-m3-article | 0.8455 | -0.0122 | [-0.0854, +0.0610] | Evet |
| pilot-draft-vector-e5-article | 0.6870 | -0.1707 | [-0.2561, -0.0976] | Hayır |

## Kategori bazında recall@5

Az sorulu kategorilerde tek bir soru ortalamayı belirgin değiştirir.

| Kategori | Soru | pilot-draft-bm25-e5-article | pilot-draft-hybrid-bge-m3-article | pilot-draft-hybrid-e5-article | pilot-draft-vector-bge-m3-article | pilot-draft-vector-e5-article |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| yurt dışına aktarım | 5 | 0.400 | 0.800 | 0.600 | 0.800 | 0.200 |
| Kurumun yapısı | 4 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| işleme şartları | 4 | 0.250 | 0.750 | 1.000 | 1.000 | 0.750 |
| özel nitelikli veriler | 4 | 0.750 | 1.000 | 1.000 | 1.000 | 0.750 |
| Kurulun çalışma esasları | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| başvuru ve şikâyet | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| genel ilkeler | 3 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 |
| ilgili kişi hakları | 3 | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 |
| tanımlar | 3 | 0.000 | 0.333 | 0.000 | 0.333 | 0.000 |
| veri güvenliği | 3 | 0.667 | 1.000 | 1.000 | 1.000 | 1.000 |
| Kanun istisnaları | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Kayıt yükümlülüğü | 2 | 0.500 | 1.000 | 0.500 | 0.500 | 0.500 |
| Saklama ve imha politikası | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| VERBİS | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Yeterlilik kararı | 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Yurt dışına aktarım usulleri | 2 | 1.000 | 0.500 | 1.000 | 0.500 | 1.000 |
| aydınlatma | 2 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 |
| kapsam ve amaç | 2 | 0.500 | 0.500 | 1.000 | 0.500 | 0.500 |
| silme ve imha | 2 | 1.000 | 0.500 | 1.000 | 0.500 | 0.500 |
| Anonimleştirme tanımı | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Arızi aktarım | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Bağlayıcı şirket kuralları | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Başkanın görevleri | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Ek süre talebi | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Kayıt bilgilerinde değişiklik | 1 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Kayıt istisnaları | 1 | 1.000 | 0.000 | 1.000 | 0.000 | 1.000 |
| Kurul incelemesi | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Kurulun bağımsızlığı | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| Kurulun yapısı | 1 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| Kurulun yetkileri | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| Kurumun görevleri | 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Periyodik imha | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Sicil kaydının silinmesi | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Sicile erişim | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| Sicilin yönetimi | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Silme tanımı | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Silme ve imha ilkeleri | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| Taahhütname | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| Uygun güvenceler | 1 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| Veri işleyenin yükümlülüğü | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Yok etme tanımı | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Yürürlük | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| tanımlar ve açık rıza | 1 | 0.000 | 1.000 | 0.000 | 1.000 | 0.000 |
| yaptırımlar | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| yurt içi aktarım | 1 | 0.000 | 0.333 | 0.333 | 0.333 | 0.333 |
| İlgili kişinin talebi | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |
| İstisna kriterleri | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| İstisnai aktarım | 1 | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 |

## Hiçbir deneyin bulamadığı sorular (4)

- **KVKK-004** Veri sorumlusu ile veri işleyen arasındaki temel fark nedir? Beklenen: `kvkk-6698:3`
- **KVKK-006** Kişisel verilerin işlenmesi hangi tür işlemleri kapsar? Beklenen: `kvkk-6698:3`
- **KVKK-027** Veri işleme açık rızaya dayanmasa bile aydınlatma yapılmalı mıdır? Beklenen: `kvkk-6698:10`
- **KVKK-045** Kişisel Verileri Koruma Kurumunun Kanunda sayılan görevleri nelerdir? Beklenen: `kvkk-6698:20`
