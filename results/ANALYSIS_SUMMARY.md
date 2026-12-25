# Ringkasan analisis (otomatis, tanpa interpretasi)

Seed: 301. Bootstrap persentil B=10000 (kepekaan (1000, 20000)). Persentil dihitung dengan interpolasi linear (default numpy).
Selisih dihitung sebagai Gemini - Groq. Satuan: detik.

## Data
```
{
  "baris_total": 231,
  "dikeluarkan_sesi_uji_atau_pilot": 14,
  "dikeluarkan_pemanasan": 16,
  "dikeluarkan_gagal": 1,
  "gagal_per_layanan_dan_jenis": {
    "gemini|ServerError": 1
  },
  "baris_valid": 200,
  "valid_per_layanan": {
    "gemini": 100,
    "groq": 100
  },
  "valid_per_sesi_layanan": {
    "sesi1|gemini": 25,
    "sesi1|groq": 25,
    "sesi2|gemini": 25,
    "sesi2|groq": 25,
    "sesi3|gemini": 25,
    "sesi3|groq": 25,
    "sesi4|gemini": 25,
    "sesi4|groq": 25
  },
  "attempt_per_layanan": {
    "gemini": 101,
    "groq": 100
  },
  "model_id_dikembalikan": {
    "gemini": [
      "gemini-3.5-flash-lite"
    ],
    "groq": [
      "qwen/qwen3.8-27b"
    ]
  },
  "finish_reason": {
    "gemini": {
      "FinishReason.STOP": 100
    },
    "groq": {
      "stop": 100
    }
  },
  "sesi_dipakai": [
    1,
    2,
    3,
    4
  ]
}
```

## total_s (waktu respons total)

### Statistik deskriptif

| layanan | n | rata_rata | sd | min | q1 | median | q3 | p90 | p95 | maks | iqr | kemiringan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemini | 100 | 2.5488 | 2.1521 | 0.8277 | 1.1618 | 1.5361 | 3.2830 | 5.3758 | 6.3949 | 10.8249 | 2.1213 | 1.9664 |
| Groq | 100 | 0.7287 | 0.4553 | 0.3423 | 0.4304 | 0.5477 | 0.8895 | 1.3894 | 1.5729 | 2.7320 | 0.4591 | 2.2074 |

### Selang kepercayaan 95%

| layanan | statistik | metode | B | estimasi | batas_bawah | batas_atas | lebar | se_bootstrap | catatan |
|---|---|---|---|---|---|---|---|---|---|
| Gemini | median | bootstrap persentil | 10000 | 1.5361 | 1.3568 | 1.8683 | 0.5115 | 0.1473 |  |
| Gemini | median | bootstrap persentil | 1000 | 1.5361 | 1.3562 | 1.8829 | 0.5267 | 0.1479 |  |
| Gemini | median | bootstrap persentil | 20000 | 1.5361 | 1.3568 | 1.8829 | 0.5260 | 0.1485 |  |
| Gemini | median | bootstrap BCa | 10000 | 1.5361 | 1.3568 | 1.8683 | 0.5115 |  |  |
| Gemini | p95 | bootstrap persentil | 10000 | 6.3949 | 5.3148 | 9.0431 | 3.7283 | 1.2349 |  |
| Gemini | p95 | bootstrap persentil | 1000 | 6.3949 | 5.3287 | 9.0431 | 3.7144 | 1.2133 |  |
| Gemini | p95 | bootstrap persentil | 20000 | 6.3949 | 5.2949 | 9.0431 | 3.7482 | 1.2304 |  |
| Gemini | p95 | bootstrap BCa | 10000 | 6.3949 | 5.4139 | 10.6832 | 5.2693 |  |  |
| Gemini | mean | bootstrap persentil | 10000 | 2.5488 | 2.1487 | 2.9759 | 0.8271 | 0.2121 |  |
| Gemini | mean | bootstrap BCa | 10000 | 2.5488 | 2.1761 | 3.0298 | 0.8538 |  |  |
| Gemini | mean | selang t klasik |  | 2.5488 | 2.1218 | 2.9759 | 0.8541 |  |  |
| Groq | median | bootstrap persentil | 10000 | 0.5477 | 0.4706 | 0.6650 | 0.1944 | 0.0435 |  |
| Groq | median | bootstrap persentil | 1000 | 0.5477 | 0.4706 | 0.6650 | 0.1944 | 0.0426 |  |
| Groq | median | bootstrap persentil | 20000 | 0.5477 | 0.4706 | 0.6650 | 0.1944 | 0.0429 |  |
| Groq | median | bootstrap BCa | 10000 | 0.5477 | 0.4706 | 0.6650 | 0.1944 |  |  |
| Groq | p95 | bootstrap persentil | 10000 | 1.5729 | 1.3644 | 1.9669 | 0.6025 | 0.2257 |  |
| Groq | p95 | bootstrap persentil | 1000 | 1.5729 | 1.3644 | 1.9669 | 0.6025 | 0.2230 |  |
| Groq | p95 | bootstrap persentil | 20000 | 1.5729 | 1.3647 | 1.9669 | 0.6022 | 0.2194 |  |
| Groq | p95 | bootstrap BCa | 10000 | 1.5729 | 1.4082 | 2.6253 | 1.2171 |  |  |
| Groq | mean | bootstrap persentil | 10000 | 0.7287 | 0.6450 | 0.8224 | 0.1774 | 0.0452 |  |
| Groq | mean | bootstrap BCa | 10000 | 0.7287 | 0.6523 | 0.8295 | 0.1772 |  |  |
| Groq | mean | selang t klasik |  | 0.7287 | 0.6383 | 0.8190 | 0.1807 |  |  |

### Selisih Gemini - Groq

| statistik | metode | B | selisih | batas_bawah | batas_atas | memuat_nol | nilai_p | db |
|---|---|---|---|---|---|---|---|---|
| median | bootstrap persentil (Gemini - Groq) | 10000 | 0.9884 | 0.7683 | 1.3370 | False |  |  |
| p95 | bootstrap persentil (Gemini - Groq) | 10000 | 4.8220 | 3.5251 | 7.5934 | False |  |  |
| mean | bootstrap persentil (Gemini - Groq) | 10000 | 1.8202 | 1.3990 | 2.2711 | False |  |  |
| mean | Welch klasik (Gemini - Groq) |  | 1.8202 | 1.3841 | 2.2562 | False | 3.737e-13 | 107.8423 |

### Pemeriksaan asumsi

| layanan | n | shapiro_W | shapiro_p | autokorelasi_lag1 | ambang_kasar_1_96_per_akar_n | n_token | spearman_rho_token | spearman_p |
|---|---|---|---|---|---|---|---|---|
| Gemini | 100 | 0.7371 | 4.322e-12 | 0.0853 | 0.1960 | 100 | 0.0373 | 0.7128 |
| Groq | 100 | 0.7472 | 7.899e-12 | 0.1045 | 0.1960 | 100 | 0.1403 | 0.1637 |

### Per sesi

| layanan | sesi | mulai_WIB | n | median | rata_rata | sd | p95 |
|---|---|---|---|---|---|---|---|
| Gemini | 1 | 2026-12-23 12:03 | 25 | 1.1979 | 1.2207 | 0.2759 | 1.7529 |
| Gemini | 2 | 2026-12-23 16:40 | 25 | 1.8045 | 2.6210 | 1.7925 | 5.7727 |
| Gemini | 3 | 2026-12-23 22:26 | 25 | 2.1229 | 3.9457 | 3.1850 | 10.3379 |
| Gemini | 4 | 2026-12-24 08:23 | 25 | 2.2060 | 2.4080 | 1.3326 | 4.5916 |
| Groq | 1 | 2026-12-23 12:03 | 25 | 0.4689 | 0.6193 | 0.3614 | 1.3446 |
| Groq | 2 | 2026-12-23 16:40 | 25 | 0.7080 | 0.7617 | 0.3580 | 1.3009 |
| Groq | 3 | 2026-12-23 22:26 | 25 | 0.6927 | 0.8710 | 0.5463 | 1.5855 |
| Groq | 4 | 2026-12-24 08:22 | 25 | 0.4487 | 0.6626 | 0.5083 | 1.4415 |

### Analisis berpasangan per percobaan (TAMBAHAN post hoc; acuan: 0 untuk selisih, 1 untuk rasio, 0.5 untuk proporsi)

| statistik | n_pasangan | estimasi | batas_bawah | batas_atas | memuat_acuan | acuan |
|---|---|---|---|---|---|---|
| median selisih (Gemini - Groq) | 99 | 0.9569 | 0.7533 | 1.3409 | False | 0.0000 |
| rata-rata selisih (Gemini - Groq) | 99 | 1.7821 | 1.3765 | 2.2180 | False | 0.0000 |
| median rasio (Gemini / Groq) | 99 | 3.0210 | 2.4951 | 3.5953 | False | 1.0000 |
| proporsi pasangan: Gemini lebih lambat | 99 | 0.9192 | 0.8586 | 0.9697 | False | 0.5000 |

## ttft_s (waktu token pertama (TTFT))

### Statistik deskriptif

| layanan | n | rata_rata | sd | min | q1 | median | q3 | p90 | p95 | maks | iqr | kemiringan |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemini | 100 | 1.8140 | 1.6503 | 0.4463 | 0.8172 | 1.0907 | 2.2037 | 4.1385 | 5.0545 | 10.3792 | 1.3865 | 2.3061 |
| Groq | 100 | 0.5193 | 0.4340 | 0.2046 | 0.2498 | 0.3299 | 0.6116 | 1.2150 | 1.2983 | 2.3607 | 0.3618 | 2.2794 |

### Selang kepercayaan 95%

| layanan | statistik | metode | B | estimasi | batas_bawah | batas_atas | lebar | se_bootstrap | catatan |
|---|---|---|---|---|---|---|---|---|---|
| Gemini | median | bootstrap persentil | 10000 | 1.0907 | 0.9721 | 1.2566 | 0.2845 | 0.0666 |  |
| Gemini | median | bootstrap persentil | 1000 | 1.0907 | 0.9721 | 1.3185 | 0.3465 | 0.0705 |  |
| Gemini | median | bootstrap persentil | 20000 | 1.0907 | 0.9721 | 1.2566 | 0.2845 | 0.0650 |  |
| Gemini | median | bootstrap BCa | 10000 | 1.0907 | 0.9721 | 1.2570 | 0.2849 |  |  |
| Gemini | p95 | bootstrap persentil | 10000 | 5.0545 | 4.1009 | 5.8991 | 1.7982 | 0.5214 |  |
| Gemini | p95 | bootstrap persentil | 1000 | 5.0545 | 4.1309 | 5.8991 | 1.7682 | 0.5376 |  |
| Gemini | p95 | bootstrap persentil | 20000 | 5.0545 | 4.0995 | 5.8991 | 1.7996 | 0.5233 |  |
| Gemini | p95 | bootstrap BCa | 10000 | 5.0545 | 4.1984 | 6.0494 | 1.8511 |  |  |
| Gemini | mean | bootstrap persentil | 10000 | 1.8140 | 1.5154 | 2.1614 | 0.6460 | 0.1655 |  |
| Gemini | mean | bootstrap BCa | 10000 | 1.8140 | 1.5331 | 2.2053 | 0.6722 |  |  |
| Gemini | mean | selang t klasik |  | 1.8140 | 1.4865 | 2.1414 | 0.6549 |  |  |
| Groq | median | bootstrap persentil | 10000 | 0.3299 | 0.2787 | 0.3958 | 0.1171 | 0.0312 |  |
| Groq | median | bootstrap persentil | 1000 | 0.3299 | 0.2782 | 0.3976 | 0.1194 | 0.0322 |  |
| Groq | median | bootstrap persentil | 20000 | 0.3299 | 0.2787 | 0.3939 | 0.1152 | 0.0311 |  |
| Groq | median | bootstrap BCa | 10000 | 0.3299 | 0.2782 | 0.3918 | 0.1136 |  |  |
| Groq | p95 | bootstrap persentil | 10000 | 1.2983 | 1.0329 | 1.7508 | 0.7179 | 0.2150 |  |
| Groq | p95 | bootstrap persentil | 1000 | 1.2983 | 1.0309 | 1.7508 | 0.7200 | 0.2219 |  |
| Groq | p95 | bootstrap persentil | 20000 | 1.2983 | 1.0330 | 1.7508 | 0.7178 | 0.2135 |  |
| Groq | p95 | bootstrap BCa | 10000 | 1.2983 | 1.2149 | 2.3348 | 1.1199 |  |  |
| Groq | mean | bootstrap persentil | 10000 | 0.5193 | 0.4388 | 0.6092 | 0.1704 | 0.0434 |  |
| Groq | mean | bootstrap BCa | 10000 | 0.5193 | 0.4476 | 0.6201 | 0.1725 |  |  |
| Groq | mean | selang t klasik |  | 0.5193 | 0.4332 | 0.6054 | 0.1722 |  |  |

### Selisih Gemini - Groq

| statistik | metode | B | selisih | batas_bawah | batas_atas | memuat_nol | nilai_p | db |
|---|---|---|---|---|---|---|---|---|
| median | bootstrap persentil (Gemini - Groq) | 10000 | 0.7608 | 0.6267 | 0.9107 | False |  |  |
| p95 | bootstrap persentil (Gemini - Groq) | 10000 | 3.7561 | 2.5898 | 4.6379 | False |  |  |
| mean | bootstrap persentil (Gemini - Groq) | 10000 | 1.2947 | 0.9839 | 1.6437 | False |  |  |
| mean | Welch klasik (Gemini - Groq) |  | 1.2947 | 0.9566 | 1.6328 | False | 1.014e-11 | 112.6296 |

### Pemeriksaan asumsi

| layanan | n | shapiro_W | shapiro_p | autokorelasi_lag1 | ambang_kasar_1_96_per_akar_n | n_token | spearman_rho_token | spearman_p |
|---|---|---|---|---|---|---|---|---|
| Gemini | 100 | 0.7142 | 1.168e-12 | -0.1350 | 0.1960 | 100 | -0.0447 | 0.6589 |
| Groq | 100 | 0.7019 | 5.988e-13 | 0.0621 | 0.1960 | 100 | -0.0304 | 0.7641 |

### Per sesi

| layanan | sesi | mulai_WIB | n | median | rata_rata | sd | p95 |
|---|---|---|---|---|---|---|---|
| Gemini | 1 | 2026-12-23 12:03 | 25 | 0.8861 | 0.9161 | 0.2138 | 1.3616 |
| Gemini | 2 | 2026-12-23 16:40 | 25 | 1.1954 | 2.0803 | 1.7245 | 5.0368 |
| Gemini | 3 | 2026-12-23 22:26 | 25 | 1.1382 | 2.2007 | 2.3046 | 5.9922 |
| Gemini | 4 | 2026-12-24 08:23 | 25 | 1.6396 | 2.0589 | 1.3309 | 4.2341 |
| Groq | 1 | 2026-12-23 12:03 | 25 | 0.2695 | 0.4307 | 0.3615 | 1.1968 |
| Groq | 2 | 2026-12-23 16:40 | 25 | 0.4815 | 0.5748 | 0.3606 | 1.2279 |
| Groq | 3 | 2026-12-23 22:26 | 25 | 0.4740 | 0.6319 | 0.4910 | 1.3537 |
| Groq | 4 | 2026-12-24 08:22 | 25 | 0.2578 | 0.4399 | 0.4940 | 1.2861 |

### Analisis berpasangan per percobaan (TAMBAHAN post hoc; acuan: 0 untuk selisih, 1 untuk rasio, 0.5 untuk proporsi)

| statistik | n_pasangan | estimasi | batas_bawah | batas_atas | memuat_acuan | acuan |
|---|---|---|---|---|---|---|
| median selisih (Gemini - Groq) | 99 | 0.7011 | 0.5402 | 0.8564 | False | 0.0000 |
| rata-rata selisih (Gemini - Groq) | 99 | 1.2520 | 0.9406 | 1.6008 | False | 0.0000 |
| median rasio (Gemini / Groq) | 99 | 3.2364 | 2.7148 | 3.9957 | False | 1.0000 |
| proporsi pasangan: Gemini lebih lambat | 99 | 0.8586 | 0.7879 | 0.9192 | False | 0.5000 |
