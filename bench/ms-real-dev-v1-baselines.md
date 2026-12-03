Tesseract best (stock `tessdata_best` models, run as a black box with `python -m oneocr_bench.ms_tess run`) on the real-sourced dev rows
(`ms-real-dev-v1`: web pages rendered in Chromium and public PDFs; text from the page's own DOM or text layer). Every set is read with
page-segmentation modes 3, 4, 6 and 11, and `<lang>+eng` with modes 3 and 6 because real pages carry Latin words. The first three columns
after the set are the mode with the lowest CER; the last three give the best value of each metric over all modes, with its mode (the
hardest per-metric baseline). CER and WER in %, scored with the multi-script scorer (no WER for zh/ja). Pages: 30 per web set, 12 ko PDF, 4 each zh PDF.

| set | pages | best-CER mode | CER % | WER % | order % | best WER % (mode) | best order % (mode) |
|---|---|---|---|---|---|---|---|
| ms-zhhans-web | 30 | chi_sim-psm6 | 9.42 | - | 5.18 | - | 5.08 (chi_sim+eng-psm6) |
| ms-zhhans-pdf | 4 | chi_sim-psm3 | 12.49 | - | 1.74 | - | 1.74 (chi_sim-psm3) |
| ms-zhhant-web | 30 | chi_tra-psm3 | 9.59 | - | 3.98 | - | 3.50 (chi_tra-psm6) |
| ms-zhhant-pdf | 4 | chi_tra+eng-psm3 | 18.37 | - | 9.17 | - | 9.06 (chi_tra-psm3) |
| ms-ja-web | 30 | jpn-psm6 | 3.60 | - | 0.60 | - | 0.58 (jpn+eng-psm6) |
| ms-ko-web | 30 | kor+eng-psm6 | 13.56 | 19.65 | 22.52 | 18.87 (kor-psm4) | 21.43 (kor-psm4) |
| ms-ko-pdf | 12 | kor+eng-psm3 | 29.46 | 36.44 | 69.50 | 34.12 (kor-psm4) | 69.50 (kor+eng-psm3) |
| ms-ar-web | 30 | ara+eng-psm6 | 5.58 | 12.24 | 12.71 | 11.76 (ara-psm6) | 12.29 (ara-psm6) |
| ms-fa-web | 30 | fas+eng-psm6 | 6.67 | 12.95 | 13.92 | 12.95 (fas+eng-psm6) | 13.92 (fas+eng-psm6) |
| ms-ur-web | 30 | urd+eng-psm3 | 6.69 | 10.83 | 11.33 | 10.83 (urd+eng-psm3) | 11.33 (urd+eng-psm3) |
| ms-he-web | 30 | heb+eng-psm6 | 6.99 | 18.18 | 19.75 | 18.18 (heb+eng-psm6) | 19.75 (heb+eng-psm6) |
| ms-hi-web | 30 | hin-psm11 | 2.10 | 4.13 | 4.24 | 4.13 (hin-psm11) | 4.24 (hin-psm11) |
| ms-bn-web | 30 | ben+eng-psm6 | 4.41 | 9.84 | 12.53 | 9.84 (ben+eng-psm6) | 12.53 (ben+eng-psm6) |
| ms-ta-web | 30 | tam+eng-psm3 | 1.84 | 7.13 | 7.47 | 7.10 (tam+eng-psm6) | 7.47 (tam+eng-psm3) |
| ms-te-web | 30 | tel+eng-psm3 | 2.13 | 4.54 | 6.45 | 4.54 (tel+eng-psm3) | 6.45 (tel+eng-psm3) |
| ms-gu-web | 30 | guj+eng-psm3 | 3.62 | 7.58 | 7.92 | 7.58 (guj+eng-psm3) | 7.92 (guj+eng-psm3) |
| ms-pa-web | 30 | pan+eng-psm6 | 4.79 | 5.63 | 5.79 | 5.63 (pan+eng-psm6) | 5.79 (pan+eng-psm6) |
| ms-kn-web | 30 | kan+eng-psm6 | 2.61 | 8.35 | 11.53 | 8.35 (kan+eng-psm6) | 10.07 (kan+eng-psm3) |
| ms-ml-web | 30 | mal+eng-psm6 | 7.68 | 26.96 | 27.67 | 26.96 (mal+eng-psm6) | 27.67 (mal+eng-psm6) |
| ms-or-web | 30 | ori-psm6 | 11.68 | 28.24 | 29.28 | 28.00 (ori+eng-psm6) | 28.90 (ori+eng-psm6) |
