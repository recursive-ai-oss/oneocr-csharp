# Third-party notices

## Unicode Character Database 17.0.0

`src/OneOcr/Unicode/NormalizationTables.g.cs` is generated from `UnicodeData.txt` and `CompositionExclusions.txt` of the Unicode
Character Database 17.0.0 (https://www.unicode.org/Public/17.0.0/ucd/); `src/OneOcr/Unicode/BidiData.g.cs` from its `DerivedBidiClass.txt` and
`BidiBrackets.txt`. Those data files are used under the Unicode License v3,
reproduced here.

```
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```


## Training and evaluation data behind the shipped models

The weights in `RecursiveAI.OneOcr.Models` and `RecursiveAI.OneOcr.Models.Documents` are trained from random initialization
on the data below. No third-party pretrained weights are used. None of the data or fonts is redistributed in this repository
or in the packages; the packages carry only our own weights. The notices are here because attribution and licence terms
were followed in making them, and so that you can check where everything came from. The scripts that fetch each source, with
pinned hashes, are in `training/datasets/` and `training/data/`; `training/datasets/LICENCES.md` has the licence reading for
each dataset with the operative clauses.

### CORD v2

Receipt images and annotations for training the detector, the recognizer's receipt stage and the extraction model's
receipt examples, and for evaluation numbers.

- Park, S., Shin, S., Lee, B., Lee, J., Surh, J., Seo, M., Lee, H.: "CORD: A Consolidated Receipt Dataset for Post-OCR
  Parsing", Document Intelligence Workshop at NeurIPS 2019. https://github.com/clovaai/cord
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), http://creativecommons.org/licenses/by/4.0/. The
  dataset's README states: "This work is licensed under a Creative Commons Attribution 4.0 International License".
- Changes: word crops and boxes were cut from the images and used with their labels; the weights are a derived model.
- The images are not redistributed.

### DocLayNet 1.0.0

Page images, layout annotations and (from the "extra" archive) text cells, for training the page detector.

- Pfitzmann, B., Auer, C., Dolfi, M., Nassar, A. S., Staar, P.: "DocLayNet: A Large Human-Annotated Dataset for
  Document-Layout Analysis", KDD 2022. https://github.com/DS4SD/DocLayNet
- Licence: Community Data License Agreement – Permissive, Version 1.0 (CDLA-Permissive-1.0),
  https://cdla.dev/permissive-1-0/. Section 3.4: "This Agreement imposes no obligations or restrictions on Your Use or
  Publication of Results." Models trained on the data are Results.
- The pages are not redistributed.

### PubLayNet 1.0.0

Layout annotations and page images, for training the page detector.

- Zhong, X., Tang, J., Jimeno Yepes, A.: "PubLayNet: largest dataset ever for document layout analysis", ICDAR 2019.
  https://github.com/ibm-aur-nlp/PubLayNet
- The annotations belong to IBM and are licensed under CDLA-Permissive-1.0 (https://cdla.dev/permissive-1-0/).
- The images come from the PubMed Central Open Access Subset. IBM does not own their copyright, and use of the images must
  abide by the PMC Open Access Subset Terms of Use. We trained only on images of articles whose PMC licence code is exactly
  CC0 or CC BY (training shard 0: 38,309 of 39,841 articles; validation: 7,755 of 7,797). Attribution for CC BY articles is
  owed to each article's authors; the article identifiers used are listed by `training/datasets/fetch_publaynet.py` in
  `licence/pmcids_*.txt` when the data is fetched. The images are not redistributed.

### Project Gutenberg texts

Public-domain books in 19 languages (217 titles; the identifiers are in `training/data/texts.yaml`) supply the text that is
rendered into synthetic line images, and the text the character language model (`charlm-v1`) and the word frequency table (`wordfreq-v2`) are estimated from. Two further
books (identifiers 1342 and 11) are used only as prose for evaluation pages. Only the body between the START and END markers
is used, with the Project Gutenberg trademark text removed. Terms: https://www.gutenberg.org/policy/permission.html — for
public-domain titles "nobody can grant, or withhold, permission to do with this item as you please", "including any commercial
use".

The word frequency table also counts words from the visible text of web pages of US federal agencies whose own notices place their
content in the public domain (the sites and the quoted notices are in `training/data/web_sources.yaml`). Only the words and their counts
are kept; no page text is stored in the table or the repository.

### Web pages of US federal agencies (recognizer fine-tuning lines)

The recognizer `crnn-v0` 0.7.3 was trained on text lines cut from screenshots of public web pages of US federal agencies whose own
website notices place their content in the public domain: eia.gov, consumerfinance.gov, doi.gov, ntsb.gov, gsa.gov, energy.gov and fda.gov
(sites marked held-out in that file are never trained on). The page list is
`training/data/web_urls.txt`; each publisher's notice, quoted and dated, is in `training/data/web_sources.yaml`. No attribution is legally required for
these works. The pages were read with an honest User-Agent, robots.txt honoured, and a pause between requests. Pages showing a copyright or
permission notice were dropped, images were never drawn, and every label is the page's own DOM text. Only the model weights are distributed; no page
text or screenshot is stored in the package or the repository.

The pages show the typefaces their sites serve. Only families on the allowlist `training/data/font_allowlist.yaml` were kept: Public Sans,
Merriweather, Figtree, Jost, Inter, Open Sans and the Noto families (SIL OFL 1.1), Roboto (Apache-2.0), and the platform's Helvetica-compatible,
Liberation (OFL-1.1) and DejaVu (free licence of the DejaVu fonts, https://dejavu-fonts.github.io/License.html) substitutes. Lines set in a held-out evaluation family were redrawn in Open Sans before use.

The page detector `dbnet-lite-v1` 0.3.2 (the weights of 0.3.0 with post-processing parameters added to its manifest) was fine-tuned on the same kind of pages: viewport-sized windows of screenshots of the sites above
(plus justice.gov, which was a training site when the detector was fine-tuned) with the line boxes the browser reported for the page's own
text; lines that could not be checked against the pixels were masked out of the loss. Sites marked held-out in `training/data/web_sources.yaml`
were not used for training. The same terms and handling apply: no page text or screenshot is distributed, only the weights.

### Generated receipt photos

The receipt stage of the recognizer training (`crnn-v0` 0.6.2 and later, including 0.7.1 to 0.7.3) also used 1,166 photographs of receipts generated with Google's
Gemini image model (`gemini-3.1-flash-image`) from varied text prompts, and a transcription of each image made by a Claude Sonnet
model. Text lines were cut from the generated images with the page reader and aligned to the transcription; lines the transcriber marked
unsure were not used. A further 250 of the photos were held out to calibrate the confidence curve and to choose between candidate
models; they were not trained on. The photos were generated under the Gemini API Additional Terms of Service and transcribed under
Anthropic's commercial terms; the project's use of both is described here so that you can judge it against those terms. The photos depict invented stores and purchases; they are not photographs of real receipts. The images and the
transcriptions are not redistributed.

### Document outline model (`docoutline-v1`)

The model that finds a document's four corners in a photo was trained on pictures we generate (documents rendered with the fonts above
and placed in procedurally drawn scenes, with exact corners from the placement), on real phone frames, and on generated no-document photos.

- **SmartDoc 2015 challenge 1, v2.0.0** (https://github.com/jchazalon/smartdoc15-ch1-dataset): about 3,700 video frames of printed pages
  on four backgrounds with the dataset's own corner annotations; a fifth background is held out. Licensed under Creative Commons
  Attribution 4.0 International (https://creativecommons.org/licenses/by/4.0/). Credit: Burie, Chazalon, Coustaty, Eskenazi, Luqman, Mehri,
  Nayef, Ogier, Prum and Rusinol, "ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc)", ICDAR 2015. The frames are
  not redistributed.
- **MIDV-2020 photos** (https://zenodo.org/records/18786808): phone photos of printed mock identity documents of seven document types
  (six for training, one held out for development) with the dataset's own document quadrilaterals. The types alb_id, fin_id and
  grc_passport are not used. Licensed under Creative Commons Attribution-ShareAlike 2.5 Generic (http://creativecommons.org/licenses/by-sa/2.5/).
  Credit: Bulatov, Emelyanova, Tropin, Skoryukina, Chernyshova, Sheshkus, Usilin, Ming, Burie, Luqman and Arlazarov, "MIDV-2020: A
  Comprehensive Benchmark Dataset for Identity Document Analysis", Computer Optics 46(2), 2022, doi:10.18287/2412-6179-CO-1006. The faces in
  the documents were obtained using Generated Photos (https://generated.photos/). The photos are not redistributed.
- **Roboflow Universe document-segmentation projects** (Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/; each project page
  states "This dataset is available under the [CC BY 4.0 license]"): photos of documents with the project authors' own polygons, used for training and
  development of the outline model. Projects, by workspace/project on https://universe.roboflow.com: freddiews/document-segmentation-tzzh7,
  maulvi-zm/document-segmentation-j6olp, jd-nbphc/document-segmentation-d355j (training) and cloudstar08-yandex-ru/document-segmentation-33gd3,
  segmentationmodel-zzb2i/document-segmentation-qjyrj (development, never trained on). The photos are not redistributed.
- **Roboflow Universe projects under other licences**: occam/receipt-segmentation-z4vqo (MIT; project licence field "MIT"), used for training (receipt
  photos with the author's polygons); receipts-nvxn4/receipt-segmentation-xdr0e, c-nguyn-s-workspace-s22b7/receipt-segmentation-yrfug and
  oliver-verity-ky3zx/receipt-739sw (CC BY 4.0), used for development only; and the scene sets yolo-object-detection-custom-dataset/study-desk-items
  (training) and patrickjamess-workspace/desk-items-segmentation (development), both CC BY 4.0, used only as real pictures with no document in them
  (pictures whose annotations name a paper-like class are dropped). The photos are not redistributed.
- **Kaggle: tiendq/dataset-document-scanner** (MIT; the dataset page's licence field reads "MIT"): photos of documents with the authors' corner
  annotations, used for development only. **Kaggle: markcsizmadia/object-detection-batteries-dices-and-toy-cars** (the licence field reads
  "CC0: Public Domain"): used for development only, as pictures with no document in them. The photos are not redistributed.
- **Kaggle: mdarobinislam/document-image-segmentation-yolo-masks** (Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/; the
  dataset page's licence field reads "Attribution 4.0 International (CC BY 4.0)"): 620 phone photos of printed and handwritten pages with one
  four-point polygon each, used as the authors' own page outlines for training and development of the document outline model (one shooting session is held
  out). The photos are not redistributed.
- **Generated no-document photos**: 945 photographs of desks, tables, keyboards, plates, napkins, books and similar objects, generated
  from text prompts with OpenAI's image model, used only as examples of pictures with no document in them (they carry no corners and no
  other labels). Each was checked against its prompt, which asks for no paper, card or printed text; none was dropped. The images are not redistributed.

### Synthetic pages and text

Everything else the detector and the extraction model were trained on is generated by the scripts in `training/`: pages laid out in
headless Chromium with exact word boxes, generated invoices and receipts with exact field values, and line images drawn with the fonts
above from the Project Gutenberg text. The generated data has no third-party terms beyond the fonts and texts named here.

### Fonts used to render synthetic training data

Synthetic lines and pages are rendered from open fonts only, taken from the Google Fonts repository
(https://github.com/google/fonts) at commit e7db6ca603fd4862010383ff17ffd6cc4ffac1c0 and checked against the hash of each
family's own licence file. 77 families, 200 font files: 72 under the SIL Open Font License 1.1
(https://openfontlicense.org), 2 under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0),
3 under the Ubuntu Font Licence 1.0 (https://ubuntu.com/legal/font-licence). The fonts are used to draw
images of text and are not part of any package. Families marked "heldout" were used only to build evaluation sets.
The font files and the full licence texts are in the Google Fonts repository under each family's directory.

| Family | Licence | Files | Use | Copyright |
|---|---|---|---|---|
| abrilfatface | OFL-1.1 | 1 | heldout | (c) 2011, TypeTogether (www.type-together.com), |
| alegreya | OFL-1.1 | 2 | train | 2011 The Alegreya Project Authors (https://github.com/huertatipografica/Alegreya) |
| alegreyasans | OFL-1.1 | 8 | heldout | 2013 The Alegreya Sans Project Authors (https://github.com/huertatipografica/Alegreya-Sans) |
| amaticsc | OFL-1.1 | 2 | train | 2015 The Amatic SC Project Authors (https://github.com/googlefonts/AmaticSC) |
| anonymouspro | OFL-1.1 | 4 | train | (c) 2009, Mark Simonson (http://www.ms-studio.com, mark@marksimonson.com), |
| anton | OFL-1.1 | 1 | train | 2020 The Anton Project Authors (https://github.com/googlefonts/AntonFont.git) |
| arimo | OFL-1.1 | 2 | train | 2026 The Arimo Project Authors (https://github.com/googlefonts/arimo) |
| arvo | OFL-1.1 | 4 | train | (c) 2010-2013, Anton Koovit (anton@korkork.com), with Reserved Font Name 'Arvo' |
| bangers | OFL-1.1 | 1 | train | 2010 The Bangers Project Authors (https://github.com/googlefonts/bangers) |
| bitter | OFL-1.1 | 2 | train | 2011 The Bitter Project Authors (https://github.com/solmatas/BitterPro) |
| cabin | OFL-1.1 | 2 | heldout | 2018 The Cabin Project Authors (https://github.com/impallari/Cabin.git) |
| cardo | OFL-1.1 | 3 | train | (c) 2002-2011, David J. Perry (hospes02@scholarsfonts.net) |
| comfortaa | OFL-1.1 | 1 | train | 2011 The Comfortaa Project Authors (https://github.com/alexeiva/comfortaa), with Reserved Font Name "Comfortaa". |
| cormorantgaramond | OFL-1.1 | 2 | train | 2015 the Cormorant Project Authors (github.com/CatharsisFonts/Cormorant) |
| courierprime | OFL-1.1 | 4 | train | 2015 The Courier Prime Project Authors (https://github.com/quoteunquoteapps/CourierPrime). |
| cousine | OFL-1.1 | 4 | train | 2026 The Cousine Project Authors (https://github.com/googlefonts/cousine) |
| crimsonpro | OFL-1.1 | 2 | train | 2018 The Crimson Pro Project Authors (https://github.com/Fonthausen/CrimsonPro) |
| crimsontext | OFL-1.1 | 6 | train | 2010 The Crimson Text Project Authors (https://github.com/googlefonts/Crimson) |
| cuprum | OFL-1.1 | 2 | train | 2020 The Cuprum Project Authors (https://github.com/alexeiva/cuprum), with Reserved Font Name "Cuprum". |
| cutivemono | OFL-1.1 | 1 | train | 2012 The Cutive Project Authors (https://github.com/googlefonts/cutivemono) |
| didactgothic | OFL-1.1 | 1 | train | (c) 2009, 2010, 2011 Daniel Johnson (<il.basso.buffo@gmail.com>). |
| domine | OFL-1.1 | 1 | heldout | 2020 The Domine Project Authors (https://github.com/googlefonts/domine) |
| ebgaramond | OFL-1.1 | 2 | train | 2017 The EB Garamond Project Authors (https://github.com/octaviopardo/EBGaramond12) |
| exo2 | OFL-1.1 | 2 | train | 2013 The Exo 2 Project Authors (https://github.com/googlefonts/Exo-2.0) |
| firamono | OFL-1.1 | 3 | train | (c) 2012-2013, The Mozilla Corporation and Telefonica S.A. |
| firasans | OFL-1.1 | 8 | train | (c) 2012-2015, The Mozilla Foundation and Telefonica S.A. |
| inconsolata | OFL-1.1 | 1 | train | 2006 The Inconsolata Project Authors |
| inter | OFL-1.1 | 2 | train | 2020 The Inter Project Authors (https://github.com/rsms/inter) |
| istokweb | OFL-1.1 | 4 | train | (c) 2008-2012, 2014, Andrey V. Panov (panov@canopus.iacp.dvo.ru), |
| jetbrainsmono | OFL-1.1 | 2 | heldout | 2020 The JetBrains Mono Project Authors (https://github.com/JetBrains/JetBrainsMono) |
| jost | OFL-1.1 | 2 | train | 2020 The Jost Project Authors (https://github.com/indestructible-type) |
| karla | OFL-1.1 | 2 | heldout | 2019 The Karla Project Authors (https://github.com/googlefonts/karla) |
| lato | OFL-1.1 | 8 | train | (c) 2010-2014 by tyPoland Lukasz Dziedzic (team@latofonts.com) with Reserved Font Name "Lato" |
| ledger | OFL-1.1 | 1 | train | (c) 2012, Denis Masharov <denis.masharov@gmail.com>, |
| librebaskerville | OFL-1.1 | 2 | train | 2012 The Libre Baskerville Project Authors (https://github.com/impallari/Libre-Baskerville) with Reserved Font Name Libre Baskerville. |
| literata | OFL-1.1 | 2 | train | 2017 The Literata Project Authors (https://github.com/googlefonts/literata) |
| lobster | OFL-1.1 | 1 | train | 2010 The Lobster Project Authors (https://github.com/impallari/The-Lobster-Font), with Reserved Font Name "Lobster". |
| lora | OFL-1.1 | 2 | train | 2011 The Lora Project Authors (https://github.com/cyrealtype/Lora-Cyrillic), with Reserved Font Name "Lora". |
| manrope | OFL-1.1 | 1 | train | 2018 The Manrope Project Authors (https://github.com/googlefonts/manrope) |
| merriweather | OFL-1.1 | 2 | train | 2020 The Merriweather Project Authors (https://github.com/EbenSorkin/Merriweather4) with Reserved Font Name "Merriweather". |
| montserrat | OFL-1.1 | 2 | train | 2024 The Montserrat.Git Project Authors (https://github.com/JulietaUla/Montserrat.git) |
| neuton | OFL-1.1 | 6 | train | 2010 The Neuton Project Authors (http://www.21326.info/), with Reserved Font Name "Neuton". |
| notosans | OFL-1.1 | 2 | train | 2022 The Noto Project Authors (https://github.com/notofonts/latin-greek-cyrillic) |
| notosansmono | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/latin-greek-cyrillic) |
| notoserif | OFL-1.1 | 2 | train | 2022 The Noto Project Authors (https://github.com/notofonts/latin-greek-cyrillic) |
| oldstandardtt | OFL-1.1 | 3 | train | 2011 The Old Standard Project Authors (amkryukov@gmail.com) |
| opensans | OFL-1.1 | 2 | train | 2020 The Open Sans Project Authors (https://github.com/googlefonts/opensans) |
| oswald | OFL-1.1 | 1 | train | 2016 The Oswald Project Authors (https://github.com/googlefonts/OswaldFont) |
| pacifico | OFL-1.1 | 1 | train | 2018 The Pacifico Project Authors (https://github.com/googlefonts/Pacifico) |
| philosopher | OFL-1.1 | 4 | train | 2011 The Philosopher Project Authors (https://github.com/alexeiva/philosopher) |
| play | OFL-1.1 | 2 | train | (c) 2011, Jonas Hecksher, Playtypes, e-types AS (lasse@e-types.com), with Reserved Font Name 'Play', 'Playtype', 'Playtype Sans'. |
| playfairdisplay | OFL-1.1 | 2 | train | 2017 The Playfair Display Project Authors (https://github.com/clauseggers/Playfair-Display), with Reserved Font Name "Playfair Display" |
| ptmono | OFL-1.1 | 1 | train | Copyright (c) 2011, ParaType Ltd. (http://www.paratype.com/public), |
| ptsans | OFL-1.1 | 4 | train | Copyright (c) 2010, ParaType Ltd. (http://www.paratype.com/public), |
| ptsansnarrow | OFL-1.1 | 2 | heldout | Copyright (c) 2010, ParaType Ltd. (http://www.paratype.com/public), |
| ptserif | OFL-1.1 | 4 | train | (c) 2010, ParaType Ltd. (http://www.paratype.com/public), |
| roboto | OFL-1.1 | 2 | train | 2011 The Roboto Project Authors (https://github.com/googlefonts/roboto-classic) |
| robotocondensed | OFL-1.1 | 2 | train | 2011 The Roboto Project Authors (https://github.com/googlefonts/roboto-classic) |
| robotomono | OFL-1.1 | 2 | heldout | 2015 The Roboto Mono Project Authors (https://github.com/googlefonts/robotomono) |
| robotoslab | Apache-2.0 | 1 | train |  |
| rubik | OFL-1.1 | 2 | train | 2015 The Rubik Project Authors (https://github.com/googlefonts/rubik) |
| ruslandisplay | OFL-1.1 | 1 | train | 2011 Oleg Snarsky, Denis Masharov, Vladimir Rabdu, with Reserved Font Name 'Ruslan', 'Ruslan Display'. |
| russoone | OFL-1.1 | 1 | train | (c) 2011-2012, Jovanny Lemonad (jovanny.ru), with Reserved Font Name "Russo" |
| scada | OFL-1.1 | 4 | train | 2012 The Scada Project Authors (lemonad@jovanny.ru) |
| sharetechmono | OFL-1.1 | 1 | train | (c) 2012, Carrois Type Design, Ralph du Carrois (post@carrois.com www.carrois.com), with Reserved Font Name 'Share' |
| sourcecodepro | OFL-1.1 | 2 | train | 2010, 2012 Adobe Systems Incorporated (http://www.adobe.com/), with Reserved Font Name 'Source'. All Rights Reserved. Source is a trademark of Adobe Systems Incorporated in the United States and/or other countries. |
| spacemono | OFL-1.1 | 4 | train | 2016 The Space Mono Project Authors (https://github.com/googlefonts/spacemono) |
| specialelite | Apache-2.0 | 1 | train |  |
| spectral | OFL-1.1 | 8 | heldout | 2017 The Spectral Project Authors (https://github.com/productiontype/Spectral) |
| tenorsans | OFL-1.1 | 1 | train | (c) 2011, Denis Masharov <denis.masharov@gmail.com>, |
| ubuntu | UFL-1.0 | 8 | train | ------------------------------- |
| ubuntucondensed | UFL-1.0 | 1 | train | ------------------------------- |
| ubuntumono | UFL-1.0 | 4 | heldout | ------------------------------- |
| vollkorn | OFL-1.1 | 2 | heldout | 2017 The Vollkorn Project Authors (https://github.com/FAlthausen/Vollkorn-Typeface) |
| worksans | OFL-1.1 | 2 | train | 2019 The Work Sans Project Authors (https://github.com/weiweihuanghuang/Work-Sans) |
| yanonekaffeesatz | OFL-1.1 | 1 | heldout | 2010 The Yanone Kaffeesatz Project Authors (https://github.com/yanone/kaffeesatz) |
| zillaslab | OFL-1.1 | 8 | train | 2017, The Mozilla Foundation |

Interface-style text lines (buttons, menus, labels, tiny text) are rendered with a second font pool, taken from the same Google Fonts
commit, except DejaVu, which comes from its 2.37 release archive (`training/data/fonts_ui.yaml`: 41 files in 15 families, with file hashes and
the hash of each family's own licence file).
Twelve families are under the SIL Open Font License 1.1, three (DejaVu Sans, Sans Mono and Serif 2.37) under the Bitstream Vera-derived
DejaVu licence (https://dejavu-fonts.github.io/License.html, permission to use and distribute the font software; the fonts are only used
to draw images and are not distributed). Libre Franklin, Overpass and Nunito are held out for evaluation.

| Family | Licence | Files | Use | Copyright |
|---|---|---|---|---|
| publicsans | OFL-1.1 | 2 | train | 2015 The Public Sans Project Authors (https://github.com/uswds/public-sans) |
| cantarell | OFL-1.1 | 4 | train | 2009 The Cantarell Project Authors (https://github.com/davelab6/cantarell) |
| atkinsonhyperlegible | OFL-1.1 | 4 | train | 2020 Braille Institute of America, Inc. |
| notosansdisplay | OFL-1.1 | 2 | train | 2012 Google Inc. All Rights Reserved. |
| poppins | OFL-1.1 | 8 | train | 2020 The Poppins Project Authors (https://github.com/itfoundry/Poppins) |
| raleway | OFL-1.1 | 2 | train | 2010 The Raleway Project Authors (impallari@gmail.com), with Reserved Font Name "Raleway". |
| mulish | OFL-1.1 | 2 | train | 2016 The Mulish Project Authors (https://github.com/googlefonts/mulish) |
| dmsans | OFL-1.1 | 2 | train | 2014 The DM Sans Project Authors (https://github.com/googlefonts/dm-fonts) |
| firacode | OFL-1.1 | 1 | train | 2014-2020 The Fira Code Project Authors (https://github.com/tonsky/FiraCode) |
| librefranklin | OFL-1.1 | 2 | heldout | 2020 The Libre Franklin Project Authors (https://github.com/googlefonts/Libre-Franklin) |
| overpass | OFL-1.1 | 2 | heldout | 2021 The Overpass Project Authors (https://github.com/RedHatOfficial/Overpass) |
| nunito | OFL-1.1 | 2 | heldout | 2014 The Nunito Project Authors (https://github.com/googlefonts/nunito) |
| dejavusans | Bitstream-Vera | 4 | train | 2003 Bitstream, Inc.; DejaVu changes in the public domain; Arev glyphs 2006 Tavmjong Bah |
| dejavusansmono | Bitstream-Vera | 2 | train | same |
| dejavuserif | Bitstream-Vera | 2 | train | same |

Screenshot-style training pages are also rendered with the Noto and Liberation fonts as installed from the Debian/Ubuntu
packages (SIL Open Font License 1.1) and the Ubuntu font family (Ubuntu Font Licence 1.0).

The evaluation pages in `bench/` additionally use these fonts, all under the SIL Open Font License 1.1, from the same Google
Fonts commit (see `bench/manifests/assets.json` for the file hashes). They are kept out of recognizer training.

| Family | Copyright |
|---|---|
| Gelasio | Copyright 2022 The Gelasio Project Authors (https://github.com/SorkinType/Gelasio) |
| Carlito | Copyright 2013 The Carlito Project Authors (https://github.com/googlefonts/carlito), with Reserved Font Name "Carlito" |
| Caladea | Copyright 2012 The Caladea Project Authors (https://github.com/huertatipografica/Caladea) |
| Source Serif 4 | Copyright 2014 The Source Serif 4 Project Authors (https://github.com/adobe-fonts/source-serif) |
| Source Sans 3 | Copyright 2010-2020 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source'. All Rights Reserved. Source is a trademark of Adobe in the United States and/or other countries. |
| IBM Plex Serif | Copyright © 2017 IBM Corp. with Reserved Font Name "Plex" |
| IBM Plex Sans | Copyright © 2017 IBM Corp. with Reserved Font Name "Plex" |

### Multi-script data (CJK, Arabic script, Hebrew, Indic)

The recognizers for Chinese, Japanese, Korean, Arabic script (Arabic, Persian, Urdu), Hebrew and nine Indic scripts, the script identifier and their
calibration are trained from random initialization on text lines and pages we generate; no third-party pretrained weights are used. The text comes from
Wikipedia, the glyphs from open fonts. Nothing below is distributed in the packages; only our weights are.

**Wikipedia text.** Paragraphs of the Arabic, Persian, Urdu, Hebrew, Hindi, Bengali, Tamil, Telugu, Gujarati, Punjabi, Kannada, Malayalam, Odia, Japanese,
Korean and Chinese Wikipedias, from the database dump of 2026-11-01 (https://dumps.wikimedia.org), are rendered into synthetic line and page images and
used for training and evaluation. The text of Wikipedia is available under the Creative Commons Attribution-ShareAlike 4.0 International License
(https://creativecommons.org/licenses/by-sa/4.0/) and the GNU Free Documentation License; the Wikimedia page on dump licensing
(https://dumps.wikimedia.org/legal.html) says "all original textual content is licensed under the GNU Free Documentation License (GFDL) and the
Creative Commons Attribution-Share-Alike 4.0 License". Credit goes to the contributors of those articles, whose names and histories are on each
article's page in the respective edition. Articles are split by a hash of language and page id into training, calibration, development and sealed
evaluation sets, so no evaluation article was trained on. The Chinese texts were converted between Simplified and Traditional forms with the OpenCC
conversion tables through `opencc-python-reimplemented` 0.1.7 (Apache License 2.0). The evaluation pages built from live articles are loaded at a pinned
revision, shown in the browser in a held-out open font, and used locally only; the text of the weights is not an adaptation of any article.

**US federal translated publications** (evaluation pages only): translated IRS publications (Publication 1, Publication 17) and USCIS guides and brochures
(M-618, M-1186) are works of the United States Government (17 U.S.C. 105(a)); USCIS states that its published information "is considered public
information and may be distributed or copied" and that the licensed photographs in its guides are not in the public domain, so every page with an
embedded image is dropped. The reading of each notice is in `training/data/LICENCES-ms.md`.

**Fonts.** The glyphs of the synthetic data come from 165 font families (272 files) of the Google Fonts repository at commit
e7db6ca603fd4862010383ff17ffd6cc4ffac1c0, all under the SIL Open Font License 1.1 (https://openfontlicense.org), each checked against the hash of its own
`OFL.txt` (`training/data/fonts_ms.yaml`). Fonts are used unmodified to draw images and are not distributed. Some families carry Reserved Font Names (for
example Noto Sans/Serif CJK, "Source"); they are used unmodified, so the reservation is not engaged. "Use" says which splits draw the family: `train`
for training, `dev` and `sealed` for evaluation sets only.

| Family | Licence | Files | Use | Copyright |
|---|---|---|---|---|
| alef | OFL-1.1 | 2 | train | (c) 2012, HaGilda & Mushon Zer-Aviv (<http://alef.hagilda.com/alef@hagilda.com>), |
| alexandria | OFL-1.1 | 1 | train | 2022 The Alexandria Project Authors (https://github.com/Gue3bara/Alexandria) |
| almarai | OFL-1.1 | 3 | train | 2019 The Almarai Project Authors (https://github.com/JuergenWillrodt/Almarai) |
| amiri | OFL-1.1 | 3 | train | 2010-2022 The Amiri Project Authors (https://github.com/aliftype/amiri). |
| amita | OFL-1.1 | 2 | train | (c) 2014, Eduardo Rodriguez Tunni. Copyright (c) 2000, Modular Infotech, Pune, INDIA. All rights reserved. Copyright (c) 2011 by Brian J. Bonislawsky DBA Astigmatic (AOETI) (astigma@astigmatic.com). All rights reserved. |
| anekbangla | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| anekdevanagari | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| anekgujarati | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| anekgurmukhi | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| anekkannada | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| anekmalayalam | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| anekodia | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| anektamil | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| anektelugu | OFL-1.1 | 1 | train | ﻿Copyright 2021 The Anek Project Authors (https://github.com/EkType/Anek) |
| assistant | OFL-1.1 | 1 | train | 2020 The Assistant Project Authors (https://github.com/hafontia/Assistant). |
| atma | OFL-1.1 | 3 | train | 2010 The Atma Project Authors (https://github.com/BlackFoundryCom/Atma) |
| baloobhai2 | OFL-1.1 | 1 | train | ﻿Copyright 2019 The Baloo 2 Project Authors (https://github.com/EkType/Baloo2) |
| baloobhaina2 | OFL-1.1 | 1 | train | ﻿Copyright 2019 The Baloo 2 Project Authors (https://github.com/EkType/Baloo2) |
| baloochettan2 | OFL-1.1 | 1 | train | ﻿Copyright 2019 The Baloo 2 Project Authors (https://github.com/EkType/Baloo2) |
| baloopaaji2 | OFL-1.1 | 1 | train | ﻿Copyright 2019 The Baloo 2 Project Authors (https://github.com/EkType/Baloo2) |
| balootamma2 | OFL-1.1 | 1 | train | ﻿Copyright 2019 The Baloo 2 Project Authors (https://github.com/EkType/Baloo2) |
| baloothambi2 | OFL-1.1 | 1 | train | ﻿Copyright 2019 The Baloo 2 Project Authors (https://github.com/EkType/Baloo2) |
| beiruti | OFL-1.1 | 1 | sealed | 2024 The Beiruti Project Authors (https://github.com/googlefonts/beiruti) |
| biryani | OFL-1.1 | 3 | train | (c) 2015 Dan Reynolds. Copyright (c) 2015 Mathieu Réguer. |
| bizudmincho | OFL-1.1 | 2 | train | 2022 The BIZ UDMincho Project Authors (https://github.com/googlefonts/morisawa-biz-ud-mincho) |
| bizudpgothic | OFL-1.1 | 2 | train | 2022 The BIZ UDGothic Project Authors (https://github.com/googlefonts/morisawa-biz-ud-mincho) |
| bizudpmincho | OFL-1.1 | 2 | dev | 2022 The BIZ UDMincho Project Authors (https://github.com/googlefonts/morisawa-biz-ud-mincho) |
| bpmfhuninn | OFL-1.1 | 1 | sealed | 2025 The Bpmf Project Authors (https://github.com/ButTaiwan/bpmfvs) |
| bpmfiansui | OFL-1.1 | 1 | train | 2025 The Bpmf Project Authors (https://github.com/ButTaiwan/bpmfvs) |
| cactusclassicalserif | OFL-1.1 | 1 | train | 2024 The Caactus Classical Serif Project Authors (https://github.com/MoonlitOwen/CactusSerif) |
| cairo | OFL-1.1 | 1 | train | 2009 The Cairo Project Authors (https://github.com/Gue3bara/Cairo) |
| catamaran | OFL-1.1 | 1 | train | 2014 The Catamaran Authors (pria.ravichandran@gmail.com) |
| changa | OFL-1.1 | 1 | train | 2018 The Changa Project Authors (https://github.com/googlefonts/changa-vf) |
| chilanka | OFL-1.1 | 1 | train | 2023 The Chilanka Project Authors (https://gitlab.com/smc/fonts/chilanka/) |
| chirongoroundtc | OFL-1.1 | 1 | sealed | 2025 The Chiron GoRound TC Project Authors (https://github.com/chiron-fonts/chiron-go-round-tc) |
| chironheihk | OFL-1.1 | 2 | sealed | 2025 The Chiron Hei HK Project Authors (https://github.com/chiron-fonts/chiron-hei-hk). |
| chironsunghk | OFL-1.1 | 2 | train | 2025 The Chiron Sung HK Project Authors (https://github.com/chiron-fonts/chiron-sung-hk). |
| davidlibre | OFL-1.1 | 3 | dev | 2016 The David Libre Project Authors (https://github.com/meirsadan/david-libre), with reserved font name "Hadash", "Gentium" and 'SIL'. |
| dhurjati | OFL-1.1 | 1 | train | (c) 2012 Andhrapradesh Society for Knowledge Networks (fonts.siliconandhra.org) |
| eczar | OFL-1.1 | 1 | train | 2014 The Eczar Project Authors (https://github.com/rosettatype/eczar) |
| elmessiri | OFL-1.1 | 1 | train | 2015 The El Messiri Project Authors (https://github.com/Gue3bara/El-Messiri) |
| frankruhllibre | OFL-1.1 | 1 | train | 2015 The Frank Ruhl Libre Project Authors (https://github.com/fontef/frankruhllibre) |
| galada | OFL-1.1 | 1 | train | 2015 Jeremie Hornus, Yoann Minet, Juan Bruce Copyright (c) 2010, Pablo Impallari (www.impallari.com/impallari@gmail.com). Copyright (c) 2010, 2011, Alexei Vanyashin (www.cyreal.org/a@cyreal.org), with Reserved Font Name Lobster. |
| gayathri | OFL-1.1 | 3 | train | 2019 The Gayathri Project Authors (https://gitlab.com/smc/fonts/gayathri) |
| gidugu | OFL-1.1 | 1 | train | 2025 The Gidugu Project Authors (https://github.com/googlefonts/gidugu) |
| gothica1 | OFL-1.1 | 3 | train | (C) Copyright HanYang I&C Co.,Ltd. All rights reserved. |
| gowunbatang | OFL-1.1 | 2 | train | 2021 The Gowun Batang Project Authors (https://github.com/yangheeryu/Gowun-Batang) |
| gowundodum | OFL-1.1 | 1 | train | 2021 The Gowun Dodum Project Authors (https://github.com/yangheeryu/Gowun-Dodum) |
| gurajada | OFL-1.1 | 1 | train | (c) 2012 Silicon Andhra (fonts.siliconandhra.org). Copyright (c) 2013, Juan Pablo del Peral (juandelperal@htfonts.com), with Reserved Font Names 'Alegreya Sans' |
| hahmlet | OFL-1.1 | 1 | train | 2020 The Hahmlet Project Authors (https://github.com/hyper-type/hahmlet) |
| halant | OFL-1.1 | 3 | train | (c) 2014, Indian Type Foundry (info@indiantypefoundry.com). |
| harmattan | OFL-1.1 | 3 | train | (c) 2007-2008, The C&MA Guinea Fulbe Team; |
| heebo | OFL-1.1 | 1 | train | 2014 The Heebo Project Authors (https://github.com/OdedEzer/heebo) |
| hinamincho | OFL-1.1 | 1 | train | 2020 The Hina Mincho Project Authors (https://github.com/satsuyako/Hina-Mincho) |
| hind | OFL-1.1 | 3 | train | (c) 2014, Indian Type Foundry (info@indiantypefoundry.com). |
| hindguntur | OFL-1.1 | 3 | sealed | (c) 2015 Indian Type Foundry (info@indiantypefoundry.com) |
| hindmadurai | OFL-1.1 | 3 | sealed | (c) 2015 Indian Type Foundry (info@indiantypefoundry.com) |
| hindmysuru | OFL-1.1 | 3 | sealed | (c) 2015 Indian Type Foundry (info@indiantypefoundry.com) |
| hindsiliguri | OFL-1.1 | 3 | sealed | (c) 2015 Indian Type Foundry (info@indiantypefoundry.com) |
| hindvadodara | OFL-1.1 | 3 | sealed | (c) 2015 Indian Type Foundry (info@indiantypefoundry.com) |
| hubballi | OFL-1.1 | 1 | train | 2016 The Hubballi Project Authors (https://github.com/erinmclaughlin/Hubballi) |
| ibmplexsansarabic | OFL-1.1 | 3 | sealed | © 2017 IBM Corp. with Reserved Font Name "Plex" |
| ibmplexsansdevanagari | OFL-1.1 | 3 | sealed | © 2017 IBM Corp. with Reserved Font Name "Plex" |
| ibmplexsanshebrew | OFL-1.1 | 3 | sealed | © 2017 IBM Corp. with Reserved Font Name "Plex" |
| ibmplexsansjp | OFL-1.1 | 3 | sealed | © 2017 IBM Corp. with Reserved Font Name "Plex" |
| ibmplexsanskr | OFL-1.1 | 3 | sealed | © 2017 IBM Corp. with Reserved Font Name "Plex" |
| jejugothic | OFL-1.1 | 1 | sealed | 2014 Jeju Special Self-Governing Province (jmg0987@korea.kr), with Reserved Font Name 'Jeju Hallasan, 'Jeju Gothic, 'Jeju Myeongjo'. |
| jejumyeongjo | OFL-1.1 | 1 | sealed | 2014 Jeju Special Self-Governing Province (jmg0987@korea.kr), with Reserved Font Name 'Jeju Hallasan, 'Jeju Gothic, 'Jeju Myeongjo'. |
| kaiseiopti | OFL-1.1 | 3 | train | 2020 The Kaisei Project Authors (https://github.com/Font-Kai/Kaisei) |
| kalam | OFL-1.1 | 3 | train | (c) 2014, Indian Type Foundry (info@indiantypefoundry.com). |
| karma | OFL-1.1 | 3 | train | (c) 2014, Indian Type Foundry (info@indiantypefoundry.com). |
| kavivanar | OFL-1.1 | 1 | train | (c) 2015, Tharique Azeez (http://thariqueazeez.com/zeezat@gmail.com) |
| khand | OFL-1.1 | 3 | train | (c) 2014, Indian Type Foundry (info@indiantypefoundry.com). |
| kleeone | OFL-1.1 | 2 | train | 2020 The Klee Project Authors (https://github.com/fontworks-fonts/Klee) |
| kufam | OFL-1.1 | 2 | train | 2019 The Kufam Project Authors (https://github.com/originaltype/kufam) |
| kumarone | OFL-1.1 | 1 | train | (c) 2015 Indian Type Foundry (info@indiantypefoundry.com) |
| lakkireddy | OFL-1.1 | 1 | train | (c) 2011 Silicon Andhra (fonts.siliconandhra.org). Copyright (c) 2010 by Font Diner, Inc DBA Sideshow. |
| lateef | OFL-1.1 | 3 | train | (c) 1994-2025, SIL Global (https://www.sil.org/), with |
| lemonada | OFL-1.1 | 1 | train | 2011 The Lemonada Project Authors (https://github.com/Gue3bara/Lemonada) |
| lohitbengali | OFL-1.1 | 1 | train | 2011-12 Lohit Fonts Project contributors |
| lxgwwenkaitc | OFL-1.1 | 3 | train | 2024 The LXGW WenKai Project Authors (https://github.com/lxgw/LxgwWenkaiTC) |
| mada | OFL-1.1 | 1 | train | 2015-2022 The Mada Project Authors (https://github.com/aliftype/mada), with Reserved Font Name "Source". |
| mallanna | OFL-1.1 | 1 | train | (c) 2012 Andhrapradesh Society for Knowledge Networks (fonts.siliconandhra.org). Copyright (c) 2011, Vernon Adams (vern@newtypography.co.uk), with Reserved Font Name Nunito |
| mandali | OFL-1.1 | 1 | train | (c) 2012 SiliconAndhra (fonts.siliconandhra.org). Copyright (c) 2011, Vernon Adams (vern@newtypography.co.uk), with Reserved Font Name Nunito |
| manjari | OFL-1.1 | 3 | train | 2018 The Manjari Project Authors (https://github.com/smc/manjari |
| markazitext | OFL-1.1 | 1 | train | 2017 The Markazi Text Project Authors (https://github.com/BornaIz/markazitext) |
| martel | OFL-1.1 | 3 | dev | (c) 2015 Dan Reynolds. Copyright (c) 2010-2015, Sorkin Type Co (www.sorkintype.com) with Reserved Font Name 'Merriweather' |
| mina | OFL-1.1 | 2 | train | 2015 The Mina Project Authors, with Reserved Font Name 'Exo' |
| miriamlibre | OFL-1.1 | 1 | sealed | 2023 The Miriam Libre Project Authors (https://github.com/simoncozens/Miriam-Libre/) |
| mplus1p | OFL-1.1 | 3 | train | 2016 The M+ Project Authors. |
| mukta | OFL-1.1 | 3 | train | (c) 2014, Girish Dalvi, Ek Type. All rights reserved. |
| muktamahee | OFL-1.1 | 3 | sealed | (c) 2017, Ek Type. All rights reserved. |
| nanumgothic | OFL-1.1 | 3 | dev | (c) 2010, NHN Corporation (http://www.nhncorp.com), |
| nanummyeongjo | OFL-1.1 | 3 | train | (c) 2010, NHN Corporation (http://www.nhncorp.com), |
| nats | OFL-1.1 | 1 | train | (c) 2012 Silicon Andhra (fonts.siliconandhra.org). Copyright (c) 2011-2012, Julieta Ulanovsky (julieta.ulanovsky@gmail.com), with Reserved Font Names 'Montserrat' |
| notokufiarabic | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/arabic) |
| notonaskharabic | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/arabic) |
| notonastaliqurdu | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/nastaliq) |
| notosansarabic | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/arabic) |
| notosansbengali | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/bengali) |
| notosansdevanagari | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/devanagari) |
| notosansgujarati | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/gujarati) |
| notosansgurmukhi | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/gurmukhi) |
| notosanshebrew | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/hebrew) |
| notosansjp | OFL-1.1 | 1 | dev | 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source' |
| notosanskannada | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/kannada) |
| notosanskr | OFL-1.1 | 1 | dev | 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source' |
| notosansmalayalam | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/malayalam) |
| notosansoriya | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/oriya) |
| notosanssc | OFL-1.1 | 1 | dev | 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source' |
| notosanstamil | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/tamil) |
| notosanstc | OFL-1.1 | 1 | dev | 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source' |
| notosanstelugu | OFL-1.1 | 1 | dev | 2022 The Noto Project Authors (https://github.com/notofonts/telugu) |
| notoserifbengali | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/bengali) |
| notoserifdevanagari | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/devanagari) |
| notoserifgujarati | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/gujarati) |
| notoserifgurmukhi | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/gurmukhi) |
| notoserifhebrew | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/hebrew) |
| notoserifjp | OFL-1.1 | 1 | train | 2012 Google Inc. All Rights Reserved. |
| notoserifkannada | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/kannada) |
| notoserifkr | OFL-1.1 | 1 | train | 2012 Google Inc. All Rights Reserved. |
| notoserifmalayalam | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/malayalam) |
| notoseriforiya | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/oriya) |
| notoserifsc | OFL-1.1 | 1 | train | 2012 Google Inc. All Rights Reserved. |
| notoseriftamil | OFL-1.1 | 2 | train | 2022 The Noto Project Authors (https://github.com/notofonts/tamil) |
| notoseriftc | OFL-1.1 | 1 | train | 2012 Google Inc. All Rights Reserved. |
| notoseriftelugu | OFL-1.1 | 1 | train | 2022 The Noto Project Authors (https://github.com/notofonts/telugu) |
| ntr | OFL-1.1 | 1 | train | (c) 2012 Silicon Andhra (fonts.siliconandhra.org). Copyright (c) 2011, Joe Prince, Admix Designs (http://www.admixdesigns.com/) with Reserved Font Name Varela Round. |
| palanquin | OFL-1.1 | 3 | sealed | 2014 Pria Ravichandran (pria.ravichandran@gmail.com) |
| pavanam | OFL-1.1 | 1 | train | (c) 2015, Tharique Azeez (http://thariqueazeez.com / zeezat@gmail.com). Copyright (c) 2012, vernon adams (vern@newtypography.co.uk) |
| peddana | OFL-1.1 | 1 | train | (c) 2012 Andhrapradesh Society for Knowledge Networks (fonts.siliconandhra.org). Copyright (c) 1997-2014, SIL International (http://scripts.sil.org/) with Reserved Font Names "Charis" and "SIL". |
| ponnala | OFL-1.1 | 1 | train | (c) 2012 Silicon Andhra (fonts.siliconandhra.org) |
| poppins | OFL-1.1 | 3 | train | 2020 The Poppins Project Authors (https://github.com/itfoundry/Poppins) |
| rajdhani | OFL-1.1 | 3 | train | (c) 2014, Indian Type Foundry (info@indiantypefoundry.com). |
| ramabhadra | OFL-1.1 | 1 | train | (c) 2012 Andhra Pradesh Society for Knowledge Networks (fonts.siliconandhra.org). Digitized data copyright (c) 2010-2012 Google Corporation. |
| ramaraja | OFL-1.1 | 1 | train | (c) 2012 Silicon Andhra (fonts.siliconandhra.org). Copyright (c) 2010, Sebastian Kosch (sebastian@aldusleaf.org), with Reserved Font Name 'Crimson' |
| rasa | OFL-1.1 | 2 | train | 2015 The Yrsa-Rasa Project Authors (https://github.com/rosettatype/yrsa-rasa/) |
| readexpro | OFL-1.1 | 1 | train | 2018 The Readex Pro Project Authors (https://github.com/ThomasJockin/readexpro), with Reserved Font Name “RevReading Lexend”. |
| rubik | OFL-1.1 | 2 | train | 2015 The Rubik Project Authors (https://github.com/googlefonts/rubik) |
| sarala | OFL-1.1 | 2 | train | 2015 by Andres Torresi. All rights reserved. |
| sawarabigothic | OFL-1.1 | 1 | train | 2016 The Sawarabi Gothic Project Authors. |
| scheherazadenew | OFL-1.1 | 3 | train | (c) 1994-2026, SIL Global (https://www.sil.org/), |
| secularone | OFL-1.1 | 1 | train | 2016 The Secular One Project Authors (https://github.com/googlefonts/secular) |
| shipporimincho | OFL-1.1 | 3 | train | 2021 The Shippori Mincho Project Authors (https://github.com/fontdasu/ShipporiMincho) |
| songmyung | OFL-1.1 | 1 | train | 2018 The SongMyung Project Authors |
| suezone | OFL-1.1 | 1 | train | 2016 Michal Sahar. All rights reserved. |
| sunflower | OFL-1.1 | 3 | train | 2008 The Sunflower Project Authors |
| suranna | OFL-1.1 | 1 | train | (c) 2012 Andhrapradesh Society for Knowledge Networks (fonts.siliconandhra.org). Copyright (c) 2011, Cyreal (www.cyreal.org) with Reserved Font Name 'Prata' |
| suravaram | OFL-1.1 | 1 | train | (c) 2012 Silicon Andhra (fonts.siliconandhra.org). Copyright (c) 2011 by vernon adams (vern@newtypography.co.uk) with Reserved Font Name 'Tienne' |
| tajawal | OFL-1.1 | 3 | train | 2018 Boutros International. (http://www.boutrosfonts.com) |
| tenaliramakrishna | OFL-1.1 | 1 | train | (c) 2012 Andhrapradesh Society for Knowledge Networks (fonts.siliconandhra.org). Copyright (c) 2011, Wojciech Kalinowski (wmk69@o2.pl), with Reserved Font Names 'Classica' |
| timmana | OFL-1.1 | 1 | train | (c) 2012 Andhrapradesh Society for Knowledge Networks (fonts.siliconandhra.org). Copyright (c) 2011, Sergiy Tkachenko (www.4thfebruary.com.ua info@4thfebruary.com.ua), with Reserved Font Names 'Sansus', 'Webissimo'. |
| tirobangla | OFL-1.1 | 2 | train | 2020 The Indigo Project Authors (https://github.com/TiroTypeworks/Indigo) |
| tirogurmukhi | OFL-1.1 | 2 | train | 2020 The Indigo Project Authors (https://github.com/TiroTypeworks/Indigo) |
| tirokannada | OFL-1.1 | 2 | train | 2020 The Indigo Project Authors (https://github.com/TiroTypeworks/Indigo) |
| tirotamil | OFL-1.1 | 2 | train | 2020 The Indigo Project Authors (https://github.com/TiroTypeworks/Indigo) |
| varelaround | OFL-1.1 | 1 | train | 2023 The Varela Round Project Authors (https://github.com/alefalefalef/Varela-Round-Hebrew/), with Reserved Font Names 'Varela' and ‘Varela Round’. |
| vazirmatn | OFL-1.1 | 1 | dev | 2015 The Vazirmatn Project Authors (https://github.com/rastikerdar/vazirmatn) |
| yantramanav | OFL-1.1 | 3 | train | 2014, Erin McLaughlin (hello@erinmclaughlin.com). Copyright 2010, Google Inc. All Rights Reserved. |
| zcoolkuaile | OFL-1.1 | 1 | train | 2018 The ZCOOL KuaiLe Project Authors (https://github.com/googlefonts/zcool-kuaile) |
| zcoolqingkehuangyou | OFL-1.1 | 1 | train | 2018 The ZCOOL QingKe HuangYou Project Authors (https://www.github.com/googlefonts/zcool-qingke-huangyou) |
| zcoolxiaowei | OFL-1.1 | 1 | train | 2018 The ZCOOL XiaoWei Project Authors (https://github.com/googlefonts/zcool-xiaowei/) |
| zenkakugothicantique | OFL-1.1 | 3 | sealed | 2022 The Zen Kaku Gothic Project Authors (https://github.com/googlefonts/zen-kakugothic) |
| zenkakugothicnew | OFL-1.1 | 3 | train | 2022 The Zen Kaku Gothic Project Authors (https://github.com/googlefonts/zen-kakugothic) |
| zenoldmincho | OFL-1.1 | 3 | train | 2021 The Zen Old Mincho Project Authors (https://github.com/googlefonts/zen-oldmincho) |

The competitors measured as information rows in `bench/` (Tesseract with its `tessdata_best` models, PaddleOCR, Apple Vision) are run as released
programs on page images; none of their code or model files is used by or distributed with this project.

### Evaluation sources a user can fetch

The benchmark harness in `bench/` can build evaluation pages from sources it fetches itself; nothing from them is committed.

- **US federal government works.** Pages and PDFs published by US federal agencies. Works of the United States Government are
  not subject to US copyright: 17 U.S.C. § 105(a), "Copyright protection under this title is not available for any work of
  the United States Government". `realweb.py` skips pages whose text carries a copyright or permission notice. You supply the
  list of PDFs and pages to `realpdf.py` and `realweb.py`, and you are responsible for choosing only federal works.
- **U.S. Web Design System (USWDS) pages.** https://github.com/uswds/uswds — the project is in the public domain, and
  contributions by the General Services Administration are released under CC0 1.0 Universal
  (https://creativecommons.org/publicdomain/zero/1.0/). Fonts, icons and style files bundled in it keep their own licences
  (SIL Open Font License 1.1 for Source Sans, Merriweather and Public Sans; Apache License 2.0 for Roboto Mono and Material
  icons); the harness captures rendered page text, not those files.
- **Wikipedia articles**, when the harness is given a title, are fetched as a permanent revision link and are available under
  CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); the pages are used for local evaluation only and are not
  redistributed.
- **US Treasury financial reports** (the real slice of the financial-document benchmark in `bench/`): six Monthly Treasury Statements
  from the Bureau of the Fiscal Service (fiscaldata.treasury.gov) and the Department of the Treasury's Agency Financial Report for fiscal
  year 2024 (home.treasury.gov). They are works of the United States Government: 17 U.S.C. § 105(a), "Copyright protection under this
  title is not available for any work of the United States Government". The Fiscal Service's site also says "The data on this site is
  available to copy, adapt, redistribute, or otherwise use for non-commercial and commercial purposes." These PDFs are fetched by
  script from their publishers (`bench/fin-dev-real-urls.json` records the URL, size and SHA-256 of each); they are not redistributed in this repository or in the
  packages, and no model was trained on them. Pages that carry a copyright or permission notice are dropped. The reading of each
  publisher's notice is in `bench/fin-dev-real-licences.md`.
- **Our own generated pages** have no third-party terms; the generators and seeds are in `bench/`.

### Device-display training and evaluation data

The window finder, refiner and display recognizer of 1.6.0 were trained on exact-truth synthetic displays and on the real and generated photos below, with the datasets' own labels (boxes, digit classes, readings) where they have them. Photos and crops are not redistributed. The held-out part of each real source is used only for evaluation. Sources are listed in `training/data/display_sources.yaml`.

- **YUVA EB** (Mendeley Data, https://data.mendeley.com/datasets/fnn44p4mj8/1, CC0 1.0): photos of seven-segment electricity-meter displays with digit boxes.
- **Zenodo meter digits** (https://zenodo.org/records/24287729, Creative Commons Attribution 4.0 International): about 22,000 single-digit crops of meter displays from the University of Novi Sad (Future Internet 2024, 16(11):402), joined into lines for the recognizer.
- **Yandex water meters** (Kaggle, tapakah68/yandextoloka-water-meters-dataset; the page's licence field reads Creative Commons Attribution-NonCommercial-NoDerivatives 4.0): 1,244 photos of water meters with a polygon around each counter, used to train the window finder; one photo in eight is held out. The photos are not redistributed and no derivative of them is distributed; the trained model weights are not a copy of the images.
- **SSDI, Seven Segment Display on Industry** (https://prip.it.kmitl.ac.th/seven-segment-display-on-industry-ssdi-dataset/; the page says it is free to use for academic research and asks for the citation S. Popayorm et al., JCSSE 2019, pp. 224-229): 48 labelled frames, used to train the window finder.
- **Roboflow Universe projects** (licence as declared by each project): bhautik-pithadiya/7-segment-display-gxhnj (Public Domain); labmonitor/7-segment-digit-number-display, seven-segment-display/7-segment-tmnsi, pocorc/seven-segment-digits-x5td4, workspace-6gwku/digital-meter-reader, piyush-kumar-uou3u/digital-meter-gzxcg and datacluster-labs-agryi/digital-thermometer-reading (Creative Commons Attribution 4.0, https://creativecommons.org/licenses/by/4.0/). Credit goes to the project authors and to DataCluster Labs for the thermometer photos.
- **Kaggle: loclaurote/seven-segment-display-dataset-yolov5** (the licence field reads "CC0: Public Domain") and **cramatsu/7-segment-display-yolov8** (MIT).
- **Wikimedia Commons photographs of devices with displays**, each under its own licence (CC0, public domain, CC BY or CC BY-SA); the files, authors and licences are listed in `training/data/display_commons_candidates.json` and `bench/` source lists. They are used for training and evaluation, are not redistributed, and the attribution of CC BY and CC BY-SA files is the listed author's.
- **DataCluster Labs thermometer photos** (Creative Commons Attribution 4.0) in the evaluation set.
- **Generated device photos**: about 17,000 photographs of glucose and blood-pressure monitors, thermometers, scales, clocks, thermostats, meters and similar devices, generated from text prompts with OpenAI's image model at known readouts, kept only where a check against the prompt's readout agreed. The prompt text is the label; the images are not redistributed.
- **DSEG seven-segment fonts**, version 0.46 by keshikan (SIL Open Font License 1.1, https://github.com/keshikan/DSEG), used unmodified to render synthetic displays for evaluation. The training renderer draws its own segments and uses no font.

### Fonts in the test fixtures

The small files in `testdata/` and the consumer smoke test are generated by scripts in this repository, with no third-party content and
no model output; they are CC0.

- `testdata/pages/skewed-two-column.png` and the other pages made by `tools/skew_pages.py` are set in Liberation Serif and Liberation
  Sans (SIL Open Font License 1.1, https://openfontlicense.org), or in DejaVu Sans and Serif where a page uses them (the free licence of
  the DejaVu fonts, https://dejavu-fonts.github.io/License.html). The fonts are used unmodified and rendered into the images; no font
  file is distributed.
- `testdata/fax/std-g3.tif` is drawn with the default font that ships inside the Pillow imaging library (`tools/make-fax-fixture.py`). It
  is a bitmap of five lines of generated text; no font file is distributed. The consumer smoke test's `hello.png` is rendered with DejaVu
  Sans by OneImage.Text.
