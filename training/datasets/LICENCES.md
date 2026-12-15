# Terms verdicts

Checked 2026-10-23 from each dataset's own licence text and the source collection's terms. Quotes are verbatim.

## CORD v2 — usable (CC BY 4.0)

- Source: https://github.com/clovaai/cord (README): "This work is licensed under a Creative Commons Attribution 4.0 International License", linking http://creativecommons.org/licenses/by/4.0/. The dataset card of the official release, https://huggingface.co/datasets/naver-clova-ix/cord-v2, carries `license: cc-by-4.0`.
- Use for training, evaluation and publishing numbers is allowed with attribution (Park et al., "CORD: A Consolidated Receipt Dataset for Post-OCR Parsing", Document Intelligence Workshop at NeurIPS 2019); images are not redistributed by us.
- Official splits: 800 train / 100 dev / 100 test. The README notes that some labels of the paper's full class set were removed for Indonesian legal reasons; only the released classes exist.

## DocLayNet 1.0.0 — usable (CDLA-Permissive-1.0)

- Source: https://github.com/DS4SD/DocLayNet (LICENSE is the Community Data License Agreement – Permissive – Version 1.0; the Hugging Face card says "License: CDLA-Permissive-1.0").
- §2.1: "Data Provider(s) hereby grant(s) to You a worldwide, non-exclusive, irrevocable (except as provided in Section 5) right to: (a) Use Data; and (b) Publish Data."
- §3.1 conditions apply only if we publish the data: give recipients the licence text and keep credit and attribution. §3.4: "This Agreement imposes no obligations or restrictions on Your Use or Publication of Results." Models trained on the data and metrics computed on it are Results.
- The pages are rendered from public-source documents (annual reports, papers, laws, tenders, manuals, patents); the licence is the provider's grant for the dataset as published. We do not republish pages.

## PubLayNet 1.0.0 — annotations usable; images usable for training and aggregate numbers, not for redistribution

- Source: `LICENSE.txt` inside `labels.tar.gz` (same text as LICENSE.md in https://github.com/ibm-aur-nlp/PubLayNet): "The annotations in this dataset belong to IBM and are licensed under a Community Data License Agreement – Permissive – Version 1.0 License. ## Images IBM does not own the copyright of the images. Use of the images must abide by the PMC Open Access Subset Terms of Use."
- So the CDLA covers the annotations only. The images are PubMed Central pages. The README says they come from the "PubMed Central Open Access Subset (commercial use collection)".
- PMC, https://pmc.ncbi.nlm.nih.gov/tools/textmining/: "Commercial use allowed: CC0, CC BY, CC BY-SA, CC BY-ND". https://pmc.ncbi.nlm.nih.gov/tools/openftlist/: "License terms vary. Please refer to the license statement in each article for specific terms of use. Users of this dataset are directly and solely responsible for compliance with copyright restrictions".
- Consequences: (1) every image is under a Creative Commons licence that allows commercial use, so training a layout model on it and publishing metrics is allowed; (2) the images stay on the worker and are never redistributed, which also avoids BY-SA and BY-ND conditions on redistribution; (3) CC BY attribution applies to redistributed copies, not to model weights, and `licence/pmcids_*.txt` (written by the fetch) lists the articles used so a notice or per-article lookup can be produced; (4) the licence per article is not in the package, so the BY-SA / BY-ND share is unknown without a lookup in PMC's file list. Residual risk: a court could read BY-ND/BY-SA differently for model training; this is a legal judgement, not a licence-text question.
- PMC's rule against systematic downloading applies to the PMC website, not to this dataset, which IBM redistributed.

## UNLV-ISRI OCR test data — no-go (not fetched)

- Source: Google Code Archive project `isri-ocr-evaluation-tools` (https://code.google.com/archive/p/isri-ocr-evaluation-tools, project metadata at https://storage.googleapis.com/google-code-archive/v2/code.google.com/isri-ocr-evaluation-tools/project.json): `"license":"asf20","contentLicense":""`. The Apache 2.0 licence is the project's, which holds the evaluation source code; no content licence is stated for the page images and ground truth, and the downloaded archive (checked for one 7.8 MB set, then deleted) holds only `.tif`, `.txt` and `.uzn` files with no readme, notice or licence.
- The images are scans of business letters, DOE reports, magazines, newspapers and legal documents from 1992–1996, each with its own third-party copyright. The tool sources carry "Copyright 1996 The Board of Regents of the Nevada System of Higher Education, on behalf, of the University of Nevada, Las Vegas, Information Science Research Institute".
- Verdict: unclear; not clearly usable for evaluation and publication of numbers. Not fetched. Options: leave it out (recommended; the held-out synthetic, rendered and public-domain sets cover clean print); or ask UNLV's ISRI in writing for terms; or use only the DOE sets, which may be US-government works, after a per-document check.

## Generated receipt photos — usable for training and evaluation; not redistributed

- What it is: receipt photographs generated with Google Gemini 3.1 Flash Image from short free-text prompts (store, occasion, setting, camera conditions; fictional receipts), and transcribed line by line by Anthropic Claude Sonnet. The transcription is the truth; photos it cannot read confidently are dropped, and lines it marks unsure are never used as labels.
- Use: the images and the transcriptions train and evaluate our own recognizer. The images, the transcriptions and the prompts stay on the training machine and are not redistributed or published.
- Everything that reads these files (`gen/receipt_photos.py`) takes a local directory of images and a directory of label JSON; neither is tracked here. Splits are by image hash (`dev`, `calib`, `train`); `dev` is never trained on and `calib` fits the confidence map only.

## SmartDoc 2015 challenge 1, v2.0.0 (document outlines in phone video frames) — usable (CC BY 4.0)

- Source: https://github.com/jchazalon/smartdoc15-ch1-dataset (README): "The associated dataset, like this new version, are licensed under a Creative Commons Attribution 4.0 International License <http://creativecommons.org/licenses/by/4.0/>." The original record, https://zenodo.org/records/1230218, states the same. Attribution: Burie et al., "ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc)", ICDAR 2015.
- What it is: 150 tablet video clips (about 25,000 frames) of 30 printed A4 pages on 5 backgrounds, with the document quadrilateral annotated in every frame by the dataset authors. Those quadrilaterals are the training and evaluation labels; nothing is labelled by us.
- Use: training and development of the document outline model, split by background (one whole background is held out). Frames stay on the training machine and are not redistributed. Checked 2026-12-13.

## MIDV-2020 photos (document outlines in phone photos of identity documents) — usable (CC BY-SA 2.5)

- Source: Zenodo record 18786808, `license.txt`: "This work is licensed under the Creative Commons Attribution-ShareAlike 2.5 Generic License." It adds: "The images of faces were obtained using Generated Photos (https://generated.photos/), the users are encouraged to include the Generated Photos attribution in any derivative works." Citation: Bulatov et al., "MIDV-2020: A Comprehensive Benchmark Dataset for Identity Document Analysis", Computer Optics 46(2), 2022.
- What it is: 1000 mock documents of 10 types, each photographed once with a quadrilateral annotated by the authors (the labels we train on; nothing is labelled by us). The documents are mock, with generated faces, so no personal data.
- Use: training and development of the document outline model from the photos of seven types; alb_id, fin_id and grc_passport are held out for a real-photo evaluation and skipped everywhere, and one more type is a development slice. Photos stay on the training machine. Weights trained on the photos carry the attribution above in THIRD-PARTY-NOTICES. Checked 2026-12-13.

## Roboflow Universe document-segmentation projects (document outlines in photos) — usable (CC BY 4.0, per project)

- Source: each project's page on https://universe.roboflow.com, checked 2026-12-13: "License: CC BY 4.0" and "This dataset is available under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)"; the project API reports the same licence field. Projects used are listed in `manifests/roboflow_outline.json`. Projects whose page states no licence (DOCAI "Document Segmentation") and the box-only "Document Scanner" set were not used.
- Labels: the authors' polygons, fitted by four vertices and kept only when the fit covers the polygon (IoU 0.93); nothing is labelled by us. Downloads need an account on the service; the key is read from the environment and never stored.
- Exclusion: every picture is compared with every evaluation photo by a 64-bit difference hash (Hamming distance 10 or less drops it), and with the other projects (4 or less drops it).
- Use: training and development of the document outline model; photos stay on the training machine.

## Roboflow Universe receipt and scene projects, and two Kaggle sets (outline photos) — usable (MIT, CC BY 4.0, CC0)

- Source, checked 2026-12-13 on each project's or dataset's own page and through its API licence field:
  - occam/receipt-segmentation-z4vqo: "License: MIT" (training; the authors' receipt polygons, fitted to four vertices as above).
  - receipts-nvxn4/receipt-segmentation-xdr0e, c-nguyn-s-workspace-s22b7/receipt-segmentation-yrfug, oliver-verity-ky3zx/receipt-739sw: "This dataset is available under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/)" (development only).
  - yolo-object-detection-custom-dataset/study-desk-items (training) and patrickjamess-workspace/desk-items-segmentation (development): the same CC BY 4.0 sentence; used only as pictures with no document in them, and a picture is dropped when its annotations name a paper-like class.
  - Kaggle tiendq/dataset-document-scanner: licence field "MIT" (development only; the authors' corner annotations). Kaggle markcsizmadia/object-detection-batteries-dices-and-toy-cars: licence field "CC0: Public Domain" (development only, no-document pictures).
  - Kaggle mdarobinislam/document-image-segmentation-yolo-masks: licence field "Attribution 4.0 International (CC BY 4.0)", checked 2026-12-13 through the dataset API (620 phone photos with one four-point polygon each; training and development, one shooting session held out). Checked and not used: mudamanchuguru/receipt-detection-dataset-yolo (Apache 2.0, axis-aligned boxes only, so no corners), sordi-ai/office-dataset (MIT, rendered office scenes with boxes), the NC/ND/unknown-licence sets in the search results.
- The uploader's licence declaration is what the services state; neither says where the photos came from. Exclusion by difference hash against the evaluation photos applies as above.
- Use: training and development of the document outline model; photos stay on the training machine. Attribution for the CC BY and MIT sets is in THIRD-PARTY-NOTICES.
