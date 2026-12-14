# Real-photo document outline set v5: sources and licences

A third confirmation set for the document outline finder, disjoint from versions 1 to 4 and from every training and development set. 139 pictures: 94 with a document (paper 91, receipts 3) and 45 without. The pictures and the corner truth are not in this repository. The set is evaluation only and is never trained on.

**Sources.**

- Wild-OMR (Kutlu, Agca, Emiroglu, Akgul; Zenodo record 21710005), 33 phone photos of printed answer sheets. The data licence file states that the images, protocol and metadata "are licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0)" and that "You are free to share and adapt this material for any purpose, including commercially, provided you give appropriate credit". https://zenodo.org/records/21710005, checked 2026-12-14. Corners: the paper outline computed from the printed corner markers and the template geometry published with the dataset, checked on overlays. Hand-held crumpled-sheet photos are not used.
- Smithsonian Open Access, 30 museum photographs. Provider page: "you can download, share, and reuse millions of the Smithsonian's images—right now, without asking"; each record keeps its own rights field, and only items marked CC0 (public domain dedication) were taken. https://www.si.edu/openaccess, checked 2026-12-14.
- Museums Victoria Collections, 26 museum photographs. Provider page: "We apply open licenses wherever possible, including marking images as Public Domain as applicable"; images are licensed separately from text, so each file keeps the licence on its own record (CC BY 4.0 or Public Domain Mark here). https://collections.museumsvictoria.com.au/about, checked 2026-12-14.
- Flickr photographs found through the Openverse catalogue API, 50 pictures (5 with a document, 45 without); each file keeps the licence on its own record (CC BY, CC BY-SA) and is listed with its landing page in the sources file. Photographers used by version 4 are excluded.

Corners for museum and Flickr pictures: a background-colour segmentation checked on overlays (museum), or marked by hand on a gridded view and then overlay-checked (Flickr).

Licence counts: CC BY 4.0 47, CC0 1.0 32, CC BY 2.0 30, CC BY SA 2.0 18, Public Domain Mark 1.0 12. Pictures are used unmodified for evaluation and are not redistributed; attribution is by the sources file. Verdict: OK with conditions (attribution, share-alike notices kept, evaluation only, no redistribution).

**Shares of the 94 documents.** Wild-OMR 35.1%, museum photographs 59.6% (Smithsonian 31.9%, Museums Victoria 27.7%), Flickr 5.3%. The set is 26 documents short of the target of 120: licence-clear sources with a usable quad ran out, and more museum scans were available but would have made the set mostly museum scans. No version-5 document is a card, and receipts number only 3.

**Realism.** The museum scans (more than half of the documents) lie on uniform grey, white or black backdrops under even light, which is easier than a phone photo on a table. Absolute scores on this set are therefore not comparable with versions 1 to 4. The Wild-OMR sheets are phone photos, partly with the paper edge beyond the frame; for those the corner truth is extrapolated outside the picture.

**Classes** (rules as in version 4): `pale` mean colour step across the four edges under 30; `tilt` an edge more than 15 degrees off the axes or opposite sides differing by more than 1.3x; `hidden` a corner within 3 percent of the frame; `blank` a sheet with no print (chosen by eye). Counts: pale 26, hidden 43, tilt 4, blank 3. Tilt and blank are short; the set was not held back for them.

**Overlap check.** A 64-bit difference hash (distance at most 10) against every training-pool picture and the pictures of versions 1 to 4 flagged candidates, each confirmed with a 256-bit (16x16) difference hash. Seven near-uniform Wild-OMR pictures (glare or dim) came within 40 of 256 bits of a pool picture and were dropped; the smallest distance among the pictures kept is 41. No file hash matches.

Not used: Mendeley receipt photo set (an aggregate of unnamed public sources), Zenodo 14388077 delivery notes (the paper fills the frame), DLC-2021 and the MIDV family, KID34K (no licence), Europeana and digitaltmuseum items (provider terms not clear enough), Wikimedia Commons (used by earlier versions).

Per-picture ids, licences, authors, landing pages and hashes: `outline-real-eval-v5-sources.json`.
