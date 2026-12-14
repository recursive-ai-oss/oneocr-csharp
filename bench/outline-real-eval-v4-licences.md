# Real-photo document outline set v4: sources and licences

A second confirmation set for the document outline finder, disjoint from versions 1 to 3 and from every training and development set. 166 photographs: 119 with a document (receipts 50, cards 48, paper 13, blank sheets 8) and 47 without. The pictures and the corner truth are not in this repository. Corners: dataset quads for the cards; brightness-segmentation corners checked on overlays for the receipts; marked by hand on gridded views for the other pictures, then overlay-checked. The set is evaluation only and is never trained on.

**Sources.**

- MIDV-500 (Smart Engines; Arlazarov et al., Computer Optics 2019), 47 frames of ID cards, passports and licences with the dataset quads. Licence file: "This work is licensed under the Creative Commons Attribution-ShareAlike 2.5 Generic License". ftp://smartengines.com/midv-500/. (MIDV-2020 is not used.)
- Zenodo records 6371710 and 7213544 (invoice and receipt phone photos), 44 pictures. Rights: Creative Commons Attribution 4.0 International. https://zenodo.org/records/6371710, https://zenodo.org/records/7213544.
- Flickr photographs found through the Openverse catalogue API, 75 pictures; each file keeps the licence on its own record (CC0, CC BY, CC BY-SA or public domain mark) and is listed with its landing page in the sources file.

Licence counts: CC BY-SA 2.5 47, CC BY 2.0 45, CC BY 4.0 44, CC BY SA 2.0 18, CC0 1.0 8, Public Domain Mark 1.0 4. Pictures are used unmodified for evaluation and are not redistributed; attribution is by the sources file. Verdict: OK with conditions (attribution, share-alike notices kept, evaluation only, no redistribution).

**Classes** (rules as in version 2): `pale` mean colour step across the four edges under 30; `tilt` an edge more than 15 degrees off the axes or opposite sides differing by more than 1.3x; `hidden` a corner within 3 percent of the frame; `blank` a sheet with no print (chosen by eye). Counts: hidden 59, tilt 16, blank 8, pale 6. Pale-on-light and blank sheets are few because licence-clear sources for them are rare; the set does not reach the target counts for those two classes.

**Overlap check.** A 64-bit difference hash (distance at most 10) against every training-pool picture and the pictures of versions 1 to 3 flagged 66 pictures, mostly pale receipts and sheets that hash alike; each was confirmed with a 256-bit (16x16) difference hash against its two nearest matches: the smallest distance is 48 of 256, so no picture was dropped. No file hash matches.

Not used: Express Expense SRD (shares pictures with an excluded training set), DocXPand (non-commercial), SmartDoc challenge data, MIDV-2020, Wikimedia Commons (used by earlier versions), stock photo sites (custom terms).

Per-picture ids, licences, authors, landing pages and hashes: `outline-real-eval-v4-sources.json`.
