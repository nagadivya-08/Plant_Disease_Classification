# Phase 1.6 — Final Approval Checklist (Before Phase 2)

Please review and confirm each decision below before starting Phase 2 (preprocessing & baseline model training).

---

## Automated Verification Status (Already Passed)

- [x] **All `38` Phase 1.5 files verified** (`0` missing, `0` corrupt, valid CSV/JSON/MD).
- [x] **Classification totals & stratification verified:** `95,560 / 20,559 / 20,530` (`136,649` internal eligible; `155/155` effective labels present in all 3 splits).
- [x] **PlantDoc isolation verified:** `0` rows in `train`/`validation`/`internal_test`; `2,499` in `classification_external_eval_plantdoc.csv`; `61` crop-only in `classification_excluded_and_held.csv`.
- [x] **Zero leakage rechecked independently:** `0` Agri `duplicate_group_id` overlaps, `0` `release_path` overlaps, `0` PlantSeg same-task or cross-task `image_md5` leaks.
- [x] **Exact reproducibility verified (`SEED = 42`):** `0` mismatches across `136,649` Agri rows and `232` PlantSeg rows.
- [x] **Original datasets & Phase 1.4/1.5 manifests untouched.**

---

## Decisions Requiring Human Approval

- [ ] **1. Approve overall Phase 1.5 split freeze** (`SEED = 42`, `classification_{train,validation,internal_test}.csv`, `plantseg_{leaf,disease}_seg_{train,validation,internal_test}.csv`) as the baseline benchmark for Phase 2.
- [ ] **2. Unresolved taxonomy (`21` internal + `2` PlantDoc-only `keep_separate_pending_review` labels):**
  - Confirm whether to keep all `23` separate for Phase 2 or approve specific merges (e.g., `wheat_wheat_bacterial_streak_(black_chaff)` with its accepted variants, `cherry_(including_sour)_*`, `apple_rust`/`apple_cedar_rust`, `corn_blight`, `tomato_yellow_virus`).
  - *Impact:* `corn_blight` and `tomato_yellow_virus` exist **only** in `plantdoc` (`classification_external_eval_plantdoc.csv`); decide whether to map them or exclude them from closed-set `155`-class PlantDoc domain-shift evaluation.
- [ ] **3. Auxiliary source roles inside Agri-Foundation-145k:**
  - Confirm keeping `cassava` (`21,397`), `plantseg_agri_subset` (`10,983`), `plantwild` non-crop-only (`7,165`), and `wheat` (`6,308`) inside the internal splits (and decide whether to run a D4 perceptual-duplicate check across those sources too if ultra-strict deduplication is required).
- [ ] **4. Low-support & extremely-low-support internal classes (`3` `<10`, `24` `10–49`, `31` `50–99`):**
  - Review [phase1_6_class_support_review.csv](phase1_6_class_support_review.csv) and confirm whether to retain all `155` classes with class-balanced loss/sampling or define a minimum-support training subset (e.g., `>= 50` or `>= 100`) while tracking rare classes separately.
- [ ] **5. Held/excluded records confirmation:**
  - Confirm keeping the `18` crop-only classes (`4,838` rows) excluded from disease classification.
  - Confirm keeping the `183` conflicting `tomatoleaf` camera stems (`765` rows) held out.
  - Confirm keeping `beet/sick_65` and `rye/sick_117` excluded from PlantSeg training/evaluation.
- [ ] **6. Final PlantSeg mask binarization threshold:**
  - Choose **`64`**, **`128`**, or **`192`** (note `rye__disease_seg` varies by median `±2.8%`, max `+6.8% / -6.3%` across `64..192`, while `beet` and `rye` leaves vary `< ±0.8%`).
- [ ] **7. Approve the `11` single-leaf beet severity candidates (+ conditional `beet/leaves/7` ↔ `sick_39`):**
  - Visually reviewed in [severity_candidates_review.png](phase1_6_plantseg_visual_review/severity_candidates_review.png); confirm approval as a **pixel-area sanity-check set** (not a standalone 4-grade severity training set, since all 12 pairs fall in `0.23%–11.79%`).
- [ ] **8. Define the 4-grade (`0`, `1`, `2`, `3`) severity grading criteria/protocol** separately before Phase 4 (not assumed or invented here).

---

*Once items 1–7 are confirmed (item 8 can wait until the severity phase), Phase 2 (preprocessing & baseline modeling) may begin.*
