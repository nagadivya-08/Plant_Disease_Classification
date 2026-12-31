# Plant disease classification and severity grading via domain adaptation

A student re-implementation based on the description in Yuan et al.,
"A knowledge-driven unified framework for plant disease classification and
severity grading via domain adaptation", Plant Phenomics 8 (2026) 100233,
https://doi.org/10.1016/j.plaphe.2026.100233 (CC BY).

This is NOT the authors' code. Their code, data and weights are listed at
https://www.uniplantcg.samlab.cn . Cite the paper in your report.

## Run

    pip install -r requirements.txt
    pytest

    # 1. Data: folders named Plant___Disease (e.g. PlantVillage)
    python prepare_manifest.py --source PlantVillage --rare-below 400 --unseen "Grape___Black_rot"

    # 2. Stage I (run all three)
    python train_ckl.py --task plant --epochs 30
    python train_ckl.py --task disease --epochs 30
    python train_ckl.py --task level --epochs 30

    # 3. Stage II (run all three)
    python train_cda.py --task plant
    python train_cda.py --task disease
    python train_cda.py --task level

    # 4. Evaluate and demo
    python evaluate.py --split val --calibrate
    python evaluate.py --split test
    python evaluate.py --split unseen
    streamlit run app.py

Use a GPU (e.g. Google Colab). The first run downloads ImageNet weights.
For a quick trial that everything runs:
`python train_ckl.py --task plant --arch tiny --epochs 1` (repeat per task).
Lower --batch if memory runs out.

`--rare-below` and `--unseen` above are examples; choose them from your class counts.
For unseen classes, about 5% of their images go to data/library_unseen.csv. They are
used only as references by `evaluate.py --split unseen`, never for training.
A new category only works after you add reference images:

    python add_to_library.py --images folder --plant Grape --disease "Black rot" --level 2

## Paper to code

| Paper | Code |
|---|---|
| ViT, 256 px, 16 px patches, stride 11 | leafcg/model.py |
| Algorithm 1, eq. 2 (Multi-Level Contrast) | leafcg/model.py, leafcg/core.py |
| Contrastive library, about 5% | leafcg/core.py `select_library` |
| Eq. 3, cross-entropy + triplet | train_ckl.py |
| Eq. 4-10, teacher-student with LoRA | train_cda.py, leafcg/lora.py |
| Severity levels 0 / <=10 / <=40 / >40 % | leafcg/core.py |
| Table 1a baselines | baseline.py |
| Fig. 7 (full vs LoRA tuning) | train_cda.py --mode full, evaluate.py --suffix _full |
| Table 2a (library size) | evaluate.py --fraction |

## Our choices and differences (state these in your report)

- Not reported in the pages of the article, so chosen by us: alpha, lambda,
  margin, similarity temperature, LoRA rank, centring momentum, crop counts,
  batch size. See leafcg/config.py.
- Starts from ImageNet weights (`--no-pretrained` to train from scratch).
- Local similarity is averaged over library patches.
- Library features are refreshed once per epoch, not at every step.
- Centring subtracts the running mean, as in DINO.
- Local crops are resized to 256 px.
- "Unknown" warnings use a similarity threshold that we added.
- macro_TPR is mean per-class recall; it may not match the paper's open-set TPR.

## Do not copy the paper's numbers as yours

94.9% disease accuracy, 90.6% severity accuracy and 82.1% TPR are the authors'
results on Leaf-CG. Report only what your own runs give.

PlantVillage has no severity labels. Without lesion masks the levels here are
colour estimates, so severity accuracy would only show agreement with that
estimate. Use Leaf-CG labels, masks, or hand-checked levels for real results.
To use your own labels, write data/manifest.csv and data/library.csv with
columns path,plant,disease,level,split (train, val, test, unseen, unlabeled).
