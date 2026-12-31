import cv2
import numpy as np
import pytest

from add_to_library import add
from leafcg.core import (level_from_area, mlc_score, read_manifest, select_library,
                         write_manifest)
from prepare_manifest import build


@pytest.mark.parametrize("area,level", [(0, 0), (0.1, 1), (10, 1), (10.1, 2), (40, 2), (40.1, 3)])
def test_levels(area, level):
    assert level_from_area(area) == level


def test_factorised_similarity_equals_algorithm_1():
    rng = np.random.default_rng(0)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
    g, gc = unit(rng.normal(size=8)), unit(rng.normal(size=8))
    z, zc = unit(rng.normal(size=(5, 8))), unit(rng.normal(size=(7, 8)))
    w = rng.random(5)
    w /= w.sum()
    local = 0.0
    for i in range(5):
        for j in range(7):
            local += w[i] * (z[i] @ zc[j]) / 7
    expected = 0.3 * (g @ gc) + 0.7 * local
    got = mlc_score(g[None], (w @ z)[None], gc[None], zc.mean(0)[None], 0.3)
    assert got[0, 0] == pytest.approx(expected)


def test_library_is_balanced_and_disjoint():
    rows = [{"path": f"{d}{i}", "plant": "p", "disease": d, "level": 1}
            for d, n in (("a", 100), ("b", 3)) for i in range(n)]
    lib, rest = select_library(rows)
    assert sum(r["disease"] == "a" for r in lib) == 5
    assert sum(r["disease"] == "b" for r in lib) == 1
    assert len(lib) + len(rest) == 103
    assert not {r["path"] for r in lib} & {r["path"] for r in rest}


def make(folder, n, spot, offset=0):
    folder.mkdir(parents=True)
    for i in range(n):
        img = np.full((200, 200, 3), 255, np.uint8)
        cv2.ellipse(img, (100, 100), (80, 60), 0, 0, 360, (40, 160, 50), -1)
        if spot:
            cv2.circle(img, (100, 100), spot, (30, 70, 120), -1)
        img[0, 0] = (i, offset, spot)      # make every file unique
        cv2.imwrite(str(folder / f"{i}.png"), img)


def test_manifest_and_new_category(tmp_path):
    src = tmp_path / "src"
    make(src / "Tomato___healthy", 20, 0, 1)
    make(src / "Tomato___Early_blight", 20, 30, 2)
    make(src / "Potato___Late_blight", 5, 60, 3)
    make(src / "Grape___Black_rot", 4, 20, 4)
    rows = build(src, unseen=["Grape___Black_rot"], rare_below=10)
    by = lambda d: [r for r in rows if r["disease"] == d]
    assert {r["level"] for r in by("healthy")} == {0}
    assert {r["level"] for r in by("Early blight")} == {2}     # 19% of the leaf
    assert sum(r["split"] == "unseen" for r in rows) == 4
    assert [r["plant"] for r in rows if r["split"] == "unlabeled"] == [""] * 5
    lib = tmp_path / "library.csv"
    write_manifest(lib, rows[:2])
    make(tmp_path / "new", 3, 10, 5)
    assert add(lib, tmp_path / "new", "Lentil", "Virus", 2) == 3
    assert add(lib, tmp_path / "new", "Lentil", "Virus", 2) == 0
    assert len(read_manifest(lib)) == 5
