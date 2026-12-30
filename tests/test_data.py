import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from potato_leaf import CLASSES
from potato_leaf.config import PLANTVILLAGE
from potato_leaf.data import build_manifest, load_manifest


def test_manifest_describes_every_leaf_four_times():
    manifest = load_manifest()
    assert len(manifest) == 2152
    assert manifest.photo.is_unique
    assert (manifest.groupby("leaf_id").size() == 4).all()
    assert manifest.groupby("label").leaf_id.nunique().to_dict() == {
        "early_blight": 250,
        "healthy": 38,
        "late_blight": 250,
    }
    assert (manifest.groupby("leaf_id").label.nunique() == 1).all()


def test_no_photograph_is_stored_twice():
    manifest = load_manifest()
    sums = np.concatenate([manifest.sha256_color, manifest.sha256_segmented])
    assert len(set(sums)) == len(sums)


def test_folds_never_separate_a_leaf():
    manifest = load_manifest()
    y = manifest.label.map(CLASSES.index)
    for seed in range(5):
        split = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        for train, test in split.split(y, y, manifest.leaf_id):
            assert not set(manifest.leaf_id[train]) & set(manifest.leaf_id[test])
            assert set(y[test]) == {0, 1, 2}


@pytest.mark.skipif(not PLANTVILLAGE.exists(), reason="photographs not downloaded")
def test_downloaded_photographs_match_the_manifest():
    assert build_manifest().equals(load_manifest())
