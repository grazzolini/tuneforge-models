from __future__ import annotations

from dataclasses import replace

import pytest

from tuneforge_models.provenance import Dataset, Evidence, ModelIdentity, Origin, TrainingRun

CHECKPOINT = Evidence("checkpoint", "c" * 64)
PARENT = Evidence("upstream/parent-checkpoint", "b" * 64)
TRAINING = TrainingRun(
    datasets=(Dataset("example", "release-1", ("training", "validation"), "Dataset authors"),),
    repository="https://example.com/training",
    commit="a" * 40,
    config=Evidence("configs/synthetic.json", "d" * 64),
    seeds={"torch": 0},
    checkpoint=CHECKPOINT,
    evaluations=(Evidence("reports/synthetic.json", "e" * 64),),
)


def test_weight_origin_and_parent_require_real_training_evidence() -> None:
    upstream = ModelIdentity("music-model", "base.en", Origin.UPSTREAM)
    assert upstream.record() == {
        "family": "music-model", "variant": "base.en", "origin": "upstream",
    }
    trained = ModelIdentity("music-model", "example", Origin.TUNEFORGE_TRAINED, TRAINING)
    fine_tuned = ModelIdentity("music-model", "variant", Origin.FINE_TUNED, TRAINING, PARENT)

    assert "parent_checkpoint" not in trained.record()
    assert trained.record()["training"] == fine_tuned.record()["training"]
    assert fine_tuned.record()["parent_checkpoint"] == {
        "reference": "upstream/parent-checkpoint", "sha256": "b" * 64,
    }
    with pytest.raises(ValueError, match="training-mismatch"):
        replace(trained, training=None)
    with pytest.raises(ValueError, match="training-mismatch"):
        replace(upstream, training=TRAINING)
    with pytest.raises(ValueError, match="parent-mismatch"):
        replace(fine_tuned, parent_checkpoint=None)
    with pytest.raises(ValueError, match="parent-mismatch"):
        replace(trained, parent_checkpoint=PARENT)


def test_training_schema_requires_dataset_splits_revision_and_evaluations() -> None:
    with pytest.raises(ValueError, match="invalid-training-dataset"):
        replace(TRAINING.datasets[0], splits=())
    with pytest.raises(ValueError, match="invalid-training-dataset"):
        replace(TRAINING.datasets[0], revision="")
    with pytest.raises(ValueError, match="invalid-training-run"):
        replace(TRAINING, commit="main")
    with pytest.raises(ValueError, match="invalid-training-run"):
        replace(TRAINING, evaluations=())
    with pytest.raises(ValueError, match="invalid-evidence-reference"):
        replace(CHECKPOINT, sha256="mutable")
