"""Model origin, training evidence, and artifact lineage for release manifests."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from urllib.parse import urlsplit

from .spec import FileDigest

REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
FAMILY_SEGMENT = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
VARIANT_SEGMENT = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


class Origin(StrEnum):
    UPSTREAM = "upstream"
    FINE_TUNED = "fine-tuned"
    TUNEFORGE_TRAINED = "tuneforge-trained"


def _https(url: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == "https" and bool(parsed.hostname) and parsed.username is None


@dataclass(frozen=True)
class Evidence:
    """A pinned checkpoint, run configuration, or evaluation report."""

    reference: str
    sha256: str

    def __post_init__(self) -> None:
        if not self.reference.strip() or SHA256.fullmatch(self.sha256) is None:
            raise ValueError("invalid-evidence-reference")


@dataclass(frozen=True)
class Dataset:
    identifier: str
    revision: str
    splits: tuple[str, ...]
    attribution: str

    def __post_init__(self) -> None:
        if (
            not all(value.strip() for value in (self.identifier, self.revision, self.attribution))
            or not self.splits
            or len(set(self.splits)) != len(self.splits)
            or not all(split.strip() for split in self.splits)
        ):
            raise ValueError("invalid-training-dataset")


@dataclass(frozen=True)
class TrainingRun:
    datasets: tuple[Dataset, ...]
    repository: str
    commit: str
    config: Evidence
    seeds: dict[str, int]
    checkpoint: Evidence
    evaluations: tuple[Evidence, ...]

    def __post_init__(self) -> None:
        if (
            not self.datasets
            or not all(isinstance(dataset, Dataset) for dataset in self.datasets)
            or not _https(self.repository)
            or REVISION.fullmatch(self.commit) is None
            or not self.seeds
            or any(not name.strip() or type(value) is not int for name, value in self.seeds.items())
            or not isinstance(self.config, Evidence)
            or not isinstance(self.checkpoint, Evidence)
            or not self.evaluations
            or not all(isinstance(report, Evidence) for report in self.evaluations)
        ):
            raise ValueError("invalid-training-run")


@dataclass(frozen=True)
class ModelIdentity:
    family: str
    variant: str
    origin: Origin
    training: TrainingRun | None = None
    parent_checkpoint: Evidence | None = None

    def __post_init__(self) -> None:
        if not FAMILY_SEGMENT.fullmatch(self.family) or not VARIANT_SEGMENT.fullmatch(self.variant):
            raise ValueError("invalid-model-identity")
        if not isinstance(self.origin, Origin):
            raise ValueError("invalid-model-origin")
        if (
            (self.origin != Origin.UPSTREAM) != (self.training is not None)
            or (self.training is not None and not isinstance(self.training, TrainingRun))
        ):
            raise ValueError("model-origin-training-mismatch")
        if (
            (self.origin == Origin.FINE_TUNED) != (self.parent_checkpoint is not None)
            or (
                self.parent_checkpoint is not None
                and not isinstance(self.parent_checkpoint, Evidence)
            )
        ):
            raise ValueError("model-origin-parent-mismatch")

    def record(self) -> dict[str, object]:
        return {key: value for key, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class Source:
    publisher: str
    revision: str
    reference: str

    def __post_init__(self) -> None:
        if (
            not self.publisher.strip()
            or not _https(self.reference)
            or REVISION.fullmatch(self.revision) is None
        ):
            raise ValueError("invalid-artifact-source")


@dataclass(frozen=True)
class Artifact:
    format: str
    digest: FileDigest
    source: Source
    license: str
    url: str
    conversion: str | None = None
    parent_sha256: str | None = None

    def __post_init__(self) -> None:
        if (
            not self.format.strip()
            or type(self.digest.size) is not int
            or self.digest.size < 1
            or SHA256.fullmatch(self.digest.sha256) is None
            or not _https(self.url)
            or not self.license.strip()
            or (self.conversion is not None and not self.conversion.strip())
            or (
                self.parent_sha256 is not None
                and (self.conversion is None or SHA256.fullmatch(self.parent_sha256) is None)
            )
        ):
            raise ValueError("invalid-artifact-provenance")

    def record(self) -> dict[str, object]:
        result = asdict(self)
        result.update(result.pop("digest"))
        if self.parent_sha256 is None:
            del result["parent_sha256"]
        return result
