"""Resolve approval selections to stable upstream models and owned Hub paths."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .beat_this_spec import CHECKPOINT_SHA256, CHECKPOINT_SIZE, CHECKPOINT_URL
from .hub_layout import FAMILY_FILES, TARGET_FILES
from .provenance import SHA256, Artifact, ModelIdentity, Origin, Source
from .spec import FileDigest

_FILENAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._(),-]*")


@dataclass(frozen=True)
class MirrorFile:
    artifact: Artifact
    allow_git_blob: bool
    download: str | None


@dataclass(frozen=True)
class Variant:
    model: ModelIdentity
    title: str
    runtime: str
    notes: str
    notice: str
    notice_sha256: str
    files: dict[str, MirrorFile]

    @property
    def metadata(self) -> str:
        return f"metadata/{self.model.variant}"

    @property
    def metadata_paths(self) -> set[str]:
        return {
            f"{self.model.family}/{self.metadata}/{path}"
            for path in ("README.md", "manifest.json", "SHA256SUMS", f"LICENSES/{self.notice}")
        }

    @property
    def payloads(self) -> dict[str, MirrorFile]:
        return {f"{self.model.family}/{name}": item for name, item in self.files.items()}


@dataclass(frozen=True)
class Pack:
    requires: frozenset[str]
    variants: tuple[Variant, ...]

    @property
    def payloads(self) -> dict[str, MirrorFile]:
        return {path: item for variant in self.variants for path, item in variant.payloads.items()}

    @property
    def metadata_paths(self) -> set[str]:
        return {path for variant in self.variants for path in variant.metadata_paths}

    @property
    def paths(self) -> set[str]:
        return set(self.payloads) | self.metadata_paths


def _variant(
    key: str, data: dict[str, Any], sources: dict[str, Source], licenses: dict[str, str]
) -> Variant:
    family, variant = key.split("/")
    if Origin(data["origin"]) != Origin.UPSTREAM:
        raise ValueError("mirror-requires-upstream-origin")
    model = ModelIdentity(family, variant, Origin.UPSTREAM)
    notice = data["license"]
    if _FILENAME.fullmatch(notice) is None or SHA256.fullmatch(licenses[notice]) is None:
        raise ValueError("invalid-mirror-license")
    files = {}
    for name, item in data["artifacts"].items():
        if _FILENAME.fullmatch(name) is None:
            raise ValueError("invalid-mirror-filename")
        artifact = Artifact(
            format=item["format"],
            digest=FileDigest(item["size"], item["sha256"]),
            source=sources[item["source"]],
            license=f"metadata/{variant}/LICENSES/{notice}",
            url=item["url"],
            conversion=item.get("conversion"),
            parent_sha256=item.get("parent_sha256"),
        )
        download = item.get("download")
        if download is not None and (
            download != "beat-this-small0"
            or artifact.url != CHECKPOINT_URL
            or artifact.digest != FileDigest(CHECKPOINT_SIZE, CHECKPOINT_SHA256)
        ):
            raise ValueError("invalid-mirror-download-method")
        allow_git_blob = item.get("allow_git_blob", False)
        if not isinstance(allow_git_blob, bool):
            raise ValueError("invalid-mirror-storage")
        files[name] = MirrorFile(artifact, allow_git_blob, download)
    if not files:
        raise ValueError("empty-model-variant")
    return Variant(
        model, data["title"], data["runtime"], data["notes"], notice, licenses[notice], files
    )


def _unique_members(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    members: dict[str, Any] = {}
    for key, value in pairs:
        if key in members:
            raise ValueError(f"duplicate-catalog-entry:{key}")
        members[key] = value
    return members


def read_catalog(repository: Path) -> dict[str, Pack]:
    data = json.loads(
        (repository / "models/mirrors.json").read_text(encoding="utf-8"),
        object_pairs_hook=_unique_members,
    )
    sources = {name: Source(**item) for name, item in data["sources"].items()}
    variants = {
        key: _variant(key, value, sources, data["licenses"])
        for key, value in data["models"].items()
    }
    owned_paths = {path.casefold() for path in TARGET_FILES}
    for variant in variants.values():
        variant_paths = set(variant.payloads) | variant.metadata_paths
        paths = {path.casefold() for path in variant_paths}
        if owned_paths & paths or len(paths) != len(variant.payloads) + len(variant.metadata_paths):
            raise ValueError("overlapping-mirror-path")
        owned_paths.update(paths)
    if any(
        parent.as_posix() in owned_paths
        for path in owned_paths for parent in Path(path).parents
    ):
        raise ValueError("overlapping-mirror-path")

    packs = {}
    assigned: set[str] = set()
    for name, group in data["groups"].items():
        keys = group["models"]
        if not keys or name in FAMILY_FILES:
            raise ValueError("invalid-mirror-selection")
        for key in keys:
            if key in assigned:
                raise ValueError("overlapping-model-selection")
            assigned.add(key)
        packs[name] = Pack(frozenset(group["requires"]), tuple(variants[key] for key in keys))
    if assigned != set(variants):
        raise ValueError("unassigned-model-variant")
    ready: set[str] = set()
    while ready != packs.keys():
        next_ready = ready | {name for name, pack in packs.items() if pack.requires <= ready}
        if next_ready == ready:
            raise ValueError("invalid-mirror-prerequisite")
        ready = next_ready
    return packs
