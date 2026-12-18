from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from urllib.parse import unquote

import pytest

from tuneforge_models import hub_publish as publish
from tuneforge_models.hub_layout import TARGET_FILES
from tuneforge_models.mirror_catalog import read_catalog
from tuneforge_models.spec import FileDigest

REPOSITORY = Path(__file__).parents[1]
PACKS = read_catalog(REPOSITORY)


def test_source_inventory_and_notices_are_byte_pinned() -> None:
    assert tuple(PACKS) == (
        "beat-this-desktop-small0",
        "beat-this-desktop-final0",
        "whisper-priority",
        "whisper-additional",
        "lv-chordia",
    )
    artifacts = {path: item for pack in PACKS.values() for path, item in pack.payloads.items()}
    assert len({item.artifact.digest.sha256 for item in artifacts.values()}) == 20
    assert sum(path.endswith(".pt") for path in artifacts) == 12
    assert sum(path.endswith(".bin") for path in artifacts) == 1
    assert "beat-this/beat_this-small0.ckpt" in artifacts
    assert "beat-this/beat_this-final0.ckpt" in artifacts
    assert "whisper/small.en.pt" in artifacts
    assert sum(path.startswith("lv-chordia/") for path in artifacts) == 5
    for pack in PACKS.values():
        for variant in pack.variants:
            notice = (REPOSITORY / "LICENSES" / variant.notice).read_bytes()
            assert hashlib.sha256(notice).hexdigest() == variant.notice_sha256


def test_successor_requires_exact_dependencies_and_preserves_converted_publishers() -> None:
    inventory = set(TARGET_FILES)
    with pytest.raises(ValueError, match="not-an-allowed"):
        publish.successor(inventory, "whisper-priority", PACKS)
    initial_pack = "beat-this-desktop-small0"
    first = inventory | PACKS[initial_pack].paths
    assert publish.successor(first, "whisper-priority", PACKS) == (
        "beat-this-desktop-small0", "whisper-priority",
    )
    assert publish.successor(first, "lv-chordia", PACKS) == (
        "beat-this-desktop-small0", "lv-chordia",
    )
    with pytest.raises(ValueError, match="not-an-allowed"):
        publish.successor(first, "whisper-additional", PACKS)
    with pytest.raises(ValueError, match="inventory-mismatch"):
        publish.successor(first | {"whisper/metadata/base/README.md"}, "crema", PACKS)
    phases: list[str] = []
    for name, pack in PACKS.items():
        assert publish.successor(inventory, name, PACKS) == (*phases, name)
        inventory |= pack.paths
        phases.append(name)
        assert publish.successor(inventory, "crema", PACKS) == tuple(phases)
        assert publish.successor(inventory, "beat-this", PACKS) == tuple(phases)
        with pytest.raises(ValueError, match="not-an-allowed"):
            publish.successor(inventory, name, PACKS)
    with pytest.raises(ValueError, match="inventory-mismatch"):
        publish.successor(inventory | {"other.bin"}, "crema", PACKS)


def test_verify_proves_sibling_identity_and_anonymous_overlay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Synthetic test data has the same manifest shape as a staged converted release.
    sibling = ".gitattributes"
    replaced = "crema/README.md"
    siblings = {
        name: {"size": 1, "lfs": None, "blob": "same"} for name in TARGET_FILES - {replaced}
    }
    expected = FileDigest(1, hashlib.sha256(b"d").hexdigest())
    publish.write_json(tmp_path / "publication.json", {
        "selection": "crema",
        "siblings": siblings,
        "overlay": {replaced: {"size": expected.size, "sha256": expected.sha256}},
    })
    snapshot = {
        **siblings,
        replaced: {"size": 1, "lfs": None, "blob": "updated"},
    }
    monkeypatch.setattr(publish, "read_remote", lambda *_args: snapshot)
    urls: list[str] = []

    def verified(url: str, size: int) -> FileDigest:
        assert size == expected.size
        urls.append(url)
        return expected

    monkeypatch.setattr(publish, "remote_digest", verified)
    revision = "a" * 40
    publish.verify(None, tmp_path, REPOSITORY, "crema", revision)
    assert urls == [f"https://huggingface.co/{publish.REPO}/resolve/{revision}/{replaced}"]

    snapshot[sibling] = {"size": 1, "lfs": None, "blob": "changed"}
    with pytest.raises(ValueError, match="sibling-bytes-changed"):
        publish.verify(None, tmp_path, REPOSITORY, "crema", revision)
    assert len(urls) == 1


def test_upload_rejects_unplanned_files_before_any_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    (overlay / "unplanned.bin").write_bytes(b"fixture")

    def write_not_called(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("unapproved publication")

    fake_hub = type("Hub", (), {"CommitOperationAdd": write_not_called})
    monkeypatch.setenv("PARENT_REVISION", "a" * 40)
    publish.write_json(tmp_path / "publication.json", {
        "selection": "crema",
        "parent": "a" * 40,
        "overlay": {},
    })
    with pytest.raises(ValueError, match="overlay-inventory"):
        publish.upload(fake_hub, None, tmp_path, REPOSITORY, "crema")


def test_prior_pack_metadata_is_verified_independently(monkeypatch: pytest.MonkeyPatch) -> None:
    name = "beat-this-desktop-small0"
    variant, = PACKS[name].variants
    snapshot = {
        path: {"size": item.artifact.digest.size, "lfs": item.artifact.digest.sha256}
        for path, item in variant.payloads.items()
    }
    canonical = publish.variant_metadata(REPOSITORY, variant)

    def remote(url: str, size: int) -> FileDigest:
        data = next(data for path, data in canonical.items() if url.endswith(path))
        return FileDigest(len(data), hashlib.sha256(data).hexdigest())

    monkeypatch.setattr(publish, "remote_digest", remote)
    revision = "a" * 40
    publish.verify_pack_payloads(snapshot, (name,), REPOSITORY, PACKS, revision)
    payload = "beat-this/beat_this-small0.ckpt"
    snapshot[payload]["lfs"] = "0" * 64
    with pytest.raises(ValueError, match="unexpected-mirror-identity:beat-this/"):
        publish.verify_pack_payloads(snapshot, (name,), REPOSITORY, PACKS, revision)

    canonical["beat-this/metadata/small0/manifest.json"] = b"tampered"
    with pytest.raises(ValueError, match="unexpected-mirror-metadata:.*manifest.json"):
        publish.verify_pack_payloads(snapshot, (name,), REPOSITORY, PACKS, revision)


def test_recovery_reconstructs_original_immutable_overlay_without_upload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name = "beat-this-desktop-small0"
    revision = "f" * 40
    parent = "a" * 40

    class Commit:
        def __init__(self, commit_id: str, title: str = "") -> None:
            self.commit_id = commit_id
            self.title = title

    class PublicApi:
        def list_repo_commits(self, repo: str, **kwargs: Any) -> list[Commit]:
            assert repo == publish.REPO
            assert kwargs == {"revision": revision, "token": False}
            return [Commit(revision, f"Publish {name} {'1' * 40} run 42/1"), Commit(parent)]

    monkeypatch.setattr(publish, "verified_parent", lambda *_args: dict.fromkeys(TARGET_FILES))
    checked = []

    def verify(_api: PublicApi, _root: Path, _repository: Path, selection: str, sha: str) -> None:
        assert selection == name
        assert sha == revision
        state = json.loads((_root / "publication.json").read_text())
        assert state["parent"] == parent
        assert set(state["overlay"]) == {"README.md"} | PACKS[name].paths
        checked.append(sha)

    monkeypatch.setattr(publish, "verify", verify)
    assert publish.recover(PublicApi(), tmp_path, REPOSITORY, name, revision) == revision
    assert checked == [revision]


@pytest.mark.parametrize(
    "case",
    [
        "exact", "unchanged", "missing", "extra", "duplicate", "reordered",
        "modified-prefix", "modified-rule", "sibling", "git-blob",
    ],
)
def test_lv_chordia_recovery_requires_exact_lfs_rules_when_attributes_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    selection = "lv-chordia"
    parent, revision = "a" * 40, "b" * 40
    before = b"*.pt filter=lfs diff=lfs merge=lfs -text\n"
    names = sorted(PACKS[selection].payloads)
    rules = [f"{name} filter=lfs diff=lfs merge=lfs -text\n".encode() for name in names]
    suffix = b"".join(rules)
    after = {
        "unchanged": before,
        "missing": before + b"".join(rules[:-1]),
        "extra": before + suffix + b"* -text\n",
        "duplicate": before + suffix + rules[0],
        "reordered": before + b"".join(reversed(rules)),
        "modified-prefix": before.replace(b"pt", b"py") + suffix,
        "modified-rule": before + suffix.replace(b"diff=lfs", b"diff=bad", 1),
    }.get(case, before + suffix)

    first = "beat-this-desktop-small0"
    prior = {
        path: {"size": 1, "lfs": None, "blob": "same"}
        for path in TARGET_FILES | PACKS[first].paths
    }
    prior[".gitattributes"] = {"size": len(before), "lfs": None, "blob": "original"}
    installed = publish.successor(set(prior), selection, PACKS)
    files, weights = publish.planned_overlay(REPOSITORY, selection, PACKS, installed)
    snapshot = dict(prior)
    for path, data in files.items():
        snapshot[path] = {"size": len(data), "lfs": None, "blob": "added"}
    if case != "unchanged":
        snapshot[".gitattributes"] = {"size": len(after), "lfs": None, "blob": "updated"}
    if case == "sibling":
        snapshot["beat-this/README.md"] = {"size": 1, "lfs": None, "blob": "different"}
    for pack in installed:
        for name, item in PACKS[pack].payloads.items():
            digest = item.artifact.digest
            lfs = None if case == "git-blob" and name == names[0] else digest.sha256
            snapshot[name] = {"size": digest.size, "lfs": lfs, "blob": "weight"}
            if pack == first:
                prior[name] = snapshot[name]
    for variant in PACKS[first].variants:
        files.update(publish.variant_metadata(REPOSITORY, variant))

    def read_parent(sha: str, path: str, size: int) -> bytes:
        assert (sha, path, size) == (parent, ".gitattributes", len(before))
        return before

    def remote(url: str, _size: int) -> FileDigest:
        path = unquote(url.removeprefix(publish.remote_url(revision, "")))
        if path in weights:
            return PACKS[selection].payloads[path].artifact.digest
        data = after if path == ".gitattributes" else files[path]
        return FileDigest(len(data), hashlib.sha256(data).hexdigest())

    history = [
        SimpleNamespace(commit_id=revision, title=f"Publish {selection} {'1' * 40} run 42/1"),
        SimpleNamespace(commit_id=parent),
    ]
    api = SimpleNamespace(list_repo_commits=lambda *args, **kwargs: history)
    monkeypatch.setattr(publish, "verified_parent", lambda *_args: prior)
    monkeypatch.setattr(publish, "read_remote", lambda *_args: snapshot)
    monkeypatch.setattr(publish, "read_small_remote", read_parent)
    monkeypatch.setattr(publish, "remote_digest", remote)
    checksums = tmp_path / "verified.sha256"
    if case not in {"exact", "unchanged"}:
        with pytest.raises(ValueError, match="published-"):
            publish.recover(api, tmp_path, REPOSITORY, selection, revision)
        assert not checksums.exists()
        return

    assert publish.recover(api, tmp_path, REPOSITORY, selection, revision) == revision
    lines = checksums.read_text().splitlines()
    subjects = {line.split("  ", 1)[1] for line in lines}
    expected = PACKS[selection].paths | {"README.md"}
    if case == "exact":
        expected.add(".gitattributes")
        assert f"{hashlib.sha256(after).hexdigest()}  .gitattributes" in lines
    assert subjects == expected


def test_whisper_turbo_card_manifest_and_checksum_use_one_variant() -> None:
    prefix = "whisper/metadata/large-v3-turbo"
    metadata, artifacts = publish.planned_overlay(
        REPOSITORY, "whisper-priority", PACKS, ("whisper-priority",)
    )
    assert set(metadata) == {"README.md"} | PACKS["whisper-priority"].metadata_paths
    assert set(artifacts) == set(PACKS["whisper-priority"].payloads)
    assert f"./{prefix}/README.md" in metadata["README.md"].decode()

    manifest = json.loads(metadata[f"{prefix}/manifest.json"])
    assert manifest["model"] == {
        "family": "whisper", "variant": "large-v3-turbo", "origin": "upstream",
    }
    assert set(manifest["artifacts"]) == {"large-v3-turbo.pt", "ggml-large-v3-turbo.bin"}
    original = manifest["artifacts"]["large-v3-turbo.pt"]
    ggml = manifest["artifacts"]["ggml-large-v3-turbo.bin"]
    assert original["conversion"] is None
    assert ggml["conversion"] == "whisper.cpp"
    assert ggml["source"]["revision"] == "98aa99a0a9db05ae2342309f5096248665f7cba3"
    assert "parent_sha256" not in ggml
    checksums = {
        name: sha for sha, name in (
            line.split("  ") for line in metadata[f"{prefix}/SHA256SUMS"].decode().splitlines()
        )
    }
    assert set(checksums) == {*manifest["files"], "metadata/large-v3-turbo/manifest.json"}
    assert checksums["ggml-large-v3-turbo.bin"] == ggml["sha256"]
    card = metadata[f"{prefix}/README.md"].decode()
    assert "(../../large-v3-turbo.pt)" in card
    assert "(../../ggml-large-v3-turbo.bin)" in card


@pytest.mark.parametrize("change", ("path", "origin", "collision", "variant-owner", "cycle"))
def test_catalog_rejects_unsafe_or_ambiguous_selection(tmp_path: Path, change: str) -> None:
    catalog = json.loads((REPOSITORY / "models/mirrors.json").read_text())
    model = catalog["models"]["beat-this/small0"]
    if change == "path":
        model["artifacts"]["../README.md"] = model["artifacts"].pop("beat_this-small0.ckpt")
    elif change == "origin":
        model["origin"] = "tuneforge-trained"
    elif change == "collision":
        model["artifacts"]["beat-this-small0.pte"] = model["artifacts"].pop("beat_this-small0.ckpt")
    elif change == "variant-owner":
        catalog["groups"]["beat-this-desktop-final0"]["models"].append("beat-this/small0")
    else:
        catalog["groups"]["beat-this-desktop-small0"]["requires"] = ["whisper-priority"]
    (tmp_path / "models").mkdir()
    (tmp_path / "models/mirrors.json").write_text(json.dumps(catalog))

    with pytest.raises(ValueError, match="mirror|model-selection"):
        read_catalog(tmp_path)


def test_prepare_and_upload_share_family_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_pack = PACKS["beat-this-desktop-small0"]
    fake_parent = "a" * 40
    fake_head = "b" * 40
    snapshot = dict.fromkeys(set(TARGET_FILES) | first_pack.paths)
    selection = "lv-chordia"
    pack = PACKS[selection]
    monkeypatch.setattr(publish, "verified_parent", lambda *_args: snapshot)
    def fetch_synthetic(_url: str, path: Path, _digest: FileDigest) -> None:
        path.write_bytes(b"file")

    monkeypatch.setattr(publish, "fetch_file", fetch_synthetic)

    def create_commit(**kwargs: Any) -> SimpleNamespace:
        assert kwargs["parent_commit"] == fake_parent
        paths = {operation["path_in_repo"] for operation in kwargs["operations"]}
        assert paths == pack.paths | {"README.md"}
        for operation in kwargs["operations"]:
            assert operation["path_or_fileobj"].is_file()
        return SimpleNamespace(oid=fake_head)

    api = SimpleNamespace(
        repo_info=lambda *_args, **_kwargs: SimpleNamespace(sha=fake_parent),
        create_commit=create_commit,
    )
    hub = SimpleNamespace(CommitOperationAdd=lambda **kwargs: kwargs)
    assert publish.prepare(api, tmp_path, REPOSITORY, selection) == fake_parent
    preparation = json.loads((tmp_path / "publication.json").read_text())
    assert set(preparation["siblings"]) == snapshot.keys() - {"README.md"}
    for name, value in {
        "PARENT_REVISION": fake_parent, "GITHUB_SHA": "1" * 40,
        "GITHUB_RUN_ID": "42", "GITHUB_RUN_ATTEMPT": "1",
    }.items():
        monkeypatch.setenv(name, value)
    assert publish.upload(hub, api, tmp_path, REPOSITORY, selection) == fake_head
