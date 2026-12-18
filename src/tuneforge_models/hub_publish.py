"""Publish only an owned conversion or the next approved byte-identical mirror pack."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.parse import quote

from .checkpoint_download import download_checkpoint
from .hub_layout import FAMILY_FILES, TARGET_FILES, converted_paths, read_tree, verify_family
from .integrity import digest
from .mirror_catalog import Pack, Variant, read_catalog
from .provenance import REVISION
from .spec import FileDigest

REPO = "grazzolini/tuneforge-models"


def installed_packs(names: set[str], packs: dict[str, Pack]) -> tuple[str, ...]:
    """Require the converted baseline and only complete approved packs."""
    installed = tuple(name for name, pack in packs.items() if pack.paths <= names)
    selected = set(installed)
    expected = set(TARGET_FILES)
    for name in installed:
        expected.update(packs[name].paths)
        if not packs[name].requires <= selected:
            raise ValueError("target-missing-publication-prerequisite")
    if names != expected:
        raise ValueError("target-remote-inventory-mismatch")
    return installed


def successor(names: set[str], selection: str, packs: dict[str, Pack]) -> tuple[str, ...]:
    installed = installed_packs(names, packs)
    if selection in FAMILY_FILES:
        return installed
    pack = packs.get(selection)
    if pack is None or selection in installed or not pack.requires <= set(installed):
        raise ValueError("selected-pack-is-not-an-allowed-publication")
    return tuple(name for name in packs if name == selection or name in installed)


def remote_url(revision: str, name: str) -> str:
    return f"https://huggingface.co/{REPO}/resolve/{revision}/{quote(name)}"


def curl_args(url: str, max_size: int) -> list[str]:
    return [
        "curl", "--disable", "--fail", "--silent", "--show-error", "--location",
        "--max-redirs", "5", "--connect-timeout", "20", "--max-time", "1800",
        "--proto", "=https", "--proto-redir", "=https", "--max-filesize", str(max_size), url,
    ]


def fetch_file(url: str, destination: Path, expected: FileDigest) -> None:
    subprocess.run([*curl_args(url, expected.size), "--output", str(destination)], check=True)
    if digest(destination) != expected:
        raise ValueError(f"source-byte-verification-failed:{destination.name}")


def remote_digest(url: str, max_size: int) -> FileDigest:
    # Pipe into the digest so anonymous verification never duplicates a large pack on disk.
    hasher = hashlib.sha256()
    size = 0
    with subprocess.Popen(curl_args(url, max_size), stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        while chunk := process.stdout.read(1024 * 1024):
            size += len(chunk)
            if size > max_size:
                process.kill()
                raise ValueError("published-file-exceeds-expected-size")
            hasher.update(chunk)
        if process.wait() != 0:
            raise ValueError("anonymous-artifact-download-failed")
    return FileDigest(size, hasher.hexdigest())


def read_small_remote(revision: str, name: str, maximum: int) -> bytes:
    if maximum < 1 or maximum > 32 * 1024 * 1024:
        raise ValueError("unexpected-size-for-converted-family-file")
    data = subprocess.check_output(curl_args(remote_url(revision, name), maximum))
    if len(data) != maximum:
        raise ValueError("remote-size-mismatch")
    return data


def byte_digest(contents: bytes) -> dict[str, int | str]:
    return {"size": len(contents), "sha256": hashlib.sha256(contents).hexdigest()}


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode()


def write_json(path: Path, value: object) -> None:
    path.write_bytes(json_bytes(value))


def variant_metadata(repository: Path, variant: Variant) -> dict[str, bytes]:
    notice = (repository / "LICENSES" / variant.notice).read_bytes()
    if hashlib.sha256(notice).hexdigest() != variant.notice_sha256:
        raise ValueError("upstream-license-digest-mismatch")
    sources = tuple(dict.fromkeys(item.artifact.source for item in variant.files.values()))
    links = ", ".join(f"[{source.publisher}]({source.reference})" for source in sources)
    rows = "\n".join(
        f"| [{name}](../../{quote(name)}) | {item.artifact.format} | "
        f"{item.artifact.digest.size} | `{item.artifact.digest.sha256}` |"
        for name, item in variant.files.items()
    )
    manifest_path = f"{variant.metadata}/manifest.json"
    card = (
        f"# {variant.title}\n\n"
        f"Source: {links}\n\nRuntime: {variant.runtime}\n\n{variant.notes}\n\n"
        f"[License notice](LICENSES/{quote(variant.notice)}) · [Manifest](manifest.json) · "
        "[Checksums](SHA256SUMS)\n\n"
        f"From the family directory, run `sha256sum -c {variant.metadata}/SHA256SUMS`.\n\n"
        "| File | Format | Bytes | SHA-256 |\n| --- | --- | ---: | --- |\n" + rows + "\n"
    )
    metadata = {
        f"{variant.metadata}/README.md": card.encode(),
        f"{variant.metadata}/LICENSES/{variant.notice}": notice,
    }
    files = {path: byte_digest(data) for path, data in metadata.items()}
    files.update({name: asdict(item.artifact.digest) for name, item in variant.files.items()})
    metadata[manifest_path] = json_bytes({
        "schema_version": 1,
        "model": variant.model.record(),
        "artifacts": {name: item.artifact.record() for name, item in variant.files.items()},
        "files": files,
    })
    files[manifest_path] = byte_digest(metadata[manifest_path])
    metadata[f"{variant.metadata}/SHA256SUMS"] = "".join(
        f"{item['sha256']}  {path}\n" for path, item in sorted(files.items())
    ).encode()
    return {f"{variant.model.family}/{path}": data for path, data in metadata.items()}


def catalog_card(repository: Path, installed: tuple[str, ...], packs: dict[str, Pack]) -> bytes:
    card = (repository / "models/HUB_README.md").read_text(encoding="utf-8")
    if installed:
        links = "".join(
            f"- [{variant.title}](./{variant.model.family}/{variant.metadata}/README.md)\n"
            for name in installed for variant in packs[name].variants
        )
        card += "\n## Upstream weight mirrors\n\n" + links
    return card.encode()


def read_remote(api: Any, revision: str) -> dict[str, dict[str, Any]]:
    if REVISION.fullmatch(revision) is None:
        raise ValueError("invalid-immutable-hub-revision")
    result = {}
    for item in api.list_repo_tree(REPO, revision=revision, recursive=True, token=False):
        if not hasattr(item, "blob_id"):
            continue
        result[item.path] = {
            "size": item.size,
            "blob": item.blob_id,
            "lfs": item.lfs.sha256 if item.lfs else None,
        }
    return result


def verify_pack_payloads(
    snapshot: dict[str, dict[str, Any]], installed: tuple[str, ...],
    repository: Path, packs: dict[str, Pack], revision: str,
) -> None:
    for name in installed:
        for variant in packs[name].variants:
            for path, content in variant_metadata(repository, variant).items():
                expected = FileDigest(len(content), hashlib.sha256(content).hexdigest())
                if remote_digest(remote_url(revision, path), expected.size) != expected:
                    raise ValueError(f"unexpected-mirror-metadata:{path}")
        for path, item in packs[name].payloads.items():
            file = snapshot[path]
            expected = item.artifact.digest
            actual = file["lfs"]
            if actual is None and item.allow_git_blob:
                actual = remote_digest(remote_url(revision, path), expected.size).sha256
            if file["size"] != expected.size or actual != expected.sha256:
                raise ValueError(f"unexpected-mirror-identity:{path}")


def verified_parent(
    api: Any, revision: str, repository: Path, packs: dict[str, Pack]
) -> dict[str, dict[str, Any]]:
    snapshot = read_remote(api, revision)
    installed = installed_packs(set(snapshot), packs)
    verify_pack_payloads(snapshot, installed, repository, packs, revision)
    for family in FAMILY_FILES:
        verify_family(
            {
                path.removeprefix(f"{family}/"): read_small_remote(
                    revision, path, snapshot[path]["size"]
                )
                for path in converted_paths(family)
            },
            family,
        )
    return snapshot


def planned_overlay(
    repository: Path, selection: str, packs: dict[str, Pack], installed: tuple[str, ...]
) -> tuple[dict[str, bytes], dict[str, dict[str, int | str]]]:
    small_files = {"README.md": catalog_card(repository, installed, packs)}
    artifacts: dict[str, dict[str, int | str]] = {}
    if selection in packs:
        pack = packs[selection]
        for variant in pack.variants:
            small_files.update(variant_metadata(repository, variant))
        artifacts.update({
            path: asdict(item.artifact.digest) for path, item in pack.payloads.items()
        })
    return small_files, artifacts


def record_preparation(
    root: Path, selection: str, parent: str, snapshot: dict[str, dict[str, Any]],
    changed: dict[str, dict[str, int | str]],
) -> None:
    write_json(
        root / "publication.json",
        {
            "selection": selection,
            "parent": parent,
            "siblings": {name: item for name, item in snapshot.items() if name not in changed},
            "overlay": changed,
        },
    )


def prepare(api: Any, root: Path, repository: Path, selection: str) -> str:
    packs = read_catalog(repository)
    revision: str = api.repo_info(REPO, revision="main", token=False).sha
    snapshot = verified_parent(api, revision, repository, packs)
    after = successor(set(snapshot), selection, packs)
    small_files, artifacts = planned_overlay(repository, selection, packs, after)

    overlay = root / "overlay"
    overlay.mkdir()
    if selection in FAMILY_FILES:
        verify_family(read_tree(root / "release"), selection)
        shutil.copytree(root / "release", overlay / selection)
    for name, data in small_files.items():
        filename = overlay / name
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_bytes(data)

    paths = overlay_paths(overlay, selection, packs)
    changed = {name: asdict(digest(overlay / name)) for name in sorted(paths)}
    changed.update(artifacts)
    record_preparation(root, selection, revision, snapshot, changed)
    return revision


def recover(api: Any, root: Path, repository: Path, selection: str, revision: str) -> str:
    if selection in FAMILY_FILES or REVISION.fullmatch(revision) is None:
        raise ValueError("invalid-recovery-pack-or-revision")
    packs = read_catalog(repository)
    # The published workflow is linear and creates one commit. Read the matching predecessor.
    commits = api.list_repo_commits(REPO, revision=revision, token=False)
    if len(commits) < 2 or commits[0].commit_id != revision:
        raise ValueError("recovery-commit-history-mismatch")
    title_pattern = rf"Publish {re.escape(selection)} [0-9a-f]{{40}} run [0-9]+/[0-9]+"
    if not re.fullmatch(title_pattern, commits[0].title):
        raise ValueError("recovery-does-not-identify-the-protected-publication")
    parent = commits[1].commit_id
    snapshot = verified_parent(api, parent, repository, packs)
    after = successor(set(snapshot), selection, packs)
    small_files, artifacts = planned_overlay(repository, selection, packs, after)
    changed = {name: byte_digest(data) for name, data in small_files.items()}
    changed.update(artifacts)
    record_preparation(root, selection, parent, snapshot, changed)
    verify(api, root, repository, selection, revision)
    return revision


def overlay_paths(root: Path, selection: str, packs: dict[str, Pack]) -> set[str]:
    paths = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("unexpected-overlay-entry")
        if path.is_file():
            paths.add(path.relative_to(root).as_posix())
    owned = converted_paths(selection) if selection in FAMILY_FILES else (
        packs[selection].metadata_paths
    )
    allowed = owned | {"README.md"}
    if paths != allowed:
        raise ValueError("unexpected-overlay-inventory")
    return paths


def upload(hub: Any, api: Any, root: Path, repository: Path, selection: str) -> str:
    preparation = json.loads((root / "publication.json").read_text())
    if preparation["selection"] != selection:
        raise ValueError("publication-selection-changed")
    overlay = root / "overlay"
    packs = read_catalog(repository)
    paths = overlay_paths(overlay, selection, packs)
    actual = {name: asdict(digest(overlay / name)) for name in paths}
    payloads = packs[selection].payloads if selection in packs else {}
    artifact_digests = {path: asdict(item.artifact.digest) for path, item in payloads.items()}
    if actual | artifact_digests != preparation["overlay"]:
        raise ValueError("staged-bytes-changed")
    parent = preparation["parent"]
    if REVISION.fullmatch(parent) is None or parent != os.environ["PARENT_REVISION"]:
        raise ValueError("publication-parent-changed")
    operations = [
        hub.CommitOperationAdd(path_in_repo=name, path_or_fileobj=overlay / name)
        for name in sorted(paths)
    ]
    with TemporaryDirectory(prefix="verified-model-", dir=root) as temporary:
        for name, item in payloads.items():
            target = Path(temporary) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            expected = item.artifact.digest
            if item.download == "beat-this-small0":
                # Reuse the producer-only JKU / maintainer mirror source chain.
                download_checkpoint(target)
                if digest(target) != expected:
                    raise ValueError("beat-this-checkpoint-digest-mismatch")
            else:
                fetch_file(item.artifact.url, target, expected)
            operation = hub.CommitOperationAdd(path_in_repo=name, path_or_fileobj=target)
            if not item.allow_git_blob:
                # Keep only one large input on disk. Preuploaded LFS data becomes visible
                # only when the final conditional commit accepts all operations.
                api.preupload_lfs_files(REPO, additions=[operation], revision="main")
                target.unlink()
            operations.append(operation)
        info = api.create_commit(
            repo_id=REPO, repo_type="model", revision="main", operations=operations,
            commit_message=f"Publish {selection} {os.environ['GITHUB_SHA']} "
            f"run {os.environ['GITHUB_RUN_ID']}/{os.environ['GITHUB_RUN_ATTEMPT']}",
            parent_commit=parent,
        )
    revision: str = info.oid
    if REVISION.fullmatch(revision) is None:
        raise ValueError("invalid-published-hub-revision")
    return revision


def _lv_chordia_attributes(
    parent: str, original: dict[str, Any], snapshot: dict[str, dict[str, Any]], pack: Pack
) -> dict[str, int | str]:
    # The Hub appends one literal LFS rule per newly tracked .sdict in the upload commit.
    current = snapshot[".gitattributes"]
    paths = sorted(pack.payloads)
    if (
        REVISION.fullmatch(parent) is None
        or original["lfs"] is not None
        or current["lfs"] is not None
        or any(snapshot[path]["lfs"] is None for path in paths)
    ):
        raise ValueError("published-unexpected-lfs-attributes")
    before = read_small_remote(parent, ".gitattributes", original["size"])
    rules = [f"{path} filter=lfs diff=lfs merge=lfs -text\n".encode() for path in paths]
    expected = before + b"".join(rules)
    if (
        not before.endswith(b"\n")
        or any(rule in before for rule in rules)
        or current["size"] != len(expected)
    ):
        raise ValueError("published-unexpected-lfs-attributes")
    return byte_digest(expected)


def verify(api: Any, root: Path, repository: Path, selection: str, revision: str) -> None:
    preparation = json.loads((root / "publication.json").read_text())
    if preparation["selection"] != selection:
        raise ValueError("publication-selection-changed")
    snapshot = read_remote(api, revision)
    packs = read_catalog(repository)
    installed = installed_packs(set(snapshot), packs)
    verify_pack_payloads(snapshot, installed, repository, packs, revision)
    siblings = preparation["siblings"]
    overlay = preparation["overlay"]
    if set(snapshot) != set(siblings) | set(overlay):
        raise ValueError("published-inventory-differs")
    changed = {name for name, item in siblings.items() if snapshot[name] != item}
    if changed:
        if selection != "lv-chordia" or changed != {".gitattributes"}:
            raise ValueError("published-sibling-bytes-changed")
        overlay[".gitattributes"] = _lv_chordia_attributes(
            preparation["parent"], siblings[".gitattributes"], snapshot, packs[selection]
        )
    for name, item in overlay.items():
        expected = FileDigest(**item)
        if remote_digest(remote_url(revision, name), expected.size) != expected:
            raise ValueError(f"published-file-differs:{name}")
    (root / "verified.sha256").write_text(
        "".join(
            f"{item['sha256']}  {name}\n" for name, item in sorted(overlay.items())
        ),
        encoding="utf-8",
    )


def main() -> None:
    repository = Path.cwd()
    selections = tuple(FAMILY_FILES) + tuple(read_catalog(repository))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "upload", "verify", "recover"))
    parser.add_argument("selection", choices=selections)
    args = parser.parse_args()
    root = Path(os.environ["RUNNER_TEMP"])
    hub = import_module("huggingface_hub")
    api = hub.HfApi(endpoint="https://huggingface.co")

    if args.action == "verify":
        verify(api, root, repository, args.selection, os.environ["REVISION"])
        return
    if args.action == "recover":
        revision = recover(api, root, repository, args.selection, os.environ["RECOVERY_REVISION"])
    elif args.action == "prepare":
        revision = prepare(api, root, repository, args.selection)
    else:
        if (
            os.environ.get("GITHUB_REF") != "refs/heads/main"
            or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("HF_OIDC_RESOURCE") != REPO
        ):
            raise ValueError("protected-model-publication-required")
        revision = upload(hub, api, root, repository, args.selection)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"revision={revision}\n")


if __name__ == "__main__":
    main()
