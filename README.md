# TuneForge Models

Source, provenance, and release tooling for machine-learning models used by
[TuneForge](https://github.com/grazzolini/tuneforge).

## Model families

Crema 0.2.0 ONNX is publicly available from the
[TuneForge model Hub](https://huggingface.co/grazzolini/tuneforge-models). TuneForge uses the
converted Crema model with ONNX Runtime as the sole Advanced Chords implementation while
preserving the `crema-advanced` engine identity. TuneForge packages the pinned 2.2 MB model and
runtime state whenever Advanced Chords is enabled.

Beat This 1.1.0 `small0` FP32 export tooling targets ExecuTorch 1.4.0/XNNPACK
with a dynamic `[1,N,128]` input contract for `N=13..1500`. Its generated PTE is publicly
available from the model Hub and stays out of Git. Publication requires maintainer approval,
two-build host validation, anonymous download verification, and provenance attestation.

Validation and publication download `small0` from JKU first, then try the
[upstream maintainer mirror](https://github.com/CPJKU/beat_this/issues/20)
only after a transport or HTTP failure. Each source has bounded timeouts and retries.
Both must match the pinned SHA-256 and byte size before becoming build input;
an integrity mismatch stops immediately without trying another source.

This Git repository contains source, provenance records, validation, and
publication tooling rather than model binaries. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for both model records.

## Local setup and notation core

Use a source checkout, Python 3.11 and uv; standalone models-package installation is unsupported.
Initialize the pinned submodule and prepare its sources before syncing dependencies:

```sh
git submodule update --init third_party/tuneforge
uv run --no-project --python 3.11 python src/tuneforge_models/music_core.py --prepare
uv sync --frozen --group dev --reinstall-package tuneforge-music-core
```

See [local validation](CONTRIBUTING.md#local-validation) for checks and conversion setup.

## Publication

Maintainers publish from `main` by manually dispatching a workflow through the
protected `model-publication` environment. The Crema and Android Beat This
workflows rebuild and validate two candidates before updating their converted releases.
The original-weight workflow stages the exact bytes listed in
[the mirror inventory](models/mirrors.json) in `<family>/<filename>`. Each
variant has a card, manifest, upstream license notice, and `SHA256SUMS` under
`<family>/metadata/<variant>/`. Check an installed variant by running
`sha256sum -c metadata/<variant>/SHA256SUMS` from the family directory.
A workflow pack selects variants for approval. Whisper's PyTorch and GGML
`large-v3-turbo` artifacts share one variant and manifest.

Dispatch desktop Beat This `small0` first and the priority Whisper pack before
additional Whisper weights. Other packs can follow `small0` independently as each
receives approval. The publisher requires exact inventories and checks the current
revision before committing. Each workflow uses
short-lived OIDC credentials, commits conditionally against the verified parent,
checks sibling identities at the returned immutable revision, downloads the
changed files anonymously for byte verification, and attests those files.
The Hub Trusted Publisher configuration must authorize the new workflow and
protected environment before dispatch. Record the verified commit and provenance
attestation before promoting an application source. If verification or attestation
is interrupted after upload, re-dispatch the same pack with its immutable revision
in `verify_existing_revision` to verify and attest without publishing again.

The current release baseline is the public Hub commit
[`895b249c4ccabaedc0770b12935c2b7b2f60e145`](https://huggingface.co/grazzolini/tuneforge-models/tree/895b249c4ccabaedc0770b12935c2b7b2f60e145).
It contains the Crema ONNX pair and the Android Beat This PTE. Those releases
keep their own cards, manifests, checksums, and license notices directly under
`crema/` and `beat-this/`.

## License

Repository-authored source and documentation are licensed under the
[MIT License](LICENSE), unless a file says otherwise. Third-party materials keep
their original licenses and attribution. The MIT License does not relicense
Crema, its model files, or any future conversion output derived from them.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) before proposing model sources,
conversion work, or release artifacts. Follow the approved publication gate
before adding model files or datasets, and never commit copyrighted audio.
Source, provenance, and release tooling for TuneForge models.
