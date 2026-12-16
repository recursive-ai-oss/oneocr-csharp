# Releasing

A release is one tag. Everything after the tag runs in GitHub Actions; nobody pushes packages by hand and no API key is stored anywhere.

## How the pieces fit

- **Version.** `<Version>` in `Directory.Build.props` is the one place. The tag must be `v` plus that version; the release workflow stops otherwise.
- **Weights.** The model files are never committed. `src/OneOcr.Models/models.json`, `src/OneOcr.Models.Documents/models.json` (name, size, SHA-256) and `src/OneOcr.Models.Family/families.json` (SHA-256) pin eighteen files. They are assets of the GitHub release named in `tools/ci/weights-release.txt`, which holds all of them: each release re-uploads every pinned file, so one tag holds everything and earlier tags stay as they were. 1.2.0 re-uploaded the five files that did not change since 1.0.0 (`crnn-v0-0.7.3.onm`, `dbnet-lite-v1-0.3.2.onm`, `charlm-v1.bin`, `wordfreq-v2.bin`, `docextract-v0-0.1.0.onm`) beside the five new ones. 1.2.1 is `v1.2.1` with all ten pinned files: the same five 1.0 files, `script-id-v1-0.3.0.onm`, `hebrew-0.1.0.onm` (unchanged since 1.2.0) and the three retrained family files `cjk-0.1.7.onm`, `arabic-0.1.1.onm` and `indic-0.1.1.onm`; `weights-release.txt` names `v1.2.1`; 1.3.0 changes no weights, so it keeps `v1.2.1` and adds no assets. 1.4.0 adds five optional document outline files (`document-outline-0.1.0-f.onm`, `document-outline-0.1.0-e.onm`, `document-outline-0.1.0-g.onm`, `document-outline-0.2.0-planes.onm`, `docrank-0.2.0.onm`), so `v1.4.0` holds all fifteen pinned files and `weights-release.txt` names `v1.4.0`; 1.5.0 changes no weights, so it keeps `v1.4.0` and adds no assets; 1.5.1 changes no weights either and keeps `v1.4.0`. 1.6.0 adds three optional device-display files (`dbnet-lite-v1-display-window-finder-0.2.0.onm`, `dbnet-lite-v1-display-refiner-0.4.0.onm`, `seg7-v3-0.1.1.onm`), so `v1.6.0` holds all eighteen pinned files (the fifteen of `v1.4.0` plus these) and `weights-release.txt` names `v1.6.0`. The outline and display files are optional to the build, so a release must check that all eighteen were fetched before packing. The release is a draft until the packages are on nuget.org, which keeps unreleased weights invisible to everyone without write access. CI and the release workflow download the assets, check every file against its pin (`tools/ci/verify-weights.py`; a file that fails is deleted), and the build checks the hash again before embedding a file. Every pinned file is required, the script identifier included: `tools/ci/weights-env.sh` and the pack stop on a missing one.
- **Package validation.** Every pack compares each package's public API with the last release (`PackageValidationBaselineVersion` in `src/Directory.Build.props`, 1.2.0 for 1.2.x patches; move it to the last minor release when the next one is cut) and fails on a breaking change, so a minor release is additive by construction. Move the baseline to the previous release when you cut the next minor version. The four family packages have no earlier release and hold no code, so they switch validation off in their project file and pack without a baseline.
- **CI** (`.github/workflows/ci.yml`) runs on pushes to `main` and `ci-check/**` on win-x64, linux-x64, linux-arm64 and osx-arm64: Release build with warnings as errors, the test suite, and the NativeAOT smoke app. On Linux it also packs the eleven packages, checks them (`tools/ci/check-packages.py`) and runs them from a fresh program on the JIT and as a NativeAOT binary (`tools/ci/consumer-smoke.sh`). The weights come from the draft release for the current version. On a `ci-check/**` branch a missing release fails the run; on `main` the run continues without weights and the tests that need them skip.
- **Release** (`.github/workflows/release.yml`) runs on a `v*` tag: it checks the tag, that the commit is on `main`, that CI passed on that exact commit, and that `CHANGELOG.md` has the version; fetches and verifies the weights; builds, tests, packs and checks; consumes the packages from a fresh program; attests provenance; pushes to nuget.org with Trusted Publishing (`NuGet/login`, no secret); attaches the packages to the draft release and publishes it with the changelog section as notes. The GitHub release goes public only after the packages are on nuget.org.

## One-time setup

1. Repository: Actions enabled. Environment `nuget` (the publish job uses it; add required reviewers if you want a manual gate there too).
2. nuget.org: a Trusted Publishing policy for the repository `recursive-ai-oss/oneocr-csharp`, workflow `release.yml`, environment `nuget`, covering `RecursiveAI.OneOcr*`. The `user` in `release.yml` is the nuget.org account that owns the policy.
3. The repository is public before the tag: build provenance attestations need it.

## Releasing a version

The release is eleven packages: `RecursiveAI.OneOcr.Models`, `RecursiveAI.OneOcr`, the four families (`.Models.Cjk`, `.Models.Arabic`, `.Models.Hebrew`, `.Models.Indic`), `.Models.Documents`, `.Llm`, `.Training`, `.Pdf` and `.Tool`, pushed in that order (`tools/ci/push-packages.sh`; `DRY_RUN=1` lists it). The families depend on the core, so they go after it. The family consumer smoke (`tools/ci/consumer-smoke-families.sh`) needs evaluation pages that are not in the repository, so the release workflow does not run it; the core consumer smoke runs. The base-only check (`tools/ci/base-only-check.sh`) is a release-check step too: the bench engine embeds no script identifier, so only this check reads Latin the way the packages do. Regenerate its pictures with `uv run --with pillow python tools/ci/base-only/gen_pictures.py`.

Run from a clean checkout of the commit to release (replace `1.2.1`). `W` is a directory holding the eighteen weight files under the asset names in the manifests (for the first upload, the files from the training exports; afterwards `GH_TOKEN=... tools/ci/fetch-weights.sh v1.2.1 "$W"` downloads them and checks every file against its pin). `tools/ci/verify-weights.py "$W"` checks a directory by itself; the pack refuses a file whose SHA-256 differs from its pin.

```sh
# 1. Version and notes are in the commit: Directory.Build.props <Version> and a "## [1.2.1] - date" section in CHANGELOG.md
#    (replace "unreleased" by the release date; the section's text becomes the release notes).

# 2. Check the weights and the packages locally if you like (needs the dotnet SDK from global.json and network access for the validation baseline).
tools/ci/verify-weights.py "$W"
tools/ci/pack.sh /tmp/packages "$W" && python3 tools/ci/check-packages.py /tmp/packages 1.2.1
tools/ci/consumer-smoke.sh /tmp/packages 1.2.1 linux-x64
# The base-only check: only RecursiveAI.OneOcr and .Models, LoadBundled() and default options, the packed version against the previous release
# from nuget.org, byte for byte, on the pictures of testdata/base-only and on extra picture directories (the Latin dev sets, on a node that
# has them: bench-v4-dev/<set> and bench-v5-real-dev/<set>). A release that changes Latin output on purpose passes --allow FILE naming the files.
tools/ci/base-only-check.sh /tmp/packages 1.2.1 1.2.0 "$DEV"/clean300-v4 "$DEV"/degraded-v4    # ... and the other Latin sets

# 3. Create the draft release. It carries the eighteen weight files now and the packages when the workflow finishes; nothing is public yet.
gh release create v1.2.1 --repo recursive-ai-oss/oneocr-csharp --draft --title v1.2.1 --notes "draft" \
  "$W"/crnn-v0-0.7.3.onm "$W"/dbnet-lite-v1-0.3.2.onm "$W"/charlm-v1.bin "$W"/wordfreq-v2.bin "$W"/docextract-v0-0.1.0.onm \
  "$W"/script-id-v1-0.3.0.onm "$W"/cjk-0.1.7.onm "$W"/arabic-0.1.1.onm "$W"/hebrew-0.1.0.onm "$W"/indic-0.1.1.onm

# 4. CI on the exact commit (its weights job reads the draft; on a ci-check branch a missing release fails the run).
git push origin HEAD:refs/heads/ci-check/release-1.2.1        # wait for a green ci run

# 5. Commit and tag go to GitHub in one push.
git tag -s v1.2.1
git push --atomic origin HEAD:refs/heads/main v1.2.1
```

Until the draft `v1.2.1` exists, the CI weights job on `main` warns that no release holds the weights and builds without them; the tests that need them skip.

Release candidates (`1.2.1-rc.N`) are packed with `-p:Version=1.2.1-rc.N` into a local feed and never pushed; the tag is only for the final version.

The consumer smoke test (step 2) installs the packages into a fresh program, reads an image, makes a searchable PDF from it and checks the PDF with OnePDF's text extraction, reads a standard-mode fax TIFF (`testdata/fax`), and does all of it again as a NativeAOT binary.

The tag triggers `release.yml`. When it finishes, the packages are listed on nuget.org (check
`https://api.nuget.org/v3-flatcontainer/<id>/index.json` for all eleven ids, lower case) and the draft release is published with the
packages attached. If a step fails before the push to nuget.org, fix it and push a new commit and tag; the draft stays a draft.
If the push succeeded and a later step failed, re-run the failed job: package pushes skip versions that exist.

A weights-only patch release uses the same flow with new assets on its own draft release (created with all the files the pins name), new pins in the manifests, `weights-release.txt` pointing at that tag, and a new version.
