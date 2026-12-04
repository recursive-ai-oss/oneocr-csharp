#!/usr/bin/env bash
# Downloads every weight file pinned in src/OneOcr.Models/models.json, src/OneOcr.Models.Documents/models.json and
# src/OneOcr.Models.Family/families.json from the GitHub release of a tag and checks each file against its pin
# (tools/ci/verify-weights.py). A draft release works: it is found by listing the repository's releases, which a token with write
# access can do. A file that fails a check is not kept.
#
#   GH_TOKEN=... tools/ci/fetch-weights.sh v1.2.0 <directory>
#
# Exit status: 0 all files fetched and verified; 1 a file is missing or does not match its pin; 3 no release has that tag.
set -euo pipefail
tag=${1:?usage: fetch-weights.sh <tag> <directory>}
out=${2:?usage: fetch-weights.sh <tag> <directory>}
repo=${GITHUB_REPOSITORY:-recursive-ai-oss/oneocr-csharp}
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mkdir -p "$out"

release=$(gh api --paginate "repos/$repo/releases?per_page=100" \
  --jq ".[] | select(.tag_name == \"$tag\") | {id, draft, assets: [.assets[] | {id, name, size}]}" | head -n 1)
if [[ -z $release ]]; then
  echo "no release with tag $tag in $repo" >&2
  exit 3
fi

RELEASE="$release" OUT="$out" REPO="$repo" python3 - <<'PY'
import json, os, subprocess, sys

release = json.loads(os.environ["RELEASE"])
out, repo = os.environ["OUT"], os.environ["REPO"]
print("release is a draft" if release["draft"] else "release is published", f"with {len(release['assets'])} assets")
assets = {a["name"]: a for a in release["assets"]}
missing = 0
for name in subprocess.run(["tools/ci/verify-weights.py", "--list"], check=True, capture_output=True, text=True).stdout.split():
    a = assets.get(name)
    if a is None:
        print(f"MISSING {name}: not an asset of the release", file=sys.stderr)
        missing += 1
        continue
    tmp = os.path.join(out, name + ".part")
    with open(tmp, "wb") as f:
        subprocess.run(["gh", "api", "-H", "Accept: application/octet-stream",
                        f"repos/{repo}/releases/assets/{a['id']}"], stdout=f, check=True)
    os.replace(tmp, os.path.join(out, name))
sys.exit(1 if missing else 0)
PY
tools/ci/verify-weights.py "$out"
