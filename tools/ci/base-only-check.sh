#!/usr/bin/env bash
# Reads pictures with only RecursiveAI.OneOcr and RecursiveAI.OneOcr.Models, the way most consumers install them (LoadBundled(), default
# options), with two versions of the packages, and fails when the output of the two differs by a byte. This is the check that sees
# what the bundled script identifier does to Latin pages; engines built from the repository without it never take that path.
#
#   tools/ci/base-only-check.sh [--allow FILE] <packages directory> <version> <previous version> [picture directory...]
#
# <version> comes from the packages directory (plus nuget.org for the rest; the word nuget instead of a directory takes it from
# nuget.org, to check a released version), <previous version> from nuget.org. The pictures of
# testdata/base-only are always read, then every extra directory (the release check passes the Latin dev sets; a root such as bench-v4-dev
# stands for all the sets below it that have a pages folder). For each picture the
# text, the page JSON and the diagnostics are compared. FILE lists expected differences, one per line: a path such as
# d0-base-only/tilt-20.json or a shell pattern such as d0-base-only/*.diag; blank lines and lines starting with # are ignored. A
# release that changes Latin output on purpose names the files here and says why in the line above.
set -euo pipefail
allow=
if [[ ${1:-} == --allow ]]; then allow=$(realpath "${2:?--allow needs a file}"); shift 2; fi
pk=${1:?usage: base-only-check.sh [--allow FILE] <packages directory|nuget> <version> <previous version> [picture directory...]}
new_mode=nuget
if [[ $pk != nuget ]]; then pk=$(cd "$pk" && pwd); new_mode=local; fi
version=${2:?}
previous=${3:?}
shift 3
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
pictures=$(cd "$here/../../testdata/base-only" && pwd)
dirs=("$pictures")
# An extra directory is one set (pictures, or a pages folder) or a root that holds several sets: bench-v4-dev and bench-v5-real-dev
# are roots, and every set below them with a pages folder is read.
for d in "$@"; do
  d=$(cd "$d" && pwd)
  if [[ -d $d/pages ]] || ! compgen -G "$d/*/pages" > /dev/null; then dirs+=("$d"); else for s in "$d"/*/pages; do dirs+=("$(dirname "$s")"); done; fi
done
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
start=$SECONDS

# run <name> <version> <source mode>: build and run the program against one version in its own folder and package cache.
run() {
  local name=$1 ver=$2 mode=$3 d="$work/$1"
  mkdir -p "$d"
  cp "$here/base-only/BaseOnly.csproj" "$here/base-only/Program.cs" "$d/"
  # The new version comes from the packages directory (and nuget.org for everything else), the previous one from nuget.org only.
  if [[ $mode == local ]]; then
    cat > "$d/nuget.config" <<CONFIG
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources><clear /><add key="local" value="$pk" /><add key="nuget.org" value="https://api.nuget.org/v3/index.json" /></packageSources>
  <packageSourceMapping>
    <packageSource key="local"><package pattern="RecursiveAI.OneOcr*" /></packageSource>
    <packageSource key="nuget.org"><package pattern="*" /></packageSource>
  </packageSourceMapping>
</configuration>
CONFIG
  else
    cat > "$d/nuget.config" <<CONFIG
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources><clear /><add key="nuget.org" value="https://api.nuget.org/v3/index.json" /></packageSources>
</configuration>
CONFIG
  fi
  (
    cd "$d"
    export NUGET_PACKAGES="$d/packages"
    dotnet run -c Release -p:OneOcrVersion="$ver" -- "$d/out" "${dirs[@]}"
  ) > "$work/$name.log" 2>&1 || { echo "$name ($ver) failed:"; tail -30 "$work/$name.log"; return 1; }
  echo "$name ($ver): $(tail -1 "$work/$name.log")"
}

run new "$version" "$new_mode" &
new_pid=$!
run old "$previous" nuget &
old_pid=$!
status=0
wait $new_pid || status=1
wait $old_pid || status=1
[[ $status == 0 ]] || exit 1

unread() { grep -l '^OCR114' "$work/$1"/out/*/*.diag 2>/dev/null | wc -l || true; }
echo "pictures with OCR114: $version $(unread new), $previous $(unread old)"

# Files that differ, or exist on one side only.
mapfile -t differing < <(cd "$work" && diff -rq old/out new/out | sed -E 's#^Files old/out/([^ ]+) and .*#\1#; s#^Only in (old|new)/out/?([^:]*): (.*)#\2/\3#; s#^/##' | sort -u)
bad=()
for f in "${differing[@]}"; do
  [[ -n $f ]] || continue
  ok=0
  if [[ -n $allow ]]; then
    while IFS= read -r pat; do
      [[ -z $pat || $pat == \#* ]] && continue
      # shellcheck disable=SC2053
      if [[ $f == $pat ]]; then ok=1; break; fi
    done < "$allow"
  fi
  [[ $ok == 1 ]] || bad+=("$f")
done
# BASE_ONLY_KEEP=<directory> keeps both outputs there (old/ and new/) for a closer look.
if [[ -n ${BASE_ONLY_KEEP:-} ]]; then mkdir -p "$BASE_ONLY_KEEP" && cp -r "$work/old/out" "$BASE_ONLY_KEEP/old" && cp -r "$work/new/out" "$BASE_ONLY_KEEP/new"; fi
total=$(cd "$work/new/out" && ls */*.txt | wc -l)
secs=$((SECONDS - start))
if ((${#bad[@]})); then
  echo "FAIL: ${#bad[@]} of $((total * 3)) outputs differ between $version and $previous (${#differing[@]} before the allow list):"
  printf '  %s\n' "${bad[@]}"
  # The first differences, text and diagnostics only, to tell at a glance what changed.
  shown=0
  for f in "${bad[@]}"; do
    [[ $f == *.json || $shown -ge 6 ]] && continue
    echo "--- $f ($previous -> $version)"
    diff "$work/old/out/$f" "$work/new/out/$f" | head -12 || true
    shown=$((shown + 1))
  done
  echo "time: ${secs}s"
  exit 1
fi
echo "ok: $total pictures, $((total * 3)) outputs byte-identical between $version and $previous (${#differing[@]} allowed differences)"
echo "time: ${secs}s"
