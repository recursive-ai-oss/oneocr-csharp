#!/usr/bin/env bash
# Installs the core, PDF and script-family packages into a fresh program outside the repository and runs it, on the JIT and as a
# NativeAOT binary. The program reads the PNG pages in <pages directory> (each with a .txt truth file beside it, for example one page
# each of Chinese, Japanese vertical, Korean, Arabic and Hebrew from a multi-script evaluation set), checks the character error rate of
# every page and that a searchable PDF made from it extracts to the same words.
#
#   tools/ci/consumer-smoke-families.sh <packages directory> <version> <rid> <pages directory>
set -euo pipefail
pk=$(cd "${1:?usage: consumer-smoke-families.sh <packages directory> <version> <rid> <pages directory>}" && pwd)
version=${2:?}
rid=${3:?}
pages=$(cd "${4:?}" && pwd)
src=$(cd "$(dirname "${BASH_SOURCE[0]}")/consumer-smoke-families" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$src"/Smoke.csproj "$src"/Program.cs "$work/"
mkdir "$work/pages"
cp "$pages"/*.png "$pages"/*.txt "$work/pages/"
cat > "$work/nuget.config" <<NUGET
<?xml version="1.0" encoding="utf-8"?>
<configuration>
  <packageSources>
    <clear />
    <add key="local" value="$pk" />
    <add key="nuget.org" value="https://api.nuget.org/v3/index.json" />
  </packageSources>
  <packageSourceMapping>
    <packageSource key="local"><package pattern="RecursiveAI.OneOcr*" /></packageSource>
    <packageSource key="nuget.org"><package pattern="*" /></packageSource>
  </packageSourceMapping>
</configuration>
NUGET
export NUGET_PACKAGES="$work/packages"
cd "$work"
echo "== JIT"
dotnet run -c Release -p:OneOcrVersion="$version"
echo "== NativeAOT ($rid)"
dotnet publish -c Release -r "$rid" -p:OneOcrVersion="$version" -o "$work/aot"
exe="$work/aot/Smoke"
[[ -f $exe.exe ]] && exe="$exe.exe"
"$exe"
