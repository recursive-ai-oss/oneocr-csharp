#!/usr/bin/env bash
# Runs the detector, engine and display-refiner tests.
#
# Needs the bundled-model environment of a normal build (OneOcrModelFile, OneOcrDetectorFile, OneOcrLanguageModelFile, OneOcrWordFrequencyFile,
# OneOcrScriptIdentifierFile, OneOcrDisplayRefinerFile) and, for the post-processing fixtures of a refiner, ONEOCR_DETECTOR_PARITY_DIR (a
# directory with fixtures.json, postprocess.json and the model as model.onm).
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PATH=$HOME/ci-dotnet/10.0.403:$PATH DOTNET_ROOT=$HOME/ci-dotnet/10.0.403 DOTNET_NOLOGO=1 ONEOCR_ARTIFACTS=${ONEOCR_ARTIFACTS:-$HOME/oneocr/refine/art10}
nice dotnet build -c Release -m:4 -p:UseSharedCompilation=false -v quiet -clp:NoSummary tests/OneOcr.Tests/OneOcr.Tests.csproj 2>&1 | grep -E 'error|warn' | head -5
cd "$ONEOCR_ARTIFACTS/bin/OneOcr.Tests/release" && dotnet OneOcr.Tests.dll -class "*DisplayRefinerTests" -class "*DetectorTests" -class "*DetectorEngineTests" 2>&1 | tail -12
