#!/usr/bin/env bash
set -euo pipefail

PROV_REPO="${1:-/tmp/Provincial}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/.build"

if [[ ! -d "${PROV_REPO}/DominionDLL" ]]; then
  echo "ERROR: Provincial repo not found at ${PROV_REPO}. Clone https://github.com/techmatt/Provincial first." >&2
  exit 1
fi

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}/src" "${BUILD_DIR}/shim/Engine/Core" "${BUILD_DIR}/shim/Engine/Utility"

# Copy DominionDLL headers & sources into build dir without touching upstream repo
cp "${PROV_REPO}/DominionDLL/"*.h "${PROV_REPO}/DominionDLL/"*.cpp "${BUILD_DIR}/src/"

# Apply our macOS compatibility shims (zero changes to Dominion card/game/AI logic;
# only replaces one unreachable MSVC `__asm int 3;` debug trap in State.cpp).
cp "${SCRIPT_DIR}/shim/Engine.h" "${BUILD_DIR}/src/Engine.h"
cp "${SCRIPT_DIR}/shim/BaseCodeDLL.h" "${BUILD_DIR}/src/BaseCodeDLL.h"
cp "${SCRIPT_DIR}/shim/Asserts.h" "${BUILD_DIR}/shim/Asserts.h"
sed -i '' 's/__asm int 3;/abort();/' "${BUILD_DIR}/src/State.cpp"

# Patch two MSVC-only syntax quirks in Engine/Core/Vector.{h,cpp} and ParameterFile.cpp
cp "${PROV_REPO}/Engine/Core/Vector.h" "${PROV_REPO}/Engine/Core/Vector.cpp" "${BUILD_DIR}/shim/Engine/Core/"
sed -i '' 's/void Clear(const T &T);/void Clear(const T \&Value);/' "${BUILD_DIR}/shim/Engine/Core/Vector.h"
sed -i '' 's/unsigned int(rand())/(unsigned int)(rand())/' "${BUILD_DIR}/shim/Engine/Core/Vector.cpp"
sed 's/(UINT)Pointer/(UINT)(uintptr_t)Pointer/' "${PROV_REPO}/Engine/Utility/ParameterFile.cpp" > "${BUILD_DIR}/shim/Engine/Utility/ParameterFile.cpp"

clang++ -std=c++14 -O3 -w -fdelayed-template-parsing -D__int64="long long" \
  -I"${BUILD_DIR}/shim" \
  -I"${BUILD_DIR}/src" \
  -I"${PROV_REPO}" \
  "${SCRIPT_DIR}/provincial_cli.cpp" \
  "${BUILD_DIR}/src/AIUtility.cpp" \
  "${BUILD_DIR}/src/BuyAgenda.cpp" \
  "${BUILD_DIR}/src/CardDatabase.cpp" \
  "${BUILD_DIR}/src/DominionGame.cpp" \
  "${BUILD_DIR}/src/Event.cpp" \
  "${BUILD_DIR}/src/GameData.cpp" \
  "${BUILD_DIR}/src/MetaTestChamber.cpp" \
  "${BUILD_DIR}/src/PlayerHeuristic.cpp" \
  "${BUILD_DIR}/src/PlayerRandom.cpp" \
  "${BUILD_DIR}/src/State.cpp" \
  "${BUILD_DIR}/src/TestChamber.cpp" \
  -pthread \
  -o "${SCRIPT_DIR}/provincial_cli"

echo "Built ${SCRIPT_DIR}/provincial_cli successfully."
