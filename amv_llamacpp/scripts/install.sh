#!/data/data/com.termux/files/usr/bin/bash
# Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
# ==============================================================================
# amv-llamacpp: Production Prebuilt Zero-Compilation Installer for Termux ARM64
# ==============================================================================
set -euo pipefail

if [ -z "${TERMUX_LLAMACPP_VERSION:-}" ]; then
    VERSION="$(curl -sL https://api.github.com/repos/uno-km/amv-llamacpp/releases/latest 2>/dev/null | grep '"tag_name":' | head -n 1 | cut -d '"' -f 4 | sed 's/^v//')"
    VERSION="${VERSION:-latest}"
else
    VERSION="${TERMUX_LLAMACPP_VERSION}"
fi
REPO="uno-km/amv-llamacpp"
PREFIX="${PREFIX:-/data/data/com.termux/files/usr}"
XDG_CACHE_HOME="${XDG_CACHE_HOME:-$HOME/.cache}"
MODELS_DIR="${TERMUX_LLAMA_MODELS_DIR:-${TERMUX_LLAMACPP_MODELS_DIR:-$XDG_CACHE_HOME/amv-llamacpp/models}}"
ARCH="$(uname -m)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/amv-llamacpp-inst.XXXXXXXX")"
FROM_SOURCE=0

cleanup() {
    rm -rf "$TMP"
}
trap cleanup EXIT INT TERM HUP

fail() {
    printf '\n[ERROR] %s\n' "$*" >&2
    exit 1
}

file_sha256() { sha256sum "$1" | awk '{print $1}'; }

# amv-llama only starts a program that has a receipt next to it with its current SHA-256.
has_receipt() {
    [ -f "$1.build-receipt.json" ] && grep -q "\"sha256\": \"$(file_sha256 "$1")\"" "$1.build-receipt.json"
}

# write_receipt PROGRAM TYPE PRESET COMMIT GPU_BACKENDS [ARCHIVE_SHA256]
write_receipt() {
    local name
    name="$(basename "$1")"
    cat <<EOF > "$1.build-receipt.json"
{
  "artifact_filename": "$name",
  "artifact_type": "$2",
  "sha256": "$(file_sha256 "$1")",
  "llama_cpp_commit": "$4",
  "build_preset": "$3",
  "gpu_backends": [$5],
  "archive_sha256": "${6:-}",
  "source_override_used": false,
  "built_at": "$(date -u +"%Y-%m-%dT%H:%M:%SZ")"
}
EOF
}

FORCE=0
DEDICATE=0

for arg in "$@"; do
    case "$arg" in
        --from-source|--build-from-source)
            FROM_SOURCE=1
            ;;
        --force|-f)
            FORCE=1
            ;;
        --dedicate)
            DEDICATE=1
            ;;
        --help|-h)
            echo "Usage: install.sh [--force] [--dedicate] [--from-source] [--help]"
            echo ""
            echo "Options:"
            echo "  (Default)       Skip if verified native binary exists; otherwise download release"
            echo "  --force, -f     Force clean re-download and re-installation"
            echo "  --dedicate      Smart triage: preserve AMEVA runtime symlink, auto-upgrade legacy"
            echo "  --from-source   Force local native CPU compilation via Clang/CMake/Ninja"
            exit 0
            ;;
    esac
done

printf '================================================================================\n'
printf '  [amv-llamacpp] Universal Installer v%s\n' "$VERSION"
printf '================================================================================\n'
printf '  Architecture : %s\n' "$ARCH"
printf '  Binary Target: %s/bin\n' "$PREFIX"
printf '  Library Target: %s/lib\n' "$PREFIX"
printf '  Models Root  : %s\n' "$MODELS_DIR"
printf '  Mode         : %s\n' "$([ "$FROM_SOURCE" = "1" ] && echo "Source Build (--from-source)" || echo "Prebuilt Binary (Zero-Compilation)")"
printf '================================================================================\n'

# Environment Verification
[ -n "${PREFIX:-}" ] || fail "This installer must run inside Android Termux."
[ -x "$PREFIX/bin/pkg" ] || fail "Termux pkg package manager was not found."

mkdir -p "$PREFIX/bin" "$PREFIX/lib" "$PREFIX/share/termux-llamacpp" "$MODELS_DIR"

# ==============================================================================
# Branch 1: Manual Source Compilation (--from-source)
# ==============================================================================
if [ "$FROM_SOURCE" = "1" ]; then
    PRESET="${TERMUX_LLAMA_PRESET:-android-arm64-baseline}"
    printf '  [amv-llamacpp] Installing build toolchain prerequisites (Preset: %s)...\n' "$PRESET"

    # Base compiler toolchain
    pkg install -y git clang cmake ninja pkg-config || true

    PINNED_COMMIT="5e6a37cb115dc1074e274ac004373f5661909695"
    PINNED_BUILD=10639  # its tag is b10639; a shallow clone does not know the number
    UPSTREAM_URL="https://github.com/ggerganov/llama.cpp.git"
    BUILD_DIR="$(mktemp -d "${TMPDIR:-/tmp}/amv-llamacpp-src.XXXXXXXX")"
    cleanup_src() { rm -rf -- "$BUILD_DIR"; cleanup; }
    trap cleanup_src EXIT INT TERM HUP

    cd "$BUILD_DIR"
    git init -q
    git remote add origin "$UPSTREAM_URL"
    git fetch --depth=1 origin "$PINNED_COMMIT"
    git checkout -q FETCH_HEAD

    CMAKE_ARGS=(
        -B build -G Ninja
        -DCMAKE_BUILD_TYPE=Release
        -DGGML_VULKAN=OFF
        -DGGML_RPC=ON
        -DGGML_OPENMP=OFF  # as in the presets; the engine has its own threads
        -DBUILD_SHARED_LIBS=OFF  # complete programs: libraries of other engines in $PREFIX/lib have the same names
        -DGGML_BUILD_TESTS=OFF
        -DGGML_BUILD_EXAMPLES=OFF
        -DLLAMA_BUILD_SERVER=ON
        -DLLAMA_BUILD_NUMBER="$PINNED_BUILD"  # selects the web page of this version; the newest one does not fit
    )

    cmake "${CMAKE_ARGS[@]}"
    cmake --build build --target llama-server llama-cli ggml-rpc-server -j4

    for bin_name in llama-server llama-cli; do
        "build/bin/$bin_name" --version >/dev/null 2>&1 || fail "The new $bin_name does not run on this device."
        install -m 0755 "build/bin/$bin_name" "$PREFIX/bin/$bin_name"
    done
    "build/bin/ggml-rpc-server" --help >/dev/null 2>&1 || fail "The new rpc-server does not run on this device."
    install -m 0755 build/bin/ggml-rpc-server "$PREFIX/bin/rpc-server"  # the name that amv-cluster looks for
    ENGINE="llama.cpp b$PINNED_BUILD, built on this device"

    # Build receipts next to the programs, with their SHA-256 and the commit that was checked out
    for bin_name in llama-server llama-cli; do
        write_receipt "$PREFIX/bin/$bin_name" local-native-build "$PRESET" "$PINNED_COMMIT" ""
    done

    # Create standard native aliases in $PREFIX/bin (isolated from Python CLI)
    ln -sf "$PREFIX/bin/llama-cli" "$PREFIX/bin/amv-llama-cli"
    ln -sf "$PREFIX/bin/llama-server" "$PREFIX/bin/amv-llama-server"

    printf '  [amv-llamacpp] The engine was built, runs on this device and is installed.\n'
fi

# ==============================================================================
# Branch 2: Default Prebuilt Release Binary Installation (Zero-Compilation)
# ==============================================================================
if [ "$FROM_SOURCE" != "1" ]; then
    # Dedicated triage mode: preserve AMEVA runtime symlink
    if [ "$DEDICATE" = "1" ] && [ -L "$PREFIX/bin/llama-cli" ]; then
        REAL_TARGET="$(readlink -f "$PREFIX/bin/llama-cli" 2>/dev/null || realpath "$PREFIX/bin/llama-cli" 2>/dev/null || echo "")"
        if echo "$REAL_TARGET" | grep -q "\.local/share/ameva"; then
            printf '  [amv-llamacpp] [DEDICATE] AMEVA Runtime managed engine detected (%s). Preserving co-existence (<0.002s).\n' "$REAL_TARGET"
            exit 0
        fi
    fi

    # "있어? 넘어가" - Skip if verified ELF binary already exists (<0.002s)
    # An engine without a matching receipt cannot be started, so it is downloaded and verified again.
    if [ "$FORCE" != "1" ] && [ -x "$PREFIX/bin/llama-cli" ] && [ -x "$PREFIX/bin/llama-server" ]; then
        if head -c 4 "$PREFIX/bin/llama-cli" 2>/dev/null | grep -q 'ELF' && has_receipt "$PREFIX/bin/llama-server" && has_receipt "$PREFIX/bin/llama-cli"; then
            printf '  [amv-llamacpp] [OK] Verified native ARM64 engine already present: %s/bin/llama-cli. Skipping download (<0.002s).\n' "$PREFIX"
            exit 0
        fi
    fi
    case "$ARCH" in
        aarch64|arm64)
            TARGET="android-arm64"
            ;;
        *)
            fail "Unsupported architecture: $ARCH. Only Android ARM64 (aarch64) is supported for prebuilt binaries."
            ;;
    esac

    # 1. Storage Space Check (Minimum 700MB)
    AVAILABLE_KB="$(df -Pk "$HOME" | awk 'NR==2 {print $4}')"
    REQUIRED_KB=700000
    if [ "$AVAILABLE_KB" -lt "$REQUIRED_KB" ]; then
        fail "Insufficient storage: At least 700 MB free space is required in $HOME."
    fi

    # 2. Minimal Runtime Tools Check
    printf '  [amv-llamacpp] Checking minimal runtime prerequisites...\n'
    MISSING_PKGS=""
    command -v curl >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS curl ca-certificates"
    command -v tar >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS tar"
    command -v sha256sum >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS coreutils"

    if [ -n "$MISSING_PKGS" ]; then
        pkg install -y $MISSING_PKGS
    fi

    ASSET="termux-llamacpp-${TARGET}.tar.gz"
    DOWNLOAD_SUCCESS=0
    CANDIDATE_URLS=(
        "https://github.com/${REPO}/releases/latest/download/termux-llamacpp-${TARGET}.tar.gz"
    )
    if [ "${VERSION}" != "latest" ]; then
        CANDIDATE_URLS+=(
            "https://github.com/${REPO}/releases/download/v${VERSION}/termux-llamacpp-${TARGET}.tar.gz"
        )
    fi

    for CANDIDATE_URL in "${CANDIDATE_URLS[@]}"; do
        printf '  [amv-llamacpp] Checking candidate release: %s\n' "$CANDIDATE_URL"
        if curl -fL --retry 2 --retry-delay 1 --connect-timeout 10 -o "$TMP/$ASSET" "$CANDIDATE_URL" 2>/dev/null; then
            if [ -s "$TMP/$ASSET" ] && [ "$(wc -c < "$TMP/$ASSET")" -gt 1000000 ]; then
                DOWNLOAD_SUCCESS=1
                printf '  [amv-llamacpp] Successfully fetched prebuilt binary bundle from: %s\n' "$CANDIDATE_URL"
                break
            fi
        fi
    done

    if [ "$DOWNLOAD_SUCCESS" = "1" ]; then
        curl -fL --connect-timeout 5 -o "$TMP/$ASSET.sha256" "${CANDIDATE_URL}.sha256" 2>/dev/null \
            || fail "The release has no checksum file (${CANDIDATE_URL}.sha256); the download cannot be verified."
        printf '  [amv-llamacpp] Verifying cryptographic SHA-256 integrity...\n'
        ARCHIVE_SHA="$(file_sha256 "$TMP/$ASSET")"
        [ "$(awk 'NR==1 {print $1}' "$TMP/$ASSET.sha256")" = "$ARCHIVE_SHA" ] || fail "Cryptographic SHA-256 checksum mismatch!"

        # Staging & Pre-Swap Extraction
        STAGING="$XDG_CACHE_HOME/termux-llamacpp/.staging-$VERSION"
        rm -rf "$STAGING"
        mkdir -p "$STAGING" "$MODELS_DIR"
        tar -xzf "$TMP/$ASSET" -C "$STAGING"

        # The programs as they are in the verified archive
        for bin_name in llama-server llama-cli; do
            SOURCE_BIN="$(find "$STAGING" -type f -name "$bin_name" | head -n 1)"
            [ -n "$SOURCE_BIN" ] || fail "The release archive does not contain $bin_name."
            rm -f "$PREFIX/bin/$bin_name.build-receipt.json" "$PREFIX/bin/$bin_name.manifest.json" "$PREFIX/bin/$bin_name"
            cp -f "$SOURCE_BIN" "$PREFIX/bin/$bin_name"
            chmod 0755 "$PREFIX/bin/$bin_name"
        done

        # Install shared libraries directly to $PREFIX/lib
        find "$STAGING" -type f -name "*.so*" -exec cp -f {} "$PREFIX/lib/" \;
        chmod 0755 "$PREFIX/lib/"*.so* 2>/dev/null || true

        # The commit is what the program reports; this also proves that it runs on this device.
        ENGINE_COMMIT="$("$PREFIX/bin/llama-server" --version 2>&1 | sed -n 's/.*version: [0-9]* (\([0-9a-f]\{7,40\}\)).*/\1/p' | head -n 1 || true)"
        [ -n "$ENGINE_COMMIT" ] || fail "The installed llama-server does not run or does not report its version."
        GPU_BACKENDS="$(find "$STAGING" \( -name 'libggml-vulkan*' -o -name 'libggml-opencl*' \) | sed -n 's/.*libggml-\([a-z]*\).*/"\1"/p' | sort -u | paste -sd, -)"
        for bin_name in llama-server llama-cli; do
            write_receipt "$PREFIX/bin/$bin_name" verified-release-download android-arm64-dotprod "$ENGINE_COMMIT" "$GPU_BACKENDS" "$ARCHIVE_SHA"
        done

        # Create standard native aliases in $PREFIX/bin (isolated from Python CLI)
        ln -sf "$PREFIX/bin/llama-cli" "$PREFIX/bin/amv-llama-cli"
        ln -sf "$PREFIX/bin/llama-server" "$PREFIX/bin/amv-llama-server"

        rm -rf "$STAGING"
        ENGINE="release $VERSION, llama.cpp $ENGINE_COMMIT"
        printf '  [amv-llamacpp] Prebuilt binary bundle successfully installed into %s/bin and %s/lib.\n' "$PREFIX" "$PREFIX"
    else
        printf '  [amv-llamacpp] Prebuilt binary bundle unavailable. Falling back to native on-device compilation...\n'
        "$0" --from-source
        exit 0
    fi
fi

# ==============================================================================
# Step 3: Python package (the engine is driven by it). The npm package is never installed from here.
# ==============================================================================
printf '  [amv-llamacpp] Checking the Python package...\n'

# 1. Python pip Package Auto-Install
if command -v python3 >/dev/null 2>&1 || command -v python >/dev/null 2>&1; then
    PY_CMD="python3"
    command -v python3 >/dev/null 2>&1 || PY_CMD="python"
    # The package was renamed termux-llamacpp -> amv-llamacpp. The old distribution ships a termux_llamacpp/
    # directory, and amv-llamacpp 2.x ships the same directory as its deprecated import alias, so the old
    # distribution is removed first; otherwise its files and the new ones overwrite each other.
    if $PY_CMD -m pip show amv-llamacpp >/dev/null 2>&1; then
        INSTALLED_VER="$($PY_CMD -m pip show amv-llamacpp 2>/dev/null | sed -n 's/^Version: //p')"
        printf '  [Python] Verified existing amv-llamacpp v%s. Preserving local package.\n' "$INSTALLED_VER"
    else
        if $PY_CMD -m pip show termux-llamacpp >/dev/null 2>&1; then
            printf '  [Python] Removing the previous package name termux-llamacpp (renamed to amv-llamacpp)...\n'
            $PY_CMD -m pip uninstall -y termux-llamacpp >/dev/null 2>&1 || printf '  [Python] Notice: could not uninstall termux-llamacpp.\n'
        fi
        printf '  [Python] Detected Python environment. Provisioning amv-llamacpp via pip...\n'
        $PY_CMD -m pip install amv-llamacpp --no-cache-dir >/dev/null 2>&1 || {
            $PY_CMD -m pip install amv-llamacpp >/dev/null 2>&1 || printf '  [Python] Notice: pip install skipped (managed environment or offline).\n'
        }
    fi
fi

printf '================================================================================\n'
printf '  [amv-llamacpp] Installation completed.\n'
printf '  Engine        : %s\n' "$ENGINE"
printf '  CLI Binaries  : %s/bin/llama-cli, %s/bin/llama-server, %s/bin/amv-llama\n' "$PREFIX" "$PREFIX" "$PREFIX"
printf '  Models Root   : %s\n' "$MODELS_DIR"
printf '================================================================================\n'
