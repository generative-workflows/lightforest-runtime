#!/bin/sh
set -eu
cd "$(dirname "$0")"
version=1.70.1
tool="target/tools/luau-lsp-$version"
if [ ! -x "$tool" ]; then
    case "$(uname -sm)" in
        "Linux x86_64") platform=linux-x86_64; hash=1a2ea1ae4f98f8946cefd970a4b54853e11ab4775e6932faa7f60cf920346567 ;;
        "Linux aarch64") platform=linux-arm64; hash=6062345b95124ca937b8c324b74bc3fddb1d6919ba133c58f8b17945ce1acbc2 ;;
        "Darwin "*) platform=macos; hash=7d3936e8dec6dc77547abd061d2e950da392562a5f94858b880f23dba50d84cd ;;
        *) echo "Unsupported platform for automatic luau-lsp setup" >&2; exit 1 ;;
    esac
    mkdir -p target/tools
    curl -fsSL -o "$tool.zip" "https://github.com/JohnnyMorganz/luau-lsp/releases/download/$version/luau-lsp-$platform.zip"
    if command -v sha256sum >/dev/null; then
        echo "$hash  $tool.zip" | sha256sum -c -
    else
        echo "$hash  $tool.zip" | shasum -a 256 -c -
    fi
    unzip -p "$tool.zip" luau-lsp > "$tool.tmp"
    chmod +x "$tool.tmp"
    mv "$tool.tmp" "$tool"
fi
analyze() {
    "$tool" analyze --flag:LuauSolverV2=true --platform=standard --definitions=@lightforest=runtime/std.d.luau "$@"
}
analyze runtime/std runtime/tests
analyze --definitions=@media=media-luau/media.d.luau media-luau/luau media-luau/tests
analyze --definitions=@media=media-luau/media.d.luau --definitions=@inference=inference/inference.d.luau inference/luau inference/examples inference/tests
