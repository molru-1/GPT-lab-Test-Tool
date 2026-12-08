#!/bin/sh
# 실행: ./build.sh [출력 폴더]   기본 dist/ -> GPT Lab.app (맥), gpt-lab-gui.exe (윈도우)
# 윈도우 exe는 mingw-w64가 필요하다: brew install mingw-w64 && rustup target add x86_64-pc-windows-gnu
set -e
cd "$(dirname "$0")"
OUT="${1:-dist}"  # 실행 중인 앱을 덮어쓰지 않으려면 다른 폴더를 지정
rm -rf "$OUT" && mkdir -p "$OUT"

cargo build --release
APP="$OUT/GPT Lab.app/Contents"
mkdir -p "$APP/MacOS"
cp target/release/gpt-lab-gui "$APP/MacOS/gpt-lab-gui"
cat > "$APP/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>GPT Lab</string>
<key>CFBundleDisplayName</key><string>GPT Lab</string>
<key>CFBundleIdentifier</key><string>local.gptlab.gui</string>
<key>CFBundleExecutable</key><string>gpt-lab-gui</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>0.1.0</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
codesign --force --deep -s - "$OUT/GPT Lab.app" 2>/dev/null || true

if command -v x86_64-w64-mingw32-gcc >/dev/null; then
  cargo build --release --target x86_64-pc-windows-gnu
  cp target/x86_64-pc-windows-gnu/release/gpt-lab-gui.exe "$OUT/"
else
  echo "mingw-w64가 없어 .exe는 건너뜀"
fi
ls -lh "$OUT"
