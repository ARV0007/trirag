#!/bin/bash
# OPTIONAL: run the TriRAG watchdog every morning at 08:07 on this Mac (macOS launchd).
# It only reads machine memory and writes DRAFT work orders + a report; it never sends anything.
# Remove it any time with:  launchctl unload ~/Library/LaunchAgents/com.trirag.watchdog.plist && rm ~/Library/LaunchAgents/com.trirag.watchdog.plist
cd "$(dirname "$0")/.." || exit 1
PROJECT="$(pwd)"
UV="$(command -v uv || echo /opt/homebrew/bin/uv)"
PLIST="$HOME/Library/LaunchAgents/com.trirag.watchdog.plist"
mkdir -p "$HOME/Library/LaunchAgents" logs
cat > "$PLIST" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>com.trirag.watchdog</string>
  <key>ProgramArguments</key><array>
    <string>$UV</string><string>run</string><string>python</string><string>-m</string><string>trirag.watchdog.watchdog</string>
  </array>
  <key>WorkingDirectory</key><string>$PROJECT</string>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>8</integer><key>Minute</key><integer>7</integer></dict>
  <key>StandardOutPath</key><string>$PROJECT/logs/watchdog.log</string>
  <key>StandardErrorPath</key><string>$PROJECT/logs/watchdog.log</string>
</dict></plist>
PL
launchctl unload "$PLIST" 2>/dev/null; launchctl load "$PLIST" && echo "WATCHDOG_SCHEDULED daily 08:07 -> logs/watchdog.log"
