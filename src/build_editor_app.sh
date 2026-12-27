#!/bin/zsh
# Build "Редактор рамок.app" in the project folder: a double click starts the server and opens the editor;
# the link boxeditor://start (the button on the page) only starts the server.
cd "${0:A:h}/.." || exit 1
APP="Редактор рамок.app"
rm -rf "$APP"
osacompile -o "$APP" - <<'A' || exit 1
on startServer()
	set here to POSIX path of (path to me)
	try
		do shell script "/bin/zsh \"$(dirname " & quoted form of here & ")/src/start_editor.sh\""
		return true
	on error msg
		display alert "Редактор рамок не запустився" message msg
		return false
	end try
end startServer
on run
	if startServer() then open location "http://127.0.0.1:8890/"
end run
on open location u
	startServer()
end open location
A
P="$APP/Contents/Info.plist"
plutil -replace CFBundleIdentifier -string local.boxeditor "$P"
plutil -replace LSUIElement -bool true "$P"
plutil -replace NSDesktopFolderUsageDescription -string "Редактор читає кадри й зберігає розмітку в теці проєкту." "$P"
plutil -replace CFBundleURLTypes -json '[{"CFBundleURLName":"Box editor","CFBundleURLSchemes":["boxeditor"]}]' "$P"
codesign --force --deep -s - "$APP"
/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$PWD/$APP"
