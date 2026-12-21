Unicode true
Icon "studio.ico"
Name "GhePensAI Studio"
OutFile "..\dist\GhePensAI-${AppVersion}-x64.exe"
RequestExecutionLevel user
SilentInstall silent
SetCompressor /SOLID lzma

Section
    InitPluginsDir
    SetOutPath "$PLUGINSDIR"
    File /r "..\build\desktop\windows\*"
    ClearErrors
    ExecWait '"$PLUGINSDIR\runtime\pythonw.exe" -IB "$PLUGINSDIR\launcher.py"' $0
    IfErrors failed
    StrCmp $0 0 done
    failed:
    MessageBox MB_ICONSTOP "Avvio di GhePensAI non riuscito."
    done:
SectionEnd
