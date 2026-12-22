Unicode true
!include "MUI2.nsh"
!include "FileFunc.nsh"
Name "MOD Magic"
OutFile "${OUTPUT}"
InstallDir "$PROGRAMFILES64\RetroComputerist\MOD Magic"
RequestExecutionLevel admin
SetCompressor /SOLID lzma
SetCompressorDictSize 32
Icon "${PAYLOAD}\app\modmagic\assets\mod-magic.ico"
UninstallIcon "${PAYLOAD}\app\modmagic\assets\mod-magic.ico"
!define MUI_ICON "${PAYLOAD}\app\modmagic\assets\mod-magic.ico"
!define MUI_UNICON "${PAYLOAD}\app\modmagic\assets\mod-magic.ico"
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_TEXT "MOD Magic is installed. Open it from the Windows Start menu."
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"
Section
  SetShellVarContext all
  SetRegView 64
  SetOutPath "$INSTDIR"
  File /r "${PAYLOAD}\*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  ${GetParameters} $0
  ClearErrors
  ${GetOptions} $0 "/VERIFY" $1
  IfErrors normal
  CreateShortCut "$INSTDIR\MOD Magic.lnk" "$INSTDIR\MOD Magic.exe"
  Goto done
  normal:
  CreateShortCut "$SMPROGRAMS\MOD Magic.lnk" "$INSTDIR\MOD Magic.exe"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\RetroComputeristModMagic" "DisplayName" "MOD Magic"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\RetroComputeristModMagic" "DisplayVersion" "1.1"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\RetroComputeristModMagic" "DisplayIcon" "$INSTDIR\MOD Magic.exe"
  WriteRegStr HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\RetroComputeristModMagic" "UninstallString" '"$INSTDIR\Uninstall.exe"'
  done:
SectionEnd
Section "Uninstall"
  SetShellVarContext all
  SetRegView 64
  ReadRegStr $0 HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\RetroComputeristModMagic" "DisplayIcon"
  StrCmp $0 "$INSTDIR\MOD Magic.exe" 0 skipregistration
  Delete "$SMPROGRAMS\MOD Magic.lnk"
  DeleteRegKey HKLM "Software\Microsoft\Windows\CurrentVersion\Uninstall\RetroComputeristModMagic"
  skipregistration:
  !include "${REMOVE_LIST}"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
