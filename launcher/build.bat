@echo off
rem Builds FaceEngine.exe (native launcher) in the project root using the C# compiler that ships with Windows.
cd /d "%~dp0"
if not exist FaceEngine.ico ..\.venv\Scripts\python.exe make_icon.py
"%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /target:winexe /optimize+ ^
  /win32icon:FaceEngine.ico /reference:System.Windows.Forms.dll /out:..\FaceEngine.exe FaceEngine.cs
