// Native launcher for Face Engine: runs the project venv (pythonw, no console) on app.py (the GUI).
// Build: launcher\build.bat   ->   FaceEngine.exe in the project root.
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Threading;
using System.Windows.Forms;

static class Launcher
{
    [STAThread]
    static int Main(string[] args)
    {
        string root = AppDomain.CurrentDomain.BaseDirectory;
        string py = Path.Combine(root, @".venv\Scripts\pythonw.exe");
        string script = Path.Combine(root, "app.py");
        string log = Path.Combine(root, @"data\faceengine.log");

        bool created;
        using (var mutex = new Mutex(true, @"Local\FaceEngine_SingleInstance", out created))
        {
            if (!created)
            {
                MessageBox.Show("Face Engine is already running.", "Face Engine",
                                MessageBoxButtons.OK, MessageBoxIcon.Information);
                return 0;
            }
            if (!File.Exists(py) || !File.Exists(script))
            {
                MessageBox.Show("Could not find the Python environment or app.py next to this exe:\n" + root +
                                "\n\nKeep FaceEngine.exe in the Face_engine project folder.", "Face Engine",
                                MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }

            var psi = new ProcessStartInfo
            {
                FileName = py,
                Arguments = "\"" + script + "\" " + string.Join(" ", args.Select(a => "\"" + a.Replace("\"", "\\\"") + "\"")),
                WorkingDirectory = root,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            psi.EnvironmentVariables["PYTHONUTF8"] = "1";
            try
            {
                using (var p = Process.Start(psi))
                {
                    p.WaitForExit();
                    if (p.ExitCode != 0)
                    {
                        MessageBox.Show("Face Engine stopped with an error (code " + p.ExitCode + ").\n\n" + Tail(log, 18) +
                                        "\n\nFull log: " + log, "Face Engine", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    }
                    return p.ExitCode;
                }
            }
            catch (Exception e)
            {
                MessageBox.Show("Failed to start Python:\n" + e.Message, "Face Engine",
                                MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
        }
    }

    static string Tail(string path, int n)
    {
        try
        {
            using (var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite))
            using (var sr = new StreamReader(fs))
            {
                var lines = sr.ReadToEnd().Split('\n');
                return string.Join("\n", lines.Skip(Math.Max(0, lines.Length - n)));
            }
        }
        catch { return "(no log available)"; }
    }
}
