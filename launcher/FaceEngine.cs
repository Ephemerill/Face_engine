// Native launcher for Face Engine: runs the project venv (pythonw, no console) on app.py (the GUI).
// On a fresh clone (no .venv yet) it offers to run setup.bat first, so clone + double-click just works.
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
            if (!File.Exists(script))
            {
                MessageBox.Show("Could not find app.py next to this exe:\n" + root +
                                "\n\nKeep FaceEngine.exe in the Face_engine project folder.", "Face Engine",
                                MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }
            // First run (fresh clone) or an interrupted setup: setup.bat drops this flag while it works.
            string pending = Path.Combine(root, @".venv\.setup_pending");
            if (!File.Exists(py) || File.Exists(pending))
            {
                int rc = RunSetup(root);
                if (rc != 0) return rc;
                if (!File.Exists(py) || File.Exists(pending))
                {
                    MessageBox.Show("Setup did not finish. Run setup.bat in the project folder to see what went wrong.",
                                    "Face Engine", MessageBoxButtons.OK, MessageBoxIcon.Error);
                    return 1;
                }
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

    // Runs setup.bat in a visible console and waits for it. Returns 0 when setup succeeded.
    static int RunSetup(string root)
    {
        string bat = Path.Combine(root, "setup.bat");
        if (!File.Exists(bat))
        {
            MessageBox.Show("Face Engine is not set up yet and setup.bat is missing from:\n" + root, "Face Engine",
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        var answer = MessageBox.Show(
            "Face Engine needs a one-time setup before the first start.\n\n" +
            "It installs Python, PyTorch (CUDA) and the other libraries into this folder, then downloads " +
            "and prepares the AI models. That is several GB and takes roughly 10-30 minutes; a window " +
            "shows the progress.\n\nAn NVIDIA (RTX) GPU is required.\n\nSet up now?",
            "Face Engine - first run", MessageBoxButtons.OKCancel, MessageBoxIcon.Information);
        if (answer != DialogResult.OK) return 1;

        var psi = new ProcessStartInfo
        {
            FileName = Path.Combine(Environment.SystemDirectory, "cmd.exe"),
            Arguments = "/c \"\"" + bat + "\" /launcher\"",
            WorkingDirectory = root,
            UseShellExecute = false,
            CreateNoWindow = false,
        };
        try
        {
            using (var p = Process.Start(psi))
            {
                p.WaitForExit();
                return p.ExitCode;  // setup.bat already explained any failure in its window
            }
        }
        catch (Exception e)
        {
            MessageBox.Show("Failed to start setup:\n" + e.Message, "Face Engine",
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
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
