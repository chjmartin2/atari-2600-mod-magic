using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    public static int Main(string[] args)
    {
        try
        {
            string root = AppDomain.CurrentDomain.BaseDirectory;
            bool check = args.Length == 1 && args[0] == "--check";
            string executable = Path.Combine(root, "runtime", check ? "python.exe" : "pythonw.exe");
            var info = new ProcessStartInfo(executable,
                check ? "-E -s -B check_runtime.py" : "-E -s -B -m modmagic.gui");
            info.WorkingDirectory = Path.Combine(root, "app");
            info.UseShellExecute = false;
            info.EnvironmentVariables["MODMAGIC_DATA_DIR"] = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "ModMagic");
            using (var child = Process.Start(info))
            {
                if (!check) return 0;
                child.WaitForExit();
                return child.ExitCode;
            }
        }
        catch (Exception error)
        {
            MessageBox.Show(error.Message, "MOD Magic", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
