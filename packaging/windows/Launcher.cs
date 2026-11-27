using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Net;
using System.Security.Cryptography;
using System.Windows.Forms;

internal static class Launcher
{
    const string UvWheel = "https://files.pythonhosted.org/packages/cf/e4/d0704c116ada58e8450890e2defaaf2f07e8d264cf94669210e0823fbcb2/uv-0.13.10-py3-none-win_amd64.whl";
    const string WheelHash = "d87b9cf8165f2b3cc596e856b5bf794da9cfad6d1b110ca9d87eed42a15b3684";
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string Runtime = Path.Combine(Root, ".runtime");

    static ProcessStartInfo Command(string program, string arguments)
    {
        var info = new ProcessStartInfo(program, arguments);
        info.WorkingDirectory = Root;
        info.UseShellExecute = false;
        info.EnvironmentVariables["UV_PYTHON_INSTALL_DIR"] = Path.Combine(Runtime, "python");
        info.EnvironmentVariables["UV_PYTHON_BIN_DIR"] = Path.Combine(Runtime, "bin");
        info.EnvironmentVariables["UV_CACHE_DIR"] = Path.Combine(Runtime, "cache");
        info.EnvironmentVariables.Remove("PYTHONHOME");
        info.EnvironmentVariables.Remove("PYTHONPATH");
        return info;
    }

    static int Run(string program, string arguments)
    {
        using (var child = Process.Start(Command(program, arguments))) { child.WaitForExit(); return child.ExitCode; }
    }

    static void Checked(string exe, string args)
    {
        int result = Run(exe, args);
        if (result != 0) throw new IOException(Path.GetFileName(exe) + " exited with code " + result + ". You can rerun setup to retry.");
    }

    static void Install()
    {
        Console.WriteLine("Preparing MOD Magic for Windows. Downloading the private Python runtime and encoder dependencies.");
        Directory.CreateDirectory(Runtime);
        using (File.Open(Path.Combine(Runtime, "setup.lock"), FileMode.OpenOrCreate, FileAccess.Write, FileShare.None))
        {
            string uv = Path.Combine(Runtime, "uv.exe");
            string wheel = Path.Combine(Runtime, "uv.whl");
            ServicePointManager.SecurityProtocol = SecurityProtocolType.Tls12;
            using (var web = new WebClient()) web.DownloadFile(UvWheel, wheel);
            using (var hash = SHA256.Create())
            using (var input = File.OpenRead(wheel))
            {
                string found = BitConverter.ToString(hash.ComputeHash(input)).Replace("-", "").ToLowerInvariant();
                if (found != WheelHash) throw new InvalidDataException("Windows setup download checksum mismatch.");
            }
            using (var archive = ZipFile.OpenRead(wheel))
                archive.Entries.Single(e => e.FullName.EndsWith("/scripts/uv.exe")).ExtractToFile(uv, true);
            File.Delete(wheel);
            Checked(uv, "venv --no-config --clear --managed-python --python 3.14.7 .runtime/venv");
            Checked(uv, "pip install --no-config --default-index https://pypi.org/simple --no-deps --only-binary :all: --require-hashes --python .runtime/venv/Scripts/python.exe -r packaging/windows/requirements.lock");
            Checked(Path.Combine(Runtime, "venv/Scripts/python.exe"), "-E -s packaging/windows/check_runtime.py");
            File.WriteAllText(Path.Combine(Runtime, "installed-1.0"), Root);
        }
    }

    [STAThread]
    public static int Main(string[] args)
    {
        try
        {
            string marker = Path.Combine(Runtime, "installed-1.0");
            string python = Path.Combine(Runtime, "venv/Scripts/python.exe");
            string driver = Path.Combine(Root, "cdfjplus-driver.bin");
            if (!File.Exists(driver)) throw new IOException("The bundled CDFJ+ driver is missing. Extract the complete release ZIP again.");
            using (var hash = SHA256.Create())
            using (var input = File.OpenRead(driver))
            {
                if (BitConverter.ToString(hash.ComputeHash(input)).Replace("-", "") != "9D1CF0FB16ED7AC7633C71A436066B2470A0BDB9B54323588793C2B1D2A95D0C")
                    throw new InvalidDataException("The bundled CDFJ+ driver failed verification. Extract the complete release ZIP again.");
            }
            if (!File.Exists(marker) || File.ReadAllText(marker) != Root || !File.Exists(python))
                Install();
            if (args.Length == 1 && args[0] == "--check")
                return Run(python, "-E -s packaging/windows/check_runtime.py");
            if (args.Length != 0) throw new ArgumentException("Run MOD Magic.exe to open Studio, or pass --check to test the installation.");
            using (Process.Start(Command(Path.Combine(Runtime, "venv/Scripts/pythonw.exe"), "-E -s -m modmagic.gui"))) { }
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error.Message);
            if (args.Length == 0) MessageBox.Show(error.Message, "MOD Magic setup", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
    }
}
