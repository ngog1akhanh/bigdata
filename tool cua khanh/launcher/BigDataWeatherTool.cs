using System;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Text;

namespace BigDataWeatherToolLauncher
{
    internal static class Program
    {
        private static int Main(string[] args)
        {
            Console.OutputEncoding = Encoding.UTF8;
            Console.Title = "GHCNh Đông Nam Á — BigData Weather Tool";

            string baseDir = ResolveProjectRoot(AppDomain.CurrentDomain.BaseDirectory);
            if (baseDir == null)
            {
                Console.Error.WriteLine("Không tìm thấy app.py trong thư mục chứa BigDataWeatherTool.exe.");
                PauseIfInteractive();
                return 1;
            }

            string pythonExe = ResolvePythonExecutable(baseDir);
            if (pythonExe == null)
            {
                Console.Error.WriteLine("Không tìm thấy Python (.venv\\Scripts\\python.exe hoặc python trên PATH).");
                PauseIfInteractive();
                return 1;
            }

            string mode = args.Length > 0 ? args[0].Trim().ToLowerInvariant() : "dashboard";
            if (mode == "--api")
            {
                Console.WriteLine("Đang khởi động API tại http://127.0.0.1:8000 ...");
                return RunPythonProcess(pythonExe, baseDir, "-m uvicorn api:app --host 127.0.0.1 --port 8000");
            }

            if (mode == "--pipeline")
            {
                string extra = args.Length > 1 ? string.Join(" ", args, 1, args.Length - 1) : "--source none --from-step 8 --to-step 8 --open-report";
                Console.WriteLine("Đang chạy Pipeline CLI...");
                int code = RunPythonProcess(pythonExe, baseDir, "run_pipeline.py " + extra);
                if (code != 0)
                {
                    PauseIfInteractive();
                }
                return code;
            }

            if (IsLocalPortOpen(8501))
            {
                string url = "http://localhost:8501";
                Console.WriteLine("Dashboard đã đang chạy tại " + url + ". Đang mở trình duyệt...");
                Process.Start(new ProcessStartInfo(url) { UseShellExecute = true });
                return 0;
            }

            Console.WriteLine("============================================================");
            Console.WriteLine("  GHCNh Đông Nam Á — Weather Analytics & Forecasting Tool");
            Console.WriteLine("  Thư mục: " + baseDir);
            Console.WriteLine("  Nhấn Ctrl+C hoặc đóng cửa sổ này để dừng Dashboard.");
            Console.WriteLine("============================================================");

            int exitCode = RunPythonProcess(pythonExe, baseDir, "launch_dashboard.py");
            if (exitCode != 0)
            {
                Console.Error.WriteLine("Ứng dụng kết thúc với mã lỗi: " + exitCode);
                PauseIfInteractive();
            }
            return exitCode;
        }

        private static string ResolveProjectRoot(string startDir)
        {
            DirectoryInfo dir = new DirectoryInfo(startDir.TrimEnd('\\', '/'));
            for (int i = 0; i < 3 && dir != null; i++)
            {
                if (File.Exists(Path.Combine(dir.FullName, "app.py")) &&
                    File.Exists(Path.Combine(dir.FullName, "launch_dashboard.py")))
                {
                    return dir.FullName;
                }
                dir = dir.Parent;
            }
            return null;
        }

        private static string ResolvePythonExecutable(string baseDir)
        {
            string venvPython = Path.Combine(baseDir, ".venv", "Scripts", "python.exe");
            if (File.Exists(venvPython))
            {
                return venvPython;
            }
            string pathEnv = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
            foreach (string entry in pathEnv.Split(';'))
            {
                if (string.IsNullOrWhiteSpace(entry)) continue;
                string candidate = Path.Combine(entry.Trim(), "python.exe");
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }
            return null;
        }

        private static bool IsLocalPortOpen(int port)
        {
            try
            {
                using (TcpClient client = new TcpClient())
                {
                    IAsyncResult res = client.BeginConnect("127.0.0.1", port, null, null);
                    bool ok = res.AsyncWaitHandle.WaitOne(TimeSpan.FromMilliseconds(350));
                    if (!ok) return false;
                    client.EndConnect(res);
                    return true;
                }
            }
            catch
            {
                return false;
            }
        }

        private static int RunPythonProcess(string pythonExe, string workingDir, string arguments)
        {
            ProcessStartInfo psi = new ProcessStartInfo
            {
                FileName = pythonExe,
                Arguments = arguments,
                WorkingDirectory = workingDir,
                UseShellExecute = false,
            };
            using (Process proc = Process.Start(psi))
            {
                if (proc == null) return 1;
                Console.CancelKeyPress += (sender, e) =>
                {
                    e.Cancel = true;
                    TryKill(proc);
                };
                AppDomain.CurrentDomain.ProcessExit += (sender, e) => TryKill(proc);
                proc.WaitForExit();
                return proc.ExitCode;
            }
        }

        private static void TryKill(Process proc)
        {
            try
            {
                if (!proc.HasExited)
                {
                    proc.Kill();
                }
            }
            catch
            {
                // Process already exited
            }
        }

        private static void PauseIfInteractive()
        {
            try
            {
                if (!Console.IsInputRedirected)
                {
                    Console.WriteLine("Nhấn phím bất kỳ để đóng...");
                    Console.ReadKey(true);
                }
            }
            catch
            {
                // Ignore if console handle is unavailable
            }
        }
    }
}
