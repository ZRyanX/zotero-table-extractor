import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(TESTS_DIR, ".."))
SCRIPTS_DIR = os.path.join(ROOT_DIR, "scripts")
for _p in (ROOT_DIR, SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import setup_env  # noqa: E402
import browserskill_setup as bsk  # noqa: E402
from online import cdp_detector  # noqa: E402


def _make_tar_gz_bytes(member_name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        info = tarfile.TarInfo(name=member_name)
        info.size = len(data)
        info.mode = 0o755
        tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _make_zip_bytes(member_name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w") as zf:
        zf.writestr(member_name, data)
    return buf.getvalue()


class TestBrowserSkillPlatformAndDiscovery(unittest.TestCase):
    def test_detect_bsk_platform_windows_and_macos(self):
        mac_arm = bsk.detect_bsk_platform(system="Darwin", machine="arm64")
        self.assertEqual(mac_arm["platform_key"], "darwin-arm64")
        self.assertEqual(mac_arm["triple"], "aarch64-apple-darwin")
        self.assertEqual(mac_arm["archive_ext"], "tar.gz")
        self.assertEqual(mac_arm["binary_name"], "bsk")

        mac_x64 = bsk.detect_bsk_platform(system="Darwin", machine="x86_64")
        self.assertEqual(mac_x64["platform_key"], "darwin-x64")
        self.assertEqual(mac_x64["triple"], "x86_64-apple-darwin")

        win_x64 = bsk.detect_bsk_platform(system="Windows", machine="AMD64", env={})
        self.assertEqual(win_x64["platform_key"], "windows-x64")
        self.assertEqual(win_x64["triple"], "x86_64-pc-windows-msvc")
        self.assertEqual(win_x64["archive_ext"], "zip")
        self.assertEqual(win_x64["binary_name"], "bsk.exe")

        win_wow64 = bsk.detect_bsk_platform(
            system="Windows",
            env={"PROCESSOR_ARCHITECTURE": "x86", "PROCESSOR_ARCHITEW6432": "AMD64"},
        )
        self.assertEqual(win_wow64["platform_key"], "windows-x64")

        win_arm64 = bsk.detect_bsk_platform(
            system="Windows", env={"PROCESSOR_ARCHITECTURE": "ARM64"}
        )
        self.assertEqual(win_arm64["platform_key"], "windows-arm64")
        self.assertEqual(win_arm64["triple"], "aarch64-pc-windows-msvc")

        with self.assertRaises(bsk.BrowserSkillError):
            bsk.detect_bsk_platform(system="FreeBSD", machine="amd64")

    def test_find_bsk_executable_priority_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            bin_path = os.path.join(td, "bsk")
            Path(bin_path).write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            os.chmod(bin_path, 0o755)

            self.assertEqual(bsk.find_bsk_executable(install_dir=td), os.path.abspath(bin_path))
            with patch.dict(os.environ, {"BSK_BIN": bin_path, "BSK_PATH": ""}):
                self.assertEqual(bsk.find_bsk_executable(), os.path.abspath(bin_path))
            with patch.dict(os.environ, {"BSK_BIN": "", "BSK_PATH": "", "BSK_INSTALL_DIR": td}):
                self.assertEqual(bsk.find_bsk_executable(), os.path.abspath(bin_path))

        with patch.dict(
            os.environ,
            {"BSK_BIN": "", "BSK_PATH": "", "BSK_INSTALL_DIR": "", "BSK_HOME": ""},
        ):
            with patch("shutil.which", return_value=None), patch("os.path.isfile", return_value=False):
                self.assertIsNone(bsk.find_bsk_executable())


class TestBrowserSkillStatusAndInstall(unittest.TestCase):
    def test_check_status_parses_v060_payload_and_uses_no_auto_start(self):
        v_proc = MagicMock(returncode=0, stdout="bsk 0.6.0\n", stderr="")
        s_proc_connected = MagicMock(
            returncode=0,
            stdout=json.dumps({
                "daemon_version": "0.6.0",
                "protocol_version": "2.0",
                "pid": 1234,
                "browsers": [{"id": "chrome-1", "name": "Google Chrome"}],
            }),
            stderr="",
        )
        with patch.object(bsk, "find_bsk_executable", return_value="/tmp/bsk"), \
             patch("subprocess.run", side_effect=[v_proc, s_proc_connected]) as mock_run:
            st = bsk.check_browserskill_status(auto_start=False)
            self.assertTrue(st["available"])
            self.assertTrue(st["daemon_running"])
            self.assertTrue(st["browser_connected"])
            self.assertTrue(st["ready"])
            status_call_env = mock_run.call_args_list[1].kwargs.get("env") or {}
            self.assertEqual(status_call_env.get("BSK_AUTO_START"), "0")

        s_proc_stopped = MagicMock(
            returncode=2,
            stdout=json.dumps({"exit_code": 2, "message": "BSK_AUTO_START=0"}),
            stderr="",
        )
        with patch.object(bsk, "find_bsk_executable", return_value="/tmp/bsk"), \
             patch("subprocess.run", side_effect=[v_proc, s_proc_stopped]):
            st2 = bsk.check_browserskill_status(auto_start=False)
            self.assertTrue(st2["available"])
            self.assertFalse(st2["daemon_running"])
            self.assertFalse(st2["browser_connected"])
            self.assertFalse(st2["ready"])

    def test_install_skips_when_already_installed(self):
        status = {
            "available": True,
            "ready": True,
            "bsk_path": "/usr/local/bin/bsk",
            "version": "bsk 0.6.0",
            "daemon_running": True,
            "browser_connected": True,
            "browsers": [{"id": "c1"}],
            "message": "BrowserSkill is ready.",
        }
        with patch.object(bsk, "find_bsk_executable", return_value="/usr/local/bin/bsk"), \
             patch.object(bsk, "_probe_bsk_version", return_value="bsk 0.6.0"), \
             patch.object(bsk, "_run_official_bsk_installer") as mock_official, \
             patch.object(bsk, "_run_bsk_doctor", return_value=(True, "ok")), \
             patch.object(bsk, "check_browserskill_status", return_value=status):
            res = bsk.install_browserskill()
        mock_official.assert_not_called()
        self.assertTrue(res["installed"])
        self.assertTrue(res["already_installed"])
        self.assertFalse(res["installed_now"])
        self.assertEqual(res["method"], "existing")

    def test_install_fallback_extracts_macos_targz_and_windows_zip(self):
        fake_unix_bin = b"#!/bin/sh\necho bsk 0.6.0\n"
        targz_bytes = _make_tar_gz_bytes("bsk", fake_unix_bin)
        targz_sha = hashlib.sha256(targz_bytes).hexdigest()
        manifest_unix = json.dumps({
            "version": "0.6.0",
            "assets": {
                "darwin-arm64": {
                    "url": "https://example.invalid/bsk-v0.6.0-aarch64-apple-darwin.tar.gz",
                    "sha256": targz_sha,
                }
            },
        }).encode("utf-8")

        with tempfile.TemporaryDirectory() as td:
            platform_info = bsk.detect_bsk_platform(system="Darwin", machine="arm64")
            with patch.object(bsk, "_bsk_http_get_bytes", side_effect=[manifest_unix, targz_bytes]):
                installed_path = bsk._install_bsk_via_release_archive(platform_info, td)
            self.assertTrue(os.path.isfile(installed_path))
            self.assertEqual(Path(installed_path).read_bytes(), fake_unix_bin)

        fake_win_bin = b"MZ-fake-bsk-exe"
        zip_bytes = _make_zip_bytes("bsk.exe", fake_win_bin)
        zip_sha = hashlib.sha256(zip_bytes).hexdigest()
        manifest_win = json.dumps({
            "version": "0.6.0",
            "assets": {
                "windows-x64": {
                    "url": "https://example.invalid/bsk-v0.6.0-x86_64-pc-windows-msvc.zip",
                    "sha256": zip_sha,
                }
            },
        }).encode("utf-8")

        with tempfile.TemporaryDirectory() as td:
            existing_exe = os.path.join(td, "bsk.exe")
            Path(existing_exe).write_bytes(b"old-exe")
            platform_win = bsk.detect_bsk_platform(system="Windows", machine="AMD64", env={})
            stop_ok = MagicMock(returncode=0, stdout="", stderr="")
            with patch.object(bsk, "_bsk_http_get_bytes", side_effect=[manifest_win, zip_bytes]), \
                 patch("subprocess.run", return_value=stop_ok) as mock_stop:
                installed_win = bsk._install_bsk_via_release_archive(platform_win, td)
            mock_stop.assert_called_once()
            self.assertEqual(mock_stop.call_args[0][0][1:], ["daemon", "stop"])
            self.assertEqual(Path(installed_win).read_bytes(), fake_win_bin)

        # Bad checksum must fail closed
        bad_manifest = json.dumps({
            "version": "0.6.0",
            "assets": {"darwin-arm64": {"sha256": "0" * 64}},
        }).encode("utf-8")
        with tempfile.TemporaryDirectory() as td:
            with patch.object(bsk, "_bsk_http_get_bytes", side_effect=[bad_manifest, targz_bytes]):
                with self.assertRaises(bsk.BrowserSkillError):
                    bsk._install_bsk_via_release_archive(
                        bsk.detect_bsk_platform(system="Darwin", machine="arm64"), td
                    )

    def test_official_windows_installer_uses_powershell(self):
        win_info = bsk.detect_bsk_platform(system="Windows", machine="AMD64", env={})
        ok_proc = MagicMock(returncode=0, stdout="installed bsk.exe")
        with patch("shutil.which", side_effect=lambda name: r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe" if "powershell" in name else None), \
             patch.object(bsk, "_bsk_http_get_bytes", return_value=b"Write-Host ok"), \
             patch("subprocess.run", return_value=ok_proc) as mock_run:
            ok, out = bsk._run_official_bsk_installer(win_info, r"C:\Users\Test\.local\bin")
        self.assertTrue(ok)
        self.assertIn("installed", out)
        cmd = mock_run.call_args[0][0]
        self.assertIn("powershell", cmd[0].lower())
        self.assertIn("-File", cmd)


class TestSetupEnvAndCLIIntegration(unittest.TestCase):
    def test_setup_env_check_includes_browserskill_and_step1_runs_first(self):
        report = setup_env.check_readiness()
        self.assertIn("browserskill", report)

        order = []
        with patch.object(setup_env, "install_browserskill_dep", side_effect=lambda **kw: order.append("bsk") or {"installed": True, "platform": {"platform_key": "darwin-arm64"}, "method": "dry_run", "bsk_path": "/tmp/bsk", "version": "bsk 0.6.0", "daemon_running": False, "browser_connected": False, "message": "dry-run"}), \
             patch.object(setup_env, "install_python_deps", side_effect=lambda **kw: order.append("pip") or {"installed": [], "failed": []}), \
             patch.object(setup_env, "install_playwright_chromium", return_value=True), \
             patch.object(setup_env, "install_patchright_chromium", return_value=True), \
             patch.object(setup_env, "install_onnx_models", return_value=True), \
             patch.object(sys, "argv", ["setup_env.py", "--dry-run"]):
            rc = setup_env.main()
        self.assertEqual(rc, 0)
        self.assertEqual(order, ["bsk", "pip"])

        with patch.object(setup_env, "install_browserskill_dep", return_value={"installed": True, "platform": {"platform_key": "darwin-arm64"}, "method": "dry_run", "bsk_path": "/tmp/bsk", "version": "bsk 0.6.0", "daemon_running": False, "browser_connected": False, "ready": False, "message": "dry-run"}) as mock_bsk_only, \
             patch.object(setup_env, "install_python_deps") as mock_pip, \
             patch.object(sys, "argv", ["setup_env.py", "--browserskill-only", "--dry-run", "--json"]):
            rc2 = setup_env.main()
        self.assertEqual(rc2, 0)
        mock_bsk_only.assert_called_once()
        mock_pip.assert_not_called()

    def test_cdp_detector_browserskill_uses_session_start_stop_and_respects_disable(self):
        with patch.dict(os.environ, {"ZTE_DISABLE_BROWSERSKILL": "1"}):
            self.assertEqual(
                cdp_detector.try_fetch_html_via_browserskill("https://example.com"),
                ("", None, "https://example.com"),
            )

        def fake_cli(cmd, **_kwargs):
            sub = cmd[1:3]
            if cmd[1] == "status":
                return subprocess.CompletedProcess(
                    cmd, 0, json.dumps({"daemon_version": "0.6.0", "browsers": [{"id": "c1"}]}), ""
                )
            if sub == ["session", "start"]:
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"session_id": "s_42"}), "")
            if cmd[1] == "navigate":
                return subprocess.CompletedProcess(cmd, 0, "ok", "")
            if cmd[1] == "get-html":
                out_path = cmd[cmd.index("--out") + 1]
                Path(out_path).write_text("<html><body><table><tr><th>A</th></tr><tr><td>1</td></tr></table></body></html>", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0, json.dumps({"url": "https://example.com/final"}), "")
            if sub == ["session", "stop"]:
                return subprocess.CompletedProcess(cmd, 0, "stopped", "")
            return subprocess.CompletedProcess(cmd, 1, "", "unexpected")

        with patch.dict(os.environ, {"ZTE_DISABLE_BROWSERSKILL": ""}), \
             patch.object(cdp_detector, "find_bsk_executable", return_value="/tmp/bsk"), \
             patch("subprocess.run", side_effect=fake_cli) as mock_run:
            html, status, final_url = cdp_detector.try_fetch_html_via_browserskill("https://example.com")
        self.assertIsNone(status)
        self.assertIn("<table>", html)
        self.assertEqual(final_url, "https://example.com/final")
        commands = [c[0][0][1:3] for c in mock_run.call_args_list]
        self.assertIn(["session", "start"], commands)
        self.assertIn(["session", "stop"], commands)

    def test_extract_cli_install_bsk_and_no_bsk_conflict(self):
        import extract_zotero_table as ezt
        import batch_run

        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "paper.pdf"
            pdf.write_bytes(b"%PDF-1.4\n")
            with patch.object(sys, "argv", ["extract_zotero_table.py", "--pdf", str(pdf), "--output", td, "--no-bsk", "--install-bsk"]):
                with self.assertRaises(SystemExit):
                    ezt.main()

            with patch.object(bsk, "install_browserskill", return_value={"message": "ok"}) as mock_inst, \
                 patch.object(ezt, "process_single_pdf", return_value=True), \
                 patch.object(sys, "argv", ["extract_zotero_table.py", "--pdf", str(pdf), "--output", td, "--install-bsk"]):
                rc = ezt.main()
            self.assertEqual(rc, 0)
            mock_inst.assert_called_once_with(run_doctor=False)

        with patch("subprocess.run", return_value=MagicMock(returncode=0, stderr="")) as mock_sub:
            _, ok, _, _ = batch_run.run_task(1, 1, "paper", "/tmp/p.pdf", online=True, no_bsk=True)
        self.assertTrue(ok)
        self.assertIn("--no-bsk", mock_sub.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
