#!/usr/bin/env python3
"""
scripts/browserskill_setup.py — Cross-platform Tencent BrowserSkill (`bsk`)
installer, readiness checker, and status CLI for Zotero Table Extractor.

Supports Windows (x64 / ARM64), macOS (Apple Silicon / Intel), and Linux
using only Python standard library modules so it can run as Step 1 before
installing any third-party Python packages.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Tuple


BSK_REPO_DEFAULT = "Tencent/BrowserSkill"
BSK_CHROME_EXTENSION_URL = (
    "https://chromewebstore.google.com/detail/hhcmgoofomhgciiibhipgmgkgnoenaoi"
)
BSK_EDGE_EXTENSION_URL = (
    "https://microsoftedge.microsoft.com/addons/detail/browserskill/emacgiaaaiojkkpkddmmdfhmokgmnikg"
)


class BrowserSkillError(Exception):
    """Base error raised during BrowserSkill installation or status probing."""


def _is_windows_platform() -> bool:
    return sys.platform.startswith("win") or platform.system() == "Windows"


def _candidate_binary_names() -> Tuple[str, ...]:
    return ("bsk.exe", "bsk") if _is_windows_platform() else ("bsk", "bsk.exe")


def _is_executable_file(path: str) -> bool:
    return bool(path and os.path.isfile(path) and os.access(path, os.X_OK))


def find_bsk_executable(install_dir: Optional[str] = None) -> Optional[str]:
    """
    Locate the BrowserSkill (`bsk`) CLI binary across Windows, macOS, and Linux.

    Search order:
      0. Explicit *install_dir* argument
      1. BSK_BIN / BSK_PATH environment variables
      2. BSK_INSTALL_DIR environment variable
      3. BSK_HOME/bin directory
      4. System PATH via shutil.which
      5. Common per-OS install directories (~/.local/bin, ~/.bsk/bin, ~/.browserskill/bin, etc.)
    """
    names = _candidate_binary_names()

    if install_dir:
        resolved_dir = os.path.abspath(os.path.expanduser(install_dir))
        for fname in names:
            cand = os.path.join(resolved_dir, fname)
            if _is_executable_file(cand):
                return os.path.abspath(cand)

    for env_key in ("BSK_BIN", "BSK_PATH"):
        env_val = (os.environ.get(env_key) or "").strip()
        if _is_executable_file(env_val):
            return os.path.abspath(env_val)

    bsk_install = (os.environ.get("BSK_INSTALL_DIR") or "").strip()
    if bsk_install:
        for fname in names:
            cand = os.path.join(os.path.expanduser(bsk_install), fname)
            if _is_executable_file(cand):
                return os.path.abspath(cand)

    bsk_home = (os.environ.get("BSK_HOME") or "").strip()
    if bsk_home:
        for fname in names:
            cand = os.path.join(os.path.expanduser(bsk_home), "bin", fname)
            if _is_executable_file(cand):
                return os.path.abspath(cand)

    for cmd_name in names:
        which_bin = shutil.which(cmd_name)
        if which_bin and _is_executable_file(which_bin):
            return os.path.abspath(which_bin)

    home = os.path.expanduser("~")
    candidate_dirs = [
        os.path.join(home, ".local", "bin"),
        os.path.join(home, ".bsk", "bin"),
        os.path.join(home, ".browserskill", "bin"),
        os.path.join(home, ".cargo", "bin"),
        os.path.join(home, "bin"),
    ]
    if _is_windows_platform():
        user_prof = os.environ.get("USERPROFILE", home)
        local_app = os.environ.get("LOCALAPPDATA", os.path.join(user_prof, "AppData", "Local"))
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        candidate_dirs.extend([
            os.path.join(user_prof, ".local", "bin"),
            os.path.join(user_prof, ".bsk", "bin"),
            os.path.join(user_prof, ".browserskill", "bin"),
            os.path.join(local_app, "BrowserSkill"),
            os.path.join(local_app, "bsk"),
            os.path.join(prog_files, "BrowserSkill"),
        ])
    else:
        candidate_dirs.extend(["/opt/homebrew/bin", "/usr/local/bin"])

    for directory in candidate_dirs:
        if not directory:
            continue
        for fname in names:
            cand = os.path.join(directory, fname)
            if _is_executable_file(cand):
                return os.path.abspath(cand)

    return None


def detect_bsk_platform(
    system: Optional[str] = None,
    machine: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    """Return normalized OS, architecture, and BrowserSkill release triple metadata."""
    env_map = os.environ if env is None else env
    raw_sys = system if system is not None else (platform.system() or sys.platform)
    sys_norm = str(raw_sys).strip().lower()

    if sys_norm == "darwin":
        os_id = "darwin"
    elif sys_norm.startswith("linux"):
        os_id = "linux"
    elif sys_norm in ("windows", "win32") or sys_norm.startswith("win"):
        os_id = "windows"
    else:
        raise BrowserSkillError(
            f"Unsupported OS for BrowserSkill installation: {raw_sys} (macOS, Windows, and Linux supported)"
        )

    if machine is not None:
        raw_arch = machine
    elif os_id == "windows":
        # Prefer WOW64 native architecture env vars on Windows (mirrors install.ps1).
        raw_arch = (
            env_map.get("PROCESSOR_ARCHITEW6432")
            or env_map.get("PROCESSOR_ARCHITECTURE")
            or platform.machine()
        )
    else:
        raw_arch = platform.machine()

    arch_norm = str(raw_arch or "").strip().lower()
    if arch_norm in ("arm64", "aarch64"):
        arch_id = "arm64"
    elif arch_norm in ("x86_64", "amd64", "x64"):
        arch_id = "x64"
    else:
        raise BrowserSkillError(
            f"Unsupported CPU architecture for BrowserSkill on {os_id}: {raw_arch}"
        )

    triple_map = {
        ("darwin", "arm64"): ("aarch64-apple-darwin", "tar.gz", "bsk"),
        ("darwin", "x64"): ("x86_64-apple-darwin", "tar.gz", "bsk"),
        ("linux", "arm64"): ("aarch64-unknown-linux-musl", "tar.gz", "bsk"),
        ("linux", "x64"): ("x86_64-unknown-linux-musl", "tar.gz", "bsk"),
        ("windows", "x64"): ("x86_64-pc-windows-msvc", "zip", "bsk.exe"),
        ("windows", "arm64"): ("aarch64-pc-windows-msvc", "zip", "bsk.exe"),
    }
    triple, archive_ext, binary_name = triple_map[(os_id, arch_id)]
    return {
        "os": os_id,
        "arch": arch_id,
        "platform_key": f"{os_id}-{arch_id}",
        "triple": triple,
        "archive_ext": archive_ext,
        "binary_name": binary_name,
    }


def resolve_bsk_install_dir(
    install_dir: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve the user-local installation directory for the `bsk` CLI binary."""
    env_map = os.environ if env is None else env
    raw = (install_dir or "").strip() or (env_map.get("BSK_INSTALL_DIR") or "").strip()
    if not raw:
        home = (
            env_map.get("USERPROFILE")
            if _is_windows_platform() and env_map.get("USERPROFILE")
            else os.path.expanduser("~")
        )
        raw = os.path.join(home, ".local", "bin")
    return os.path.abspath(os.path.expanduser(raw))


def _prepend_dir_to_process_path(directory: str) -> None:
    """Ensure *directory* is on the current process PATH so subsequent `bsk` calls resolve."""
    if not directory:
        return
    current = os.environ.get("PATH", "")
    parts = [p for p in current.split(os.pathsep) if p]
    norm_target = os.path.normcase(os.path.abspath(directory))
    if any(os.path.normcase(os.path.abspath(p)) == norm_target for p in parts):
        return
    os.environ["PATH"] = directory + (os.pathsep + current if current else "")


def _bsk_http_get_bytes(url: str, timeout: float = 30.0) -> bytes:
    """Download *url* via urllib with an explicit timeout and User-Agent."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "zotero-table-extractor-bsk-setup/1.0"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _probe_bsk_version(bsk_bin: str, timeout: float = 4.0) -> Optional[str]:
    """Run ``bsk --version`` and return its version string on success, else None."""
    try:
        res = subprocess.run(
            [bsk_bin, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        if res.returncode == 0:
            return (res.stdout or res.stderr).strip() or "unknown"
    except Exception:
        pass
    return None


def _run_official_bsk_installer(
    platform_info: Dict[str, str],
    install_dir: str,
    *,
    repo: str = BSK_REPO_DEFAULT,
    version: Optional[str] = None,
    timeout: float = 120.0,
) -> Tuple[bool, str]:
    """Run Tencent/BrowserSkill's official install.sh (macOS/Linux) or install.ps1 (Windows)."""
    proc_env = os.environ.copy()
    proc_env["BSK_REPO"] = repo
    proc_env["BSK_INSTALL_DIR"] = install_dir
    if version:
        proc_env["BSK_VERSION"] = version.lstrip("v")

    os_id = platform_info["os"]
    with tempfile.TemporaryDirectory(prefix="bsk-installer-") as tmp_dir:
        if os_id in ("darwin", "linux"):
            sh_bin = shutil.which("sh") or "/bin/sh"
            if not os.path.exists(sh_bin) and not shutil.which("sh"):
                return False, "POSIX shell 'sh' not found"
            script_url = f"https://raw.githubusercontent.com/{repo}/main/install.sh"
            script_path = os.path.join(tmp_dir, "install.sh")
            try:
                script_bytes = _bsk_http_get_bytes(script_url, timeout=min(timeout, 30.0))
                with open(script_path, "wb") as f:
                    f.write(script_bytes)
            except Exception as exc:
                return False, f"Failed to download install.sh: {exc}"
            try:
                res = subprocess.run(
                    [sh_bin, script_path],
                    env=proc_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout,
                )
            except Exception as exc:
                return False, f"Failed executing install.sh: {exc}"
            output = (res.stdout or "").strip()
            if res.returncode != 0:
                return False, f"install.sh exited with {res.returncode}: {output}"
            return True, output

        ps_bin = (
            shutil.which("pwsh")
            or shutil.which("powershell")
            or shutil.which("powershell.exe")
        )
        if not ps_bin:
            sys_root = proc_env.get("SystemRoot", r"C:\Windows")
            candidate_ps = os.path.join(
                sys_root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe"
            )
            if os.path.isfile(candidate_ps):
                ps_bin = candidate_ps
        if not ps_bin:
            return False, "PowerShell executable not found on Windows"

        script_url = f"https://raw.githubusercontent.com/{repo}/main/install.ps1"
        script_path = os.path.join(tmp_dir, "install.ps1")
        try:
            script_bytes = _bsk_http_get_bytes(script_url, timeout=min(timeout, 30.0))
            with open(script_path, "wb") as f:
                f.write(script_bytes)
            cmd = [ps_bin, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script_path]
        except Exception:
            # Fallback to PowerShell TLS 1.2 web fetch in case Python SSL store lacks root certs.
            ps_inline = (
                "[Net.ServicePointManager]::SecurityProtocol = "
                "[Net.SecurityProtocolType]::Tls12 -bor [Net.ServicePointManager]::SecurityProtocol; "
                f"irm '{script_url}' | iex"
            )
            cmd = [ps_bin, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_inline]

        try:
            res = subprocess.run(
                cmd,
                env=proc_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except Exception as exc:
            return False, f"Failed executing install.ps1: {exc}"
        output = (res.stdout or "").strip()
        if res.returncode != 0:
            return False, f"install.ps1 exited with {res.returncode}: {output}"
        return True, output


def _extract_binary_from_archive(
    archive_path: str, archive_ext: str, binary_name: str
) -> Optional[bytes]:
    """Extract *binary_name* bytes safely from a downloaded tar.gz or zip archive."""
    if archive_ext == "tar.gz":
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if member.isfile() and os.path.basename(member.name) == binary_name:
                    f_obj = tf.extractfile(member)
                    if f_obj is not None:
                        return f_obj.read()
        return None

    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if not info.is_dir() and os.path.basename(info.filename) == binary_name:
                return zf.read(info.filename)
    return None


def _install_bsk_via_release_archive(
    platform_info: Dict[str, str],
    install_dir: str,
    *,
    repo: str = BSK_REPO_DEFAULT,
    version: Optional[str] = None,
    timeout: float = 120.0,
) -> str:
    """Cross-platform pure-Python fallback downloading and SHA-256 verifying Release assets."""
    github_base = f"https://github.com/{repo}"
    clean_version = version.lstrip("v") if version else None

    manifest: Optional[Dict[str, Any]] = None
    if clean_version:
        tag = f"cli-v{clean_version}"
        manifest_url = f"{github_base}/releases/download/{tag}/version.json"
        try:
            manifest = json.loads(
                _bsk_http_get_bytes(manifest_url, timeout=min(timeout, 25.0)).decode("utf-8")
            )
        except Exception:
            manifest = None
    else:
        manifest_url = f"{github_base}/releases/latest/download/version.json"
        try:
            manifest = json.loads(
                _bsk_http_get_bytes(manifest_url, timeout=min(timeout, 25.0)).decode("utf-8")
            )
        except Exception as exc:
            raise BrowserSkillError(
                f"Could not fetch BrowserSkill version.json from {manifest_url}: {exc}"
            ) from exc
        clean_version = str((manifest or {}).get("version") or "").strip().lstrip("v")
        if not clean_version:
            raise BrowserSkillError("Could not parse BrowserSkill version from version.json")
        tag = f"cli-v{clean_version}"

    platform_key = platform_info["platform_key"]
    assets = manifest.get("assets") if isinstance(manifest, dict) else None
    asset = assets.get(platform_key) if isinstance(assets, dict) else None
    if platform_info["os"] == "windows" and platform_info["arch"] == "arm64" and not asset:
        raise BrowserSkillError(
            f"version.json does not list a Windows ARM64 package for bsk {clean_version}"
        )

    expected_sha = (
        str(asset.get("sha256") or "").strip().lower() if isinstance(asset, dict) else ""
    )
    archive_name = f"bsk-v{clean_version}-{platform_info['triple']}.{platform_info['archive_ext']}"
    download_url = (
        str(asset.get("url")).strip()
        if isinstance(asset, dict) and asset.get("url")
        else f"{github_base}/releases/download/{tag}/{archive_name}"
    )

    with tempfile.TemporaryDirectory(prefix="bsk-py-install-") as tmp_dir:
        archive_path = os.path.join(tmp_dir, archive_name)
        try:
            archive_bytes = _bsk_http_get_bytes(download_url, timeout=timeout)
        except Exception as exc:
            raise BrowserSkillError(f"Failed downloading {download_url}: {exc}") from exc

        if expected_sha:
            actual_sha = hashlib.sha256(archive_bytes).hexdigest().lower()
            if actual_sha != expected_sha:
                raise BrowserSkillError(
                    f"Checksum mismatch for {archive_name}: expected {expected_sha}, got {actual_sha}"
                )

        with open(archive_path, "wb") as f:
            f.write(archive_bytes)

        binary_name = platform_info["binary_name"]
        extracted_bytes = _extract_binary_from_archive(
            archive_path, platform_info["archive_ext"], binary_name
        )
        if not extracted_bytes:
            raise BrowserSkillError(
                f"{binary_name} not found inside downloaded archive {archive_name}"
            )

        os.makedirs(install_dir, exist_ok=True)
        target_path = os.path.join(install_dir, binary_name)
        staged_path = os.path.join(install_dir, f".{binary_name}.install-{uuid.uuid4().hex}")
        try:
            with open(staged_path, "wb") as f:
                f.write(extracted_bytes)
            if platform_info["os"] != "windows":
                os.chmod(staged_path, 0o755)
            elif os.path.exists(target_path):
                # Mirror install.ps1: stop running daemon before replacing bsk.exe on Windows.
                stop_res = subprocess.run(
                    [staged_path, "daemon", "stop"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15.0,
                )
                if stop_res.returncode != 0:
                    raise BrowserSkillError(
                        "Could not stop running bsk daemon on Windows before replacing bsk.exe; "
                        "stop any active bsk daemon and retry."
                    )
            os.replace(staged_path, target_path)
            if platform_info["os"] != "windows":
                os.chmod(target_path, 0o755)
            return target_path
        except Exception:
            if os.path.exists(staged_path):
                try:
                    os.remove(staged_path)
                except OSError:
                    pass
            raise


def _parse_json_safely(raw_text: str) -> Optional[Any]:
    """Safely parse JSON from stdout that may include log banners or JSON Lines."""
    if not raw_text or not raw_text.strip():
        return None
    text = raw_text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    first_brace, last_brace = text.find("{"), text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        try:
            return json.loads(text[first_brace : last_brace + 1])
        except Exception:
            pass

    first_bracket, last_bracket = text.find("["), text.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        try:
            return json.loads(text[first_bracket : last_bracket + 1])
        except Exception:
            pass

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    for line in reversed(lines[-50:]):
        if (line.startswith("{") and line.endswith("}")) or (
            line.startswith("[") and line.endswith("]")
        ):
            try:
                return json.loads(line)
            except Exception:
                continue
    return None


def parse_bsk_status_payload(parsed: Any, returncode: int = 0) -> Tuple[bool, bool, List[Any]]:
    """
    Normalize ``bsk status --json`` output across CLI versions into
    ``(daemon_running, browser_connected, browsers)``.
    """
    if not isinstance(parsed, dict) or returncode != 0:
        return False, False, []

    daemon_val = parsed.get("daemon", parsed.get("daemon_running"))
    if isinstance(daemon_val, dict):
        daemon_running = daemon_val.get("running") is True or daemon_val.get("ok") is True
    elif isinstance(daemon_val, bool):
        daemon_running = daemon_val
    else:
        daemon_running = (
            bool(parsed.get("daemon_version"))
            or parsed.get("ok") is True
            or parsed.get("ready") is True
            or parsed.get("status") in ("ok", "ready", "running")
        )

    raw_browsers = parsed.get("browsers", parsed.get("connected_browsers", []))
    browsers = raw_browsers if isinstance(raw_browsers, list) else []
    browser_connected = daemon_running and (
        any(not isinstance(b, dict) or b.get("connected", True) is not False for b in browsers)
        or parsed.get("browser_connected") is True
        or parsed.get("extension_connected") is True
        or parsed.get("ready") is True
    )
    return daemon_running, browser_connected, browsers


def check_browserskill_status(
    bsk_bin: Optional[str] = None,
    timeout: float = 6.0,
    auto_start: bool = False,
) -> Dict[str, Any]:
    """Query BrowserSkill CLI, daemon, and browser extension connection status."""
    exe = bsk_bin or find_bsk_executable()
    if not exe:
        return {
            "available": False,
            "ready": False,
            "bsk_path": None,
            "version": None,
            "daemon_running": False,
            "browser_connected": False,
            "browsers": [],
            "message": (
                "BrowserSkill (bsk) executable not found. "
                "Run 'python setup_env.py --browserskill-only' or 'python scripts/browserskill_setup.py install'."
            ),
            "raw": None,
        }

    version_str = _probe_bsk_version(exe, timeout=timeout)
    probe_env = os.environ.copy()
    if not auto_start:
        probe_env["BSK_AUTO_START"] = "0"
    try:
        s_res = subprocess.run(
            [exe, "status", "--json"],
            env=probe_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        parsed = _parse_json_safely(s_res.stdout or "")
        daemon_running, browser_connected, browsers = parse_bsk_status_payload(
            parsed, returncode=s_res.returncode
        )
        msg = (
            "BrowserSkill is ready."
            if (daemon_running and browser_connected)
            else (
                "Daemon is running, but no browser extension is connected yet."
                if daemon_running
                else "BrowserSkill daemon is stopped. Run 'bsk daemon start' to start it."
            )
        )
        return {
            "available": True,
            "bsk_path": exe,
            "version": version_str,
            "daemon_running": daemon_running,
            "browser_connected": browser_connected,
            "browsers": browsers,
            "ready": daemon_running and browser_connected,
            "message": msg,
            "protocol_version": parsed.get("protocol_version") if isinstance(parsed, dict) else None,
            "raw": parsed or (s_res.stdout or ""),
        }
    except Exception as exc:
        return {
            "available": True,
            "bsk_path": exe,
            "version": version_str,
            "daemon_running": False,
            "browser_connected": False,
            "browsers": [],
            "ready": False,
            "message": f"Failed to query BrowserSkill daemon status: {exc}",
            "raw": None,
        }


def _run_bsk_doctor(bsk_bin: str, timeout: float = 15.0) -> Tuple[Optional[bool], str]:
    """Run ``bsk doctor`` capturing combined output."""
    try:
        res = subprocess.run(
            [bsk_bin, "doctor"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return (res.returncode == 0), (res.stdout or "").strip()
    except Exception as exc:
        return None, str(exc)


def install_browserskill(
    *,
    install_dir: Optional[str] = None,
    version: Optional[str] = None,
    repo: str = BSK_REPO_DEFAULT,
    force: bool = False,
    check_only: bool = False,
    run_doctor: bool = True,
    dry_run: bool = False,
    timeout: float = 120.0,
) -> Dict[str, Any]:
    """
    Ensure the BrowserSkill (`bsk`) CLI dependency is installed for Windows, macOS, or Linux.

    - Idempotent: skips installation if `bsk` is already installed and responds to `--version`
      (unless *force* or *version* is specified).
    - On Windows: tries PowerShell `install.ps1` first, then falls back to SHA-256 verified `.zip`.
    - On macOS/Linux: tries `sh` + `install.sh` first, then falls back to SHA-256 verified `.tar.gz`.
    """
    if not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", repo or ""):
        raise BrowserSkillError(f"Invalid GitHub repository specification: {repo!r}")

    platform_info = detect_bsk_platform()
    target_install_dir = resolve_bsk_install_dir(install_dir)
    extension_urls = {
        "chrome": BSK_CHROME_EXTENSION_URL,
        "edge": BSK_EDGE_EXTENSION_URL,
    }

    existing_exe = find_bsk_executable(install_dir=install_dir)
    existing_ver = _probe_bsk_version(existing_exe) if existing_exe else None

    already_installed = False
    installed_now = False
    method: Optional[str] = None
    installer_notes: List[str] = []
    exe: Optional[str] = None
    version_str: Optional[str] = None

    if existing_exe and existing_ver and not force and not version:
        exe = existing_exe
        version_str = existing_ver
        already_installed = True
        method = "existing"
    elif dry_run:
        installer_script = "install.ps1" if platform_info["os"] == "windows" else "install.sh"
        return {
            "installed": bool(existing_exe and existing_ver),
            "already_installed": bool(existing_exe and existing_ver),
            "installed_now": False,
            "dry_run": True,
            "method": "dry_run",
            "platform": platform_info,
            "install_dir": target_install_dir,
            "bsk_path": existing_exe or os.path.join(target_install_dir, platform_info["binary_name"]),
            "version": existing_ver,
            "daemon_running": False,
            "browser_connected": False,
            "browsers": [],
            "ready": False,
            "doctor_ok": None,
            "doctor_output": None,
            "extension_urls": extension_urls,
            "notes": [
                f"DRY-RUN: would install bsk ({platform_info['platform_key']}) into "
                f"{target_install_dir} via https://raw.githubusercontent.com/{repo}/main/{installer_script}"
            ],
            "message": (
                f"DRY-RUN: would install BrowserSkill ({platform_info['platform_key']}) into {target_install_dir}."
            ),
        }
    elif check_only:
        return {
            "installed": False,
            "already_installed": False,
            "installed_now": False,
            "method": None,
            "platform": platform_info,
            "install_dir": target_install_dir,
            "bsk_path": existing_exe,
            "version": existing_ver,
            "daemon_running": False,
            "browser_connected": False,
            "browsers": [],
            "ready": False,
            "doctor_ok": None,
            "doctor_output": None,
            "extension_urls": extension_urls,
            "notes": [],
            "message": (
                "BrowserSkill (bsk) CLI is not installed yet. "
                "Run 'python setup_env.py --browserskill-only' or 'python scripts/browserskill_setup.py install'."
            ),
        }
    else:
        ok, installer_msg = _run_official_bsk_installer(
            platform_info,
            target_install_dir,
            repo=repo,
            version=version,
            timeout=timeout,
        )
        if ok:
            method = "official_installer"
            if installer_msg:
                installer_notes.append(installer_msg)
            exe = find_bsk_executable(install_dir=target_install_dir)
            version_str = _probe_bsk_version(exe) if exe else None

        if not ok or not exe or not version_str:
            if not ok and installer_msg:
                installer_notes.append(f"Official installer fallback: {installer_msg}")
            exe = _install_bsk_via_release_archive(
                platform_info,
                target_install_dir,
                repo=repo,
                version=version,
                timeout=timeout,
            )
            method = "python_release_fallback"
            version_str = _probe_bsk_version(exe)
            if not version_str:
                raise BrowserSkillError(f"Installed bsk binary at {exe} failed '--version' check")

        installed_now = True

    _prepend_dir_to_process_path(os.path.dirname(exe))
    doctor_ok, doctor_output = _run_bsk_doctor(exe) if run_doctor else (None, None)
    status_info = check_browserskill_status(bsk_bin=exe)

    ready = bool(status_info.get("ready"))
    if ready:
        msg = f"BrowserSkill CLI ({version_str}) and browser extension are ready."
    else:
        msg = (
            f"BrowserSkill CLI ({version_str}) is installed at {exe}, "
            f"but browser extension is not connected yet ({status_info.get('message')}). "
            f"Install/enable the extension in Chrome ({BSK_CHROME_EXTENSION_URL}) or Edge ({BSK_EDGE_EXTENSION_URL})."
        )

    return {
        "installed": True,
        "already_installed": already_installed,
        "installed_now": installed_now,
        "method": method,
        "platform": platform_info,
        "install_dir": target_install_dir,
        "bsk_path": exe,
        "version": version_str,
        "daemon_running": bool(status_info.get("daemon_running")),
        "browser_connected": bool(status_info.get("browser_connected")),
        "browsers": status_info.get("browsers", []),
        "ready": ready,
        "doctor_ok": doctor_ok,
        "doctor_output": doctor_output,
        "extension_urls": extension_urls,
        "notes": installer_notes,
        "message": msg,
    }


def _print_install_report(info: Dict[str, Any]) -> None:
    plat = info["platform"]
    print(f"BrowserSkill Setup ({plat['platform_key']}):")
    print(f"  CLI Installed:      {info['installed']} ({info['method'] or 'not installed'})")
    print(f"  Executable:         {info['bsk_path'] or 'Not found'}")
    print(f"  Version:            {info['version'] or 'N/A'}")
    print(f"  Daemon Running:     {info['daemon_running']}")
    print(f"  Browser Connected:  {info['browser_connected']}")
    if info.get("doctor_ok") is not None:
        print(f"  bsk doctor OK:      {info['doctor_ok']}")
    if info.get("doctor_output"):
        print("  bsk doctor output:")
        for line in str(info["doctor_output"]).splitlines():
            print(f"    {line}")
    print(f"  Status Message:     {info['message']}")
    if not info.get("browser_connected"):
        print("  Browser Extensions:")
        print(f"    Chrome / Chromium: {BSK_CHROME_EXTENSION_URL}")
        print(f"    Microsoft Edge:    {BSK_EDGE_EXTENSION_URL}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Cross-platform Tencent BrowserSkill (bsk) installer & readiness checker (Windows/macOS/Linux)"
    )
    subparsers = parser.add_subparsers(dest="subcommand", help="Subcommand to execute")

    install_p = subparsers.add_parser(
        "install",
        help="Ensure BrowserSkill (bsk) CLI is installed for the current computer",
    )
    install_p.add_argument("--json", action="store_true", help="Emit structured JSON output")
    install_p.add_argument("--force", action="store_true", help="Reinstall even if bsk is already present")
    install_p.add_argument("--check-only", action="store_true", help="Check installation without installing")
    install_p.add_argument("--dry-run", action="store_true", help="Simulate install without downloading")
    install_p.add_argument("--install-dir", default=None, help="Override target directory (default: ~/.local/bin)")
    install_p.add_argument("--version", default=None, help="Pin specific bsk CLI version (e.g. 0.6.0)")
    install_p.add_argument("--skip-doctor", action="store_true", help="Skip running 'bsk doctor'")
    install_p.add_argument(
        "--require-extension",
        action="store_true",
        help="Exit with non-zero status unless browser extension is connected",
    )
    install_p.add_argument("--timeout", type=float, default=120.0, help="Download/installer timeout in seconds")

    status_p = subparsers.add_parser("status", help="Check BrowserSkill CLI, daemon, and extension status")
    status_p.add_argument("--json", action="store_true", help="Emit structured JSON diagnostics")

    subparsers.add_parser("doctor", help="Run 'bsk doctor'")

    args = parser.parse_args()
    if not args.subcommand or args.subcommand == "status":
        info = check_browserskill_status()
        ready = bool(info["available"] and info["daemon_running"] and info["browser_connected"])
        if getattr(args, "json", False):
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 0 if ready else 1
        print("Checking Tencent BrowserSkill status...")
        print(f"  Installed:          {info['available']}")
        print(f"  Executable:         {info['bsk_path'] or 'Not found'}")
        print(f"  Version:            {info['version'] or 'N/A'}")
        print(f"  Daemon Running:     {info['daemon_running']}")
        print(f"  Browser Connected:  {info['browser_connected']}")
        if info["browsers"]:
            print(f"  Connected Browsers: {info['browsers']}")
        print(f"  Status Message:     {info['message']}")
        return 0 if ready else 1

    if args.subcommand == "doctor":
        exe = find_bsk_executable()
        if not exe:
            print("Error: BrowserSkill (bsk) CLI is not installed.", file=sys.stderr)
            return 1
        return subprocess.run([exe, "doctor"]).returncode

    if args.subcommand == "install":
        try:
            info = install_browserskill(
                install_dir=args.install_dir,
                version=args.version,
                force=args.force,
                check_only=args.check_only,
                run_doctor=not args.skip_doctor,
                dry_run=args.dry_run,
                timeout=args.timeout,
            )
        except Exception as exc:
            if args.json:
                print(
                    json.dumps(
                        {"installed": False, "ready": False, "error": str(exc)},
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(f"Error installing BrowserSkill (bsk): {exc}", file=sys.stderr)
            return 1

        ok_exit = bool(info["installed"]) and (not args.require_extension or bool(info["ready"]))
        if args.json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            _print_install_report(info)
        return 0 if ok_exit else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
