#!/usr/bin/env python3
"""
common.py — 共享工具函数（原 _common.py；is_metadata_table 已并入原 general_html_extractor 的扩展启发式）

本模块收敛了原本散落在多个脚本中的重复实现：
- 配置加载：load_config / get_config_path
- Cookie 工具：get_cnki_cookies_path / get_crawl4ai_cookies_path / load_cookies_from_file
- 文本与表格清洗（HTML 提取场景）：clean_text / escape_formula / clean_table_filename
- 表格过滤：is_supplementary / is_metadata_table

注意：extract_zotero_table.py 与 online/ 包中的 clean_text / escape_formula
是语义不同的特化版本（PDF 文本保留内部换行、数值型公式识别等），仍各自保留，
不在本模块中统一。
"""

import os
import re
import json
import tempfile
import threading
import contextlib
from typing import Optional, Tuple

try:
    from .models import ExtractedTable, TableCell
except ImportError:
    try:
        from models import ExtractedTable, TableCell
    except ImportError:
        ExtractedTable = None
        TableCell = None

try:
    from .teds import teds_similarity, dataframe_to_table_tree, parse_html_to_tree, TableNode
except ImportError:
    try:
        from teds import teds_similarity, dataframe_to_table_tree, parse_html_to_tree, TableNode
    except ImportError:
        teds_similarity = None
        dataframe_to_table_tree = None
        parse_html_to_tree = None
        TableNode = None



try:
    from .system_detector import (
        IS_MACOS, IS_WINDOWS, IS_LINUX, SYSTEM,
        get_paper_tables_dir, get_zotero_db_path, get_zotero_storage_dir,
        get_aihub_root, get_audit_db_path, get_targeted_audit_db_path,
        get_journal_downloader_script, get_agent_reasoning_dir,
        adapt_path, setup_environment
    )
except ImportError:
    try:
        from system_detector import (
            IS_MACOS, IS_WINDOWS, IS_LINUX, SYSTEM,
            get_paper_tables_dir, get_zotero_db_path, get_zotero_storage_dir,
            get_aihub_root, get_audit_db_path, get_targeted_audit_db_path,
            get_journal_downloader_script, get_agent_reasoning_dir,
            adapt_path, setup_environment
        )
    except ImportError:
        IS_MACOS = True
        IS_WINDOWS = False
        IS_LINUX = False
        SYSTEM = "Darwin"
        adapt_path = lambda p: p
        setup_environment = lambda: None


# ---------------------------------------------------------------------------
# 配置加载
# ---------------------------------------------------------------------------

def get_skill_root():
    """Returns the skill root folder (parent of the scripts directory)."""
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_config_path():
    """Returns the path to config.json in the skill root folder."""
    return os.path.join(get_skill_root(), 'config.json')


_COMPANION_KEY_MAP = {
    "ELSEVIER_API_KEY": "ELSEVIER_API_KEY",
    "elsevier_api_key": "ELSEVIER_API_KEY",
    "ELSEVIER_INSTTOKEN": "ELSEVIER_INSTTOKEN",
    "elsevier_insttoken": "ELSEVIER_INSTTOKEN",
    "SPRINGER_API_KEY": "SPRINGER_API_KEY",
    "springer_api_key": "SPRINGER_API_KEY",
    "IS_CAMPUS_NETWORK": "IS_CAMPUS_NETWORK",
    "is_campus_network": "IS_CAMPUS_NETWORK",
    "NETWORK_PROXY": "NETWORK_PROXY",
    "network_proxy": "NETWORK_PROXY",
    "PROXY_URL": "NETWORK_PROXY",
    "proxy_url": "NETWORK_PROXY",
    "EZPROXY_ENABLED": "EZPROXY_ENABLED",
    "ezproxy_enabled": "EZPROXY_ENABLED",
    "EZPROXY_LOGIN_URL": "EZPROXY_LOGIN_URL",
    "ezproxy_login_url": "EZPROXY_LOGIN_URL",
    "EZPROXY_URL": "EZPROXY_LOGIN_URL",
    "ezproxy_url": "EZPROXY_LOGIN_URL",
    "WEBVPN_ENABLED": "WEBVPN_ENABLED",
    "webvpn_enabled": "WEBVPN_ENABLED",
    "WEBVPN_BASE_URL": "WEBVPN_BASE_URL",
    "webvpn_base_url": "WEBVPN_BASE_URL",
    "WEBVPN_KEY": "WEBVPN_KEY",
    "webvpn_key": "WEBVPN_KEY",
    "WEBVPN_IV": "WEBVPN_IV",
    "webvpn_iv": "WEBVPN_IV",
    "CARSI_ENABLED": "CARSI_ENABLED",
    "carsi_enabled": "CARSI_ENABLED",
    "CARSI_IDP": "CARSI_IDP",
    "carsi_idp": "CARSI_IDP",
    "CARSI_IDP_NAME": "CARSI_IDP",
    "carsi_idp_name": "CARSI_IDP",
    "UNPAYWALL_EMAIL": "UNPAYWALL_EMAIL",
    "unpaywall_email": "UNPAYWALL_EMAIL",
    "CROSSREF_EMAIL": "CROSSREF_EMAIL",
    "crossref_email": "CROSSREF_EMAIL",
    "email": "UNPAYWALL_EMAIL",
    "OPENALEX_API_KEY": "OPENALEX_API_KEY",
    "openalex_api_key": "OPENALEX_API_KEY",
    "CORE_API_KEY": "CORE_API_KEY",
    "core_api_key": "CORE_API_KEY",
    "ZOTERO_API_KEY": "ZOTERO_API_KEY",
    "zotero_api_key": "ZOTERO_API_KEY",
    "ZOTERO_USER_ID": "ZOTERO_USER_ID",
    "zotero_library_id": "ZOTERO_USER_ID",
    "ZOTERO_LIBRARY_TYPE": "ZOTERO_LIBRARY_TYPE",
    "zotero_library_type": "ZOTERO_LIBRARY_TYPE",
}

_COMPANION_BOOL_KEYS = frozenset({
    "IS_CAMPUS_NETWORK",
    "EZPROXY_ENABLED",
    "WEBVPN_ENABLED",
    "CARSI_ENABLED",
})


def _parse_bool_flag(val):
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("1", "true", "yes", "y")


def _parse_dotenv_file(env_path):
    """Parse a .env file into a dict without mutating os.environ."""
    parsed = {}
    if not env_path or not os.path.isfile(env_path):
        return parsed
    try:
        with open(env_path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
                    val = val[1:-1]
                elif " #" in val:
                    val = val.split(" #", 1)[0].rstrip()
                if key:
                    parsed[key] = val
    except Exception:
        pass
    return parsed


def _discover_companion_downloader_roots():
    """Return candidate journal-supp-downloader root directories that exist locally."""
    roots = []
    seen = set()

    def _add(path):
        if path:
            norm = os.path.abspath(path)
            if os.path.isdir(norm) and norm not in seen:
                seen.add(norm)
                roots.append(norm)

    try:
        if callable(globals().get("get_journal_downloader_script")):
            script_path = get_journal_downloader_script()
            if script_path and os.path.isfile(script_path):
                _add(os.path.dirname(os.path.dirname(script_path)))
    except Exception:
        pass

    skill_parent = os.path.dirname(get_skill_root())
    _add(os.path.join(skill_parent, "journal-supp-downloader"))
    home = os.path.expanduser("~")
    _add(os.path.join(home, ".gemini", "antigravity-cli", "skills", "journal-supp-downloader"))
    _add(os.path.join(home, ".gemini", "config", "skills", "journal-supp-downloader"))
    return roots


def _load_companion_academic_credentials():
    """
    从 companion 生态（~/.scansci-pdf、~/.journal_supp_downloader_profile、
    journal-supp-downloader/.env & config*.json）读取未在主配置中设定的凭据与网络标记。
    返回映射后的标准大写键字典；任何读取异常均静默忽略，且永不打印密钥值。
    """
    if os.getenv("ZTE_DISABLE_COMPANION_CREDS") == "1":
        return {}

    merged = {}
    home = os.path.expanduser("~")
    scansci_data_dir = (os.getenv("SCANSCI_PDF_DATA_DIR") or "").strip()
    json_candidates = []
    if scansci_data_dir:
        json_candidates.append(os.path.join(os.path.expanduser(scansci_data_dir), "config.json"))
    json_candidates.extend([
        os.path.join(home, ".scansci-pdf", "config.json"),
        os.path.join(home, ".journal_supp_downloader_profile", "config.json"),
    ])
    roots = _discover_companion_downloader_roots()
    for root in roots:
        json_candidates.append(os.path.join(root, "config.json"))
        json_candidates.append(os.path.join(root, "config.local.json"))

    def _absorb(raw_key, raw_val):
        if raw_val in (None, ""):
            return
        mapped = _COMPANION_KEY_MAP.get(raw_key)
        if not mapped:
            return
        if mapped in _COMPANION_BOOL_KEYS:
            merged[mapped] = _parse_bool_flag(raw_val)
        else:
            val_str = str(raw_val).strip()
            if val_str:
                merged[mapped] = val_str
                if raw_key == "email" and not merged.get("CROSSREF_EMAIL"):
                    merged["CROSSREF_EMAIL"] = val_str

    for jpath in json_candidates:
        if not os.path.isfile(jpath):
            continue
        try:
            with open(jpath, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            if isinstance(payload, dict):
                for k, v in payload.items():
                    _absorb(k, v)
        except Exception:
            pass

    for root in roots:
        for env_name in (".env", ".env.local"):
            env_map = _parse_dotenv_file(os.path.join(root, env_name))
            for k, v in env_map.items():
                _absorb(k, v)

    return merged


def load_config():
    """Loads config.json from the skill root, applying companion & env overrides.

    敏感配置支持环境变量覆盖，并在主配置留空时回退读取同生态工具
    （journal-supp-downloader .env / ~/.scansci-pdf/config.json）的凭据：
    - FIRECRAWL_API_KEY ← $FIRECRAWL_API_KEY
    - ELSEVIER_API_KEY ← $ELSEVIER_API_KEY
    - ELSEVIER_INSTTOKEN ← $ELSEVIER_INSTTOKEN
    - PADDLEOCR_MCP_AISTUDIO_ACCESS_TOKEN ← $PADDLEOCR_ACCESS_TOKEN
    """
    config_path = get_config_path()
    data = {}
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                import platform
                os_type = platform.system().lower()
                if os_type == "windows":
                    if data.get("PLAYWRIGHT_USER_DATA_DIR_WINDOWS"):
                        data["PLAYWRIGHT_USER_DATA_DIR"] = data["PLAYWRIGHT_USER_DATA_DIR_WINDOWS"]
                elif os_type == "darwin" and data.get("PLAYWRIGHT_USER_DATA_DIR_MAC"):
                    data["PLAYWRIGHT_USER_DATA_DIR"] = data["PLAYWRIGHT_USER_DATA_DIR_MAC"]
        except Exception as e:
            print(f"Warning: Failed to load config from {config_path}: {e}")

    # 跨平台路径适配与回退（macOS, Linux, Windows 统一生效）
    for _path_key in (
        "PAPER_TABLES_DIR",
        "ZOTERO_DIR",
        "ZOTERO_DB_PATH",
        "ZOTERO_STORAGE_DIR",
        "PLAYWRIGHT_USER_DATA_DIR",
        "SUPP_DOWNLOADER_SCRIPT",
    ):
        if data.get(_path_key) and isinstance(data[_path_key], str):
            data[_path_key] = adapt_path(data[_path_key])

    if not data.get("PAPER_TABLES_DIR"):
        data["PAPER_TABLES_DIR"] = get_paper_tables_dir()
    if not data.get("ZOTERO_DB_PATH"):
        data["ZOTERO_DB_PATH"] = get_zotero_db_path()

    # 同生态凭据与网络标志低优先级回退（仅填补主配置未设置或为空的项）
    companion_creds = _load_companion_academic_credentials()
    for c_key, c_val in companion_creds.items():
        if data.get(c_key) in (None, "") and c_val not in (None, ""):
            data[c_key] = c_val

    # 默认多云与引擎配置
    if "MINERU_API_KEY" not in data:
        data["MINERU_API_KEY"] = ""
    if "MINERU_API_BASE" not in data:
        data["MINERU_API_BASE"] = "https://mineru.net"
    if "MINERU_TOKEN" not in data:
        data["MINERU_TOKEN"] = ""
    if "MINERU_USE_CLI" not in data:
        data["MINERU_USE_CLI"] = "auto"
    if "MINERU_CLI_PATH" not in data:
        data["MINERU_CLI_PATH"] = ""
    if "MINERU_MODEL" not in data:
        data["MINERU_MODEL"] = "vlm"
    if "OCR_ENGINE" not in data:
        data["OCR_ENGINE"] = "auto"
    if "DOCLING_ENABLED" not in data:
        data["DOCLING_ENABLED"] = True
    if "DOCLING_OFFLINE_FALLBACK" not in data:
        data["DOCLING_OFFLINE_FALLBACK"] = True
    if "GMFT_ENABLED" not in data:
        data["GMFT_ENABLED"] = True
    if "IMG2TABLE_ENABLED" not in data:
        data["IMG2TABLE_ENABLED"] = True
    if "ELSEVIER_INSTTOKEN" not in data:
        data["ELSEVIER_INSTTOKEN"] = ""
    if "SPRINGER_API_KEY" not in data:
        data["SPRINGER_API_KEY"] = ""
    if "SPRINGER_TDM_ENABLED" not in data:
        data["SPRINGER_TDM_ENABLED"] = True
    if "IS_CAMPUS_NETWORK" not in data:
        data["IS_CAMPUS_NETWORK"] = False
    if "NETWORK_PROXY" not in data:
        data["NETWORK_PROXY"] = ""
    if "EZPROXY_ENABLED" not in data:
        data["EZPROXY_ENABLED"] = False
    if "EZPROXY_LOGIN_URL" not in data:
        data["EZPROXY_LOGIN_URL"] = ""
    if "WEBVPN_ENABLED" not in data:
        data["WEBVPN_ENABLED"] = False
    if "WEBVPN_BASE_URL" not in data:
        data["WEBVPN_BASE_URL"] = ""
    if "WEBVPN_KEY" not in data:
        data["WEBVPN_KEY"] = ""
    if "WEBVPN_IV" not in data:
        data["WEBVPN_IV"] = ""
    if "UNPAYWALL_EMAIL" not in data:
        data["UNPAYWALL_EMAIL"] = ""
    if "CROSSREF_EMAIL" not in data:
        data["CROSSREF_EMAIL"] = ""
    if "OPENALEX_API_KEY" not in data:
        data["OPENALEX_API_KEY"] = ""
    if "CORE_API_KEY" not in data:
        data["CORE_API_KEY"] = ""
    if "ZOTERO_SYNC_ENABLED" not in data:
        data["ZOTERO_SYNC_ENABLED"] = False
    if "ZOTERO_BETTER_NOTES_ENABLED" not in data:
        data["ZOTERO_BETTER_NOTES_ENABLED"] = True
    if "ZOTERO_AUTO_ATTACH_XLSX" not in data:
        data["ZOTERO_AUTO_ATTACH_XLSX"] = True
    if "ZOTERO_API_KEY" not in data:
        data["ZOTERO_API_KEY"] = ""
    if "ZOTERO_USER_ID" not in data:
        data["ZOTERO_USER_ID"] = ""
    if "ZOTERO_LIBRARY_TYPE" not in data:
        data["ZOTERO_LIBRARY_TYPE"] = "user"
    if "CARSI_ENABLED" not in data:
        data["CARSI_ENABLED"] = False
    if "CARSI_IDP" not in data:
        data["CARSI_IDP"] = ""
    if "TIER2_HEDGE_DELAY_S" not in data:
        data["TIER2_HEDGE_DELAY_S"] = 4.0
    if "NEGATIVE_CACHE_ENABLED" not in data:
        data["NEGATIVE_CACHE_ENABLED"] = True
    if "NEGATIVE_CACHE_TTL_S" not in data:
        data["NEGATIVE_CACHE_TTL_S"] = 1800
    if "MINERU_POPO_ENABLED" not in data:
        data["MINERU_POPO_ENABLED"] = False
    if "MINERU_POPO_AUTO_HARDWARE" not in data:
        data["MINERU_POPO_AUTO_HARDWARE"] = True
    if "MINERU_POPO_BACKEND" not in data:
        data["MINERU_POPO_BACKEND"] = "auto"
    if "MINERU_POPO_MODEL_PATH" not in data:
        data["MINERU_POPO_MODEL_PATH"] = "DreamEternal/MinerU-Popo"
    if "MINERU_POPO_VLLM_URL" not in data:
        data["MINERU_POPO_VLLM_URL"] = ""
    if "MINERU_POPO_VLLM_API_KEY" not in data:
        data["MINERU_POPO_VLLM_API_KEY"] = ""
    if "MINERU_POPO_MODEL_NAME" not in data:
        data["MINERU_POPO_MODEL_NAME"] = "Popo"
    if "MINERU_POPO_REPO_PATH" not in data:
        data["MINERU_POPO_REPO_PATH"] = ""
    if "MINERU_POPO_TIMEOUT" not in data:
        data["MINERU_POPO_TIMEOUT"] = 60
    if "MINERU_POPO_ALLOW_DOWNLOAD" not in data:
        data["MINERU_POPO_ALLOW_DOWNLOAD"] = False

    # 环境变量覆盖敏感配置
    env_overrides = {
        'FIRECRAWL_API_KEY': 'FIRECRAWL_API_KEY',
        'ELSEVIER_API_KEY': 'ELSEVIER_API_KEY',
        'ELSEVIER_INSTTOKEN': 'ELSEVIER_INSTTOKEN',
        'SPRINGER_API_KEY': 'SPRINGER_API_KEY',
        'SPRINGER_TDM_ENABLED': 'SPRINGER_TDM_ENABLED',
        'IS_CAMPUS_NETWORK': 'IS_CAMPUS_NETWORK',
        'NETWORK_PROXY': 'NETWORK_PROXY',
        'EZPROXY_ENABLED': 'EZPROXY_ENABLED',
        'EZPROXY_LOGIN_URL': 'EZPROXY_LOGIN_URL',
        'WEBVPN_ENABLED': 'WEBVPN_ENABLED',
        'WEBVPN_BASE_URL': 'WEBVPN_BASE_URL',
        'WEBVPN_KEY': 'WEBVPN_KEY',
        'WEBVPN_IV': 'WEBVPN_IV',
        'UNPAYWALL_EMAIL': 'UNPAYWALL_EMAIL',
        'CROSSREF_EMAIL': 'CROSSREF_EMAIL',
        'OPENALEX_API_KEY': 'OPENALEX_API_KEY',
        'CORE_API_KEY': 'CORE_API_KEY',
        'PADDLEOCR_MCP_AISTUDIO_ACCESS_TOKEN': 'PADDLEOCR_ACCESS_TOKEN',
        'MINERU_API_KEY': 'MINERU_API_KEY',
        'MINERU_API_BASE': 'MINERU_API_BASE',
        'MINERU_TOKEN': 'MINERU_TOKEN',
        'MINERU_USE_CLI': 'MINERU_USE_CLI',
        'MINERU_CLI_PATH': 'MINERU_CLI_PATH',
        'MINERU_MODEL': 'MINERU_MODEL',
        'MINERU_POPO_ENABLED': 'MINERU_POPO_ENABLED',
        'MINERU_POPO_AUTO_HARDWARE': 'MINERU_POPO_AUTO_HARDWARE',
        'MINERU_POPO_BACKEND': 'MINERU_POPO_BACKEND',
        'MINERU_POPO_MODEL_PATH': 'MINERU_POPO_MODEL_PATH',
        'MINERU_POPO_VLLM_URL': 'MINERU_POPO_VLLM_URL',
        'MINERU_POPO_VLLM_API_KEY': 'MINERU_POPO_VLLM_API_KEY',
        'MINERU_POPO_MODEL_NAME': 'MINERU_POPO_MODEL_NAME',
        'MINERU_POPO_REPO_PATH': 'MINERU_POPO_REPO_PATH',
        'MINERU_POPO_ALLOW_DOWNLOAD': 'MINERU_POPO_ALLOW_DOWNLOAD',
        'OCR_ENGINE': 'OCR_ENGINE',
        'DOCLING_ENABLED': 'DOCLING_ENABLED',
        'DOCLING_OFFLINE_FALLBACK': 'DOCLING_OFFLINE_FALLBACK',
        'GMFT_ENABLED': 'GMFT_ENABLED',
        'IMG2TABLE_ENABLED': 'IMG2TABLE_ENABLED',
        'ZOTERO_SYNC_ENABLED': 'ZOTERO_SYNC_ENABLED',
        'ZOTERO_BETTER_NOTES_ENABLED': 'ZOTERO_BETTER_NOTES_ENABLED',
        'ZOTERO_AUTO_ATTACH_XLSX': 'ZOTERO_AUTO_ATTACH_XLSX',
        'ZOTERO_API_KEY': 'ZOTERO_API_KEY',
        'ZOTERO_USER_ID': 'ZOTERO_USER_ID',
        'ZOTERO_LIBRARY_TYPE': 'ZOTERO_LIBRARY_TYPE',
        'CARSI_ENABLED': 'CARSI_ENABLED',
        'CARSI_URL': 'CARSI_URL',
        'CARSI_IDP': 'CARSI_IDP',
        'NEGATIVE_CACHE_ENABLED': 'NEGATIVE_CACHE_ENABLED',
    }
    for config_key, env_key in env_overrides.items():
        env_val = os.getenv(env_key)
        if env_val:
            if env_val.lower() in ('true', '1'):
                data[config_key] = True
            elif env_val.lower() in ('false', '0'):
                data[config_key] = False
            else:
                data[config_key] = env_val

    if not data.get("CARSI_IDP") and os.getenv("CARSI_IDP_NAME"):
        data["CARSI_IDP"] = os.getenv("CARSI_IDP_NAME").strip()

    # 兼容 Springer Nature / scansci-pdf 常见环境变量别名
    if not str(data.get("SPRINGER_API_KEY") or "").strip():
        for _sp_env in ("SPRINGER_NATURE_API_KEY", "SPRINGER_TDM_API_KEY"):
            _sv = (os.getenv(_sp_env) or "").strip()
            if _sv:
                data["SPRINGER_API_KEY"] = _sv
                break
    if not str(data.get("NETWORK_PROXY") or "").strip():
        _sc_proxy = (os.getenv("SCANSCI_PDF_PROXY") or "").strip()
        if _sc_proxy:
            data["NETWORK_PROXY"] = _sc_proxy

    # 兼容 opendatalab/MinerU-Popo 官方 POPO_* 环境变量别名
    for _popo_cfg_k, _popo_env_k in (
        ("MINERU_POPO_BACKEND", "POPO_INFERENCE_BACKEND"),
        ("MINERU_POPO_MODEL_PATH", "POPO_MODEL_PATH"),
        ("MINERU_POPO_VLLM_URL", "POPO_VLLM_URL"),
        ("MINERU_POPO_VLLM_API_KEY", "POPO_VLLM_API_KEY"),
        ("MINERU_POPO_MODEL_NAME", "POPO_MODEL_NAME"),
    ):
        _pv = os.getenv(_popo_env_k)
        if _pv and _pv.strip():
            data[_popo_cfg_k] = _pv.strip()

    for _num_key, _cast in (("TIER2_HEDGE_DELAY_S", float), ("NEGATIVE_CACHE_TTL_S", int), ("MINERU_POPO_TIMEOUT", int)):
        _env_num = os.getenv(_num_key)
        if _env_num is not None and _env_num.strip() != "":
            try:
                data[_num_key] = _cast(_env_num.strip())
            except (TypeError, ValueError):
                pass

    # 自动同步 MINERU_TOKEN 与 MINERU_API_KEY
    if data.get("MINERU_TOKEN") and not data.get("MINERU_API_KEY"):
        data["MINERU_API_KEY"] = data["MINERU_TOKEN"]
    elif data.get("MINERU_API_KEY") and not data.get("MINERU_TOKEN"):
        data["MINERU_TOKEN"] = data["MINERU_API_KEY"]

    return data


def is_carsi_configured(config=None) -> bool:
    """Return True only when CARSI institutional SSO is explicitly configured."""
    cfg = config if isinstance(config, dict) else load_config()
    enabled = cfg.get("CARSI_ENABLED")
    if isinstance(enabled, bool) and enabled:
        return True
    if isinstance(enabled, str) and enabled.strip().lower() in ("true", "1", "yes"):
        return True
    for key in ("CARSI_URL", "CARSI_IDP", "CARSI_IDP_NAME", "CARSI_SCHOOL"):
        val = cfg.get(key) or os.getenv(key, "")
        if isinstance(val, str) and val.strip():
            return True
    env_flag = (os.getenv("CARSI_ENABLED") or "").strip().lower()
    return env_flag in ("true", "1", "yes")


def get_requests_proxies(config=None):
    """返回 requests 兼容的 proxies 字典（仅当显式配置了 NETWORK_PROXY / SCANSCI_PDF_PROXY 时），否则返回 None。"""
    cfg = config if isinstance(config, dict) else load_config()
    proxy = str(
        cfg.get("NETWORK_PROXY")
        or os.getenv("NETWORK_PROXY")
        or os.getenv("SCANSCI_PDF_PROXY")
        or ""
    ).strip()
    if not proxy:
        return None
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    return {"http": proxy, "https": proxy}


def resolve_springer_api_key_info(config=None):
    """
    安全解析 SPRINGER_API_KEY 的配置状态与来源（不暴露明文密钥）。
    返回: {"configured": bool, "enabled": bool, "source": str, "preview": str}
    """
    cfg = config if isinstance(config, dict) else load_config()
    enabled = _parse_bool_flag(cfg.get("SPRINGER_TDM_ENABLED", True))

    def _is_real_key(val):
        s = str(val or "").strip()
        if not s:
            return False
        low = s.lower()
        return not (low.startswith("your-") or low in ("changeme", "placeholder", "none", "null"))

    def _mask(val):
        s = str(val or "").strip()
        if not s:
            return ""
        if len(s) > 10:
            return f"{s[:4]}...{s[-4:]}"
        return "***"

    # 1. Environment variables take highest priority
    for env_name in ("SPRINGER_API_KEY", "SPRINGER_NATURE_API_KEY", "SPRINGER_TDM_API_KEY"):
        ev = (os.getenv(env_name) or "").strip()
        if _is_real_key(ev):
            return {"configured": True, "enabled": enabled, "source": f"env:{env_name}", "preview": _mask(ev)}

    # 2. Local config.json
    cfg_path = get_config_path()
    if os.path.isfile(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8-sig") as fh:
                raw_cfg = json.load(fh)
            if isinstance(raw_cfg, dict) and _is_real_key(raw_cfg.get("SPRINGER_API_KEY")):
                return {
                    "configured": True,
                    "enabled": enabled,
                    "source": "config.json",
                    "preview": _mask(raw_cfg.get("SPRINGER_API_KEY")),
                }
        except Exception:
            pass

    # 3. Companion credentials (~/.scansci-pdf/config.json, etc.)
    companion = _load_companion_academic_credentials()
    if _is_real_key(companion.get("SPRINGER_API_KEY")):
        return {
            "configured": True,
            "enabled": enabled,
            "source": "companion(~/.scansci-pdf/config.json)",
            "preview": _mask(companion.get("SPRINGER_API_KEY")),
        }

    # 4. Fallback to passed-in config dict (e.g. unit tests passing explicit dict)
    if _is_real_key(cfg.get("SPRINGER_API_KEY")):
        return {
            "configured": True,
            "enabled": enabled,
            "source": "config",
            "preview": _mask(cfg.get("SPRINGER_API_KEY")),
        }

    return {"configured": False, "enabled": enabled, "source": "", "preview": ""}


def build_elsevier_headers(config=None, accept="application/json"):
    """构造 Elsevier API 请求头，自动附带 X-ELS-APIKey 与可选 X-ELS-InstToken。"""
    cfg = config if isinstance(config, dict) else load_config()
    api_key = str(cfg.get("ELSEVIER_API_KEY") or os.getenv("ELSEVIER_API_KEY") or "").strip()
    if not api_key:
        return {}
    headers = {"X-ELS-APIKey": api_key}
    if accept:
        headers["Accept"] = accept
    insttoken = str(cfg.get("ELSEVIER_INSTTOKEN") or os.getenv("ELSEVIER_INSTTOKEN") or "").strip()
    if insttoken:
        headers["X-ELS-InstToken"] = insttoken
    return headers


def get_polite_email(config=None, service="unpaywall"):
    """返回 Unpaywall/Crossref/OpenAlex 礼貌池（Polite Pool）邮箱标识。"""
    cfg = config if isinstance(config, dict) else load_config()
    svc = (service or "").strip().lower()
    if svc == "crossref":
        email = cfg.get("CROSSREF_EMAIL") or cfg.get("UNPAYWALL_EMAIL")
    else:
        email = cfg.get("UNPAYWALL_EMAIL") or cfg.get("CROSSREF_EMAIL")
    email = str(email or os.getenv("UNPAYWALL_EMAIL") or os.getenv("CROSSREF_EMAIL") or "").strip()
    return email or "supp_downloader@academic-research.org"


# ---------------------------------------------------------------------------
# 浏览器提取全局锁（并行模式下的序列化保护）
# ---------------------------------------------------------------------------

_BROWSER_THREAD_LOCK = threading.Lock()
_BROWSER_THREAD_LOCKS_GUARD = threading.Lock()
_BROWSER_THREAD_LOCKS = {"browser_extraction": _BROWSER_THREAD_LOCK}


def _get_browser_thread_lock(name: str) -> threading.Lock:
    with _BROWSER_THREAD_LOCKS_GUARD:
        lk = _BROWSER_THREAD_LOCKS.get(name)
        if lk is None:
            lk = threading.Lock()
            _BROWSER_THREAD_LOCKS[name] = lk
        return lk


@contextlib.contextmanager
def browser_extraction_lock(name="browser_extraction", timeout: float = 120.0, cancel_event=None):
    """
    浏览器类提取（Playwright 调试 Chrome / 共享 user-data-dir）的全局互斥锁。

    并行提取时（HTML ∥ Paddle 竞速、批量多论文并发），基于共享浏览器状态的
    渠道（共享 profile 目录）不能同时运行，否则会出现 profile 文件锁竞争
    与崩溃。

    本锁提供两层保护：
      1. 进程内 threading.Lock —— 保护同进程内多线程并发；
      2. 跨进程文件锁（fcntl / Windows msvcrt LK_NBLCK 有界重试）—— 保护
         多子进程并发，修复 Windows 下 msvcrt.LK_LOCK 仅等 10s 抛出 Errno 36
         后静默放行的并发崩溃问题；支持 cancel_event 提前退出等待。

    非浏览器类渠道（HTTP 直连 / curl_cffi / Firecrawl / Scrapling / Crawl4AI
    独立浏览器实例）无需此锁，可自由并行。
    """
    import time as _time

    lock_path = os.path.join(tempfile.gettempdir(), f"zotero_table_extractor_{name}.lock")
    thread_lock = _get_browser_thread_lock(name)
    wait_s = max(0.5, float(120.0 if timeout is None else timeout))
    deadline = _time.monotonic() + wait_s

    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise TimeoutError(f"Cancelled waiting for in-process browser lock '{name}'")
        rem = deadline - _time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out waiting for in-process browser lock '{name}' after {wait_s:.1f}s")
        if thread_lock.acquire(timeout=min(0.1, rem)):
            break

    f = None
    file_locked = False
    try:
        try:
            f = open(lock_path, "a+")
        except OSError:
            f = None

        if f is not None:
            if os.name == "nt":
                import msvcrt
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise TimeoutError(f"Cancelled waiting for cross-process browser lock '{name}'")
                    try:
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                        file_locked = True
                        break
                    except OSError:
                        if _time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for cross-process browser lock '{name}' after {wait_s:.1f}s"
                            )
                        _time.sleep(0.05)
            else:
                import fcntl
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise TimeoutError(f"Cancelled waiting for cross-process browser lock '{name}'")
                    try:
                        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        file_locked = True
                        break
                    except BlockingIOError:
                        if _time.monotonic() >= deadline:
                            raise TimeoutError(
                                f"Timed out waiting for cross-process browser lock '{name}' after {wait_s:.1f}s"
                            )
                        _time.sleep(0.05)
                    except OSError:
                        # Filesystems without flock support: fall back gracefully
                        break
        yield
    finally:
        if f is not None:
            try:
                if file_locked:
                    if os.name == "nt":
                        import msvcrt
                        f.seek(0)
                        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                f.close()
            except Exception:
                pass
        thread_lock.release()


# ---------------------------------------------------------------------------
# Cookie 工具
# ---------------------------------------------------------------------------

def get_cnki_cookies_path():
    """Resolves and returns the path to cnki_cookies.txt in the user's home directory."""
    home = os.path.expanduser('~')
    # Check both normal and hidden variants
    paths = [
        os.path.join(home, 'cnki_cookies.txt'),
        os.path.join(home, '.cnki_cookies.txt')
    ]
    for p in paths:
        if os.path.exists(p):
            return p
    return paths[0]  # Default fallback


def get_crawl4ai_cookies_path():
    home = os.path.expanduser("~")
    return os.path.join(home, ".zotero_crawl4ai_cookies.json")


def get_companion_cookie_paths():
    """Return existing publisher/institutional cookie files shared with companion tools."""
    import glob

    home = os.path.expanduser("~")
    scansci_cache = os.path.join(home, ".scansci-pdf", "cache")
    candidates = [
        get_crawl4ai_cookies_path(),
        os.path.join(home, ".journal_supp_downloader_profile", "cookies.json"),
        os.path.join(scansci_cache, "publisher_cookies.json"),
        os.path.join(scansci_cache, "instsci-cookies.json"),
        os.path.join(scansci_cache, "instsci_cookies.json"),
        os.path.join(scansci_cache, "vpnsci-cookies.json"),
        os.path.join(scansci_cache, "vpnsci_cookies.json"),
        os.path.join(scansci_cache, "ezproxy_cookies.json"),
        os.path.join(home, ".scansci-pdf", "instsci-cookies.json"),
    ]
    carsi_dir = os.path.join(scansci_cache, "carsi_cookies")
    if os.path.isdir(carsi_dir):
        candidates.extend(sorted(glob.glob(os.path.join(carsi_dir, "*.json"))))
    for root in _discover_companion_downloader_roots():
        candidates.append(os.path.join(root, "cookies.json"))
        candidates.append(os.path.join(root, "instsci-cookies.json"))
    seen = set()
    existing = []
    for p in candidates:
        norm = os.path.abspath(p)
        if norm not in seen and os.path.isfile(norm):
            seen.add(norm)
            existing.append(norm)
    return existing


def _normalize_same_site(raw_val):
    """Normalize browser/extension sameSite values to Playwright-accepted ('Strict'|'Lax'|'None')."""
    if not raw_val or not isinstance(raw_val, str):
        return None
    low = raw_val.strip().lower()
    if low == "strict":
        return "Strict"
    if low == "lax":
        return "Lax"
    if low in ("none", "no_restriction"):
        return "None"
    # 'unspecified' or unknown values must be omitted for Playwright add_cookies()
    return None


def _extract_cookie_dicts_from_json(data):
    """Flatten JSON cookie payloads: list, {'cookies': [...]}, or domain/publisher-keyed dicts."""
    if isinstance(data, list):
        return [c for c in data if isinstance(c, dict)]
    if isinstance(data, dict):
        if isinstance(data.get("cookies"), list):
            return [c for c in data["cookies"] if isinstance(c, dict)]
        collected = []
        for val in data.values():
            if isinstance(val, list):
                collected.extend(c for c in val if isinstance(c, dict) and c.get("name"))
            elif isinstance(val, dict) and isinstance(val.get("cookies"), list):
                collected.extend(c for c in val["cookies"] if isinstance(c, dict) and c.get("name"))
        if collected:
            return collected
    return []


def load_cookies_from_file(file_path):
    """
    Parses cookies from a Netscape cookie file or JSON cookie file.
    Supports list, {'cookies': [...]}, and publisher/domain-keyed JSON stores.
    Returns a list of dicts suitable for Playwright's context.add_cookies().
    """
    import math

    cookies = []
    if not file_path or not os.path.exists(file_path):
        return cookies
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()

        # Try JSON first
        try:
            data = json.loads(content)
            raw_list = _extract_cookie_dicts_from_json(data)
            if isinstance(data, (list, dict)):
                for c in raw_list:
                    name = c.get("name")
                    if not name:
                        continue
                    domain = c.get("domain")
                    url_val = c.get("url")
                    if not domain and not url_val:
                        continue
                    val = c.get("value")
                    cookie = {
                        "name": str(name),
                        "value": "" if val is None else str(val),
                        "secure": bool(c.get("secure", False)),
                        "httpOnly": bool(c.get("httpOnly", False)),
                    }
                    if domain:
                        cookie["domain"] = str(domain)
                        cookie["path"] = str(c.get("path") or "/")
                    else:
                        cookie["url"] = str(url_val)

                    raw_exp = c.get("expirationDate")
                    if raw_exp is None:
                        raw_exp = c.get("expires")
                    if raw_exp is not None and raw_exp != "":
                        try:
                            exp_f = float(raw_exp)
                            if math.isfinite(exp_f):
                                cookie["expires"] = int(exp_f)
                        except (TypeError, ValueError):
                            pass

                    norm_ss = _normalize_same_site(c.get("sameSite"))
                    if norm_ss:
                        cookie["sameSite"] = norm_ss
                    cookies.append(cookie)
                return cookies
        except Exception:
            pass

        # Fallback to Netscape cookie format
        for line in content.split('\n'):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) >= 7:
                domain, flag, path, secure_str, expiration, name, value = parts[:7]
                cookie = {
                    "domain": domain,
                    "path": path,
                    "secure": secure_str.upper() == "TRUE",
                    "expires": int(expiration) if expiration.isdigit() else -1,
                    "name": name,
                    "value": value
                }
                cookies.append(cookie)
    except Exception as e:
        print(f"Warning: Failed to parse cookies from {file_path}: {e}")
    return cookies


# ---------------------------------------------------------------------------
# 文本与表格清洗（HTML / 结构化提取场景）
# 注意：本文件中的 clean_text / clean_latex_and_ocr 专用于通用提取与 HTML 场景；
# 复杂的 PDF 地学矿物科学表格后处理逻辑集中在 table_postprocess.py。
# ---------------------------------------------------------------------------

def is_markdown_separator(line: str) -> bool:
    """
    判断一行文本是否为 Markdown 表格的表头分割线（如 |---|---| 或 |:---:|---:|）。

    严谨判定护栏：
    1. 首尾必须包裹竖线 | ；
    2. 至少分割出 2 个或以上单元格 (len(cells) >= 2)；
    3. 每个单元格去除首尾空格后必须非空；
    4. 单元格字符集必须严格为连字符 '-' 与冒号 ':' 的子集，且每个单元格内至少包含一个连字符 '-'。
    杜绝将全缺失值或包含连字符的普通数据行误判为分隔线。
    """
    if not isinstance(line, str):
        return False
    stripped = line.strip()
    if not (stripped.startswith('|') and stripped.endswith('|')):
        return False
    inner = stripped[1:-1]
    cells = [c.strip() for c in inner.split('|')]
    if len(cells) < 2:
        return False
    return all(len(c) > 0 and set(c).issubset({'-', ':'}) and '-' in c for c in cells)


def ensure_macos_corefoundation():
    """Preload macOS CoreFoundation with RTLD_GLOBAL before importing curl_cffi/scrapling."""
    import sys
    if sys.platform != "darwin":
        return True
    try:
        import ctypes
        cf_path = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        if os.path.exists(cf_path):
            ctypes.CDLL(cf_path, mode=ctypes.RTLD_GLOBAL)
        return True
    except Exception:
        return False


def copy_sqlite_snapshot(src_db: str, dst_db: str) -> str:
    """Create a WAL-consistent, non-blocking snapshot copy of a SQLite database (e.g. live zotero.sqlite)."""
    import shutil
    import sqlite3
    import time

    dst_dir = os.path.dirname(os.path.abspath(dst_db))
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)

    # Do NOT call sqlite3.Connection.backup() on a potentially locked live DB:
    # CPython's backup() loops indefinitely on SQLITE_BUSY/SQLITE_LOCKED.
    # Instead copy main DB + -wal sidecar cleanly and validate/checkpoint on the private copy.
    for attempt in range(2):
        cleanup_sqlite_snapshot(dst_db)
        shutil.copy2(src_db, dst_db)
        wal_src = src_db + "-wal"
        has_wal = os.path.exists(wal_src)
        if has_wal:
            try:
                shutil.copy2(wal_src, dst_db + "-wal")
            except Exception:
                has_wal = False

        conn = None
        try:
            conn = sqlite3.connect(dst_db)
            conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
            if has_wal:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return dst_db
        except Exception:
            if attempt == 0:
                time.sleep(0.05)
                continue
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    # Final best-effort copy including both -wal and -shm sidecars
    cleanup_sqlite_snapshot(dst_db)
    shutil.copy2(src_db, dst_db)
    for suffix in ("-wal", "-shm"):
        sidecar = src_db + suffix
        if os.path.exists(sidecar):
            try:
                shutil.copy2(sidecar, dst_db + suffix)
            except Exception:
                pass
    return dst_db


def cleanup_sqlite_snapshot(dst_db: str):
    """Remove temporary SQLite snapshot and any -wal/-shm sidecar files."""
    if not dst_db:
        return
    for suffix in ("", "-wal", "-shm"):
        target = dst_db + suffix
        if os.path.exists(target):
            try:
                os.remove(target)
            except Exception:
                pass


def clean_text(val):
    if val is None:
        return ""
    val = str(val).strip()
    val = val.replace('\x00', '')
    val = val.replace('\r', '').replace('\n', ' ')
    val = " ".join(val.split())
    return val

def clean_latex_and_ocr(val, enable_chemical_typo_fix: bool = False, preserve_scripts: bool = False):
    """Clean raw LaTeX math markup, OCR typos, and garbled symbols.
    Aggressive chemical substitutions (H20 -> H2O, CQ -> CO2, Tin -> Tm) are decoupled
    and disabled by default to prevent destroying legitimate sample codes or mineral abbreviations.
    When preserve_scripts=True, script markers (^{...}, _{...}, X_n) are preserved for Excel CellRichText rendering.
    """
    if not isinstance(val, str) or not val:
        return val

    # 0. Convert HTML sub/sup markup before stripping remaining tags
    val = re.sub(r'<sub(?:\s+[^>]*)?>(.*?)</sub>', r'_{\1}', val, flags=re.IGNORECASE | re.DOTALL)
    val = re.sub(r'<sup(?:\s+[^>]*)?>(.*?)</sup>', r'^{\1}', val, flags=re.IGNORECASE | re.DOTALL)
    val = re.sub(r'<[^>]+>', ' ', val)
    val = re.sub(r'\\n', ' ', val)

    # 1. Clean LaTeX cases environments
    val = re.sub(r'\\begin\{[^}]*\}|\\end\{[^}]*\}', '', val)
    val = re.sub(r'\\\\', ' ', val)
    val = re.sub(r'&amp;|&', ' ', val)

    # 2. Remove \text{...}, \mathrm{...}, \mathbf{...}
    val = re.sub(r'\\(text|mathrm|mathbf|mathit|boldsymbol)\{([^}]*)\}', r'\2', val)
    val = re.sub(r'\\math[a-z]+\{([^}]*)\}', r'\1', val)

    # 3. Standardize math symbols & superscripts
    val = val.replace(r'\times', '×').replace(r'\pm', '±').replace(r'\cdot', '·').replace(r'^\circ', '°').replace(r'\circ', '°').replace(r'^{\circ}', '°')
    val = val.replace(r'\approx', '≈').replace(r'\leq', '≤').replace(r'\geq', '≥').replace(r'\neq', '≠')
    val = val.replace(r'\Delta', 'Δ').replace(r'\delta', 'δ').replace(r'\mu', 'μ').replace(r'\omega', 'ω').replace(r'\phi', 'φ').replace(r'\beta', 'β').replace(r'\gamma', 'γ')

    # Superscripts / subscripts cleanup: ^{206} -> 206 or preserved as ^{206}
    val = re.sub(r'\^\{+([0-9a-zA-Z\+\-\*\s]+)\}+', r'^{\1}' if preserve_scripts else r'^\1', val)
    val = re.sub(r'_\{+([0-9a-zA-Z\+\-\*\s]+)\}+', r'_{\1}' if preserve_scripts else r'_\1', val)
    val = re.sub(r'(?<=\d)\s*times\s*(?=\d)', ' × ', val)

    if preserve_scripts:
        val = val.replace('^{', '\uE000').replace('_{', '\uE001')
        val = re.sub('(\uE000|\uE001)([^\uE002{}]*)}', '\\1\\2\uE002', val)

    # Strip LaTeX $ delimiters and braces
    val = val.replace('$', '').replace('\\', '').replace('{', '').replace('}', '')
    if preserve_scripts:
        val = val.replace('\uE000', '^{').replace('\uE001', '_{').replace('\uE002', '}')
    else:
        def _strip_chem_sub(m):
            prefix = val[:m.start()]
            if re.search(r'(?:^|[^A-Za-z])[a-z]{2,}$', prefix + m.group(1)):
                return m.group(0)
            return f"{m.group(1)}{m.group(2)}"
        val = re.sub(r'([A-Za-z])_([0-9]+)', _strip_chem_sub, val)
    val = re.sub(r'\s*±\s*', ' ± ', val)
    val = re.sub(r'\s*\^\s*([0-9+-]+)\s*', r'^\1', val)

    # 4. Fix common OCR typos in chemical formulas & mineral terms (Only when explicitly enabled)
    if enable_chemical_typo_fix:
        val = re.sub(r'\bNaC1\b', 'NaCl', val)
        val = re.sub(r'\bCaC12\b', 'CaCl2', val)
        val = re.sub(r'\bH20\b', 'H2O', val)
        val = re.sub(r'\bCQ\b', 'CO2', val)
        val = re.sub(r'\bCtL\b', 'CH4', val)
        val = re.sub(r'\bTin-\b', 'Tm -', val)
        val = re.sub(r'\bTin\b', 'Tm', val)
        val = re.sub(r'\bcastiterite\b', 'cassiterite', val, flags=re.I)
        val = re.sub(r'\bberthlerite\b', 'berthierite', val, flags=re.I)
        val = re.sub(r'\bFable\b', 'Table', val, flags=re.I)

    # Fix common OCR garbled text in mineral paragenesis
    val = val.replace('(_+qz)', '(± qz)').replace('(_+ qz)', '(± qz)')
    val = re.sub(r'\b200o\b', '200°', val)
    val = val.replace("'-", "-")

    # Normalize space line-by-line while preserving \n for subrow expansion
    lines = [re.sub(r'[ \t]+', ' ', l).strip() for l in re.split(r'\n|\\n', val)]
    return '\n'.join([l for l in lines if l])


def escape_formula(val):
    if isinstance(val, str) and str(val).startswith(('=', '+', '-', '@')):
        return "'" + str(val)
    return val


def df_map(df, func):
    """
    Pandas 2.x / 3.x 兼容的 DataFrame 逐元素映射函数。
    在 Pandas 2.1+ / 3.0+ 优先使用 df.map()，旧版本兼容回退到 df.applymap()。
    """
    if df is None:
        return None
    if hasattr(df, 'map'):
        return df.map(func)
    return df.applymap(func)


def clean_table_filename(raw_title, index):
    if not raw_title:
        return f"Table {index}"

    cleaned = raw_title.strip().replace('\r', '').replace('\n', ' ')
    cleaned = " ".join(cleaned.split())

    # Remove illegal characters for windows filename
    cleaned = re.sub(r'[\\/*?:"<>|]', '_', cleaned)
    cleaned = cleaned[:100].strip()

    # Check if it already starts with "表几" / "附表几" / "Table几" / "Appendix Table A1" / "Supplementary Table S1" etc.
    pattern = (
        r'^(?:'
        r'附表|附录表|补充表|表|'
        r'Supplementary\s+(?:Table|material)|Supplemental\s+Table|'
        r'Extended\s+Data\s+Table|Appendix\s+Table|'
        r'Additional\s+(?:Table|file)|'
        r'Tableau?x?|Tables?|Tab\b'
        r')\.?\s*'
        r'(?:[A-Za-z]?\d+(?:[\.\-]\d+)*|[ivxlcdm]+|ni|rn|[一二三四五六七八九十百千万零壹贰叁肆伍陆柒捌玖拾]+|[A-Za-z]\b)'
    )
    if not re.match(pattern, cleaned, re.IGNORECASE):
        return f"Table {index} {cleaned}"

    return cleaned


HYPHEN_CHARS = r'[\-\u2010\u2011\u2012\u2013\u2014\u2015—–._~]'
TABLE_SUB_SEP = r'(?:\s*[\-\u2010\u2011\u2012\u2013\u2014\u2015—–_~]\s*|\.(?!\s))'
CHINESE_DIGITS = r'[一二三四五六七八九十百千万零〇两壹贰叁肆伍陆柒捌玖拾佰仟]'
ROMAN_DIGITS = r'[\u2160-\u217fIVXLCDMivxlcdm]'
FULLWIDTH_DIGITS = r'[\uff10-\uff19]'
ROMAN_NUM_PATTERN = r'(?:[\u2160-\u217f]+|\b(?=[MDCLXVI])M*(?:C[MD]|D?C{0,3})(?:X[CL]|L?X{0,3})(?:I[XV]|V?I{0,3})(?<=[MDCLXVI])\b)'
TABLE_NUM_PART = r'(?:[A-Za-z]?[0-9\uff10-\uff19]+|' + ROMAN_NUM_PATTERN + r'|' + CHINESE_DIGITS + r'+|\b[A-Za-z]\b)'
TABLE_LABEL_PATTERN = r'(?:附表|附录表|补充表|表|Supplementary\s+Table|Supplemental\s+Table|Extended\s+Data\s+Table|Appendix\s+Table|TABLE|Table|Tab(?:\.|\b))\s*(?:' + TABLE_NUM_PART + r'(?:' + TABLE_SUB_SEP + TABLE_NUM_PART + r')*(?:\([a-zA-Z0-9]\)|（[a-zA-Z0-9]）|[a-zA-Z]\b)?)'
TABLE_LABEL_RE = re.compile(TABLE_LABEL_PATTERN, re.IGNORECASE)


_CN_DIGIT_MAP = {
    '零': 0, '〇': 0,
    '一': 1, '壹': 1,
    '二': 2, '贰': 2, '两': 2,
    '三': 3, '叁': 3,
    '四': 4, '肆': 4,
    '五': 5, '伍': 5,
    '六': 6, '陆': 6,
    '七': 7, '柒': 7,
    '八': 8, '捌': 8,
    '九': 9, '玖': 9,
}
_CN_UNIT_MAP = {'十': 10, '拾': 10, '百': 100, '佰': 100, '千': 1000, '仟': 1000}


def chinese_numeral_to_arabic(cn_str: str) -> Optional[int]:
    """将中文数字（如 '一', '三', '十', '十二', '二十三', '壹', '拾贰'）转换为正整数。"""
    if not cn_str:
        return None
    s = cn_str.strip()
    if not s or not all(ch in _CN_DIGIT_MAP or ch in _CN_UNIT_MAP for ch in s):
        return None
    total = 0
    current = 0
    has_unit = False
    for ch in s:
        if ch in _CN_DIGIT_MAP:
            current = _CN_DIGIT_MAP[ch]
        elif ch in _CN_UNIT_MAP:
            unit = _CN_UNIT_MAP[ch]
            has_unit = True
            if current == 0:
                current = 1
            total += current * unit
            current = 0
    if not has_unit and len(s) > 1:
        # 逐位中文数字（如 '一二' -> 12）
        val = 0
        for ch in s:
            val = val * 10 + _CN_DIGIT_MAP[ch]
        return val if val > 0 else None
    total += current
    return total if total > 0 else None


def _normalize_cn_numeral_segments(num_str: str) -> str:
    """将表号中纯中文数字段（如 '三', '二-三', '十二'）规范化为阿拉伯数字（'3', '2-3', '12'）。"""
    if not num_str:
        return num_str

    def _repl(match):
        token = match.group(0)
        val = chinese_numeral_to_arabic(token)
        return str(val) if val is not None else token

    return re.sub(r'[零〇一二两三四五六七八九十百千壹贰叁肆伍陆柒捌玖拾佰仟]+', _repl, num_str)


_ROMAN_NUMERAL_MAP = {
    'i': 1, 'ii': 2, 'iii': 3, 'iv': 4, 'v': 5,
    'vi': 6, 'vii': 7, 'viii': 8, 'ix': 9, 'x': 10,
    'xi': 11, 'xii': 12, 'xiii': 13, 'xiv': 14, 'xv': 15,
    'xvi': 16, 'xvii': 17, 'xviii': 18, 'xix': 19, 'xx': 20,
    'xxi': 21, 'xxii': 22, 'xxiii': 23, 'xxiv': 24, 'xxv': 25,
    'xxvi': 26, 'xxvii': 27, 'xxviii': 28, 'xxix': 29, 'xxx': 30,
}


_STRICT_ROMAN_LABEL_RE = re.compile(
    r'^(?=[mdclxvi])m*(?:c[md]|d?c{0,3})(?:x[cl]|l?x{0,3})(?:i[xv]|v?i{0,3})$',
    re.IGNORECASE,
)


def _normalize_roman_key(num_str: str) -> str:
    """将纯罗马数字表号 (如 'ii', 'iv', 'xii') 映射为阿拉伯数字字符串，用于跨格式表号匹配。"""
    s = (num_str or "").strip().lower()
    if s in _ROMAN_NUMERAL_MAP:
        return str(_ROMAN_NUMERAL_MAP[s])
    return s


def _is_valid_canon_num_key(num: str) -> bool:
    if not num:
        return False
    if _STRICT_ROMAN_LABEL_RE.match(num):
        return num.lower() in _ROMAN_NUMERAL_MAP
    return bool(re.match(
        r'^(?:\d+(?:[\.\-_]\d+)*(?:[a-z]|\([a-z0-9]+\)|（[a-z0-9]+）)?|[a-z][\.\-_]?\d+(?:[\.\-_]\d+)*|[a-z](?:\([a-z0-9]+\))?)$',
        num,
        re.IGNORECASE,
    ))


def canonicalize_table_label_key(raw_label: str) -> Optional[Tuple[str, str]]:
    """
    将中英文、中文数字及罗马数字表号映射为统一规范键 `(category, num_key)`，用于双语同页去重与跨语言表号核验。
    示例：
      - '表3' / 'Table 3' / '表三' / 'Table III' -> ('main', '3')
      - '表3.13' / 'Table 3.13' -> ('main', '3.13')
      - '表3-13' / 'Table 3-13' -> ('main', '3-13')
      - '附表1' / 'Table S1' / 'Supplementary Table 1' -> ('supp', '1')
      - '附录表1' / 'Table A1' / 'Appendix Table 1' -> ('app', '1')
    """
    fmt = format_table_label(raw_label)
    if not fmt:
        return None
    s = fmt.strip()

    m_supp = re.match(
        r'^(?:(?:Supplementary|Supplemental)\s+Table\s+S?|Table\s+S|附表\s*S?|补充表\s*S?)(.+)$',
        s,
        re.IGNORECASE,
    )
    if m_supp:
        num = _normalize_roman_key(re.sub(r'\s+', '', m_supp.group(1)).lower())
        if _is_valid_canon_num_key(num):
            return ('supp', num)
        return None

    m_app = re.match(
        r'^(?:Appendix\s+Table\s+A?|Table\s+A|附录表\s*A?)(.+)$',
        s,
        re.IGNORECASE,
    )
    if m_app:
        num = _normalize_roman_key(re.sub(r'\s+', '', m_app.group(1)).lower())
        if _is_valid_canon_num_key(num):
            return ('app', num)
        return None

    m_ext = re.match(
        r'^(?:Extended\s+Data\s+Table\s+E?|Table\s+E)(.+)$',
        s,
        re.IGNORECASE,
    )
    if m_ext:
        num = _normalize_roman_key(re.sub(r'\s+', '', m_ext.group(1)).lower())
        if _is_valid_canon_num_key(num):
            return ('ext', num)
        return None

    m_main = re.match(r'^(?:Table\s+|表\s*)(.+)$', s, re.IGNORECASE)
    if m_main:
        num = _normalize_roman_key(re.sub(r'\s+', '', m_main.group(1)).lower())
        if _is_valid_canon_num_key(num):
            return ('main', num)

    return None


def table_labels_equivalent(label1: Optional[str], label2: Optional[str]) -> bool:
    """Return True if two table labels refer to the same canonical table (including bilingual Table N vs 表N)."""
    if not label1 or not label2:
        return False
    f1 = format_table_label(str(label1))
    f2 = format_table_label(str(label2))
    if not f1 or not f2:
        return False
    k1 = canonicalize_table_label_key(f1)
    k2 = canonicalize_table_label_key(f2)
    if k1 is not None and k2 is not None:
        return k1 == k2
    return f1.lower() == f2.lower()


_FULLWIDTH_LABEL_TRANS = str.maketrans(
    '０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ',
    '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz',
)


def format_table_label(raw_label: str) -> str:
    """
    规范化表号名称，严密保留并标准化文中的所有真实命名形式。
    支持罗马数字 (Table I/IV)、S-附表 (Table S1)、中文汉字 (表一/表三 -> 表1/表3)、章节多级表号以及严格剥离标题首词。
    """
    if not raw_label:
        return ""
    s = raw_label.strip().replace('\xa0', ' ').replace('\u3000', ' ').translate(_FULLWIDTH_LABEL_TRANS)
    # 折叠小型大写字母导致的拆字空格（如 GeoScienceWorld/Silverchair 的 "T ABLE 1" / "T A B L E 2"）
    s = re.sub(r'(?<![A-Za-z])T\s*A\s*B\s*L\s*E(?![A-Za-z])', 'Table', s, flags=re.IGNORECASE)
    s = re.sub(r'(?<![A-Za-z])T\s*A\s*B\s*\.(?![A-Za-z])', 'Tab.', s, flags=re.IGNORECASE)
    
    # 截断紧随在表号后面的标题部分（如 "Table 1. Description", "Table 1: Geological", "Table 1 - Summary", "Tab 1: Description", "表三、标题"）
    prefix_pat = r'^((?:Supplementary\s+Table|Supplemental\s+Table|Extended\s+Data\s+Table|Appendix\s+Table|TABLE|Table|Tab(?:\.|\b)|附表|附录表|补充表|表)\s*(?:' + TABLE_NUM_PART + r'(?:' + TABLE_SUB_SEP + TABLE_NUM_PART + r')*(?:\([a-zA-Z0-9]\)|（[a-zA-Z0-9]）|[a-zA-Z]\b)?))(?:[\.\:\：\—\–\、\s]+.*)?$'
    s = re.sub(prefix_pat, r'\1', s, flags=re.IGNORECASE).strip()

    # 1. 中文表号规范化（含中文大写/小写数字转阿拉伯数字：表一 -> 表1, 表三 -> 表3, 表一〇 -> 表10, 附表二 -> 附表2）
    m_cn = re.match(r'^(附表|附录表|补充表|表)\s*([A-Za-z0-9\u3007\u4e00-\u9fa5\u2160-\u217fIVXLCDMivxlcdm]+(?:\s*' + HYPHEN_CHARS + r'\s*[A-Za-z0-9\u3007\u4e00-\u9fa5\u2160-\u217fIVXLCDMivxlcdm]+)*(?:\([a-zA-Z0-9]\)|（[a-zA-Z0-9]）|[a-zA-Z])?)$', s, re.IGNORECASE)
    if m_cn:
        prefix, num = m_cn.groups()
        num_clean = re.sub(r'[\s\u2010\u2011\u2012\u2013\u2014\u2015—–_]', '-', num)
        num_clean = re.sub(r'-{2,}', '-', num_clean).strip('-')
        num_clean = _normalize_cn_numeral_segments(num_clean)
        return f"{prefix}{num_clean}"

    # 1b. 纯数字章节表号（如 4.9, 4.10, 4.11）
    m_num = re.match(r'^(\d+\.\d+(?:\.\d+)?)$', s)
    if m_num:
        return f"表{m_num.group(1)}"
        
    # 2. 英文表号规范化
    m_en = re.match(r'^(Supplementary\s+Table|Supplemental\s+Table|Extended\s+Data\s+Table|Appendix\s+Table|TABLE|Table|Tab(?:\.|\b))\s*([A-Za-z0-9IVXLCDMivxlcdm]+(?:[-—–._][A-Za-z0-9IVXLCDMivxlcdm]+)*(?:\([a-zA-Z0-9]\)|[a-zA-Z])?)$', s, re.IGNORECASE)
    if m_en:
        prefix, num = m_en.groups()
        num_clean = re.sub(r'[—–_]', '-', num)
        if prefix.upper() in ('TABLE', 'TABLE ', 'TAB.', 'TAB'):
            prefix_clean = 'Table'
        elif 'extended' in prefix.lower():
            prefix_clean = 'Extended Data Table'
        elif 'supplemental' in prefix.lower():
            prefix_clean = 'Supplemental Table'
        elif 'supplementary' in prefix.lower():
            prefix_clean = 'Supplementary Table'
        elif 'appendix' in prefix.lower():
            prefix_clean = 'Appendix Table'
        else:
            prefix_clean = re.sub(r'\s+', ' ', prefix).capitalize()
        return f"{prefix_clean} {num_clean}"
        
    return s


def make_unique_columns(cols: list) -> list:
    """
    确保 DataFrame 列名列表中的每个列名严格唯一，避免同名列导致的索引混乱或报错。
    若存在重复列名，按出现的先后顺序添加 _2, _3 等后缀。
    """
    seen = {}
    unique_cols = []
    for i, c in enumerate(cols):
        name = str(c).strip() if (c is not None and str(c).strip()) else f"Col_{i+1}"
        if name not in seen:
            seen[name] = 1
            unique_cols.append(name)
        else:
            seen[name] += 1
            unique_cols.append(f"{name}_{seen[name]}")
    return unique_cols


# ---------------------------------------------------------------------------
# 表格过滤
# ---------------------------------------------------------------------------

def _normalize_meta_text(val: object) -> str:
    """Normalize fullwidth ASCII/punctuation and special hyphens for metadata/prose detection."""
    if val is None:
        return ""
    import unicodedata as _ud
    s = _ud.normalize('NFKC', str(val))
    return s.replace('\u2043', '-').replace('\u2010', '-').replace('\u2011', '-').replace('\u2013', '-').replace('\u2014', '-').strip()


_SQUEEZED_NUM_PAT = re.compile(r'(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])')
_SQUEEZED_TOK_NUM_RE = re.compile(r'^[<>≤≥±~]?[-+]?\d+(?:\.\d+)?[%‰]?$')
_SQUEEZED_DATUM_JOIN_RE = re.compile(
    r'([-+]?\d+(?:\.\d+)?)\s*(?:±|\+/-|[~～–—]|to|至|×)\s*[-+]?\d+(?:\.\d+)?',
    re.IGNORECASE,
)
_SQUEEZED_SPACE_DASH_RE = re.compile(r'([-+]?\d+(?:\.\d+)?)\s+-\s+[-+]?\d+(?:\.\d+)?')


def _strip_single_datum_parens(text: str) -> str:
    """Remove parenthetical citations, counts, units, or single-interval annotations before squeeze check."""
    def _repl(m):
        inner = m.group(1)
        inner_c = _SQUEEZED_DATUM_JOIN_RE.sub(r'\1', _SQUEEZED_SPACE_DASH_RE.sub(r'\1', inner))
        inner_toks = [t.strip(',;[]') for t in inner_c.split()]
        num_cnt = sum(1 for t in inner_toks if _SQUEEZED_TOK_NUM_RE.match(t))
        if num_cnt <= 1 or re.search(r'(?:et\s+al\.?|(?:19|20)\d{2}[a-z]?|n\s*=)', inner, re.IGNORECASE):
            return ' '
        return m.group(0)
    return re.sub(r'\(([^()]{1,60})\)', _repl, text)


def _collapse_single_datum_expressions(nv: str) -> str:
    s = re.sub(r'(?:^|(?<=[\s/(]))([-+])\s+(?=\d)', r'\1', nv)
    s = _strip_single_datum_parens(s)
    s = _SQUEEZED_SPACE_DASH_RE.sub(r'\1', s)
    s = _SQUEEZED_DATUM_JOIN_RE.sub(r'\1', s)
    return _SQUEEZED_DATUM_JOIN_RE.sub(r'\1', s)


def is_table_squeezed(df) -> bool:
    """
    检测 DataFrame 是否存在列挤压问题（即因提取器列边界合并导致多个数值/元素挤入单个单元格，
    或因缺少横线导致多行数据被换行符打包进 1-2 个单元格）。
    """
    if df is None or getattr(df, 'empty', True) or getattr(df, 'shape', (0, 0))[1] == 0:
        return False
    for col_idx in range(df.shape[1]):
        col_vals = df.iloc[:, col_idx].dropna().astype(str).tolist()
        if not col_vals:
            continue
        norm_vals = [
            re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.', _normalize_meta_text(v).replace('\u2212', '-'))
            for v in col_vals
        ]
        squeezed_count = 0
        for nv in norm_vals:
            nv_s = _collapse_single_datum_expressions(nv)
            toks = [t.strip(',;()[]') for t in nv_s.split()]
            is_num_tok = [bool(_SQUEEZED_TOK_NUM_RE.match(t)) for t in toks]
            has_adj_nums = any(is_num_tok[i] and is_num_tok[i + 1] for i in range(len(is_num_tok) - 1))
            if len(col_vals) <= 2:
                if nv.count('\n') >= 2 and sum(1 for ln in nv.splitlines() if _SQUEEZED_NUM_PAT.search(ln)) >= 3:
                    return True
                if sum(is_num_tok) >= 4:
                    return True
            if has_adj_nums or sum(is_num_tok) >= 3:
                squeezed_count += 1
        if len(col_vals) >= 3 and (squeezed_count / len(col_vals)) >= 0.3:
            return True
    return False


_GARBLE_URL_DOI_RE = re.compile(r'(?:https?://\S+|www\.\S+|\b10\.\d{4,9}/\S+|\S+@\S+\.\S+|[A-Za-z0-9_]+=[%\w\-]+)', re.IGNORECASE)
_GARBLE_LATEX_SCRIPT_RE = re.compile(r'[_^]\{([^{}]*)\}')
_EXT_GARBLE_SYMS = frozenset('!#$%&;<>?@[\\]^`{|}~')
_SYMBOL_FONT_UNIT_PUA = frozenset({
    '\uf06d', '\uf0b0', '\uf0b1', '\uf0b4', '\uf0a3', '\uf0b3', '\uf02d', '\uf0ae',
    '\uf028', '\uf029', '\uf02b', '\uf02f', '\uf03c', '\uf03d', '\uf03e', '\uf05b',
    '\uf05d', '\uf07e', '\uf0b9', '\uf0bb',
})

_SPLIT_SHORT_VALID_WORDS = frozenset({
    'a', 'an', 'the', 'and', 'or', 'in', 'on', 'at', 'to', 'by', 'of', 'for', 'is', 'as', 'no', 'so', 'up',
    'we', 'he', 'it', 'do', 'go', 'be', 'if', 'my', 'me', 'us', 'are', 'was', 'not', 'but', 'all', 'can',
    'had', 'has', 'its', 'may', 'new', 'one', 'our', 'out', 'per', 'see', 'two', 'use', 'way', 'who', 'low',
    'old', 'red', 'wet', 'dry', 'big', 'top', 'end', 'age', 'ore', 'gas', 'oil', 'mud', 'bed', 'cut', 'dip',
    'ppm', 'ppb', 'wt', 'avg', 'min', 'max', 'std', 'dev', 'var', 'val', 'num', 'row', 'col', 'obs', 'ref',
    'fig', 'tab', 'map', 'run', 'set', 'sum', 'log', 'ph', 'eh', 'au', 'ag', 'cu', 'pb', 'zn', 'sb', 'as',
    'fe', 'hg', 'co', 'ni', 'cr', 'mn', 'mg', 'ca', 'na', 'al', 'si', 'ti', 'ba', 'sr', 'rb', 'cs', 'zr',
    'hf', 'nb', 'ta', 'th', 'la', 'ce', 'pr', 'nd', 'sm', 'eu', 'gd', 'tb', 'dy', 'ho', 'er', 'tm', 'yb',
    'lu', 'bi', 'mo', 'sn', 'se', 'te', 'pt', 'pd', 'py', 'qz', 'gn', 'sp', 'cp', 'po', 'ap', 'bt', 'ms',
    'pl', 'kf', 'ep', 'cal', 'dol', 'ank', 'brt', 'fl', 'via', 'vs', 'non', 'sub', 'pre', 'syn', 'post',
    'mid', 'geo', 'sem', 'edx', 'xrf', 'xrd', 'icp', 'bar', 'km', 'cm', 'mm', 'um', 'nm', 'ma', 'ga', 'ka',
    'day', 'yr', 'yrs', 'yes', 'off', 'etc', 'est', 'act', 'alt', 'mod', 'rel', 'pit', 'raw', 'bad',
    'high', 'rich', 'poor', 'fine', 'thin', 'deep', 'wide', 'type', 'zone', 'vein', 'rock', 'host', 'core',
    'rim', 'bulk', 'pure', 'mean', 'mode', 'mass', 'peak', 'band', 'grain', 'size', 'area', 'site', 'spot',
})
_SPLIT_DOMAIN_LOWER_TOKENS = frozenset({
    'nd', 'bdl', 'tr', 'na', 'nil', 'qtz', 'qz', 'py', 'gn', 'sp', 'cp', 'po', 'stib', 'stb', 'sph', 'gal',
    'cc', 'cal', 'dol', 'ank', 'brt', 'fl', 'chl', 'ser', 'ms', 'bt', 'pl', 'kf', 'ep', 'km', 'cm', 'mm',
    'um', 'nm', 'ml', 'kg', 'mg', 'ppm', 'ppb', 'wt', 'ma', 'ga', 'ka', 'yrs', 'yr', 'vs', 'et', 'al', 'etc',
    'sb', 'pb', 'zn', 'fe', 'cu', 'as', 'ag', 'au', 'hg', 'bi', 'sn', 'mo', 'se', 'te', 'co', 'ni', 'cr',
    'mn', 'ca', 'si', 'ti', 'ba', 'sr', 'rb', 'cs', 'zr', 'hf', 'nb', 'ta', 'th', 'la', 'ce', 'pr', 'sm',
    'eu', 'gd', 'tb', 'dy', 'ho', 'er', 'tm', 'yb', 'lu', 'st', 'rd',
})
_SPLIT_BOUND_SUFFIX_RE = re.compile(
    r'^(?:izations?|isations?|ifications?|ations?|tions?|sions?|zations?|utions?|gations?|cations?|tations?|lations?|nations?|rations?|'
    r'ments?|ness(?:es)?|ities|icity|ically|ical|ological|ologies|ology|graphy|metry|scopy|'
    r'ings?|ated|ating|ized|izing|ised|ising|able|ible|ance|ence|eral|ntal|alogical|aracterization|'
    r'inued|ectral|eposit|cation|lution|mages|pots|irms|ther|ich|ium|eously|ively|ously|ally|'
    r'ed|es|er|ers|est|ism|ist|ists|oids?|ites?|ize|ise|ures?)$'
)
_SPLIT_IMPOSSIBLE_ONSET_RE = re.compile(
    r'^(?:nt|nd|mp|ld|lt|lf|lk|lm|lp|ls|rb|rc|rd|rf|rg|rk|rl|rm|rn|rp|rs|rt|rv|rz|'
    r'sb|sd|sg|sr|sv|tl|tn|tm|ts|tz|ct|pt|ft|xt|ck|cs|ps|mn|bn|gn|pn|kn|'
    r'x[bcdfghjklmnpqrstvwxz]|xam|rld|lve|lci|lfe|mbi|nfo|nly|nve|rke|rme|rro|rso|tio|tiv|tral)'
)
_SPLIT_THREE_CONS_RE = re.compile(r'^[bcdfghjklmnpqrstvwxz]{3,}')
_SPLIT_VALID_THREE_CONS_RE = re.compile(r'^(?:str|spr|scr|spl|shr|thr|squ|sch|sph|chr|chl|phr|pht)')
_SPLIT_VALID_Y_SHORT = frozenset({'by', 'my', 'fly', 'dry', 'cry', 'try', 'fry', 'sky', 'shy', 'why', 'spy', 'ply', 'sly', 'pry', 'wry', 'sty', 'rye'})
_SCI_DATA_CELL_RE = re.compile(
    r'^(?:[<>≤≥±~]?\s*[−\-–+]?\d+(?:\.\d+)?(?:\s*(?:[±/–\-~至]|to)\s*[−\-–+]?\d+(?:\.\d+)?)?\s*(?:[%‰]|ppm|ppb|wt%|Ma|Ga|ka|°C|m|km|cm|mm|g|kg)?|n\.?d\.?|b\.?d\.?l?\.?|NA)$',
    re.IGNORECASE,
)
_EN_PROSE_STOPWORDS = frozenset({
    'the', 'of', 'in', 'and', 'to', 'for', 'with', 'by', 'from', 'on', 'at', 'as', 'is', 'are', 'was',
    'were', 'that', 'which', 'this', 'these', 'an', 'be', 'have', 'has', 'had', 'can', 'also', 'its',
    'their', 'our', 'we', 'based',
})


def _norm_sci_cell(val: object) -> str:
    s = _normalize_meta_text(val).replace('\u2212', '-').lstrip("'").strip()
    s = re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.', s)
    return re.sub(r'(?:^|(?<=[\s/]))([-+])\s+(?=\d)', r'\1', s)


def is_font_garbled_dataframe(df) -> bool:
    """
    Detect font-encoding garble in extracted DataFrames:
    - C0 control chars, U+FFFD replacement chars, pdfplumber (cid:N), dense PUA sequences
    - ASCII-shifted / sequential Type1 subset glyph mojibake (without C0/PUA codepoints).
    """
    if df is None or getattr(df, 'empty', True):
        return False
    texts = []
    for c in getattr(df, 'columns', []):
        cs = str(c).strip() if c is not None else ''
        if cs and not re.match(r'^(?:Col_?\d+|Column_?\d+|Unnamed(?:\s*[:_]\s*\d+)?|\d+)$', cs, re.IGNORECASE):
            texts.append(cs)
    for v in df.values.flatten():
        if v is not None:
            vs = str(v).strip()
            if vs and vs.lower() not in ('nan', 'none'):
                texts.append(vs)
    if not texts:
        return False

    joined = '\n'.join(texts)
    if len(re.findall(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', joined)) >= 2:
        return True
    if joined.count('\ufffd') >= 2:
        return True
    if len(re.findall(r'\(cid:\d+\)', joined)) >= 2:
        return True
    pua_chars = re.findall(r'[\ue000-\uf8ff]', joined)
    if pua_chars:
        non_unit_pua = [ch for ch in pua_chars if ch not in _SYMBOL_FONT_UNIT_PUA]
        if non_unit_pua:
            non_unit_joined = ''.join(ch for ch in joined if ch not in _SYMBOL_FONT_UNIT_PUA)
            if len(set(non_unit_pua)) >= 3 or len(non_unit_pua) >= 4 or re.search(r'[\ue000-\uf8ff]{3,}', non_unit_joined):
                return True

    asc_run_cells = 0
    moji_cells = 0
    moji_tokens = 0

    def _is_asc_garble_run(run_s: str) -> bool:
        if len(run_s) < 4:
            return False
        has_alpha = any(ch.isalpha() for ch in run_s)
        has_punct = any(not ch.isalnum() for ch in run_s)
        if has_punct and (has_alpha or any(ch in ':;<=>?@[\\]^`{|}~#$%&()*+' for ch in run_s)):
            return True
        if run_s.isalpha() and len(run_s) >= 5:
            return True
        return False

    for t in texts:
        cleaned = _GARBLE_LATEX_SCRIPT_RE.sub(r'\1', _GARBLE_URL_DOI_RE.sub(' ', t))
        cell_has_asc = False
        cell_has_moji = False
        for tok in cleaned.split():
            if re.match(r'^[<>≤≥~±]?\s*[-+]?\d+(?:\.\d+)?%?(?:\s*[~～\-–—±]\s*[-+]?\d+(?:\.\d+)?%?(?:\(\d+\))?)+$', tok):
                continue
            run = ''
            for ch in tok:
                if 0x21 <= ord(ch) <= 0x7E:
                    if not run:
                        run = ch
                    elif ord(ch) - ord(run[-1]) == 1:
                        run += ch
                    else:
                        if _is_asc_garble_run(run):
                            cell_has_asc = True
                        run = ch
                else:
                    if _is_asc_garble_run(run):
                        cell_has_asc = True
                    run = ''
            if _is_asc_garble_run(run):
                cell_has_asc = True

            tok_clean = re.sub(r'\[\d+(?:[,\-–]\d+)*\]', '', tok)
            tok_clean = re.sub(r'%o\b', '‰', tok_clean)
            tok_clean = re.sub(r'\(\s*[<>=≤≥]?\s*[-+]?\d+(?:\.\d+)?%?(?:\s*[–\-~]\s*[-+]?\d+(?:\.\d+)?%?)?\s*\)', '', tok_clean)
            if not tok_clean or re.match(r'^(?:\*{1,4}|~{1,4}|10\^[-+]?\d+|(?:[A-Z]&[A-Z])|p\s*[<>]\s*0\.\d+|\^#|\{\})$', tok_clean, re.IGNORECASE):
                continue
            sandwiched = bool(re.search(
                r'(?:[A-Za-z0-9][!#$\\`{}][A-Za-z0-9]|[A-Za-z][|][A-Za-z0-9]|[A-Za-z0-9][|][A-Za-z]|[A-Za-z][%?][0-9]|[0-9][%?][A-Za-z])',
                tok_clean,
            ))
            tok_no_sep = tok_clean.strip('.,;:!?*()[]"\'')
            distinct_weird = {ch for ch in tok_no_sep if ch in _EXT_GARBLE_SYMS} - {';', '%', '^', '{', '}'}
            if '!' in tok_no_sep and tok_no_sep.count('!') >= 2:
                distinct_weird.add('!dup')
            if '%' in tok_no_sep and re.search(r'(?:^[%!]|[!/]%|[%!]{2,})', tok_no_sep):
                distinct_weird.add('%bad')
            if sandwiched or len(distinct_weird) >= 2:
                cell_has_moji = True
                moji_tokens += 1
        if cell_has_asc:
            asc_run_cells += 1
        if cell_has_moji:
            moji_cells += 1

    return bool(
        asc_run_cells >= 2
        or (moji_cells >= 2 and moji_tokens >= 3)
        or (asc_run_cells >= 1 and moji_cells >= 1)
    )


def _is_midword_split_pair(s1: str, s2: str) -> bool:
    s1r = s1.rstrip()
    s2l = s2.lstrip()
    if not s1r or not s2l or not s1r[-1].isalpha() or not s2l[0].islower():
        return False
    if re.search(r'(?:https?://|www\.|@)', s1r) or re.search(r'(?:https?://|www\.|@)', s2l):
        return False
    m1 = re.search(r'([A-Za-z]+)$', s1r)
    m2 = re.match(r'^([a-z]+)', s2l)
    if not m1 or not m2:
        return False
    lw, rw = m1.group(1), m2.group(1)
    if len(lw) + len(rw) < 3 or rw in _SPLIT_DOMAIN_LOWER_TOKENS:
        return False
    is_single_code_cell = (s1r == lw and len(lw) <= 2)
    is_num_unit_tail = bool(len(lw) == 1 and re.search(r'\d[\s\xa0\u2009]+[A-Za-z]$', s1r))
    if len(rw) == 1 and rw != 'a':
        return True
    if not re.search(r'[aeiouy]', rw):
        return True
    if re.match(r'^[bcdfghjklmnpqrstvwxz]{1,2}y$', rw) and rw not in _SPLIT_VALID_Y_SHORT:
        return True
    if _SPLIT_IMPOSSIBLE_ONSET_RE.match(rw):
        return True
    if _SPLIT_THREE_CONS_RE.match(rw) and not _SPLIT_VALID_THREE_CONS_RE.match(rw):
        return True
    if _SPLIT_BOUND_SUFFIX_RE.match(rw):
        return True
    if not is_single_code_cell and not is_num_unit_tail:
        if len(lw) <= 2 and lw.lower() not in _SPLIT_SHORT_VALID_WORDS:
            return True
        if len(lw) >= 4 and len(rw) >= 3 and lw.lower().endswith('i') and lw.lower() not in {
            'anti', 'mini', 'semi', 'multi', 'poly', 'fungi', 'cacti', 'radii', 'alkali', 'nuclei', 'taxi', 'ski',
        }:
            return True
        if len(lw) >= 3 and len(rw) >= 3 and lw.lower().endswith('v') and lw.lower() not in {'rev', 'spiv', 'ev'}:
            return True
        if (
            len(lw) <= 4
            and lw.endswith(('ch', 'wh', 'qu', 'sh', 'th'))
            and lw.lower() not in {
                'which', 'such', 'much', 'rich', 'with', 'both', 'path', 'bath', 'math',
                'high', 'fish', 'wash', 'mesh', 'ash', 'rush', 'push', 'depth', 'width',
                'north', 'south', 'earth', 'month', 'smith', 'worth',
            }
        ):
            return True
    return False


_PROSE_HDR_LEADING_RE = re.compile(
    r'^(?:[-+±~*·•,.;:!?，。；：！？、)）\]】]|(?:（|\()\s*\d+(?:\s*[）)]|\s+)|[-+±~]\s*\d+|\d+(?:\.\d+)?\s+[\u4e00-\u9fff])'
)
_CN_PROSE_HDR_CLAUSE_RE = re.compile(
    r'(?:的有效|的形式|存在于|以.{1,8}形式|表明|认为|显示|导致|具有|位于|处于|因此|由于|以及|之间|之一|并且|而且|虽然|但是|可以|通过|从而|相对(?:较低|较高)|(?:进入|包括|来自|约束|研究)$)'
)


def _is_prose_fragment_header(col_text: str) -> bool:
    """Return True if a column header resembles a prose/formula fragment rather than a clean column label."""
    if col_text is None:
        return False
    hs = _normalize_meta_text(col_text)
    if not hs:
        return False
    if any(p in hs for p in ('。', '；', ';', '，', '！', '？', '\n')) or re.search(r',\s*[\u4e00-\u9fff]{2,}', hs):
        return True
    if _PROSE_HDR_LEADING_RE.match(hs):
        return True
    hs_compact = re.sub(r'\s+', '', hs)
    if _CN_PROSE_HDR_CLAUSE_RE.search(hs_compact):
        return True
    if len(hs_compact) > 8 and '的' in hs_compact and not re.search(r'(?:特征|组合|关系|类型|分布|划分|年代|成因|作用|影响|演化|成分|性质|产状)$', hs_compact):
        return True
    return False


def is_midword_split_prose_table(df) -> bool:
    """
    Detect prose/figure pseudo-tables created when text-strategy extractors slice
    multi-column prose paragraphs (English, fullwidth ASCII, or Chinese) across column boundaries.
    """
    if df is None or getattr(df, 'empty', True) or df.shape[1] < 2 or df.shape[0] < 3:
        return False
    non_empty = []
    for v in df.values.flatten():
        if v is not None:
            vs = _normalize_meta_text(v)
            if vs and vs.lower() not in ('nan', 'none'):
                non_empty.append(vs)
    if not non_empty:
        return False
    sci_num_ratio = sum(1 for v in non_empty if _SCI_DATA_CELL_RE.match(_norm_sci_cell(v))) / len(non_empty)
    if sci_num_ratio >= 0.15:
        return False

    rows_to_check = []
    hdrs = [_normalize_meta_text(c) if c is not None else '' for c in df.columns]
    hdr_levels = [re.split(r'\s*>\s*', h) for h in hdrs]
    max_lvls = max((len(x) for x in hdr_levels), default=1)
    for lv in range(max_lvls):
        row_lv = []
        for x in hdr_levels:
            val = x[lv].strip() if lv < len(x) else ''
            if re.match(r'^(?:Col_?\d+|Column_?\d+|Unnamed(?:\s*[:_]\s*\d+)?)$', val, re.IGNORECASE):
                val = ''
            row_lv.append(val)
        rows_to_check.append(row_lv)
    for r in range(df.shape[0]):
        rows_to_check.append([
            _normalize_meta_text(df.iat[r, c]) if df.iat[r, c] is not None and str(df.iat[r, c]).strip().lower() not in ('nan', 'none') else ''
            for c in range(df.shape[1])
        ])

    split_count = 0
    split_rows = 0
    hyphen_wraps = 0
    fig_hits = 0
    cn_split_rows = 0
    cn_prose_rows = 0
    cn_punct_frag_cells = 0
    for r_vals in rows_to_check:
        non_e = [(c, v) for c, v in enumerate(r_vals) if v]
        if not non_e:
            continue
        row_has_split = False
        row_has_cn_split = False
        rebuilt = []
        for idx_p, (c, v) in enumerate(non_e):
            if re.fullmatch(r'[\s,.;:!?()\[\]，。；：！？（）【】、]+', v) or re.match(r'^[)）\]][,.;:，。；：]*$', v):
                cn_punct_frag_cells += 1
            if idx_p > 0:
                prev_c, prev_v = non_e[idx_p - 1]
                if c - prev_c <= 2 and _is_midword_split_pair(prev_v, v):
                    split_count += 1
                    row_has_split = True
                    rebuilt[-1] = rebuilt[-1] + v
                    continue
                if c - prev_c <= 2:
                    pv_s, v_s = prev_v.rstrip(), v.lstrip()
                    if pv_s and v_s and re.match(r'[\u4e00-\u9fff]', pv_s[-1]) and re.match(r'[\u4e00-\u9fff，。；：）,:;)]', v_s[0]):
                        if (
                            pv_s[-1] in '的了与和在是为对由被将把及于从向到而或来作'
                            or v_s[0] in '，。；：）,:;)'
                            or len(pv_s) == 1
                            or len(v_s) == 1
                        ):
                            row_has_cn_split = True
            rebuilt.append(v)
        if row_has_split:
            split_rows += 1
        if row_has_cn_split:
            cn_split_rows += 1
        if re.search(r'[A-Za-z]{2,}-$', non_e[-1][1]):
            hyphen_wraps += 1
        rebuilt_line = ' '.join(rebuilt)
        rebuilt_compact = re.sub(r'\s+', '', rebuilt_line)
        if re.match(r'^(?:Figure|Fig\.?|Plate|图|附图)\s*\d+[\.\:\s]', rebuilt_line, re.IGNORECASE):
            fig_hits += 1
        if (
            len(re.findall(r'[\u4e00-\u9fff]', rebuilt_compact)) >= 14
            and (
                '。' in rebuilt_compact
                or '；' in rebuilt_compact
                or ';' in rebuilt_compact
                or (
                    ('，' in rebuilt_compact or ',' in rebuilt_compact)
                    and bool(re.search(r'(?:的|了|表明|显示|认为|因此|由于|存在于|位于|主要|分布|组成|相对|导致)', rebuilt_compact))
                )
            )
            and sum(1 for _, vv in non_e if _SCI_DATA_CELL_RE.match(_norm_sci_cell(vv))) <= 1
        ):
            cn_prose_rows += 1

    if (split_count >= 4 and (split_rows / max(1, df.shape[0])) >= 0.15) or (
        split_count >= 2 and (hyphen_wraps >= 2 or fig_hits >= 1)
    ):
        return True

    # Chinese chopped-prose / running-header split grid detection (protects structured summary tables)
    hdrs_non_ph = [
        h for h in hdrs
        if h and not re.match(r'^(?:Col_?\d+|Column_?\d+|Unnamed(?:\s*[:_]\s*\d+)?)$', h, re.I)
    ]
    hdr_joined = re.sub(r'\s+', '', ' '.join(hdrs_non_ph))
    has_cn_running_hdr = bool(re.search(r'(?:等：|学报|：来自|图\s*\d+|研究$|约束$)', hdr_joined))
    has_clean_cn_hdrs = (
        not has_cn_running_hdr
        and not any(_is_prose_fragment_header(h) for h in hdrs_non_ph)
        and sum(1 for h in hdrs_non_ph if len(h) <= 18) >= max(2, int(df.shape[1] * 0.6))
        and any(kw in hdr_joined for kw in ('矿床', '样品', '样号', '矿物', '阶段', '编号', '测点', '同位素', '模型', '特征', '元素', '年龄', '规模', '岩性'))
    )
    if sci_num_ratio < 0.12 and not has_clean_cn_hdrs:
        if (cn_prose_rows >= 4 and (cn_prose_rows / max(1, df.shape[0])) >= 0.30) or (
            cn_split_rows >= 4 and (cn_split_rows / max(1, df.shape[0])) >= 0.25 and (cn_prose_rows >= 2 or cn_punct_frag_cells >= 2 or has_cn_running_hdr)
        ) or (
            has_cn_running_hdr and (cn_prose_rows >= 2 or cn_split_rows >= 2 or fig_hits >= 1)
        ):
            return True

    return False


def is_table_low_quality(df) -> bool:
    """
    检测 DataFrame 是否为低质量/损坏提取（如混入大量正文长句段落、章节标题、或有效数据极度稀疏）。
    支持 1 行表与单列表，避免对汇总行或键值表的形状误杀。
    """
    if df is None or df.empty or df.shape[0] < 1 or df.shape[1] < 1:
        return True

    if is_font_garbled_dataframe(df):
        return True

    if is_midword_split_prose_table(df):
        return True

    # 1. 检查是否混入了正文段落或论文元数据（基金项目、作者简介、章节标题等）
    article_metadata_kws = ['基金项目', '作者简介', '中图分类号', '文献标识码', '收稿日期', '通信作者', '引用格式', 'received:', 'accepted:', 'revised:']
    prose_pollution_count = 0
    
    # 检查表头是否属于合法的文本/描述型表格（通用科学表头保护，排除正文片段伪表头）
    _norm_hdrs = [_normalize_meta_text(c) for c in df.columns]
    _clean_hdrs = [h for h in _norm_hdrs if h and not _is_prose_fragment_header(h)]
    header_str = ' '.join(str(c) for c in df.columns).lower()
    _clean_header_str = ' '.join(_clean_hdrs).lower()
    is_valid_summary_table = (
        not any(_is_prose_fragment_header(h) for h in _norm_hdrs if h)
        and any(kw in _clean_header_str for kw in [
            '时间', '单位', '内容', '特征', '描述', '层位', '构造', '类型', '阶段', '矿物', '样品', '岩性', '年龄', '方法', '来源', '编号', '地点', '产状',
            'variable', 'parameter', 'description', 'definition', 'property', 'value', 'type', 'category', 'method', 'condition', 'name', 'unit',
            'assemblage', 'paragenesis', 'sequence', 'stage', 'stages', 'mineral'
        ])
    )
    
    for r in range(df.shape[0]):
        row_cells = [str(df.iat[r, c]).strip() for c in range(df.shape[1]) if str(df.iat[r, c]).strip() not in ['', 'nan', 'none']]
        row_str = ' '.join(row_cells)
        # 匹配论文元数据行
        if any(kw in row_str.lower() for kw in article_metadata_kws):
            prose_pollution_count += 1
            continue
        # 匹配章节标题（如 1.2 地质背景）：仅在单格或极窄行且首格自身即为章节编号+标题时触发，杜绝首列浮点数 + 次列中文矿物名被误杀
        if len(row_cells) <= 2 and row_cells and re.match(r'^\d+\.\d+(?:\.\d+)?\s+[\u4e00-\u9fa5]{2,}', row_cells[0]):
            prose_pollution_count += 1
            continue
        # 匹配大面积正文陈述句（整行只有 1 个单元格且包含句号长句）
        if len(row_cells) == 1 and len(row_str) >= 30 and '。' in row_str and not is_valid_summary_table:
            prose_pollution_count += 1
            continue
        # 匹配 [Image: ...] 占位伪表（常见于 MinerU 将插图+正文混切为 2 列）
        if df.shape[1] <= 3 and any(re.search(r'\[Image\s*:', str(c), re.I) for c in df.columns) and any('。' in v or len(v) >= 30 for v in row_cells):
            prose_pollution_count += 1
            continue

    # 只要包含 2 行以上论文正文/元数据污染行，且占比超过 30%，判定为污染表
    if prose_pollution_count >= 2 and (df.shape[0] <= 4 or prose_pollution_count / max(1, df.shape[0]) >= 0.3):
        return True

    # 1b. 双列/单列连续正文段落伪表及跨栏混吞整段正文拦截（保护结构化汇总表）
    if df.shape[1] <= 4 and df.shape[0] >= 4:
        _sci_num_cell_re = re.compile(
            r'^(?:[<>≤≥±~]?\s*[-+]?\d+(?:\.\d+)?(?:\s*(?:[±/–\-~至]\s*[-+]?\d+(?:\.\d+)?)?)?\s*(?:[%‰]|ppm|ppb|wt%|Ma|Ga|ka|°C)?)$',
            re.IGNORECASE,
        )
        _lower_start_re = re.compile(r'^[a-z][a-z\s,;(\-]{10,}')
        _trailing_break_re = re.compile(
            r'(?:[A-Za-z]-$|\b(?:the|a|an|of|to|in|for|and|or|by|with|from|on|at|as|is|are|was|were|that|which|this|these|their)$)'
        )
        _en_stop_re = re.compile(r'\b(?:the|of|in|and|to|for|with|from|that|this|these|were|was|are|is|have|has|had|which)\b', re.IGNORECASE)
        _norm_all_cells = [
            _normalize_meta_text(df.iat[r, c])
            for r in range(df.shape[0])
            for c in range(df.shape[1])
            if df.iat[r, c] is not None and str(df.iat[r, c]).strip().lower() not in ("", "nan", "none")
        ]
        if len(_norm_all_cells) >= 6:
            _tbl_sci_ratio = sum(1 for v in _norm_all_cells if _sci_num_cell_re.match(v)) / len(_norm_all_cells)
            if _tbl_sci_ratio < 0.55:
                for c_idx in range(df.shape[1]):
                    _c_hdr = _normalize_meta_text(df.columns[c_idx])
                    _c_hdr_stops = len(_en_stop_re.findall(_c_hdr))
                    _hdr_is_prose_or_ph = (
                        not _c_hdr
                        or bool(re.match(r'^(?:Col_?\d+|Column_?\d+|Unnamed(?:\s*[:_]\s*\d+)?|\d+)$', _c_hdr, re.I))
                        or len(_c_hdr) >= 40
                        or _c_hdr.endswith('-')
                        or (_c_hdr_stops >= 2 and len(_c_hdr.split()) >= 5)
                        or '。' in _c_hdr
                    )
                    if not _hdr_is_prose_or_ph:
                        continue
                    _c_vals = [
                        _normalize_meta_text(df.iat[r, c_idx])
                        for r in range(df.shape[0])
                        if df.iat[r, c_idx] is not None and str(df.iat[r, c_idx]).strip().lower() not in ("", "nan", "none")
                    ]
                    if len(_c_vals) >= 6:
                        _avg_c_len = sum(len(v) for v in _c_vals) / len(_c_vals)
                        _hyphen_cnt = sum(1 for v in _c_vals if len(v) >= 12 and v.rstrip().endswith('-'))
                        _trail_prep_cnt = sum(1 for v in _c_vals if len(v) >= 20 and _trailing_break_re.search(v))
                        _stop_prose_cnt = sum(
                            1 for v in _c_vals
                            if len(v.split()) >= 6 and len(_en_stop_re.findall(v)) >= 2
                        )
                        _wrap_hits = sum(
                            1 for v in _c_vals
                            if (len(v.split()) >= 3 and _lower_start_re.match(v) and (len(_en_stop_re.findall(v)) >= 1 or '.' in v or v.rstrip().endswith('-')))
                            or (len(v) >= 20 and _trailing_break_re.search(v))
                        )
                        _has_real_prose_breaks = (
                            _hyphen_cnt >= 2
                            or _trail_prep_cnt >= 2
                            or (_stop_prose_cnt >= 4 and _wrap_hits >= 3)
                        )
                        if (
                            _avg_c_len >= 26
                            and _has_real_prose_breaks
                            and (_tbl_sci_ratio < 0.25 or (_wrap_hits / len(_c_vals) >= 0.35 and df.shape[1] <= 3))
                        ):
                            return True

        if df.shape[1] <= 2 and len(_norm_all_cells) >= 6:
            num_cell_ratio = sum(1 for v in _norm_all_cells if _sci_num_cell_re.match(v)) / len(_norm_all_cells)
            if num_cell_ratio < 0.12:
                long_cells = [v for v in _norm_all_cells if len(v) >= 28]
                cn_sent_re = re.compile(r'[\u4e00-\u9fa5]{10,}.*[，。；]')
                cont_hits = sum(
                    1 for v in _norm_all_cells
                    if (_lower_start_re.match(v) and (len(_en_stop_re.findall(v)) >= 1 or '.' in v or v.rstrip().endswith('-')))
                    or (len(v) >= 25 and _trailing_break_re.search(v))
                    or (len(v) >= 28 and cn_sent_re.search(v))
                    or (len(v.split()) >= 6 and len(_en_stop_re.findall(v)) >= 2)
                )
                if len(long_cells) / len(_norm_all_cells) >= 0.45 and (cont_hits / len(_norm_all_cells)) >= 0.30:
                    return True
                # 中文窄列断行散文/标点碎片（如 162x2 正文段被折成短行含 （1）/（2）/。/；/，）
                _clean_sum_hdr = (
                    is_valid_summary_table
                    and not any(_is_prose_fragment_header(str(c)) or len(str(c)) > 25 for c in df.columns)
                )
                if df.shape[0] >= 6 and not _clean_sum_hdr:
                    _punct_frags = sum(1 for v in _norm_all_cells if re.fullmatch(r'[\s,.;:!?()\[\]，。；：！？（）【】、]+', v))
                    _row_joined_2c = [
                        re.sub(
                            r'\s+', '',
                            ' '.join(
                                _normalize_meta_text(df.iat[r, c])
                                for c in range(df.shape[1])
                                if df.iat[r, c] is not None and str(df.iat[r, c]).strip().lower() not in ("", "nan", "none")
                            )
                        )
                        for r in range(df.shape[0])
                    ]
                    _cn_clause_rows = sum(
                        1 for ln in _row_joined_2c
                        if len(re.findall(r'[\u4e00-\u9fff]', ln)) >= 6
                        and (
                            '。' in ln
                            or '；' in ln
                            or ';' in ln
                            or bool(re.search(r'[（(][1-9][）)]', ln))
                            or (('，' in ln or ',' in ln) and bool(re.search(r'(?:的|了|表明|显示|认为|因此|由于|存在|位于|相对|之间|以及)', ln)))
                        )
                    )
                    if (_cn_clause_rows >= 4 and _cn_clause_rows / max(1, df.shape[0]) >= 0.20) or (
                        _punct_frags >= 5 and _cn_clause_rows >= 2
                    ):
                        return True
                # 若表头含 [Image: ...] 占位符或第 2 列为全空 Col_2，且首列为含句号长句或超过 45% 长段正文，拦截
                has_img_placeholder_hdr = any(re.search(r'\[Image\s*:', str(c), re.I) for c in df.columns)
                if has_img_placeholder_hdr and (any('。' in v for v in _norm_all_cells) or len(long_cells) / len(_norm_all_cells) >= 0.5):
                    return True

    # 2. 检查是否有竖排文字拆行导致的碎片化（例如某列连续多行只有单个汉字且无其他有效列支撑）
    common_single_cn_tokens = {
        '金', '银', '铜', '铁', '铅', '锌', '钨', '锡', '钼', '锑', '汞', '砷', '硫', '碳', '氧', '硅', '铝', '钙', '镁', '钾', '钠',
        '是', '否', '有', '无', '高', '中', '低', '强', '弱', '大', '小', '优', '良', '差', '男', '女',
        '甲', '乙', '丙', '丁', '戊', '己', '庚', '辛', '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '东', '西', '南', '北',
    }
    total_cells = df.shape[0] * df.shape[1]
    non_empty = sum(1 for v in df.values.flatten() if v is not None and str(v).strip() and str(v).strip().lower() not in ['', 'nan', 'none'])
    if non_empty == 0:
        return True
    for c in range(min(3, df.shape[1])):
        col_vals = [str(df.iat[r, c]).strip() for r in range(df.shape[0]) if str(df.iat[r, c]).strip() not in ['', 'nan', 'none']]
        single_chars = [v for v in col_vals if len(v) == 1 and re.match(r'[\u4e00-\u9fa5]', v) and v not in common_single_cn_tokens]
        if len(single_chars) >= 6 and (len(single_chars) / max(1, len(col_vals)) >= 0.85) and (df.shape[1] <= 2 or (non_empty / max(1, total_cells)) < 0.35):
            return True

    # 3. 检查空单元格占比（稀疏度过高通常为错位散文或误切）
    # 豁免：化学元素分析表/同位素比值表/相关性与三角稀疏矩阵天然存在结构性空白
    geo_elem_pattern = r'\b(?:SiO2|TiO2|Al2O3|Fe2O3|FeO|MnO|MgO|CaO|Na2O|K2O|P2O5|LOI|Total|Fe|Cu|Pb|Zn|Au|Ag|Sb|As|Hg|W|Mo|Bi|Co|Ni|Cr|V|Ba|Sr|Rb|Cs|Zr|Hf|Nb|Ta|Th|U|La|Ce|Pr|Nd|Sm|Eu|Gd|Tb|Dy|Ho|Er|Tm|Yb|Lu|Y|REE|δ34S|δ18O|δ13C|δD|206Pb/204Pb|207Pb/204Pb|208Pb/204Pb|wt%|ppm|ppb|Ma|Ga|ka|测点|样品|矿物)\b'
    try:
        cfg = load_config()
        extra_domain_kws = cfg.get("DOMAIN_KEYWORDS", [])
        if extra_domain_kws:
            geo_elem_pattern = geo_elem_pattern[:-2] + '|' + '|'.join(re.escape(k) for k in extra_domain_kws) + r')\b'
    except Exception:
        pass
    col_str_joined = " ".join(str(c) for c in df.columns)
    is_geochem_table = bool(re.search(geo_elem_pattern, col_str_joined, re.IGNORECASE))

    if df.shape[0] >= 3 and df.shape[1] >= 3 and (non_empty / total_cells) < 0.25:
        # 通用科学稀疏矩阵保护：排除 ColN / Unnamed / 纯数字等无意义占位表头，防止散文/图例网格漏放
        sci_val_re = re.compile(
            r'^[<>≤≥±~]?\s*[-+]?\d+(?:\.\d+)?(?:\s*(?:[±/–\-~]\s*[-+]?\d+(?:\.\d+)?)?)?\s*(?:[%‰]|ppm|ppb|wt%|Ma|Ga|ka|°C)?$'
        )
        sci_num_cnt = sum(
            1 for v in df.values.flatten()
            if v is not None and sci_val_re.match(str(v).strip())
        )
        non_placeholder_headers = [
            str(c).strip() for c in df.columns
            if str(c).strip()
            and not re.match(r'^(?:Unnamed:\s*\d+|Col_?\d+|Column_?\d+|\d+)$', str(c).strip(), re.IGNORECASE)
        ]
        placeholder_ratio = 1.0 - (len(non_placeholder_headers) / max(1, df.shape[1]))
        if df.shape[1] >= 4 and placeholder_ratio >= 0.40 and sci_num_cnt < max(3, int(non_empty * 0.08)):
            return True
        if df.shape[1] >= 6 and placeholder_ratio >= 0.70 and (non_empty / total_cells) < 0.30:
            col0_prose_hits = sum(
                1 for r in range(df.shape[0])
                if df.iat[r, 0] is not None and str(df.iat[r, 0]).strip().lower() not in ('', 'nan', 'none') and (
                    '。' in str(df.iat[r, 0])
                    or len(re.findall(r'[\u4e00-\u9fa5]', str(df.iat[r, 0]))) >= 12
                )
            )
            if col0_prose_hits >= 3:
                return True
        if not (is_geochem_table or (sci_num_cnt >= 2 and len(non_placeholder_headers) >= 2 and (non_empty / total_cells) >= 0.08)):
            return True

    # 3b. 拦截超高稀疏单/双列图件/地质图 OCR 错切矩阵（如 325×2 地图标注碎片或 16×1 空行残片）
    if df.shape[1] <= 2 and df.shape[0] >= 8 and (non_empty / max(1, total_cells)) <= 0.25:
        sci_val_2c_re = re.compile(r'^[<>≤≥±~]?\s*[-+]?\d+(?:\.\d+)?(?:\s*(?:[±/–\-~]\s*[-+]?\d+(?:\.\d+)?)?)?\s*(?:[%‰]|ppm|ppb|wt%|Ma|Ga|ka|°C)?$')
        sci_2c_cnt = sum(1 for v in df.values.flatten() if v is not None and sci_val_2c_re.match(str(v).strip()))
        if sci_2c_cnt / max(1, non_empty) < 0.15:
            return True

    # 4. 检查是否存在 100% 空白列（原生提取常见列切分损坏）
    if df.shape[1] > 3:
        all_empty_cols = 0
        for c in range(df.shape[1]):
            col_cells = [str(df.iat[r, c]).strip() for r in range(df.shape[0]) if str(df.iat[r, c]).strip() not in ['', 'nan', 'none']]
            if not col_cells:
                all_empty_cols += 1
        if all_empty_cols >= 2:
            return True

    # 5. 检查是否为散点图/直方图坐标轴与图表刻度残片（仅针对明确的坐标轴对比如 'δ34s (‰) vs'，严禁将 'et al., 20' 或 'wt% sio2' 等正常地球化学特征词判为残片）
    all_cells_flat = [str(df.iat[r, c]).strip() for r in range(df.shape[0]) for c in range(df.shape[1]) if str(df.iat[r, c]).strip() not in ['', 'nan', 'none']]
    all_str_concat = " ".join(all_cells_flat).lower()
    if any(kw in all_str_concat for kw in ['δ34s (‰) vs', 'watson et al 2006', 'tomkins et al']):
        has_named_header = any(
            bool(str(c).strip() and not str(c).startswith(('Unnamed', 'Col')) and not str(c).strip().isdigit())
            for c in df.columns
        )
        if not has_named_header and df.shape[0] <= 10 and (non_empty / max(1, total_cells)) < 0.45:
            return True

    # 6. 单列坍缩多列表/连续中文正文/坏损乱码检测：保留合法单列参数/序列清单（如 ["Param1", "Param2", "Param3"]），
    #    拦截多列坍缩表、连续中文长句、期刊页眉断裂块、PUA/C0 坏损文本以及小尺寸图比例尺残片
    if df.shape[1] == 1 and df.shape[0] >= 2:
        col0_vals = [
            str(df.iat[r, 0]).strip()
            for r in range(df.shape[0])
            if str(df.iat[r, 0]).strip() not in ('', 'nan', 'none')
        ]
        hdr0_str = str(df.columns[0]).strip()
        _all_1c_txt = hdr0_str + " " + " ".join(col0_vals)
        if (
            len(re.findall(r'[\ue000-\uf8ff\ufffd]', _all_1c_txt)) >= 2
            or len(re.findall(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', _all_1c_txt)) >= 2
        ):
            return True
        _hdr0_compact = re.sub(r'\s+', '', hdr0_str).lower()
        if ('\n' in hdr0_str and any(k in _hdr0_compact for k in ('学报', 'journal', 'reviews', 'bulletin'))) and any(
            '。' in v or len(v) >= 20 for v in col0_vals
        ):
            return True
        if len(col0_vals) >= 3:
            if is_table_squeezed(df):
                return True
            collapsed_rows = sum(
                1 for v in col0_vals
                if (len(v.split()) >= 5 and len(v) >= 28)
                or (len(re.findall(r'(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])', v)) >= 2 and len(v.split()) >= 3)
            )
            if collapsed_rows >= 3 and (collapsed_rows / len(col0_vals)) >= 0.45:
                return True
            cn_prose_1c = sum(
                1 for v in col0_vals
                if (
                    '。' in v
                    or '？' in v
                    or '！' in v
                    or (len(v) >= 22 and '，' in v and not re.match(r'^[\d\-+]', v))
                    or bool(re.search(r'(?:进行了|分析在|根据|由于|表明|可以|可知|显示|其中|本次研究|方面的研究|目前尚不|高低与|有关)', v))
                )
            )
            if (cn_prose_1c >= 2 and (cn_prose_1c / len(col0_vals)) >= 0.35) or cn_prose_1c >= 5:
                return True
            if (
                re.match(r'^(?:Table|Tab\.?|表)\s*\d+', hdr0_str, re.IGNORECASE)
                and len(hdr0_str) >= 25
                and sum(1 for v in col0_vals if len(v) >= 25 or len(v.split()) >= 4) >= max(2, int(len(col0_vals) * 0.4))
            ):
                return True
            if len(col0_vals) >= 15:
                _dec_1c_ratio = sum(1 for v in col0_vals if re.fullmatch(r'[-+]?\d+(?:\.\d+)?%?', v)) / len(col0_vals)
                _words_1c = re.findall(r'[A-Za-z]+', ' '.join(col0_vals).lower())
                if _dec_1c_ratio < 0.10 and len(_words_1c) >= max(20, len(col0_vals) * 2):
                    _sw_cnt = sum(1 for w in _words_1c if w in _EN_PROSE_STOPWORDS)
                    if _sw_cnt >= 8 and (_sw_cnt / len(_words_1c)) >= 0.16:
                        return True
            if len(col0_vals) >= 10 and (len(hdr0_str) <= 2 or re.match(r'^(?:Col_?\d+|Unnamed(?:\s*[:_]\s*\d+)?|\d+)$', hdr0_str, re.I)):
                _short_debris = sum(1 for v in col0_vals if len(v) <= 3)
                _dec_1c = sum(1 for v in col0_vals if re.fullmatch(r'[-+]?\d+\.\d+%?', v))
                if (_short_debris / len(col0_vals)) >= 0.65 and _dec_1c <= 1:
                    return True

    # 7. 图注 / 图例伪表过滤（如表头或首行直接为 "Fig. 3 A" / "图 5" / "Histograms of ..." / "Photomicrographs of ..." 且几乎无数据列）
    if df.shape[0] <= 8 or df.shape[1] == 1 or (df.shape[1] <= 4 and df.shape[0] <= 15):
        _top_check = [str(c).strip() for c in df.columns[:3]]
        for _ri in range(min(3, df.shape[0])):
            for _ci in range(min(3, df.shape[1])):
                _v = str(df.iat[_ri, _ci]).strip()
                if _v and _v.lower() not in ('nan', 'none'):
                    _top_check.append(_v)
        hdr_first = " ".join(_top_check)
        _has_fig_cue = bool(re.search(
            r'(?:^|\b)(?:Fig\.?\s*\d+\s*[A-Za-z]?|Figure\s*\d+|Plate\s*\d+|Histograms?\s+of|Photomicrographs?\s+of|Back-?scattered\s+electron\s+image)|(?:图|附图)\s*\d+',
            hdr_first,
            re.IGNORECASE,
        ))
        _has_1c_scale_hdr = (
            df.shape[1] <= 2
            and any(re.search(r'\b\d+\s*(?:cm|mm|μm|µm|um|nm)\b', str(c), re.I) for c in df.columns)
            and bool(re.search(r'(?:图|附图|Fig\.?|Figure|\([a-f]\)|（[a-f]）)', hdr_first, re.I))
        )
        _has_map_scale_legend = (
            not is_valid_summary_table
            and df.shape[1] <= 4
            and df.shape[0] <= 15
            and any(len(c) <= 20 and re.search(r'\b\d+\s*(?:km|cm|mm|μm|µm|um|nm)\b', c, re.I) for c in ([str(x).strip() for x in df.columns] + all_cells_flat[:8]))
            and any(re.match(r'^(?:Col_?\d+|Unnamed(?:\s*[:_]\s*\d+)?)$', str(c).strip(), re.I) for c in df.columns)
            and not any(re.fullmatch(r'[-+]?\d+\.\d+%?', v) for v in all_cells_flat)
        )
        if _has_fig_cue or _has_1c_scale_hdr or _has_map_scale_legend:
            num_cells = sum(1 for v in all_cells_flat if re.fullmatch(r'[-+]?\d+(?:\.\d+)?%?', v))
            if (num_cells / max(1, len(all_cells_flat))) < 0.15 and (df.shape[0] <= 8 or df.shape[1] == 1 or _has_map_scale_legend):
                return True

    # 7b. 版权声明/下载水印与极小 1 列比例尺残片拦截（如 (2,1) "© 2010 The Authors" / "py | 0 7 cm"）
    joined_all_low = (header_str + " " + all_str_concat).lower()
    if any(
        bp in joined_all_low
        for bp in (
            "this article was downloaded by",
            "reproduced with permission of the copyright owner",
            "further reproduction prohibited without permission",
        )
    ):
        return True
    if df.shape[1] <= 2 and df.shape[0] <= 3:
        _dec_cnt_sm = sum(1 for v in all_cells_flat if re.fullmatch(r'[-+]?\d+\.\d+%?', v))
        _has_scale_sm = any(re.search(r'\b\d+\s*(?:cm|mm|μm|um|nm)\b', v, re.I) for v in ([str(x) for x in df.columns] + all_cells_flat))
        _has_sci_hdr_sm = bool(re.search(r'(?:param|sample|mineral|element|component|parameter|样品|矿物|元素|参数|成分)', header_str, re.I))
        if _has_scale_sm and _dec_cnt_sm == 0 and not _has_sci_hdr_sm and len(all_cells_flat) <= 4:
            return True
    if df.shape[1] == 1 and df.shape[0] <= 3:
        if "©" in joined_all_low or "all rights reserved" in joined_all_low or "the authors" in joined_all_low:
            return True
        dec_cnt_1c = sum(1 for v in all_cells_flat if re.fullmatch(r'[-+]?\d+\.\d+%?', v))
        has_tbl_lbl = bool(
            hasattr(df, "attrs")
            and (
                TABLE_LABEL_RE.search(str(df.attrs.get("label", "") or ""))
                or TABLE_LABEL_RE.search(str(df.attrs.get("table_title", "") or ""))
            )
        )
        _hdr0_1c_s = str(df.columns[0]).strip()
        _is_ph_1c_hdr = bool(re.match(r'^(?:0|Col_?\d+|Unnamed(?:\s*[:_]\s*\d+)?)$', _hdr0_1c_s, re.I))
        _is_subfig_only = bool(all_cells_flat) and all(re.fullmatch(r'(?:\(?[a-fA-F]\)|（[a-fA-F]）)', v) for v in all_cells_flat)
        _is_journal_1c = bool(re.search(r'(?:第\s*\d+\s*卷|第\s*\d+\s*期|\d{4}\s*年\s*\d+\s*月|china\s+mining|vol\.?\s*\d+)', joined_all_low, re.I))
        if (not has_tbl_lbl or _is_ph_1c_hdr or _is_subfig_only or _is_journal_1c) and df.shape[0] <= 2:
            if dec_cnt_1c == 0 and len(all_cells_flat) <= 2:
                return True

    # 8. 目录页伪表过滤（仅限窄表 <=4 列：大量带点状引导线或章节编号+页码的行，且非定量数值表）
    if df.shape[1] <= 4 and df.shape[0] >= 3:
        toc_row_re = re.compile(
            r'(?:'
            r'(?:\.{3,}|…{2,}|·{3,})\s*\d{0,4}\s*$'
            r'|^(?:第[一二三四五六七八九十百]+[章节]|(?:\d+\.)+\d+\s+[\u4e00-\u9fa5A-Za-z])'
            r')'
        )
        row_strs_toc = [
            " ".join(
                str(df.iat[r, c]).strip()
                for c in range(df.shape[1])
                if df.iat[r, c] is not None and str(df.iat[r, c]).strip().lower() not in ('', 'nan', 'none')
            )
            for r in range(df.shape[0])
        ]
        non_empty_toc_rows = [s for s in row_strs_toc if s]
        if len(non_empty_toc_rows) >= 3:
            toc_hits = sum(1 for s in non_empty_toc_rows if toc_row_re.search(s))
            decimal_vals = sum(1 for v in all_cells_flat if re.fullmatch(r'[-+]?\d+\.\d+%?', v))
            if toc_hits >= 2 and (toc_hits / len(non_empty_toc_rows)) >= 0.35 and decimal_vals <= 1:
                return True

    # 9. 宽矩阵破碎正文段落伪表拦截（如 12x29 英文摘要/正文按词间距切碎，高空洞且充满介词/冠词短格）
    if df.shape[1] >= 8 and df.shape[0] >= 3:
        non_empty_wide = [
            str(df.iat[r, c]).strip()
            for r in range(df.shape[0])
            for c in range(df.shape[1])
            if df.iat[r, c] is not None and str(df.iat[r, c]).strip().lower() not in ('', 'nan', 'none')
        ]
        if non_empty_wide:
            fill_wide = len(non_empty_wide) / max(1, df.shape[0] * df.shape[1])
            sci_wide_cnt = sum(1 for v in non_empty_wide if _SCI_DATA_CELL_RE.match(_norm_sci_cell(v)))
            sci_wide_ratio = sci_wide_cnt / len(non_empty_wide)
            if fill_wide < 0.70 and sci_wide_ratio < 0.08:
                stop_cells = sum(
                    1 for v in non_empty_wide
                    if not _SCI_DATA_CELL_RE.match(_norm_sci_cell(v))
                    and len(v.split()) <= 3
                    and any(w.lower().strip('.,;:()') in _EN_PROSE_STOPWORDS for w in v.split())
                )
                if stop_cells >= max(8, df.shape[0]) and (stop_cells / len(non_empty_wide)) >= 0.20:
                    return True

    return False


def is_supplementary(title_or_label):
    if not title_or_label:
        return False
    s = str(title_or_label).strip()
    if re.search(
        r'(?:supplement|suppl\.?|supporting\s+info(?:rmation)?|appendix|extended\s+data\s+table|\badditional\s+(?:file|table|data|material)|\bsupp_|\b(?:table|tab\.?|表)\s*S\d+|附表|附录表|补充表)',
        s,
        re.IGNORECASE,
    ):
        return True
    # Strict case-sensitive identifiers for SI / ESM / standalone S1 labels (avoids Si_ppm or "Samples S1-S5")
    if re.search(r'(?:^|[\s/\\])(?:SI|ESM)[_\-\s](?:Table|Tab|\d|[A-Za-z])', s):
        return True
    if re.match(r'^\s*S\d+(?:[.\-]\d+)*\s*$', s):
        return True
    return False


def is_metadata_table(df):
    """
    Checks if a DataFrame represents literature metadata, citation info, or reference lists.
    Includes size/prose heuristics for general publisher pages (merged from general_html_extractor).
    避免误杀含“单位”(计量单位)列的数据表或文献计量学研究表。
    """
    metadata_keywords = [
        "收稿日期", "基金项目", "作者简介", "通信作者", "通讯作者",
        "中图分类号", "文献标志码", "文献标识码", "文章编号", "参考文献",
        "文献信息", "作者信息", "journal info", "copyright", "conflict of interest",
        "author", "authors", "email", "e-mail", "affiliation", "affiliations",
        "correspondence", "orcid", "contributor", "contributors", "doi",
        "published date", "publication date", "citation info", "document details",
        # CNKI 引文块关键词
        "题名", "出版机构", "出版年", "DOI码", "注册时间", "同方知网",
        "link.cnki.net", "kns.cnki.net", "中国知网", "手机知网",
        "以下是您获得的URL地址",
        # 摘要页元数据框关键词
        "摘要", "关键词", "版权", "目录", "outline", "table of contents",
        "点击次数", "下载次数", "引用次数", "被引次数",
        "摘要点击", "全文链接",
    ]
    
    # 仅用于特定结构检查的关键词（避免误杀含"单位"(计量单位)或"参考文献"数据列的正常数据表）
    col_only_keywords = {"作者", "参考文献", "references", "reference"}

    # 1. 严格多特征共现判定：单独一列"单位"绝对不构成元数据表（单位是常见物理量/计量单位列）
    col_set = set(str(c).lower().strip() for c in df.columns)
    row0_set = set()
    if len(df) >= 1 and all(re.match(r'^(?:\d+|Unnamed:\s*\d+)$', str(c).strip()) for c in df.columns):
        row0_set = set(str(v).lower().strip() for v in df.iloc[0].tolist())
    combined_hdr_set = col_set | row0_set
    if "作者" in combined_hdr_set and ("单位" in combined_hdr_set or "机构" in combined_hdr_set or "affiliation" in combined_hdr_set or "e-mail" in combined_hdr_set or "email" in combined_hdr_set):
        return True
    if "作者简介" in combined_hdr_set or "通讯作者" in combined_hdr_set or "通信作者" in combined_hdr_set:
        return True
    # 英文作者-机构-邮箱名单表 / CRediT 贡献角色表（机构邮编等含数字也不应逃逸）
    if (
        ({"author", "authors", "name"} & combined_hdr_set)
        and ({"affiliation", "affiliations", "lead role", "supporting role"} & combined_hdr_set)
        and ({"email", "e-mail", "correspondence", "lead role", "supporting role"} & combined_hdr_set)
    ):
        return True
    # Elsevier 首页空格分隔眉题/摘要伪表（如 "A R T I C L E  I N F O" / "a r t i c l e i n f o" 与 "A B S T R A C T"）
    has_explicit_tbl_attr = bool(
        hasattr(df, 'attrs') and (
            TABLE_LABEL_RE.search(str(df.attrs.get('label', '') or ''))
            or TABLE_LABEL_RE.search(str(df.attrs.get('table_title', '') or ''))
        )
    )
    if df.shape[1] <= 4 and not has_explicit_tbl_attr:
        probe_tokens = {re.sub(r'\s+', '', str(c)).lower() for c in df.columns if c is not None}
        for r in range(min(5, len(df))):
            for c in range(df.shape[1]):
                v_probe = str(df.iat[r, c] if df.iat[r, c] is not None else '').strip()
                if v_probe and v_probe.lower() not in ('nan', 'none'):
                    probe_tokens.add(re.sub(r'\s+', '', v_probe).lower())
        has_els_art_info = any('articleinfo' in tok for tok in probe_tokens)
        has_els_abstract = any(
            tok == 'abstract' or 'articlehistory' in tok or 'abstract:' in tok or 'correspondingauthor' in tok
            for tok in probe_tokens
        )
        if has_els_art_info and (has_els_abstract or df.shape[1] == 2):
            return True

    # 1b. 宽矩阵/多列首页摘要、关键词与作者单位网格拦截（含 postprocess_dataframe 提升为 '>' 多级表头后的形态）
    _fm_hdr_s = " ".join(str(c) for c in df.columns).lower()
    _fm_top_s = " ".join(
        str(v) for v in df.head(8).values.flatten()
        if v is not None and str(v).strip().lower() not in ("", "nan", "none")
    ).lower()
    _fm_combined = f"{_fm_hdr_s} {_fm_top_s}"
    _has_fm_abs_kw = bool(re.search(
        r'(?:\babstract\s*[:：]|\bkey\s*words?\s*[:：]|摘\s*要\s*[:：]|关\s*键\s*词\s*[:：]|about\s+the\s+(?:first\s+)?author\s*[:：])',
        _fm_combined,
    ))
    if _has_fm_abs_kw:
        _fm_non_empty = [
            str(v).strip() for v in df.values.flatten()
            if v is not None and str(v).strip().lower() not in ("", "nan", "none")
        ]
        _fm_sci_ratio = (
            sum(1 for v in _fm_non_empty if _SCI_DATA_CELL_RE.match(_norm_sci_cell(v))) / len(_fm_non_empty)
            if _fm_non_empty else 0.0
        )
        _fm_has_affil = bool(re.search(
            r'(?:\buniversity\b|\binstitute\b|\bacademy\b|\blaboratory\b|\bdepartment\b|\bministry\b|研究所|学院|大学|重点实验室)',
            _fm_combined,
        ))
        if _fm_sci_ratio < 0.12 and (df.shape[1] >= 6 or _fm_has_affil):
            return True
    # 摘要页引文卡片 / PDF 查看器元信息 UI / 附件列表框
    bib_card_hits = len(
        {"title", "authors", "journal", "volume", "issue", "date", "pages", "published date", "doi", "publisher"}
        & combined_hdr_set
    )
    if bib_card_hits >= 4 and df.shape[0] <= 3:
        return True
    if "zoom option" in combined_hdr_set and df.shape[1] == 1:
        return True
    if ({"filename", "file name"} & combined_hdr_set) and (
        {"description", "file size", "pdf version", "page count", "fast web view"} & combined_hdr_set
    ):
        return True
    # 期刊详情页复制引文 1x2 小框（含 "复制"/"copy" + "doi:" 或 "引用"）
    if df.shape[0] <= 2 and df.shape[1] <= 2 and not any(
        TABLE_LABEL_RE.search(str(getattr(df, 'attrs', {}).get(k, '') or '')) for k in ('label', 'table_title')
    ):
        flat_lower = " ".join(str(v).lower() for v in df.values.flatten() if v is not None)
        if ("doi:" in flat_lower or "引用" in flat_lower) and ("复制" in flat_lower or "copy" in flat_lower or len(df) == 1):
            return True

    # 参考文献列表伪表拦截（如单/双列内连续出现 "[1]包民伟... [J]" 或 "Author et al., 2015, 123-145"）
    if df.shape[1] <= 2 and df.shape[0] >= 2:
        row_texts = [
            " ".join(
                str(df.iat[r, c]).strip()
                for c in range(df.shape[1])
                if str(df.iat[r, c]).strip() not in ("", "nan", "none")
            )
            for r in range(df.shape[0])
        ]
        non_empty_rows = [rt for rt in row_texts if rt]
        if len(non_empty_rows) >= 2:
            bib_re = re.compile(
                r'(?:^\s*\[\d+\]\s*\S|\[[JMCDRP](?:/OL)?\]|et\s+al\.,?\s*(?:19|20)\d{2}.*\d+[-–]\d+)',
                re.IGNORECASE,
            )
            bib_hits = sum(1 for rt in non_empty_rows if bib_re.search(rt))
            if bib_hits >= 2 and (bib_hits / len(non_empty_rows)) >= 0.40:
                return True

    # 作者-单位角标映射表（如 ['邓昌州', '1'] / ['张嘉玮', '2,3,4 *']）
    if df.shape[1] == 2 and not any(
        TABLE_LABEL_RE.search(str(getattr(df, 'attrs', {}).get(k, '') or '')) for k in ('label', 'table_title')
    ):
        hdr0 = str(df.columns[0]).strip()
        hdr1 = str(df.columns[1]).strip()
        affil_idx_re = re.compile(r'^\d+(?:[,，、\s\-–]+\d+)*(?:\s*[*†‡§#])?$')
        col1_vals = [str(v).strip() for v in df.iloc[:, 1].tolist() if v is not None and str(v).strip()]
        col0_vals = [str(v).strip() for v in df.iloc[:, 0].tolist() if v is not None and str(v).strip()]
        if col1_vals and col0_vals and affil_idx_re.match(hdr1):
            all_col1_affil = all(affil_idx_re.match(v) for v in col1_vals)
            all_col0_names = not re.search(r'\d', hdr0) and len(hdr0) <= 30 and all(
                not re.search(r'\d', v) and len(v) <= 30 for v in col0_vals
            )
            if all_col1_affil and all_col0_names:
                return True

    header_col_strs = [str(c).strip() for c in df.columns]
    valid_summary_kws = [
        '矿床', '矿段', '矿区', '矿体', '年龄', '阶段', '样品', '样号', '矿物', '方法', '层位', '同位素', '特征', '年代', '定年',
        '地质', '地点', '蚀变', '围岩', '岩矿', '岩性', '测试对象', '测温', '包裹体', '测点', '点号', '元素', '氧化',
        '成矿', '期次', '名称', '坐标', '规模', '产状', '构造', '分布', '厚度', '脉体', '组合', '工作量', '工作项目',
        'deposit', 'age', 'sample', 'mineral', 'method', 'isotope', 'stage', 'dating', 'spot', 'lithology',
        'alteration', 'element', 'inclusion', 'ore', 'host rock', 'no.',
        'summary', 'comparison', 'parameter', 'variable', 'definition', 'property', 'value', 'type', 'category', 'description', 'unit',
        'condition', 'conditions', 'temperature', 'pressure', 'assemblage', 'characteristic', 'composition', 'feature', 'location', 'occurrence', 'physicochemical',
        '指标', '参数', '变量', '对比', '属性', '类型', '结果', '实验', '模型', '定义', '说明', '描述', '单位'
    ]
    try:
        cfg = load_config()
        extra_domain_kws = cfg.get("DOMAIN_KEYWORDS", [])
        if extra_domain_kws:
            valid_summary_kws.extend([str(k).lower() for k in extra_domain_kws])
    except Exception:
        pass

    def _split_header_parts(c_str: str):
        return [p.strip() for p in re.split(r'\s*>\s*|_', c_str) if p.strip()]

    has_prose_headers = any(
        bool(re.search(r'(?:进行了|分析在|根据|由于|表明|可以|可知|显示|其中|本次研究|实验室完|测试过程|目前尚不|方面的研究|通常是|这些矿床)', sub))
        or ('。' in sub)
        or (len(sub) > 30 and '，' in sub and not any(kw in sub.lower() for kw in valid_summary_kws))
        for c in header_col_strs
        for sub in (_split_header_parts(c) or [c])
    )

    has_explicit_table_label = bool(
        hasattr(df, 'attrs') and (
            TABLE_LABEL_RE.search(str(df.attrs.get('label', '') or '')) or
            TABLE_LABEL_RE.search(str(df.attrs.get('table_title', '') or ''))
        )
    )
    def _sub_matches_summary_kw(sub_s: str) -> bool:
        sl = sub_s.strip().lower()
        if not sl or len(sl) > 65:
            return False
        for kw in valid_summary_kws:
            if kw == sl:
                return True
            if kw.isascii():
                if re.search(r'\b' + re.escape(kw) + r'\b', sl):
                    return True
            elif kw in sl:
                return True
        return False

    is_col_summary_table = (
        not has_prose_headers
        and any(_sub_matches_summary_kw(sub) for c in header_col_strs for sub in (_split_header_parts(c) or [c]))
    )
    is_valid_summary_table = has_explicit_table_label or is_col_summary_table

    # 统计元数据列命中数（需多特征共现或强特征命中，防止单列 DOI/被引 误杀文献计量表）
    strong_metadata_hits = 0
    weak_metadata_hits = 0
    strong_metadata_kws = {"收稿日期", "基金项目", "作者简介", "通信作者", "通讯作者", "中图分类号", "文献标志码", "文献标识码", "文章编号", "同方知网", "link.cnki.net", "kns.cnki.net", "以下是您获得的URL地址"}
    
    for col in df.columns:
        col_str = _normalize_meta_text(col).lower()
        for kw in metadata_keywords:
            if kw in col_only_keywords:
                if kw in ("参考文献", "references", "reference") and (col_str == kw or col_str.startswith(kw)) and not is_col_summary_table:
                    if df.shape[1] <= 2:
                        return True
                    _ref_txt = _normalize_meta_text(" ".join(str(v) for v in df.values.flatten() if v is not None and str(v) != 'nan'))
                    _ref_sci_cnt = sum(1 for v in df.values.flatten() if v is not None and _SCI_DATA_CELL_RE.match(_norm_sci_cell(_normalize_meta_text(v))))
                    if _ref_sci_cnt / max(1, df.size) < 0.12 and (
                        len(re.findall(r'\[\d+\]|\b(?:19|20)\d{2}\b|doi\.org', _ref_txt, re.I)) >= 3
                        or not has_explicit_table_label
                    ):
                        return True
                continue
            if kw.isascii():
                hit = bool(re.search(r'\b' + re.escape(kw) + r'\b', col_str))
            else:
                hit = kw in col_str
            if hit:
                if kw in strong_metadata_kws:
                    strong_metadata_hits += 1
                else:
                    weak_metadata_hits += 1

    has_numbers = any(re.search(r'\d', str(v)) for v in df.values.flatten() if v is not None)
    if strong_metadata_hits >= 1 or (weak_metadata_hits >= 2 and (df.shape[0] <= 3 or not has_numbers)):
        return True

    # 3c. 过滤插图说明 / 图注（Fig. / Figure / 图 / 附图）：
    # 仅当表格窄小（列数 <= 2 且行数 <= 3）且无正规表号、表头或首格本身为长句图注时才判定为图注，杜绝数据格引用 "Fig. 1" / "图1" 时一票否决整表
    if not has_explicit_table_label and df.shape[1] <= 2 and df.shape[0] <= 3:
        top_cells_text = [str(col).strip() for col in df.columns]
        for r in range(min(2, len(df))):
            for c in range(min(2, len(df.columns))):
                val = str(df.iloc[r, c]).strip()
                if val and val != 'nan':
                    top_cells_text.append(val)
        for txt in top_cells_text:
            if len(txt) >= 15 and re.search(r'^(?:Fig(?:ure|\.)?|图\s*\d+|附图\s*\d+|Plate\s*\d+|Photo\s*\d+)\s*[:.\s\d]', txt, re.IGNORECASE):
                return True

    # 检查表头是否全部为页码与期刊运行眉题（如 216 F. An, Y. Zhu / Ore Geology Reviews）
    header_str = " ".join(str(c) for c in df.columns).lower()
    if any(kw in header_str for kw in ['ore geology reviews', 'geochimica', 'sciencedirect', 'journal of', 'mineralium deposita', 'economic geology', 'gsa bulletin']):
        if re.search(r'\b(?:19|20)\d{2}\b', header_str) and ('/' in header_str or 'vol.' in header_str or 'pp.' in header_str):
            # 如果下方前2行也没有正规科学列名，则判定为页眉/非数据表
            first_row_str = " ".join(str(x) for x in df.iloc[0]).lower() if len(df) > 0 else ""
            if any(kw in first_row_str for kw in ['fig.', 'figure', '图', 'table 1.', 'table 2.', 'table 3.']):
                return True

    has_col_summary_kw = is_col_summary_table
    # 3d. 过滤无编号文献列表 / 参考文献段落及资助-作者简介框（含全角字符与宽表多列引文块）
    all_table_text = _normalize_meta_text(" ".join(
        [str(c) for c in df.columns if c is not None]
        + [str(v) for v in df.values.flatten() if v is not None and str(v) != 'nan']
    ))
    all_table_low = all_table_text.lower()
    sci_num_re = re.compile(r'^(?:[<>≤≥±~]?\s*[-+]?\d+(?:\.\d+)?(?:\s*(?:[±/–\-~至]\s*[-+]?\d+(?:\.\d+)?)?)?\s*(?:[%‰]|ppm|ppb|wt%|Ma|Ga|ka|°C)?)$', re.IGNORECASE)
    _meta_non_empty = [_normalize_meta_text(v) for v in df.values.flatten() if v is not None and str(v).strip().lower() not in ('', 'nan', 'none')]
    numeric_count = sum(1 for v in _meta_non_empty if sci_num_re.match(_norm_sci_cell(v)))
    num_ratio = numeric_count / max(1, len(_meta_non_empty))

    if not has_col_summary_kw and num_ratio < 0.12:
        has_fund_grant = bool(re.search(r'(?:国家自然科学基金|重点项目|科研项目|联合资助|基金资助|资助项目)', all_table_text))
        has_author_email = bool(re.search(r'(?:e-?mail\s*[:：]|@[\w.\-]+)', all_table_low))
        bio_terms = sum(
            1 for bt in ('博士', '硕士', '教授', '副教授', '研究员', '高级工程师', '工程师', '研究方向', '工作方向', '年生', '出生')
            if bt in all_table_text
        )
        if (has_fund_grant and (has_author_email or bio_terms >= 1 or '资助' in all_table_text)) or (has_author_email and bio_terms >= 2):
            return True

    year_citations = len(re.findall(r'\b(?:19|20)\d{2}\b', all_table_text))
    et_al_hits = len(re.findall(r'\b(?:et\s+al\.|pp\.|vol\.|journal|thesis|dissertation|p\.\s*\d+|sssr|geophys\.|v\.\s*\d+)\b', all_table_text, re.IGNORECASE))
    bib_bracket_hits = sum(
        1 for v in _meta_non_empty
        if re.match(r'^\s*\[\d+\]\s*[A-Za-z\u4e00-\u9fff]', v)
    ) + sum(
        1 for c in df.columns
        if c is not None and re.match(r'^\s*\[\d+\]\s*[A-Za-z\u4e00-\u9fff]', _normalize_meta_text(c))
    )
    if (year_citations >= 5 or et_al_hits >= 3 or bib_bracket_hits >= 3 or '参考文献' in all_table_text) and not has_col_summary_kw and (
        (len(df) >= 4 and df.shape[1] <= 3)
        or (len(df) >= 2 and df.shape[1] <= 4 and et_al_hits >= 3 and year_citations >= 3)
        or (len(df) >= 2 and df.shape[1] <= 3 and year_citations >= 6 and ('doi.org' in all_table_low or 'http' in all_table_low or et_al_hits >= 1))
        or (len(df) >= 3 and num_ratio < 0.10 and year_citations >= 4 and (et_al_hits >= 2 or bib_bracket_hits >= 2 or 'doi.org' in all_table_low))
    ):
        if (numeric_count / max(1, df.size)) < 0.15:
            return True

    # 3e. 数值占比与多列散文/论文署名块检查：纯文字定性描述段落或稀疏作者署名伪表拦截
    total_cells = 0
    numeric_cells = 0
    long_prose_cells = 0
    for val in df.values.flatten():
        if val is None:
            continue
        val_str = _normalize_meta_text(val)
        if not val_str or val_str.lower() == 'nan':
            continue
        total_cells += 1
        is_cn_prose = (
            any(p in val_str for p in ['。', '！', '？']) or
            ('；' in val_str and not re.search(r'\d', val_str)) or
            bool(re.search(r'(?:进行了|分析在|根据|由于|表明|可以|可知|显示|其中|本次研究|实验室完|测试过程|目前尚不|方面的研究|通常是|这些矿床|综上所述)', val_str)) or
            (not is_col_summary_table and len(val_str) > 45 and '，' in val_str and bool(re.search(r'[\u4e00-\u9fa5]', val_str))) or
            (not is_col_summary_table and len(val_str) > 55 and re.search(r'[\u4e00-\u9fa5]{24,}', val_str))
        )
        is_en_prose = (len(val_str) > 30 and ' ' in val_str and ('.' in val_str or ';' in val_str))
        if is_cn_prose or is_en_prose:
            long_prose_cells += 1
        if re.search(r'[-+]?\d+(?:[.\-–～~±]\d+)?\s*(?:Ma|Ga|ka|ppm|ppb|‰|％|%|°C|bar|kbar|Mpa|Gpa)?', val_str):
            if re.search(r'\d+(?:\.\d+)?', val_str):
                numeric_cells += 1

    numeric_ratio = (numeric_cells / total_cells) if total_cells > 0 else 0.0
    prose_ratio = (long_prose_cells / total_cells) if total_cells > 0 else 0.0

    if has_prose_headers and not is_col_summary_table and numeric_ratio < 0.25:
        return True

    # 拦截作者署名/期刊引文宽表误吸（如 5TQGQI5D/表1: 多列稀疏矩阵含期刊名/单位/大量逗号署名且数值稀少）
    placeholder_hdr_cnt = sum(
        1 for c in header_col_strs
        if not c or c.isdigit() or re.match(r'^(?:Unnamed:\s*\d+|Col_?\d+|Column_?\d+)$', c, re.IGNORECASE)
    )
    comma_name_hdr_cnt = sum(1 for c in header_col_strs if c.endswith(',') or re.match(r'^[A-Za-z\-]+,?\s*\d*$', c))
    if df.shape[1] >= 6 and numeric_ratio < 0.15 and (
        (placeholder_hdr_cnt / max(1, df.shape[1])) >= 0.40
        or (comma_name_hdr_cnt >= 4 and (df.notna().sum().sum() / max(1, df.size)) < 0.30)
    ):
        if any(k in all_table_text.lower() for k in ('geology in china', 'acta petrologica', 'ore geology', 'university', 'institute', '大学', '研究所', '学院')):
            return True

    if df.shape[0] >= 3 and df.shape[1] >= 2 and total_cells > 0:
        if not is_col_summary_table:
            if prose_ratio >= 0.40 and (numeric_ratio < 0.15 or df.shape[1] <= 2):
                return True
            if prose_ratio > 0.25 and numeric_ratio < 0.15:
                return True
        elif prose_ratio >= 0.80 and numeric_ratio == 0 and df.shape[1] <= 2 and not has_explicit_table_label:
            return True
        named_cols = [c for c in df.columns if str(c).strip() and not str(c).strip().isdigit() and not re.match(r'^Col_?\d+$', str(c).strip(), re.I) and not str(c).startswith('Unnamed') and not str(c).startswith('_')]
        if len(named_cols) == 0 and prose_ratio > 0.20 and numeric_ratio < 0.15:
                return True

    # 2. Check first few rows (多特征共现与强特征命中，防止单行粘连页脚误杀多行真实数据表)
    text_content = ""
    strong_meta_row_count = 0
    head_rows = df.head(8)
    for idx, row in head_rows.iterrows():
        row_lower = " ".join(str(val) for val in row).lower()
        text_content += row_lower + " "
        if any((re.search(r'\b' + re.escape(kw) + r'\b', row_lower) if kw.isascii() else (kw in row_lower)) for kw in strong_metadata_kws):
            strong_meta_row_count += 1

    if strong_meta_row_count >= 1 and (df.shape[0] <= 3 or strong_meta_row_count / max(1, len(head_rows)) >= 0.5):
        return True

    content_weak_hits = 0
    for kw in metadata_keywords:
        if kw in col_only_keywords or kw in strong_metadata_kws:
            continue
        hit = bool(re.search(r'\b' + re.escape(kw) + r'\b', text_content)) if kw.isascii() else (kw in text_content)
        if hit:
            content_weak_hits += 1

    if content_weak_hits >= 3 and not is_valid_summary_table and (df.shape[0] <= 3 or not has_numbers):
        return True

    # 3. Check if it's a reference list (e.g. bibliography where first col has bracketed numbers like [1], [2])
    if len(df.columns) > 0:
        try:
            first_col = df.iloc[:, 0].dropna()
            if len(first_col) > 2:
                citation_rows = 0
                for val in first_col:
                    val_str = str(val).strip()
                    if val_str.startswith('[') and ']' in val_str:
                        # Simple check if there's a number inside brackets
                        inside = val_str[1:val_str.index(']')]
                        if inside.isdigit():
                            citation_rows += 1
                if (citation_rows / len(first_col)) > 0.5:
                    return True
        except Exception:
            pass

    # 3b. CNKI 引文块特征：单列表 + 行首含 "题名：" / "作者：" / "DOI码：" 等
    if df.shape[1] == 1 and df.shape[0] >= 5:
        first_col_vals = [str(v).strip() for v in df.iloc[:, 0].dropna()]
        cnki_label_count = sum(1 for v in first_col_vals if re.match(
            r'^(?:题名|作者|来源|出版机构|出版年|DOI码|注册时间|以下是您获得的URL地址)[：:]', v))
        if cnki_label_count >= 3:
            return True

    # 3b2. 附表目录 Sheet：内容为 "Table S1: ..." / "Supplementary Table N: ..." 描述行
    if df.shape[1] <= 3 and df.shape[0] >= 3:
        all_text = " ".join(str(v).strip() for v in df.values.flatten() if v is not None and str(v).strip()).lower()
        toc_patterns = [
            r'table\s*s\d+\s*[:：-]',
            r'supplementary\s+table\s*\d+\s*[:：-]',
            r'附表\s*\d+\s*[:：-]',
            r'description\s+of\s+(?:samples|table)',
        ]
        toc_hits = sum(1 for p in toc_patterns if re.search(p, all_text))
        if toc_hits >= 2:
            return True

    # 3c. 数值占比检查：纯文字定性描述表（数值单元格占比 < 10%）
    #     修复：地质学中有很多合法的文字为主数据表（特征比较表、成矿阶段表），
    #     需要区分"结构化文字表"（有明确列字段名）和"散文段落"（无列结构）。
    if df.shape[0] >= 3 and df.shape[1] >= 2:
        total_cells = 0
        numeric_cells = 0
        for val in df.values.flatten():
            if val is None:
                continue
            val_str = str(val).strip()
            if not val_str:
                continue
            total_cells += 1
            # 改进数字识别：识别带单位/范围符号的数字（如 "482 Ma", "482～646", "119Ma"）
            if re.search(r'\d+(?:[.\-～~]\d+)?\s*(?:Ma|Ga|ka|ppm|ppb|‰|％|%|°C|bar|kbar|Mpa|Gpa)?', val_str):
                # 至少含一个数字 token
                if re.search(r'\b\d+(?:\.\d+)?\b', val_str):
                    numeric_cells += 1
        if total_cells > 0:
            numeric_ratio = numeric_cells / total_cells
            avg_cell_len = sum(len(str(v).strip()) for v in df.values.flatten() if v is not None and str(v).strip()) / max(1, total_cells)
            # 检查是否有明确列名或表标签（科学数据表/定性对比表不过滤）
            has_structured_header = False
            named_cols = [c for c in df.columns if str(c).strip() and not str(c).strip().isdigit() and not str(c).startswith('Col') and not str(c).startswith('Unnamed')]
            if len(named_cols) >= 2 or df.attrs.get('label'):
                has_structured_header = True
            elif df.shape[1] >= 3:
                first_row = [str(c).strip() if c is not None else '' for c in df.iloc[0]]
                non_numeric_headers = sum(1 for c in first_row if c and not c.replace('.', '').replace('-', '').replace(',', '').isdigit())
                if non_numeric_headers >= 2:
                    has_structured_header = True
            # 纯文字段落：无列名、数值占比 < 5% 且单元格平均长度 > 35
            if numeric_ratio < 0.05 and avg_cell_len > 35 and not has_structured_header:
                return True

    # 4. Reject extremely small tables that are mostly prose blocks
    #    (extended heuristics for general publisher pages)
    #    修复：旧版 shape[0]<=2 or shape[1]<=1 一律拒绝，误杀合法小表
    #    （1 行汇总表、单列样品清单、2 行 3 列小表）。
    #    新版：仅当「行少 AND 列少 AND 单元格为长文本（散文）」时拒绝。
    if df.shape[0] <= 1 and df.shape[1] <= 1:
        return True
    if df.shape[0] <= 3 and df.shape[1] <= 2:
        has_numeric = False
        max_cell_len = 0
        non_empty_cells = []
        for val in df.values.flatten():
            if val is not None:
                val_str = str(val).strip()
                if val_str:
                    non_empty_cells.append(val_str)
                    if re.search(r'\d', val_str) and not re.search(r'[a-zA-Z]{15,}', val_str):
                        has_numeric = True
                    # 中文每字符信息量高，15 汉字 ≈ 30 英文字符
                    chinese_count = len(re.findall(r'[\u4e00-\u9fa5]', val_str))
                    effective_len = chinese_count * 2 + (len(val_str) - chinese_count)
                    max_cell_len = max(max_cell_len, effective_len)
        avg_len = sum(len(c) for c in non_empty_cells) / len(non_empty_cells) if non_empty_cells else 0
        # 含数字且单元格短 -> 合法数据表，不拒绝
        if has_numeric and max_cell_len <= 30:
            return False
        # 无数字且有长单元格 -> 散文块，拒绝
        if not has_numeric and max_cell_len > 30:
            return True
        # 无数字且全部短文本 -> 仍可能是分类列表，保留

    return False


_SINGLE_COL_CHROME_RE = re.compile(
    r'(?:摘要|关键词|基金项目|引用本文|收稿日期|修回日期|点击次数|下载次数|下载全文|'
    r'上一篇|下一篇|版权所有|ISSN|CNKI|DOI\s*[:：]|Abstract|Keywords|Download|Citation|'
    r'Copyright|References|E-?mail|通讯作者|作者简介)',
    re.IGNORECASE,
)


def is_unlabeled_single_col_layout_shell(df, has_explicit_label: bool = False) -> bool:
    """
    区分「单列外框/导航/摘要排版壳」（如 view_abstract.aspx 无表头且含论文导航/长散文的 1 列表）
    与「合法单列数据表」（如 <table><tr><th>Items</th></tr><tr><td>Alpha</td></tr></table>）。
    """
    if df is None or df.empty:
        return True
    if df.shape[1] >= 2:
        return False
    if has_explicit_label or df.attrs.get('label') or df.attrs.get('table_title'):
        return False
    if df.shape[1] == 0:
        return True

    col0 = df.columns[0]
    col0_s = str(col0).strip() if col0 is not None else ""
    if not col0_s or col0_s.isdigit() or col0_s.lower().startswith("unnamed:") or col0_s.lower().startswith("col"):
        return True

    texts = [col0_s]
    for val in df.iloc[:, 0].tolist():
        if val is not None:
            s = str(val).strip()
            if s and s.lower() != "nan":
                texts.append(s)
    if len(texts) <= 1:
        return True
    for t in texts:
        if len(t) > 80 or _SINGLE_COL_CHROME_RE.search(t):
            return True
    return False


_ANTI_BOT_MARKERS = (
    "just a moment",
    "请稍候",
    "performing security verification",
    "attention required",
    "cf-browser-verification",
    "cf-challenge",
    "cf-turnstile",
    "challenges.cloudflare.com",
    "__cf_chl_",
    "challenge-platform",
    "cf_styles",
    "checking your browser",
    "access denied",
    "are you a robot",
    "verify you are human",
    "there was a problem",
    "enable javascript and cookies to continue",
    "radware bot manager",
    "bot manager",
    "validate.perfdrive.com",
    "bm-verify",
    "datadome",
    "perimeterx",
    "incapsula",
    "imperva",
    "/tspd/",
    "apm_do_not_touch",
    "安全验证",
    "your privacy, your choice",
)


def is_anti_bot_blocked(title: str = "", html_or_text: str = "") -> bool:
    """Return True if a fetched page title or HTML/text indicates an anti-bot or challenge block."""
    t_low = (title or "").strip().lower()
    if t_low in ("sciencedirect", "cloudflare", "error", "403", "page not found", "security verification"):
        return True
    if t_low and any(marker in t_low for marker in _ANTI_BOT_MARKERS):
        return True

    raw = html_or_text or ""
    if not raw:
        return False

    raw_head = raw[:12000].lower()
    # Genuine full-text academic HTML pages (with citation_doi/citation_title metadata or large article HTML)
    # may embed GDPR consent text ("your privacy, your choice") or JS strings ("there was a problem").
    # Do not false-positive them as challenge shells when their <title> is not an anti-bot page.
    has_article_meta = (
        'name="citation_doi"' in raw_head
        or "name='citation_doi'" in raw_head
        or 'name="citation_title"' in raw_head
        or "name='citation_title'" in raw_head
        or 'name="dc.identifier"' in raw_head
        or (len(raw) > 30000 and ("<article" in raw_head or "<table" in raw[:40000].lower()))
    )
    if has_article_meta:
        m_title = re.search(r"<title[^>]*>(.*?)</title>", raw_head, re.IGNORECASE | re.DOTALL)
        html_title = re.sub(r"\s+", " ", m_title.group(1)).strip() if m_title else ""
        if html_title and (
            html_title in ("sciencedirect", "cloudflare", "error", "403", "page not found", "security verification")
            or any(m in html_title for m in _ANTI_BOT_MARKERS)
        ):
            return True
        return False

    return any(marker in raw_head for marker in _ANTI_BOT_MARKERS)


def is_valid_xlsx_filename(filename: str) -> bool:
    """Return True for genuine .xlsx workbooks, skipping Office (~$) locks and macOS AppleDouble (._) files."""
    base = os.path.basename(str(filename or ""))
    return base.lower().endswith(".xlsx") and not base.startswith("~$") and not base.startswith("._")
