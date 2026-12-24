#!/usr/bin/env python3
"""
extract_zotero_table.py — 主入口（CLI）：Zotero/本地 PDF 表格提取与 Excel 导出。

批量模式两阶段执行（预分析 → 并行提取）；单篇任务内 HTML ∥ Paddle 竞速。
整合 DocLayout-YOLO 本地 AI 视觉版面提取与回退保障。
"""
from __future__ import annotations

try:
    import onnxruntime  # noqa: F401  # Preload before numpy/pandas/torch on Windows to avoid DLL init 0xC0000005
except Exception:
    pass

try:
    from .system_detector import (
        IS_MACOS, IS_WINDOWS, get_paper_tables_dir, get_zotero_db_path,
        get_zotero_storage_dir, get_journal_downloader_script,
        get_agent_reasoning_dir, get_audit_db_path, get_targeted_audit_db_path, adapt_path
    )
except ImportError:
    from system_detector import (
        IS_MACOS, IS_WINDOWS, get_paper_tables_dir, get_zotero_db_path,
        get_zotero_storage_dir, get_journal_downloader_script,
        get_agent_reasoning_dir, get_audit_db_path, get_targeted_audit_db_path, adapt_path
    )


import sys
import os
import re
import tempfile
import urllib.parse
from decimal import Decimal, InvalidOperation
import json
import argparse
import threading
import concurrent.futures
from typing import Tuple, Set, Optional, List, Dict, Any, Union

import pandas as pd

try:
    import pymupdf as fitz
except ImportError:
    import fitz
sys.modules['fitz'] = fitz

# Force UTF-8 stdout and stderr encoding on Windows to prevent encoding errors
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8', errors='ignore', line_buffering=True)
    sys.stderr.reconfigure(encoding='utf-8', errors='ignore', line_buffering=True)


# Import online extraction package (online/ 子包)
try:
    from . import online
except ImportError:
    try:
        import online
    except ImportError:
        online = None

# Import OCR client helper
try:
    from . import ocr_client
except ImportError:
    try:
        import ocr_client
    except ImportError:
        ocr_client = None

# Split-out helpers
try:
    from .common import format_table_label, is_supplementary, is_valid_xlsx_filename, table_labels_equivalent
    from .table_postprocess import parse_structured_vlm_content
    from .excel_export import make_safe_filename, save_tables_to_excel
    from .pdf_tables import get_page_effective_rotation, export_crops_to_excel, bake_pdf_rotations
    from .pdf_table_extractor import extract_tables_from_pdf
except ImportError:
    try:
        from common import format_table_label, is_supplementary, is_valid_xlsx_filename, table_labels_equivalent
    except ImportError:
        format_table_label = lambda x: str(x).strip() if x else ""
        is_supplementary = lambda x: False
        is_valid_xlsx_filename = lambda f: os.path.basename(str(f or "")).lower().endswith(".xlsx") and not os.path.basename(str(f or "")).startswith(("~$", "._"))
        table_labels_equivalent = lambda a, b: bool(a and b and format_table_label(a).lower() == format_table_label(b).lower())
    from table_postprocess import parse_structured_vlm_content
    from excel_export import make_safe_filename, save_tables_to_excel
    from pdf_tables import get_page_effective_rotation, export_crops_to_excel, bake_pdf_rotations
    try:
        from pdf_table_extractor import extract_tables_from_pdf
    except ImportError:
        extract_tables_from_pdf = None


def scan_pdf_table_expected_labels(pdf_path: str) -> Tuple[Set[str], int]:
    """
    轻量级扫描 PDF 文本层，提取全文预期的标准表格标题声明与表号集合。
    支持长文献（全篇扫描，无 150 页人为截断），返回 (expected_labels, expected_count)。
    """
    import re
    try:
        try:
            from .common import format_table_label, TABLE_LABEL_RE
        except ImportError:
            from common import format_table_label, TABLE_LABEL_RE
    except ImportError:
        format_table_label = lambda x: x
        TABLE_LABEL_RE = re.compile(r'\b((?:TABLE|Table|表)\s*\d+(?:\.\d+)?)', re.IGNORECASE)

    try:
        try:
            from .table_validator import scan_pdf_table_declarations
        except ImportError:
            from table_validator import scan_pdf_table_declarations
        decls = scan_pdf_table_declarations(pdf_path)
        labels = set()
        for p, d_list in decls.items():
            for d in d_list:
                if not d.get('is_continuation'):
                    lbl = d.get('label')
                    if lbl:
                        labels.add(format_table_label(lbl))
        if not labels:
            # 当 scan_pdf_table_declarations 对真实 PDF 经严格正文过滤后合法返回空字典 {} 时，
            # 严禁回退至无上下文过滤的全文正则扫表（防止把正文引用或参考标题误认为存在漏表）。
            if os.path.exists(pdf_path):
                return set(), 0
        else:
            # 合并中英文双语同号声明（如同一篇论文同时出现“表1”与“Table 1”）
            deduped = set()
            cn_nums = set()
            for lbl in labels:
                m_cn = re.match(r'^表\s*([A-Za-z]?\d+(?:[-.]\d+)*[a-zA-Z]?)$', lbl)
                if m_cn:
                    cn_nums.add(m_cn.group(1).lower())
            for lbl in labels:
                m_en = re.match(r'^Table\s+([A-Za-z]?\d+(?:[-.]\d+)*[a-zA-Z]?)$', lbl, re.IGNORECASE)
                if m_en and m_en.group(1).lower() in cn_nums:
                    continue
                deduped.add(lbl)
            return deduped, len(deduped)
    except Exception:
        pass

    try:
        import pymupdf as fitz
        doc = fitz.open(pdf_path)
        labels = set()
        num_pages = len(doc)
        for i in range(num_pages):
            text = doc[i].get_text("text")
            if not text:
                continue
            for m in TABLE_LABEL_RE.finditer(text):
                pos = m.start()
                before = text[max(0, pos-15):pos]
                after = text[pos+len(m.group(0)):pos+len(m.group(0))+15]
                # 排除明显的正文引用前缀与后缀
                if any(before.rstrip().endswith(p) for p in ['见', '从', '（', '(', '如', '由', '根据', '在', 'in', 'see', 'from']):
                    continue
                if any(after.lstrip().startswith(s) for s in ['）', ')', '中', '可以', '所示', '可知', '看出']):
                    continue
                raw_lbl = m.group(0)
                formatted = format_table_label(raw_lbl)
                if formatted:
                    labels.add(formatted)
        doc.close()
        return labels, len(labels)
    except Exception:
        return set(), 0


def _count_pdf_table_captions(pdf_path: str) -> int:
    """保持向后兼容的轻量级表数统计"""
    _, count = scan_pdf_table_expected_labels(pdf_path)
    return count


def _is_remote_url(path: Any) -> bool:
    return (
        isinstance(path, str)
        and path.startswith(('http://', 'https://'))
        and not os.path.isfile(path)
    )


def _looks_like_pdf_url(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
        path_low = (parsed.path or "").lower()
        query_low = (parsed.query or "").lower()
        return path_low.endswith(".pdf") or ".pdf" in query_low
    except Exception:
        return False


def _download_remote_pdf(url: str, temps_to_clean: list) -> Optional[str]:
    """
    Probe and stream-download a remote PDF URL to a temporary local .pdf file.
    Returns the local temp file path (registered in temps_to_clean) if the URL genuinely
    serves a PDF (never saves HTML/JSON/XML pages as .pdf); otherwise returns None.
    """
    if not _is_remote_url(url):
        return None
    try:
        import requests
    except ImportError:
        return None

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ZoteroTableExtractor/1.0)",
        "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    }
    html_like_cts = (
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "application/json",
        "application/xml",
        "text/xml",
    )
    if not _looks_like_pdf_url(url):
        try:
            head_resp = requests.head(url, allow_redirects=True, timeout=10, headers=headers)
            if head_resp is not None and getattr(head_resp, "status_code", 500) < 400:
                head_ct = (head_resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                if head_ct in html_like_cts:
                    return None
        except Exception:
            pass

    resp = None
    tmp_path = None
    try:
        resp = requests.get(url, stream=True, allow_redirects=True, timeout=30, headers=headers)
        if resp is None or getattr(resp, "status_code", 500) >= 400:
            return None

        ct = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ct in html_like_cts:
            return None

        chunks_iter = None
        if hasattr(resp, "iter_content"):
            try:
                chunks_iter = iter(resp.iter_content(chunk_size=65536))
            except Exception:
                chunks_iter = None

        head_chunks = []
        head_len = 0
        if chunks_iter is not None:
            for ch in chunks_iter:
                if isinstance(ch, (bytes, bytearray)) and ch:
                    bch = bytes(ch)
                    head_chunks.append(bch)
                    head_len += len(bch)
                    if head_len >= 4096:
                        break

        first_chunk = b"".join(head_chunks)
        if not first_chunk:
            raw_bytes = getattr(resp, "content", None)
            if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
                first_chunk = bytes(raw_bytes)
                chunks_iter = iter(())

        if not first_chunk:
            return None

        stripped_head = first_chunk.lstrip()[:32].lower()
        if stripped_head.startswith((b"<!doctype", b"<html", b"<head", b"<?xml", b"{")):
            return None

        has_pdf_magic = b"%PDF-" in first_chunk[:1024]
        if not has_pdf_magic:
            return None

        tf = tempfile.NamedTemporaryFile(suffix=".pdf", prefix="zotero_remote_", delete=False)
        tmp_path = tf.name
        try:
            tf.write(first_chunk)
            if chunks_iter is not None:
                for ch in chunks_iter:
                    if isinstance(ch, (bytes, bytearray)) and ch:
                        tf.write(ch)
        finally:
            tf.close()

        temps_to_clean.append(tmp_path)
        return tmp_path
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return None
    finally:
        if resp is not None and hasattr(resp, "close"):
            try:
                resp.close()
            except Exception:
                pass


def _preprocess_local_pdf(local_pdf_path: str, temps_to_clean: list) -> Tuple[str, Optional[List[int]], bool]:
    """Run Tier-1 lossless orientation remediation and scanned rotation baking.

    Note: `quick_detect_candidate_pages()` is a loose orientation-remediation probe
    (e.g. `drawings >= 15` / low-word scan heuristic) and is used strictly for
    `remediate_pdf_pages_lossless()`. It must NOT be returned as `caller_candidate`
    table pages for `extract_tables_from_pdf()`, where it would pollute `target_pages`
    and `step3_pages` with non-table pages; hence the second tuple element is `None`.
    """
    import pymupdf as fitz

    target_pdf_path = local_pdf_path
    ori_cand_pages = None
    was_remediated = False

    # Fail-Fast：空文件 / 0 页 / 损坏 PDF 直接跳过 Doc-Ori 与方向重绘，避免无意义加载 ONNX 模型
    if isinstance(local_pdf_path, str) and os.path.isfile(local_pdf_path):
        try:
            if local_pdf_path.lower().endswith(".pdf") and os.path.getsize(local_pdf_path) == 0:
                return target_pdf_path, None, False
            with fitz.open(local_pdf_path) as _chk_doc:
                if len(_chk_doc) == 0:
                    return target_pdf_path, None, False
        except Exception:
            return target_pdf_path, None, False

    # Tier 1: 页面级无损顺时针方向校准 (Lossless Page Rotation Remediation)
    try:
        try:
            from .doc_orientation_detector import remediate_pdf_pages_lossless
        except ImportError:
            from doc_orientation_detector import remediate_pdf_pages_lossless

        try:
            try:
                from .pdf_table_extractor import quick_detect_candidate_pages
            except ImportError:
                from pdf_table_extractor import quick_detect_candidate_pages
            ori_cand_pages = quick_detect_candidate_pages(target_pdf_path)
        except Exception:
            pass

        lossless_path, was_rotated, tmp_lossless = remediate_pdf_pages_lossless(
            target_pdf_path,
            candidate_pages=ori_cand_pages
        )
        if was_rotated and tmp_lossless:
            target_pdf_path = lossless_path
            temps_to_clean.append(tmp_lossless)
            was_remediated = True
    except Exception as e_ori:
        print(f"[Doc-Ori Tier 1] 无损旋转探测提示: {e_ori}")

    try:
        from .pdf_table_extractor import has_text_layer, quick_classify_pdf
    except ImportError:
        from pdf_table_extractor import has_text_layer, quick_classify_pdf

    # 使用 pdf-inspector quick_classify_pdf (5~10ms) 进行超快速预检
    clf_res = quick_classify_pdf(target_pdf_path)
    if clf_res.get('confidence', 0) >= 0.8 and clf_res.get('pdf_type') in ('text_based', 'scanned'):
        is_native = (clf_res['pdf_type'] == 'text_based')
    else:
        is_native = has_text_layer(target_pdf_path)

    has_rotation = False
    try:
        doc = fitz.open(target_pdf_path)
        page_rotations = [get_page_effective_rotation(p) for p in doc]
        has_rotation = any(r != 0 for r in page_rotations)
        doc.close()
    except Exception as e_fitz:
        print(f"[Doc-Ori Tier 1] 打开 PDF 失败: {e_fitz}")
        return target_pdf_path, None, was_remediated

    # 全页像素光栅化烘焙 (baking) 会把页面栅格化为位图图片并彻底抹除原生矢量文本层与 Tagged 结构树。
    # 因此仅对纯扫描版 PDF 执行旋转烘焙 (以兼容外部 OCR 工具)；
    # 对 native PDF，保留原生数字化文本层，视口与视觉切图走正向渲染，矢量几何提取已适配 rotation_matrix。
    if has_rotation and not is_native:
        print(f"[PDF] 检测到旋转页面或文字方向 (Baking page rotations)...")
        eff_baked, was_baked, tmp_baked = bake_pdf_rotations(target_pdf_path, dpi=150)
        if was_baked and tmp_baked:
            target_pdf_path = eff_baked
            temps_to_clean.append(tmp_baked)
            print(f"[PDF] Baked rotated PDF saved to: {target_pdf_path}")
    elif has_rotation and is_native:
        print(f"[PDF] Native PDF 存在旋转页面 (保留原生矢量文本层与 Tagged 结构，视口与视觉切图走正向渲染，矢量几何通过 rotation_matrix 归一化)")

    return target_pdf_path, None, was_remediated


def process_single_pdf(pdf_path, args, is_batch=False, plan=None):
    """Processes a single PDF file, extracting tables online or falling back to PDF.

    plan: optional pre-analysis result from batch_planner.analyze_pdf (doi/title/url/is_cnki),
          used to skip redundant metadata resolution and drive parallel racing.
    """
    print(f"\nProcessing: {pdf_path}")
    
    target_pdf_path = pdf_path
    temps_to_clean = []
    cand_pages = None
    was_remediated = None
    try:
        # --online-only 模式永不执行本地 PDF 方向模型与候选页预处理；
        # 正常模式下亦延后至真正回退 Step 2 本地 PDF 提取时按需执行，节省 2-5s/篇。
        if getattr(args, 'pdf_only', False) and os.path.exists(pdf_path) and os.path.isfile(pdf_path):
            target_pdf_path, cand_pages, was_remediated = _preprocess_local_pdf(pdf_path, temps_to_clean)

        return _do_process_single_pdf(
            target_pdf_path,
            orig_pdf_path=pdf_path,
            args=args,
            is_batch=is_batch,
            plan=plan,
            candidate_pages=cand_pages,
            remediated=was_remediated,
        )
    finally:
        for t_p in temps_to_clean:
            if t_p and os.path.exists(t_p):
                try:
                    os.remove(t_p)
                except Exception:
                    pass


def _extract_language_probe_text(pdf_path: str, plan: dict = None) -> str:
    """
    提取用于中英文语种判定的标题文本：
    优先使用元数据中的真实标题；退化到文件名时，剥离中文版 Zotero 的
    `作者1和作者2 - 年份 - ` / `作者 等 - 年份 - ` 前缀及独立 `等`/`和` 连接词，
    杜绝将 `Pavlova和Borisenko - 2008 - The age...pdf` 误判为中文文献。
    """
    if plan and plan.get('title'):
        return str(plan.get('title')).strip()

    filename = os.path.basename(str(pdf_path or ""))
    stem = os.path.splitext(filename)[0].strip()
    if not stem:
        return ""

    # 匹配 Zotero 标准命名: "Author 等 - 2008 - Title..." 或 "Author1和Author2 - 2008 - Title..."
    m_zot = re.match(r'^.+?\s*[-–—]\s*(?:19\d{2}|20\d{2})\s*[-–—]\s*(.+)$', stem)
    if m_zot:
        return m_zot.group(1).strip()

    # 若无 "- YYYY -" 分隔符，剥离夹在拉丁字母/空格间的 Zotero 中文作者连接词 ("等" / "和")
    cleaned = re.sub(r'(?<=[A-Za-zÀ-ÿ])\s*(?:等|和)\s*(?=[A-Za-zÀ-ÿ\s\-_\d]|$)', ' ', stem)
    return cleaned.strip()


def is_pre_2020_chinese_paper(pdf_path: str, plan: dict = None) -> bool:
    """
    判断文献是否为 2020 年之前的中文文献。
    此类文献在知网/万方上绝大多数无在线 HTML 结构（仅有扫描版或纯 PDF），
    应直接进入本地/PaddleOCR PDF 提取管线，跳过无谓的网页请求以大幅提高效率。
    """
    filename = os.path.basename(str(pdf_path or ""))
    probe_text = _extract_language_probe_text(pdf_path, plan)

    # 1. 严格中文语种检测（避免单汉字 "等"/"和" 误杀英文文献）
    cjk_cnt = len(re.findall(r'[\u4e00-\u9fa5]', probe_text))
    if cjk_cnt < 2:
        return False
    latin_cnt = len(re.findall(r'[A-Za-z]', probe_text))
    if cjk_cnt < 4 and (cjk_cnt / max(1, cjk_cnt + latin_cnt)) < 0.15:
        return False

    # 2. 年份提取（优先采用预解析元数据中的出版年份，避免文件名中的观测年代区间如 1990-2024 劫持判定）
    m_year = None
    if plan and plan.get('year'):
        m_year = re.search(r'(?:^|[\D_])(19\d{2}|20\d{2})(?:[\D_]|$)', str(plan.get('year')))
    if not m_year:
        all_years = [int(y) for y in re.findall(r'(?:^|[\D_])(19\d{2}|20\d{2})(?=[\D_]|$)', filename) if 1900 <= int(y) <= 2035]
        if all_years:
            year = max(all_years)
            if year < 2020:
                return True
            return False

    if m_year:
        year = int(m_year.group(1))
        if year < 2020:
            return True

    return False


def call_journal_supp_downloader(doi_or_url: str, output_dir: str) -> bool:
    """
    调用独立的 journal-supp-downloader 技能下载学术论文补充数据与附表。
    """
    candidates = [
        os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "journal-supp-downloader", "scripts", "journal_downloader.py"),
        os.path.expanduser("~/.gemini/antigravity-cli/skills/journal-supp-downloader/scripts/journal_downloader.py"),
        get_journal_downloader_script(),
    ]
    supp_downloader_script = None
    for cand in candidates:
        if os.path.exists(cand):
            supp_downloader_script = cand
            break

    if not supp_downloader_script:
        print(f"[Supp Downloader] 未找到附表下载技能脚本 (已探测路径: {candidates[0]})")
        return False

    import subprocess
    cmd = [sys.executable, supp_downloader_script, doi_or_url, "-o", output_dir]
    sub_env = os.environ.copy()
    try:
        cfg = load_config() if callable(load_config) else {}
        for _k in (
            "ELSEVIER_API_KEY",
            "ELSEVIER_INSTTOKEN",
            "SPRINGER_API_KEY",
            "UNPAYWALL_EMAIL",
            "CROSSREF_EMAIL",
            "OPENALEX_API_KEY",
            "CORE_API_KEY",
        ):
            if cfg.get(_k) and not sub_env.get(_k):
                sub_env[_k] = str(cfg[_k])
        if cfg.get("IS_CAMPUS_NETWORK") and not sub_env.get("IS_CAMPUS_NETWORK"):
            sub_env["IS_CAMPUS_NETWORK"] = "true"
    except Exception:
        pass
    try:
        print(f"[Supp Downloader] 正在调用 journal-supp-downloader 技能抓取附表...")
        ret = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=sub_env)
        if ret.returncode == 0:
            print(f"[Supp Downloader] 附表下载成功完成！")
            return True
        else:
            print(f"[Supp Downloader] 下载返回状态码 {ret.returncode}: {ret.stderr[:200]}")
    except Exception as e:
        print(f"[Supp Downloader] 调用异常: {e}")
    return False


def _trigger_zotero_sync(pdf_path, target_output, dfs, args):
    """触发 Zotero 与 Zotero-Better-Notes 生态联动（若配置或命令行显式开启）。"""
    try:
        try:
            from .zotero_sync import sync_extracted_tables_to_zotero
        except ImportError:
            from zotero_sync import sync_extracted_tables_to_zotero
        try:
            from .common import load_config
        except ImportError:
            from common import load_config

        force_sync = getattr(args, 'sync_zotero', False)
        excel_target = None
        excel_files = []
        if os.path.isfile(target_output) and target_output.endswith('.xlsx'):
            excel_target = target_output
            excel_files = [target_output]
        elif os.path.isdir(target_output):
            import glob
            xlsxs = sorted(p for p in glob.glob(os.path.join(target_output, "*.xlsx")) if is_valid_xlsx_filename(p))
            if xlsxs:
                excel_files = xlsxs
                excel_target = xlsxs[0] if len(xlsxs) == 1 else xlsxs

        sync_dfs = list(dfs) if dfs else []
        if excel_files and not sync_dfs:
            for x_path in excel_files:
                try:
                    sheets = pd.read_excel(x_path, sheet_name=None, dtype=str, keep_default_na=False)
                    base_lbl = os.path.splitext(os.path.basename(x_path))[0]
                    for s_name, s_df in sheets.items():
                        if s_df is not None and not s_df.empty:
                            if not getattr(s_df, 'attrs', None):
                                s_df.attrs = {}
                            s_df.attrs.setdefault('label', base_lbl if len(sheets) == 1 else s_name)
                            sync_dfs.append(s_df)
                except Exception:
                    pass

        if excel_target and excel_files and any(os.path.exists(f) for f in excel_files) and sync_dfs:
            cfg = load_config() if callable(load_config) else {}
            if getattr(args, 'zotero_api_key', None):
                cfg['ZOTERO_API_KEY'] = args.zotero_api_key
            if getattr(args, 'zotero_user_id', None):
                cfg['ZOTERO_USER_ID'] = args.zotero_user_id
            if getattr(args, 'db_path', None):
                cfg['ZOTERO_DB_PATH'] = args.db_path

            sync_extracted_tables_to_zotero(
                pdf_path, excel_target, sync_dfs, config=cfg, force_sync=force_sync
            )
    except Exception as e_sync:
        print(f"[ZoteroSync Hook Notice] {e_sync}")


def _normalize_merge_key(val: Any) -> str:
    """
    标准化合并连接键：消除大小写、首尾空白以及浮点数/整数格式差异 (如 '25.0' -> '25')。
    采用 Decimal 无损解析，杜绝大整数编号精度塌陷与高精度浮点碰撞。
    保护带前导零的样本编号 (如 '01', '007', '+007') 不被截断为整数。
    """
    if pd.isna(val) or val is None:
        return ""
    s = str(val).strip()
    if s.lower() in ("", "nan", "none", "null", "-", "—", "infinity", "inf"):
        return ""
    # 保护前导零整数编码 (如 01, 007, +007)
    if re.match(r'^[+-]?0\d+$', s):
        clean = s.lstrip('+')
        return clean.casefold()
    try:
        # 纯整数无损保留
        if re.match(r'^[+-]?\d+$', s):
            return str(int(s))
        d = Decimal(s)
        if not d.is_finite():
            return s.casefold()
        if d == d.to_integral():
            return str(int(d))
        sign, digits, exp = d.as_tuple()
        if exp < 0:
            return f"{d:f}".rstrip('0').rstrip('.')
        elif exp >= 0:
            return str(int(d))
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        pass
    return s.casefold()


def _merge_complementary_tables(primary_df: pd.DataFrame, secondary_df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    智能合并两张属于同一表格但行列/字段互补的 DataFrame：
    保留 primary_df 作为主干结构（包含其全量行与数据），
    安全补充 secondary_df 中独有的列数据，杜绝字段丢失。
    严禁盲目按行位置补列，必须在确认行身份后对齐合并；
    保留双方未匹配行（避免丢行），若存在重复键冲突或无法置信确认行身份时返回 None 以便独立保留版本。
    """
    prim = primary_df.reset_index(drop=True)
    sec = secondary_df.reset_index(drop=True)

    p_cols = list(prim.columns)
    s_cols = list(sec.columns)
    p_map = {str(c).lower().strip(): c for c in p_cols}
    s_map = {str(c).lower().strip(): c for c in s_cols}

    common_lower = [c for c in p_map if c in s_map and not c.startswith(('unnamed', 'col')) and c not in ('', 'nan', 'none')]
    extra_s_lower = [c for c in s_map if c not in p_map and not c.startswith(('unnamed', 'col')) and c not in ('', 'nan', 'none')]

    extra_s_cols = [s_map[c] for c in extra_s_lower]

    merged = None
    if common_lower:
        p_on = [p_map[c] for c in common_lower]
        try:
            rename_dict = {s_map[c]: p_map[c] for c in common_lower}
            sec_renamed = sec.rename(columns=rename_dict)
            on_cols = p_on

            prim_join = prim.copy()
            sec_join = sec_renamed.copy()
            for c in on_cols:
                prim_join[f'_key_{c}'] = prim_join[c].apply(_normalize_merge_key)
                sec_join[f'_key_{c}'] = sec_join[c].apply(_normalize_merge_key)

            key_cols = [f'_key_{c}' for c in on_cols]

            prim_valid = prim_join[prim_join[key_cols].apply(lambda row: any(v != "" for v in row), axis=1)]
            sec_valid = sec_join[sec_join[key_cols].apply(lambda row: any(v != "" for v in row), axis=1)]

            # 1. 检查复合键唯一性与数据冲突：
            # 若任意一方存在重复复合键且非键列数据存在冲突，或键重复导致对应歧义，严禁盲目去重覆盖数值，直接放弃合并
            has_composite_conflict = False
            sec_has_dups = sec_valid.duplicated(subset=key_cols, keep=False).any()
            prim_has_dups = prim_valid.duplicated(subset=key_cols, keep=False).any()

            if sec_has_dups:
                for _, group in sec_valid.groupby(key_cols):
                    if len(group) > 1:
                        non_key_cols = [c for c in sec_renamed.columns if c not in on_cols and not c.startswith('_key_')]
                        for col in non_key_cols:
                            distinct_vals = set(
                                str(v).strip() for v in group[col]
                                if pd.notna(v) and str(v).strip().lower() not in ('nan', 'none')
                            )
                            if len(distinct_vals) > 1:
                                has_composite_conflict = True
                                break
                    if has_composite_conflict:
                        break

            if not has_composite_conflict and prim_has_dups:
                prim_non_key = [c for c in prim.columns if c not in on_cols and not c.startswith('_key_')]
                for _, group in prim_valid.groupby(key_cols):
                    if len(group) > 1:
                        for col in prim_non_key:
                            distinct_vals = set(
                                str(v).strip() for v in group[col]
                                if pd.notna(v) and str(v).strip().lower() not in ('nan', 'none')
                            )
                            if len(distinct_vals) > 1:
                                has_composite_conflict = True
                                break
                    if has_composite_conflict:
                        break

            # 复合键唯一性保护：若键重复导致对应歧义或存在冲突，放弃盲目去重合并
            if sec_has_dups or prim_has_dups or has_composite_conflict:
                has_composite_conflict = True

            if not has_composite_conflict and len(sec_valid) > 0 and len(prim_valid) > 0:
                sec_to_merge = sec_valid[key_cols + extra_s_cols].copy()
                sec_to_merge['_sec_matched_idx'] = sec_valid.index

                merged_candidate = pd.merge(
                    prim_join,
                    sec_to_merge,
                    on=key_cols,
                    how='left'
                )

                matched_sec_indices = set(int(x) for x in merged_candidate['_sec_matched_idx'].dropna())
                merged_candidate = merged_candidate.drop(columns=key_cols + ['_sec_matched_idx'])

                non_empty_added = sum(
                    1 for c in extra_s_cols if c in merged_candidate.columns
                    for v in merged_candidate[c] if pd.notna(v) and str(v).strip() not in ('', 'nan', 'none')
                )

                # 只有在双方存在置信匹配（至少匹配到有效数据）时才接受
                if len(matched_sec_indices) > 0 and (non_empty_added > 0 or not extra_s_cols):
                    unmatched_sec = sec_renamed[~sec_renamed.index.isin(matched_sec_indices)]
                    all_cols = list(prim.columns) + [c for c in extra_s_cols if c not in prim.columns]
                    if not unmatched_sec.empty:
                        aligned_unmatched = pd.DataFrame(index=unmatched_sec.index)
                        for c in all_cols:
                            aligned_unmatched[c] = unmatched_sec[c] if c in unmatched_sec.columns else ''
                        merged_candidate = pd.concat([merged_candidate, aligned_unmatched], ignore_index=True)
                    merged = merged_candidate

            if merged is None and not has_composite_conflict:
                # 复合键未能匹配，仅在存在明确样本/实体标识列且无数据冲突时，尝试单标识列对齐
                id_keywords = ('sample', 'id', 'name', 'specimen', 'no', 'num', 'number', 'code', 'site', 'station', 'point', '样', '编号', '样品', '名称')
                id_key_cols = [k for k in key_cols if any(w in k.lower() for w in id_keywords)]
                candidate_fallback_keys = id_key_cols if id_key_cols else []

                best_single = None
                max_matches = 0
                for k in candidate_fallback_keys:
                    prim_keys = prim_join[prim_join[k] != ''][k]
                    sec_keys = sec_join[sec_join[k] != ''][k]
                    # 标识键必须在双方非空记录中唯一，严禁一对多或多对多匹配
                    if len(prim_keys) == 0 or len(sec_keys) == 0:
                        continue
                    if len(prim_keys) != prim_keys.nunique() or len(sec_keys) != sec_keys.nunique():
                        continue

                    sec_k_valid = sec_join[sec_join[k] != ''].copy()
                    has_data_conflict = False
                    other_common = [c for c in on_cols if f'_key_{c}' != k]
                    if other_common:
                        sec_check = sec_k_valid.set_index(k)
                        for idx, row in prim_join.iterrows():
                            key_val = row[k]
                            if key_val and key_val in sec_check.index:
                                sec_row = sec_check.loc[key_val]
                                for c in other_common:
                                    kc = f'_key_{c}'
                                    pv = row[kc]
                                    sv = sec_row[kc]
                                    if pv and sv and pv != sv:
                                        has_data_conflict = True
                                        break
                            if has_data_conflict:
                                break
                    if has_data_conflict:
                        continue

                    sec_to_merge = sec_k_valid[[k] + extra_s_cols].copy()
                    sec_to_merge['_sec_matched_idx'] = sec_k_valid.index
                    cand = pd.merge(
                        prim_join,
                        sec_to_merge,
                        on=[k],
                        how='left'
                    )

                    matched_sec_indices = set(int(x) for x in cand['_sec_matched_idx'].dropna())
                    cand = cand.drop(columns=key_cols + ['_sec_matched_idx'])

                    n_added = sum(
                        1 for c in extra_s_cols if c in cand.columns
                        for v in cand[c] if pd.notna(v) and str(v).strip() not in ('', 'nan', 'none')
                    )
                    if len(matched_sec_indices) > 0 and (n_added > max_matches or (max_matches == 0 and not extra_s_cols)):
                        unmatched_sec = sec_renamed[~sec_renamed.index.isin(matched_sec_indices)]
                        all_cols = list(prim.columns) + [c for c in extra_s_cols if c not in prim.columns]
                        if not unmatched_sec.empty:
                            aligned_unmatched = pd.DataFrame(index=unmatched_sec.index)
                            for c in all_cols:
                                aligned_unmatched[c] = unmatched_sec[c] if c in unmatched_sec.columns else ''
                            cand = pd.concat([cand, aligned_unmatched], ignore_index=True)
                        max_matches = max(n_added, 1)
                        best_single = cand
                if best_single is not None:
                    merged = best_single
        except Exception:
            merged = None

    if merged is None:
        # 共同字段无法置信匹配行身份或存在冲突时，绝不按物理位置盲目补列，直接返回 None 告知调用方独立保留冲突双方数据
        return None

    merged = merged.fillna('')
    merged.attrs = dict(prim.attrs)
    if not merged.attrs.get('label') and sec.attrs.get('label'):
        merged.attrs['label'] = sec.attrs['label']
    if not merged.attrs.get('table_title') and sec.attrs.get('table_title'):
        merged.attrs['table_title'] = sec.attrs['table_title']
    return merged


def _merge_online_and_pdf_tables(online_list, pdf_list):
    """
    智能合并在线高保真表格与本地 PDF / MinerU 提取表格：
    比对数据覆盖度 (shape[0] * shape[1] 以及有效非空数据元胞数)。
    若本地 PDF / MinerU 版本相比在线版本显著具有更多数据行/单元格 (例如在线版本仅为付费墙折叠/预览截断)，
    优先使用本地 PDF 完整表覆盖在线残表，杜绝因盲目保存在线表而丢弃完整本地大表；
    若两端字段互补（例如在线拥有独有列），执行字段合并保留全量列，防止丢列。
    严格核对表格身份，杜绝无表号表误替换不同页已标定表。
    """
    if not online_list:
        return list(pdf_list) if pdf_list else []
    if not pdf_list:
        return list(online_list)

    for o_item in online_list:
        if hasattr(o_item, 'attrs') and not o_item.attrs.get('source'):
            o_item.attrs['source'] = 'online'
    for p_item in pdf_list:
        if hasattr(p_item, 'attrs') and not p_item.attrs.get('source'):
            p_item.attrs['source'] = 'pdf'

    combined = list(online_list)

    def _calc_cells(df):
        if df is None or df.empty:
            return 0
        return sum(1 for v in df.values.flatten() if pd.notna(v) and str(v).strip() not in ('', 'nan', 'none'))

    for p_df in pdf_list:
        p_lbl = p_df.attrs.get('label') or p_df.attrs.get('table_title')
        fmt_p_lbl = format_table_label(p_lbl) if p_lbl else None
        p_page = p_df.attrs.get('page_idx')

        matched_idx = None
        if fmt_p_lbl:
            # 1. 显式表号精准匹配（含中英文等价 Table N <-> 表N）
            for idx, o_df in enumerate(combined):
                o_lbl = o_df.attrs.get('label') or o_df.attrs.get('table_title')
                fmt_o_lbl = format_table_label(o_lbl) if o_lbl else None
                if fmt_o_lbl and table_labels_equivalent(fmt_o_lbl, fmt_p_lbl):
                    matched_idx = idx
                    break
        else:
            # 2. PDF 表格无明确表号：必须核对列重合度与页面归属，严禁无条件认定或跨页顶替
            for idx, o_df in enumerate(combined):
                o_lbl = o_df.attrs.get('label') or o_df.attrs.get('table_title')
                fmt_o_lbl = format_table_label(o_lbl) if o_lbl else None
                o_page = o_df.attrs.get('page_idx')

                # 若两端均明确指定了页码且不在同一页，绝不可匹配
                if p_page is not None and o_page is not None and p_page != o_page:
                    continue

                o_cells = set(
                    str(v).strip().lower() for v in o_df.values.flatten()
                    if pd.notna(v) and str(v).strip().lower() not in ('', 'nan', 'none', '-', '—')
                )
                p_cells = set(
                    str(v).strip().lower() for v in p_df.values.flatten()
                    if pd.notna(v) and str(v).strip().lower() not in ('', 'nan', 'none', '-', '—')
                )
                shared_cells = o_cells & p_cells

                o_cols = set(str(c).lower().strip() for c in o_df.columns if not str(c).startswith(('Unnamed', 'Col')) and str(c).strip() not in ('', 'nan', 'none'))
                p_cols = set(str(c).lower().strip() for c in p_df.columns if not str(c).startswith(('Unnamed', 'Col')) and str(c).strip() not in ('', 'nan', 'none'))
                
                cols_match = False
                if o_cols and p_cols:
                    jaccard = len(o_cols & p_cols) / max(1, len(o_cols | p_cols))
                    is_subset = o_cols.issubset(p_cols) or p_cols.issubset(o_cols)
                    if jaccard >= 0.5 or (is_subset and len(o_cols & p_cols) >= 2):
                        cols_match = True

                # 若在线表有明确标签（如 Table 1），而 PDF 表格无明确表号：
                # 严禁仅凭列名重合就顶替已标定表！必须满足数据真值重合
                if fmt_o_lbl and not fmt_p_lbl:
                    cell_overlap_ratio = len(shared_cells) / max(1, min(len(o_cells), len(p_cells))) if (o_cells and p_cells) else 0.0
                    if cols_match and len(shared_cells) >= 2 and cell_overlap_ratio >= 0.25:
                        matched_idx = idx
                        break
                elif not fmt_o_lbl and not fmt_p_lbl:
                    cell_overlap_ratio = len(shared_cells) / max(1, min(len(o_cells), len(p_cells))) if (o_cells and p_cells) else 0.0
                    if cols_match and (cell_overlap_ratio >= 0.25 or (p_page is not None and o_page is not None and p_page == o_page)):
                        matched_idx = idx
                        break

        if matched_idx is not None:
            o_df = combined[matched_idx]
            p_rows, o_rows = len(p_df), len(o_df)
            p_cells = _calc_cells(p_df)
            o_cells = _calc_cells(o_df)
            p_coverage = p_df.shape[0] * p_df.shape[1]
            o_coverage = o_df.shape[0] * o_df.shape[1]

            tbl_desc = fmt_p_lbl or o_df.attrs.get('label') or "Table"

            # 字段互补分析：检查是否有任一方拥有对方缺失的有效列
            o_cols_clean = set(str(c).lower().strip() for c in o_df.columns if not str(c).startswith(('Unnamed', 'Col')) and str(c).strip() not in ('', 'nan', 'none'))
            p_cols_clean = set(str(c).lower().strip() for c in p_df.columns if not str(c).startswith(('Unnamed', 'Col')) and str(c).strip() not in ('', 'nan', 'none'))
            common_cols = o_cols_clean & p_cols_clean
            extra_o_cols = [c for c in o_df.columns if str(c).lower().strip() in (o_cols_clean - p_cols_clean)] if common_cols else []
            extra_p_cols = [c for c in p_df.columns if str(c).lower().strip() in (p_cols_clean - o_cols_clean)] if common_cols else []

            # 如果本地 PDF 表格列数显著更多 (例如大于等于在线列数的 2 倍) 或容积显著更大且缺乏共同字段重合，视为本地完整表覆盖截断的在线残表
            is_p_overwhelming = (
                (p_df.shape[1] >= 2 * o_df.shape[1]) or
                (p_coverage >= 2 * o_coverage and p_df.shape[1] > o_df.shape[1])
            )

            if extra_o_cols:
                # 在线表具有 PDF 缺失的补充列：绝不能因 PDF 列数更多而跳过补列丢弃在线独有字段，优先互补合并
                merged = _merge_complementary_tables(p_df, o_df)
                if merged is not None:
                    print(f"[Merge] 本地 PDF 表格 [{tbl_desc}] 与在线表格字段互补，合并保留在线补充列 {extra_o_cols} 并保留全量行 ({len(merged)}行/{len(merged.columns)}列)")
                    combined[matched_idx] = merged
                else:
                    # 无法置信对齐行身份，保留冲突双方独立数据，杜绝数据错配与遗失
                    print(f"[Merge] 本地 PDF 表格 [{tbl_desc}] 与在线表格无法置信匹配行身份，保留双方独立版本")
                    combined.append(p_df)
            elif extra_p_cols:
                # 在线行数或行内容与 PDF 字段互补：以在线为主干，补充 PDF 独有列并保留全量行
                merged = _merge_complementary_tables(o_df, p_df)
                if merged is not None:
                    print(f"[Merge] 在线表格 [{tbl_desc}] 与本地 PDF 表格字段互补，合并保留 PDF 补充列 {extra_p_cols} 并保留全量行 ({len(merged)}行/{len(merged.columns)}列)")
                    combined[matched_idx] = merged
                else:
                    print(f"[Merge] 在线表格 [{tbl_desc}] 与本地 PDF 表格无法置信匹配行身份，保留双方独立版本")
                    combined.append(p_df)
            else:
                # 结构完全包含或一方在所有维度显著更全
                is_p_better = (
                    is_p_overwhelming or
                    (not extra_o_cols and p_rows > o_rows) or
                    (not extra_o_cols and p_cells > o_cells) or
                    (not extra_o_cols and p_coverage > o_coverage and p_cells >= o_cells)
                )
                if is_p_better:
                    # 若双方存在共同字段，优先尝试互补合并保留双方全量行（杜绝丢弃在线独有样本）
                    merged = None
                    if common_cols:
                        merged = _merge_complementary_tables(p_df, o_df)
                    if merged is not None:
                        print(f"[Merge] 本地 PDF 表格 [{tbl_desc}] 覆盖在线残表并合并保留双方全量行 ({len(merged)}行/{len(merged.columns)}列)")
                        combined[matched_idx] = merged
                    else:
                        print(f"[Merge] 本地 PDF 表格 [{tbl_desc}] 数据覆盖显著更全 ({p_rows}行/{p_cells}单元格/容积{p_coverage} vs 在线{o_rows}行/{o_cells}单元格/容积{o_coverage})，覆盖截断的在线表")
                        p_df_copy = p_df.copy()
                        p_df_copy.attrs = dict(p_df.attrs)
                        if not p_df_copy.attrs.get('label') and o_df.attrs.get('label'):
                            p_df_copy.attrs['label'] = o_df.attrs['label']
                        if not p_df_copy.attrs.get('table_title') and o_df.attrs.get('table_title'):
                            p_df_copy.attrs['table_title'] = o_df.attrs['table_title']
                        combined[matched_idx] = p_df_copy
        else:
            combined.append(p_df)

    return combined


def _do_process_single_pdf(pdf_path, orig_pdf_path, args, is_batch=False, plan=None, candidate_pages=None, remediated=None):
    remote_temps = []
    try:
        return _do_process_single_pdf_impl(
            pdf_path,
            orig_pdf_path,
            args,
            is_batch=is_batch,
            plan=plan,
            candidate_pages=candidate_pages,
            remediated=remediated,
            remote_temps=remote_temps,
        )
    finally:
        for t_p in remote_temps:
            if t_p and os.path.exists(t_p):
                try:
                    os.remove(t_p)
                except Exception:
                    pass


def _do_process_single_pdf_impl(pdf_path, orig_pdf_path, args, is_batch=False, plan=None, candidate_pages=None, remediated=None, remote_temps=None):
    if remote_temps is None:
        remote_temps = []
    raw_orig_pdf_path = orig_pdf_path
    downloaded_remote_pdf = None
    output_path = args.output
    if isinstance(orig_pdf_path, str) and orig_pdf_path.startswith(('http://', 'https://')):
        _u_path = urllib.parse.urlparse(orig_pdf_path).path.rstrip('/')
        filename_base = os.path.splitext(os.path.basename(_u_path or orig_pdf_path))[0] or "remote_paper"
    else:
        filename_base = os.path.splitext(os.path.basename(orig_pdf_path))[0]
    safe_base = make_safe_filename(filename_base)
    user_single_file = getattr(args, 'single_file', False)

    if output_path.endswith(".xlsx"):
        target_output = output_path
        single_file = True
    else:
        parent_name = os.path.basename(os.path.normpath(output_path))
        from difflib import SequenceMatcher
        sim = SequenceMatcher(None, parent_name.lower(), safe_base.lower()).ratio()
        if sim > 0.5:
            target_dir = output_path
        else:
            target_dir = os.path.join(output_path, safe_base)
        os.makedirs(target_dir, exist_ok=True)

        if user_single_file:
            target_output = os.path.join(target_dir, f"{safe_base}.xlsx")
            single_file = True
        else:
            target_output = target_dir
            single_file = False

    if getattr(args, 'enable_llm', False):
        os.environ["LLM_TABLE_REASONER_ENABLED"] = "1"

    extracted_online = False
    online_only = getattr(args, 'online_only', False)
    pdf_only = getattr(args, 'pdf_only', False)
    online_dfs = []
    online_labels = set()
    online_skip_labels = set()

    # 1. 先从 CLI 参数及 Zotero DB 补全轻量元数据（单文件 CLI 未传 --title 时避免误用含 "等"/"和" 的文件名做门控判定）
    effective_plan = dict(plan) if isinstance(plan, dict) else {}
    for _ak in ('doi', 'title', 'url'):
        _av = getattr(args, _ak, None)
        if _av and isinstance(_av, str) and _av.strip() and not effective_plan.get(_ak):
            effective_plan[_ak] = _av.strip()
    _has_explicit_db = bool(getattr(args, 'db_path', None))
    _need_zot_meta = (
        (not effective_plan.get('title'))
        or (_has_explicit_db and not effective_plan.get('item_type'))
        or (not effective_plan.get('doi') and not effective_plan.get('url'))
    )
    if not pdf_only and online is not None and isinstance(orig_pdf_path, str) and os.path.isfile(orig_pdf_path):
        if _need_zot_meta:
            try:
                try:
                    from .online.doi_resolver import get_zotero_item_metadata as _get_zot_meta
                except ImportError:
                    from online.doi_resolver import get_zotero_item_metadata as _get_zot_meta
                _zmeta = _get_zot_meta(orig_pdf_path, db_path=getattr(args, 'db_path', None))
                if isinstance(_zmeta, dict):
                    for _mk in ('doi', 'title', 'url', 'year', 'item_type'):
                        _val = _zmeta.get(_mk)
                        if _mk == 'url' and _val and not _is_remote_url(str(_val).strip()):
                            _val = None
                        if _val and not effective_plan.get(_mk):
                            effective_plan[_mk] = _val
            except Exception:
                pass

    _is_cnki_thesis = False
    if not pdf_only and online is not None:
        try:
            try:
                from .online.doi_resolver import is_cnki_thesis_metadata as _check_thesis
            except ImportError:
                from online.doi_resolver import is_cnki_thesis_metadata as _check_thesis
            _is_cnki_thesis = _check_thesis(
                doi=effective_plan.get('doi'),
                url=effective_plan.get('url') or (orig_pdf_path if _is_remote_url(orig_pdf_path) else None),
                item_type=effective_plan.get('item_type'),
                title=effective_plan.get('title'),
            ) is True
        except Exception:
            _is_cnki_thesis = False

    # 检查是否为 2020 年前中文文献或知网硕博论文 -> 直接跳过网页抓取，直通 PDF 管线
    if is_pre_2020_chinese_paper(orig_pdf_path, effective_plan or plan):
        print(f"[Online] 检测到 2020 年前中文文献，知网/万方无在线 HTML 结构，直接进入 PDF 提取管线")
    elif _is_cnki_thesis:
        print(f"[Online] 检测到知网硕博学位论文（CNKI 仅提供 CAJ/PDF，无 HTML 阅读页），直接进入 PDF 提取管线")
    elif not pdf_only and online is not None:
        try:
            print("[Online] Attempting online HTML table extraction...")
            _pre_for_online = None
            if plan is not None:
                _pre_for_online = effective_plan
            elif effective_plan.get('doi') or effective_plan.get('url') or effective_plan.get('item_type') or effective_plan.get('title'):
                _pre_for_online = dict(effective_plan)
                _pre_for_online['_partial_meta'] = True
            try:
                res = online.extract_tables_online(
                    pdf_path=orig_pdf_path,
                    table_idx=getattr(args, 'table_idx', 'all'),
                    db_path=getattr(args, 'db_path', None),
                    api_key=getattr(args, 'firecrawl_key', None),
                    cnki_strategy=getattr(args, 'cnki_strategy', 'auto'),
                    headed=getattr(args, 'headed', False),
                    user_data_dir=getattr(args, 'user_data_dir', None),
                    pre_resolved=_pre_for_online,
                    race=not getattr(args, 'sequential', False),
                    cancel_event=None,
                    skip_supplementary=getattr(args, 'skip_supplementary', False),
                )
            except TypeError:
                res = online.extract_tables_online(
                    pdf_path=orig_pdf_path,
                    table_idx=getattr(args, 'table_idx', 'all'),
                    db_path=getattr(args, 'db_path', None),
                    api_key=getattr(args, 'firecrawl_key', None),
                    cnki_strategy=getattr(args, 'cnki_strategy', 'auto'),
                    headed=getattr(args, 'headed', False),
                    user_data_dir=getattr(args, 'user_data_dir', None),
                    pre_resolved=_pre_for_online,
                    race=not getattr(args, 'sequential', False),
                    cancel_event=None,
                )
            if res and isinstance(res, tuple):
                online_dfs = list(res[0] or [])
                online_title = res[1]
            elif isinstance(res, list):
                online_dfs = list(res)
                online_title = None
            if online_dfs:
                is_local_orig_pdf = bool(
                    orig_pdf_path and isinstance(orig_pdf_path, str) and os.path.isfile(orig_pdf_path)
                )
                has_sparse_or_truncated = False
                for o_df in online_dfs:
                    if o_df is None or o_df.empty:
                        has_sparse_or_truncated = True
                        break
                    non_empty_count = sum(
                        1 for v in o_df.values.flatten()
                        if pd.notna(v) and str(v).strip() not in ('', 'nan', 'none', '-', '—')
                    )
                    density = non_empty_count / max(1, o_df.size)
                    # 允许合法小型双行/三行高密度表（如均值±标准差汇总表），仅拦截空白、极稀疏(<4有效单元格)或明显截断表
                    has_ellipsis_trunc = any(
                        str(v).strip() in ('...', '…', 'See full table')
                        for v in o_df.iloc[-1].values
                    ) if len(o_df) > 0 else False
                    if (len(o_df) <= 1 and non_empty_count < 4) or non_empty_count < 4 or density < 0.25 or has_ellipsis_trunc:
                        has_sparse_or_truncated = True
                        break

                if not is_local_orig_pdf and _is_remote_url(orig_pdf_path) and (_looks_like_pdf_url(orig_pdf_path) or has_sparse_or_truncated):
                    dl_pdf = _download_remote_pdf(orig_pdf_path, remote_temps)
                    if dl_pdf:
                        downloaded_remote_pdf = dl_pdf
                        orig_pdf_path = dl_pdf
                        is_local_orig_pdf = True

                expected_labels, expected_count = (
                    scan_pdf_table_expected_labels(orig_pdf_path) if is_local_orig_pdf else (set(), 0)
                )

                # 收集已获取的在线表格标签
                online_labels = set()
                online_skip_labels = set()
                try:
                    try:
                        from .common import TABLE_LABEL_RE as _TBL_RE
                    except ImportError:
                        from common import TABLE_LABEL_RE as _TBL_RE
                except ImportError:
                    _TBL_RE = None

                def _add_lbl_variant(val):
                    if not val:
                        return
                    online_labels.add(val)
                    online_skip_labels.add(make_safe_filename(val))

                def _register_supp_family(num_str):
                    num_clean = re.sub(r'^[sS]', '', str(num_str or '').strip())
                    if not num_clean:
                        return
                    for v in (
                        f"Table S{num_clean}",
                        f"Supplementary Table S{num_clean}",
                        f"Supplementary Table {num_clean}",
                        f"Supplemental Table S{num_clean}",
                        f"Supplemental Table {num_clean}",
                        f"附表{num_clean}",
                        f"附表S{num_clean}",
                        f"补充表{num_clean}",
                        f"补充表S{num_clean}",
                    ):
                        _add_lbl_variant(v)

                def _register_appendix_family(num_str):
                    num_clean = re.sub(r'^[aA]', '', str(num_str or '').strip())
                    if not num_clean:
                        return
                    for v in (
                        f"Table A{num_clean}",
                        f"Appendix Table A{num_clean}",
                        f"Appendix Table {num_clean}",
                        f"附录表{num_clean}",
                        f"附录表A{num_clean}",
                    ):
                        _add_lbl_variant(v)

                def _register_online_label(raw_lbl_str):
                    if not raw_lbl_str:
                        return
                    raw_s = str(raw_lbl_str)
                    is_supp_raw = is_supplementary(raw_s)
                    candidates_lbl = [format_table_label(raw_s)]
                    if _TBL_RE is not None:
                        for m_emb in _TBL_RE.finditer(raw_s):
                            fmt_emb = format_table_label(m_emb.group(0))
                            # 若原始字符串属于附表（如 "Supplementary Table from sheet 'Table 4' of 'mmc2.xlsx'"），
                            # 将其中嵌入的 "Table 4" 提升为 "Supplementary Table 4"，杜绝误覆盖正文 Table 4
                            if is_supp_raw and fmt_emb and not is_supplementary(fmt_emb):
                                m_plain = re.match(r'^(?:Table\s+|表\s*)(\d+(?:[-.]\d+)*[a-zA-Z]?)$', fmt_emb, re.IGNORECASE)
                                if m_plain:
                                    fmt_emb = f"Supplementary Table {m_plain.group(1)}"
                            candidates_lbl.append(fmt_emb)

                    # Elsevier Object API mmcN 附表编号映射（如 Supplementary Table mmc2-Sheet1 -> Table S2）
                    for m_mmc in re.finditer(r'\bmmc(\d+)\b', raw_s, re.IGNORECASE):
                        _register_supp_family(m_mmc.group(1))
                    # Springer Nature MOESMN 附表编号映射（如 MOESM1_ESM -> Table S1）
                    for m_moesm in re.finditer(r'\bmoesm(\d+)\b', raw_s, re.IGNORECASE):
                        _register_supp_family(m_moesm.group(1))

                    for check_lbl in candidates_lbl:
                        if not check_lbl:
                            continue
                        _add_lbl_variant(check_lbl)

                        # 附表等价族：Table S1 <-> Supplementary Table S1 <-> Supplementary Table 1 <-> 附表1
                        m_supp = re.match(
                            r'^(?:(?:Supplementary|Supplemental)\s+Table\s+S?|Table\s+S|附表\s*S?|补充表\s*S?)(\d+(?:[-.]\d+)*[a-zA-Z]?)$',
                            check_lbl,
                            re.IGNORECASE,
                        )
                        if m_supp:
                            _register_supp_family(m_supp.group(1))
                            continue

                        # 附录表等价族：Table A1 <-> Appendix Table A1 <-> Appendix Table 1 <-> 附录表1
                        m_app = re.match(
                            r'^(?:Appendix\s+Table\s+A?|Table\s+A|附录表\s*A?)(\d+(?:[-.]\d+)*[a-zA-Z]?)$',
                            check_lbl,
                            re.IGNORECASE,
                        )
                        if m_app:
                            _register_appendix_family(m_app.group(1))
                            continue

                        m_ext = re.match(r'^(?:Extended\s+Data\s+Table\s+|Table\s+E)(\d+(?:[-.]\d+)*[a-zA-Z]?)$', check_lbl, re.IGNORECASE)
                        if m_ext:
                            _add_lbl_variant(f"Extended Data Table {m_ext.group(1)}")
                            _add_lbl_variant(f"Table E{m_ext.group(1)}")
                            continue

                        m_cn = re.match(r'^表\s*([A-Za-z]?\d+(?:[-.]\d+)*[a-zA-Z]?)$', check_lbl)
                        if m_cn:
                            _add_lbl_variant(f"Table {m_cn.group(1)}")
                        m_en = re.match(r'^Table\s+([A-Za-z]?\d+(?:[-.]\d+)*[a-zA-Z]?)$', check_lbl, re.IGNORECASE)
                        if m_en:
                            _add_lbl_variant(f"表{m_en.group(1)}")

                for o_df in online_dfs:
                    _register_online_label(o_df.attrs.get('label'))
                    _register_online_label(o_df.attrs.get('table_title'))

                try:
                    try:
                        from .common import canonicalize_table_label_key as _canon_tbl_key
                    except ImportError:
                        from common import canonicalize_table_label_key as _canon_tbl_key
                except ImportError:
                    _canon_tbl_key = None

                online_canon_keys = set()
                if _canon_tbl_key is not None:
                    for ol in online_labels:
                        ck = _canon_tbl_key(ol)
                        if ck is not None:
                            online_canon_keys.add(ck)

                if expected_labels:
                    missing_labels = {
                        lbl for lbl in expected_labels
                        if lbl not in online_labels
                        and not (_canon_tbl_key is not None and _canon_tbl_key(lbl) in online_canon_keys)
                    }
                else:
                    missing_labels = set()
                # 若缺失集合仅包含附表号，且在线已提取的附表总数（如 Elsevier mmc/MOESM 多工作表）>= 预期附表数，
                # 视为已通过附表工作簿覆盖，避免触发伪漏检
                if missing_labels:
                    supp_missing = {lbl for lbl in missing_labels if is_supplementary(lbl)}
                    expected_supp = {lbl for lbl in expected_labels if is_supplementary(lbl)}
                    supp_online_cnt = sum(
                        1 for o_df in online_dfs
                        if is_supplementary(o_df.attrs.get('label') or o_df.attrs.get('table_title'))
                    )
                    if supp_missing and supp_online_cnt >= max(len(expected_supp), len(supp_missing)):
                        missing_labels = missing_labels - supp_missing

                # 若剩余缺失表号全部属于外部补充材料 (Table S* / 附表*) 且正文 PDF 对应页上不存在实际表格线框，
                # 说明该表位于外部独立补充附件（如 MDPI /s1 ZIP、ESM）而非正文 PDF 中，跳过无意义的 120s 本地 PDF 补漏
                if missing_labels and is_local_orig_pdf and all(is_supplementary(lbl) for lbl in missing_labels):
                    try:
                        import pymupdf as _fitz_supp_chk
                        try:
                            from .table_validator import scan_pdf_table_declarations as _scan_supp_decls
                        except ImportError:
                            from table_validator import scan_pdf_table_declarations as _scan_supp_decls
                        _supp_decls_map = _scan_supp_decls(orig_pdf_path) or {}
                        _supp_pages = set()
                        _miss_canon = {_canon_tbl_key(m) for m in missing_labels if _canon_tbl_key is not None and _canon_tbl_key(m)}
                        for _p_idx_s, _decls_s in _supp_decls_map.items():
                            for _d_s in _decls_s:
                                _dl_s = format_table_label(_d_s.get('label', '')) or _d_s.get('label', '')
                                if _dl_s in missing_labels or (
                                    _canon_tbl_key is not None and _canon_tbl_key(_dl_s) in _miss_canon
                                ):
                                    _supp_pages.add(_p_idx_s)
                        if _supp_pages:
                            _has_supp_grid_in_pdf = False
                            with _fitz_supp_chk.open(orig_pdf_path) as _sdoc:
                                for _sp in _supp_pages:
                                    if 0 <= _sp < len(_sdoc):
                                        _stabs = _sdoc[_sp].find_tables()
                                        if _stabs and getattr(_stabs, 'tables', None):
                                            if any(getattr(tb, 'row_count', 0) >= 2 and getattr(tb, 'col_count', 0) >= 2 for tb in _stabs.tables):
                                                _has_supp_grid_in_pdf = True
                                                break
                            if not _has_supp_grid_in_pdf:
                                print(
                                    f"[Online] 缺失表号 {sorted(list(missing_labels))} 仅为外部补充材料引用（本地正文 PDF 对应页无表格结构），"
                                    f"直接采纳在线结果跳过冗余本地 PDF 补漏。"
                                )
                                missing_labels = set()
                                expected_count = min(expected_count, len(online_dfs))
                    except Exception:
                        pass

                # 检查本地 PDF 是否为扫描件/含扫描页，以及是否有潜在表格线框或矢量结构
                # --online-only 模式下不回退本地 PDF，跳过昂贵的逐页 find_tables() 扫描
                has_pdf_table_cues = False
                has_scanned_page = False
                scan_info = {}
                if is_local_orig_pdf and not online_only:
                    try:
                        try:
                            from .table_validator import classify_pdf_scanned_pages
                        except ImportError:
                            from table_validator import classify_pdf_scanned_pages
                        scan_info = classify_pdf_scanned_pages(orig_pdf_path) or {}
                    except Exception:
                        scan_info = {'open_failed': True}

                    local_pdf_corrupt_or_empty = bool(
                        scan_info.get('open_failed') or scan_info.get('total_pages', 0) == 0
                    )
                    if not local_pdf_corrupt_or_empty:
                        try:
                            try:
                                from .pdf_table_extractor import has_text_layer
                            except ImportError:
                                from pdf_table_extractor import has_text_layer
                            if not has_text_layer(orig_pdf_path):
                                has_scanned_page = True
                        except Exception:
                            pass

                        scanned_list = list(scan_info.get('scanned_pages') or [])
                        if scanned_list:
                            # 文本型现代 PDF 若在线已覆盖 100% 预期表声明，1-2 页孤立无文本图页不应拖入本地 OCR
                            online_covered_all_declared = bool(
                                expected_labels
                                and len(missing_labels) == 0
                                and len(online_dfs) >= expected_count
                            )
                            if not (
                                scan_info.get('is_text_based_pdf')
                                and online_covered_all_declared
                                and len(scanned_list) <= 2
                            ):
                                has_scanned_page = True

                    need_table_cues = (
                        not local_pdf_corrupt_or_empty
                        and not expected_labels
                        and expected_count == 0
                        and not has_scanned_page
                    )
                    if need_table_cues:
                        try:
                            import pymupdf as fitz
                            doc = fitz.open(orig_pdf_path)
                            online_tbl_cnt = len(online_dfs)
                            detected_pdf_tables = 0
                            for page in doc:
                                tabs = page.find_tables()
                                valid_tabs = [
                                    tb for tb in (tabs.tables if (tabs and tabs.tables) else [])
                                    if getattr(tb, 'row_count', 0) >= 2 and getattr(tb, 'col_count', 0) >= 2
                                ]
                                if valid_tabs:
                                    detected_pdf_tables += len(valid_tabs)
                                    if detected_pdf_tables > online_tbl_cnt:
                                        has_pdf_table_cues = True
                                        break
                            doc.close()
                        except Exception:
                            pass

                is_complete = False

                if not is_local_orig_pdf:
                    is_complete = bool(online_dfs)
                elif has_scanned_page or has_sparse_or_truncated:
                    # 扫描页或在线预览截断表，完整性未知，严禁提前判定为完整，必须由本地管线补充核查
                    is_complete = False
                elif expected_labels:
                    is_complete = (len(missing_labels) == 0 and len(online_dfs) >= expected_count)
                elif expected_count > 0:
                    is_complete = (len(online_dfs) >= expected_count)
                else:
                    # expected_count == 0 且无扫描页：若既无明确表声明也无矢量表格线索，视为完整
                    is_complete = (not has_pdf_table_cues and len(online_dfs) > 0)

                if not is_complete:
                    if has_scanned_page:
                        print(f"[Online Warning] PDF 包含扫描页或无文本层，表格完整性未知，将由本地管线补充核查。")
                    elif missing_labels:
                        print(f"[Online Warning] 在线提取获得 {len(online_dfs)} 个表，缺失预期表号: {sorted(list(missing_labels))} (全文共检测到 {expected_count} 个表声明)。")
                    elif len(online_dfs) < expected_count:
                        print(f"[Online Warning] 在线提取获得 {len(online_dfs)} 个表，少于全文预期数量 {expected_count} 个表。")
                    elif has_sparse_or_truncated:
                        print(f"[Online Warning] 在线提取获得 {len(online_dfs)} 个表，但检测到稀疏或截断表格，将由本地管线补充核查。")
                    else:
                        print(f"[Online Warning] 在线提取获得 {len(online_dfs)} 个表，但 PDF 中检测到矢量表格线索（未识别到明确表号声明），将由本地管线补充核查。")
                else:
                    cov_cnt = len(expected_labels) if expected_labels else len(online_dfs)
                    print(f"[Online] Got {len(online_dfs)} tables via online HTML source (覆盖全部 {cov_cnt} 个预期表号). Saving...")

                if is_complete or online_only:
                    save_ok = save_tables_to_excel(
                        online_dfs, target_output,
                        getattr(args, 'headers', None), single_file,
                        skip_supplementary=getattr(args, 'skip_supplementary', False)
                    )
                    if save_ok:
                        extracted_online = True
                        print(f"[Online] Successfully extracted tables via online HTML source -> {target_output}")
                        _trigger_zotero_sync(raw_orig_pdf_path, target_output, online_dfs, args)
                        return True
                    else:
                        print(f"[Online Warning] 在线提取的 {len(online_dfs)} 个候选表格在导出质量校验中全部被过滤。")
                else:
                    # 暂不提前落盘至 target_output，避免第一次写出追加脚注/转换上下标后在合并阶段二次读盘自相冲突产生 _p{N}/_v2 重复文件
                    extracted_online = True
                    print(f"[Online -> PDF Supplement] 已保留 {len(online_dfs)} 个在线表格，将由本地 PDF 管线补充剩余缺失表格...")
            else:
                print("[Online] Online extraction returned no tables; falling back to PDF.")
        except Exception as e:
            print(f"[Online Warning] Online extraction failed or skipped: {e}")

    if online_only:
        print("[Mode] --online-only set. Skipping PDF fallback.")
        if extracted_online:
            save_ok = save_tables_to_excel(
                online_dfs, target_output,
                getattr(args, 'headers', None), single_file,
                skip_supplementary=getattr(args, 'skip_supplementary', False)
            )
            if save_ok:
                _trigger_zotero_sync(raw_orig_pdf_path, target_output, online_dfs, args)
                return True
            return False
        return False

    # 2. PDF 本地提取模式（结构化优先，OCR 兜底）
    structured = getattr(args, 'structured_file', None)
    if not (structured and os.path.exists(structured)):
        if downloaded_remote_pdf is None and _is_remote_url(pdf_path):
            downloaded_remote_pdf = _download_remote_pdf(pdf_path, remote_temps)
        if downloaded_remote_pdf and _is_remote_url(pdf_path):
            print(f"[PDF -> Remote] 已将远程 PDF 下载至临时本地文件: {downloaded_remote_pdf}")
            orig_pdf_path = downloaded_remote_pdf
            proc_pdf, dl_cand_pages, dl_remediated = _preprocess_local_pdf(downloaded_remote_pdf, remote_temps)
            pdf_path = proc_pdf
            if candidate_pages is None:
                candidate_pages = dl_cand_pages
            remediated = dl_remediated
        elif remediated is None and isinstance(pdf_path, str) and os.path.isfile(pdf_path):
            proc_pdf, local_cand_pages, local_remediated = _preprocess_local_pdf(pdf_path, remote_temps)
            pdf_path = proc_pdf
            if candidate_pages is None:
                candidate_pages = local_cand_pages
            remediated = local_remediated

    is_remote_non_pdf_input = _is_remote_url(pdf_path)
    if is_remote_non_pdf_input and not (structured and os.path.exists(structured)):
        if extracted_online and online_dfs:
            save_ok = save_tables_to_excel(
                online_dfs, target_output,
                getattr(args, 'headers', None), single_file,
                skip_supplementary=getattr(args, 'skip_supplementary', False)
            )
            if save_ok:
                _trigger_zotero_sync(raw_orig_pdf_path, target_output, online_dfs, args)
                return True
        print("[Notice] 在线抓取未获取到表格，且输入 URL 非本地 PDF 文件，跳过本地 PDF/OCR 管线。")
        return False

    print("[PDF] Executing structured table extraction pipeline...")

    # 本地离线结构化文件支持
    if structured and os.path.exists(structured):
        try:
            with open(structured, encoding='utf-8') as f:
                content = f.read()
            vlm_dfs = parse_structured_vlm_content(content)
            if vlm_dfs:
                print(f"[PDF -> Structured] Extracted {len(vlm_dfs)} structured tables from local file.")
                combined_struct_dfs = _merge_online_and_pdf_tables(online_dfs, vlm_dfs)

                if save_tables_to_excel(combined_struct_dfs, target_output, getattr(args, 'headers', None), single_file,
                                        skip_supplementary=getattr(args, 'skip_supplementary', False)):
                    _trigger_zotero_sync(raw_orig_pdf_path, target_output, combined_struct_dfs, args)
                    return True
        except Exception as e:
            print(f"[PDF -> Structured Warning] Failed to parse structured file: {e}")

    # 使用结构化提取管线（带全局时间预算护栏与在线保底回退）
    pdf_extracted = False
    _local_pdf_timed_out = False
    _local_pdf_failed = False
    _local_pdf_ocr_ran = False
    if extract_tables_from_pdf is not None:
        import threading as _th_pdf_b
        try:
            _cfg_pdf = load_config() if callable(load_config) else {}
        except Exception:
            _cfg_pdf = {}
        try:
            _raw_pdf_budget = os.getenv("PDF_EXTRACTION_BUDGET_S") or (_cfg_pdf or {}).get("PDF_EXTRACTION_BUDGET_S")
            if _raw_pdf_budget:
                local_pdf_budget_s = max(0.05, float(_raw_pdf_budget))
            else:
                local_pdf_budget_s = 150.0
                # 超长学位论文/专著 (>80 页) 且无在线表格时，适度放宽本地预算至 195s（仍远低于 300s 外部上限）
                if not (extracted_online and online_dfs) and isinstance(pdf_path, str) and os.path.isfile(pdf_path):
                    try:
                        import pymupdf as _fitz_b
                        with _fitz_b.open(pdf_path) as _bdoc:
                            if len(_bdoc) > 80:
                                local_pdf_budget_s = 195.0
                    except Exception:
                        pass
        except Exception:
            local_pdf_budget_s = 150.0
        if extracted_online and online_dfs:
            # 已有在线保底表格时收紧本地补漏预算，确保在线+本地总耗时稳控在 300s 护栏内
            local_pdf_budget_s = min(local_pdf_budget_s, 120.0)

        pdf_cancel_event = _th_pdf_b.Event()
        pdf_budget_timer = _th_pdf_b.Timer(local_pdf_budget_s, pdf_cancel_event.set)
        pdf_budget_timer.daemon = True
        pdf_budget_timer.start()

        _partial_pdf_results = []

        def _invoke_pdf_pipeline():
            try:
                return extract_tables_from_pdf(
                    pdf_path,
                    use_ocr_fallback=True,
                    candidate_pages=candidate_pages,
                    remediated=remediated,
                    time_budget_s=local_pdf_budget_s,
                    cancel_event=pdf_cancel_event,
                    partial_results_sink=_partial_pdf_results,
                )
            except TypeError:
                try:
                    return extract_tables_from_pdf(
                        pdf_path,
                        use_ocr_fallback=True,
                        candidate_pages=candidate_pages,
                        remediated=remediated,
                        time_budget_s=local_pdf_budget_s,
                        cancel_event=pdf_cancel_event,
                    )
                except TypeError:
                    return extract_tables_from_pdf(
                        pdf_path,
                        use_ocr_fallback=True,
                        candidate_pages=candidate_pages,
                        remediated=remediated,
                    )

        try:
            _pipe_box = {"out": None, "err": None}

            def _run_pipe():
                try:
                    _pipe_box["out"] = _invoke_pdf_pipeline()
                except Exception as _ep:
                    _pipe_box["err"] = _ep

            _pipe_th = _th_pdf_b.Thread(target=_run_pipe, daemon=True)
            _pipe_th.start()
            # 给予协作式取消收口宽限；若底层 C 扩展仍未返回则强制接管并落盘已得局部/在线表
            _grace_s = min(15.0, max(0.15, local_pdf_budget_s * 0.2))
            _pipe_th.join(timeout=local_pdf_budget_s + _grace_s)

            if _pipe_th.is_alive():
                _local_pdf_timed_out = True
                pdf_cancel_event.set()
                _b_label = f"{int(local_pdf_budget_s)}s" if local_pdf_budget_s >= 1.0 else f"{local_pdf_budget_s:.2f}s"
                try:
                    recovered_partial = [
                        r for r in list(_partial_pdf_results)
                        if isinstance(r, dict) and r.get('df') is not None and not getattr(r['df'], 'empty', True)
                    ]
                except Exception:
                    recovered_partial = []
                if recovered_partial:
                    try:
                        try:
                            from .pdf_table_extractor import _dedup_same_page_tables as _dedup_partial
                        except ImportError:
                            from pdf_table_extractor import _dedup_same_page_tables as _dedup_partial
                        recovered_partial = _dedup_partial(recovered_partial, pdf_path=None)
                    except Exception:
                        pass
                    try:
                        from table_postprocess import merge_continuation_tables as _merge_partial
                        _rec_dfs = [r['df'] for r in recovered_partial if r.get('df') is not None]
                        _merged_rec = _merge_partial(_rec_dfs)
                        if _merged_rec and len(_merged_rec) < len(_rec_dfs):
                            recovered_partial = [
                                {
                                    'df': _mdf,
                                    'page_idx': _mdf.attrs.get('page_idx', 0) if hasattr(_mdf, 'attrs') else 0,
                                    'table_idx': _mi,
                                    'bbox': None,
                                }
                                for _mi, _mdf in enumerate(_merged_rec)
                            ]
                    except Exception:
                        pass
                    print(
                        f"[PDF Budget Guard] 本地 PDF 管线达到总预算上限 ({_b_label})，"
                        f"优雅回收已提取的 {len(recovered_partial)} 个表格！"
                    )
                    results, logs = recovered_partial, []
                elif extracted_online and online_dfs:
                    print(f"[PDF Budget Guard] 本地 PDF 补漏达到总预算上限 ({_b_label})，立即收口并保底落盘已提取的 {len(online_dfs)} 个在线表格！")
                    results, logs = [], []
                else:
                    print(f"[PDF Budget Guard] 本地 PDF 管线达到总预算上限 ({_b_label})，强制收口返回。")
                    results, logs = [], []
            elif _pipe_box["err"] is not None:
                raise _pipe_box["err"]
            else:
                results, logs = _pipe_box["out"] or ([], [])
                if any(
                    any(tag in str(_lg) for tag in ("Step 3b", "Step 5", "PaddleOCR", "MinerU", "OCR"))
                    for _lg in (logs or [])
                ):
                    _local_pdf_ocr_ran = True

            for log_line in logs:
                print(f"  [Pipeline] {log_line}")

            if results:
                dfs = [r['df'] for r in results]
                extractors = [r['df'].attrs.get('extractor', 'unknown') for r in results]
                print(f"[PDF] 提取到 {len(dfs)} 个表格 (extractors: {set(extractors)})")
                
                # 在线高保真表格与 PDF 补漏表格智能合并（比对覆盖度，杜绝盲目丢弃完整本地表）
                combined_dfs = _merge_online_and_pdf_tables(online_dfs, dfs)

                if save_tables_to_excel(combined_dfs, target_output, getattr(args, 'headers', None), single_file,
                                        skip_supplementary=getattr(args, 'skip_supplementary', False)):
                    print(f"[PDF] Successfully exported tables to: {target_output}")
                    pdf_extracted = True
                    _trigger_zotero_sync(raw_orig_pdf_path, target_output, combined_dfs, args)
                    return True
            else:
                print("[PDF] 结构化管线未提取到表格，尝试 OCR/切图备用管线...")
        except Exception as e:
            _local_pdf_failed = True
            print(f"[PDF] 管线异常: {e}，尝试 OCR/切图备用管线...")
        finally:
            pdf_budget_timer.cancel()
            pdf_cancel_event.set()

    # 当结构化管线不可用/异常/未运行 OCR 兜底（且未触发外层总预算超时）时，触发 OCR / 切图兜底回退
    if not pdf_extracted and not _local_pdf_timed_out and (
        extract_tables_from_pdf is None or _local_pdf_failed or not _local_pdf_ocr_ran
    ):
        print("[PDF] 正在进入 PaddleOCR / PP-StructureV3 兜底切图回退管线...")
        if ocr_client:
            try:
                full_md = ocr_client.run_paddleocr_vl(pdf_path, pages=None, cancel_event=None)
                if full_md:
                    vlm_dfs = parse_structured_vlm_content(full_md)
                    combined_vlm_dfs = _merge_online_and_pdf_tables(online_dfs, vlm_dfs)

                    if combined_vlm_dfs and save_tables_to_excel(combined_vlm_dfs, target_output, getattr(args, 'headers', None), single_file,
                                                                        skip_supplementary=getattr(args, 'skip_supplementary', False)):
                        print(f"[PDF -> PaddleOCR-VL-1.6] Successfully exported tables to: {target_output}")
                        _trigger_zotero_sync(raw_orig_pdf_path, target_output, combined_vlm_dfs, args)
                        return True
            except Exception as e:
                print(f"[PDF -> VLM Notice] VLM execution note: {e}")

        try:
            import glob as _glob_sync
            _pre_xlsx_mtimes = (
                {p: os.path.getmtime(p) for p in _glob_sync.glob(os.path.join(target_output, "*.xlsx")) if is_valid_xlsx_filename(p)}
                if os.path.isdir(target_output) else {}
            )
            print("[PDF -> PP-StructureV3] 正在使用 PP-StructureV3 / 切图识别表格并导出 Excel...")
            crop_kwargs = {"existing_dfs": online_dfs}
            if online_skip_labels:
                crop_kwargs["skip_labels"] = online_skip_labels
            try:
                crop_ok = export_crops_to_excel(pdf_path, target_output, **crop_kwargs)
            except TypeError:
                crop_ok = export_crops_to_excel(pdf_path, target_output, existing_dfs=online_dfs)
            if crop_ok:
                print(f"[PDF -> PP-StructureV3] 已成功识别并导出表格至: {target_output}")
                exported_dfs = list(online_dfs) if online_dfs else []
                try:
                    if os.path.isfile(target_output):
                        _xlsx_cands = [target_output]
                    else:
                        _all_xlsxs = sorted(p for p in _glob_sync.glob(os.path.join(target_output, "*.xlsx")) if is_valid_xlsx_filename(p))
                        _fresh_xlsxs = [
                            p for p in _all_xlsxs
                            if p not in _pre_xlsx_mtimes or os.path.getmtime(p) > _pre_xlsx_mtimes[p]
                        ]
                        _xlsx_cands = _fresh_xlsxs if _fresh_xlsxs else _all_xlsxs
                    if _xlsx_cands:
                        _loaded = []
                        for _xp in _xlsx_cands:
                            try:
                                _sheets = pd.read_excel(_xp, sheet_name=None, dtype=str, keep_default_na=False)
                                _base = os.path.splitext(os.path.basename(_xp))[0]
                                for _sn, _sdf in _sheets.items():
                                    if _sdf is not None and not _sdf.empty:
                                        _sdf.attrs.setdefault('label', _base if len(_sheets) == 1 else _sn)
                                        _loaded.append(_sdf)
                            except Exception:
                                pass
                        if _loaded and (
                            not exported_dfs
                            or len(_loaded) > len(exported_dfs)
                            or (
                                len(_loaded) == len(exported_dfs)
                                and any(_loaded[i].shape != exported_dfs[i].shape for i in range(len(_loaded)))
                            )
                        ):
                            exported_dfs = _loaded
                except Exception:
                    pass
                _trigger_zotero_sync(raw_orig_pdf_path, target_output, exported_dfs, args)
                return True
        except Exception as e:
            print(f"[PDF -> PP-StructureV3 Notice] Export notice: {e}")

    # 如果在线已经提取了部分表格，即使本地补充未抓取到更多表格，在此统一落盘并视为任务成功
    if extracted_online and online_dfs:
        save_ok = save_tables_to_excel(
            online_dfs, target_output,
            getattr(args, 'headers', None), single_file,
            skip_supplementary=getattr(args, 'skip_supplementary', False)
        )
        if save_ok:
            _trigger_zotero_sync(raw_orig_pdf_path, target_output, online_dfs, args)
            return True
        return False

    return False


def main():
    parser = argparse.ArgumentParser(description="Zotero Table Extractor - Extract tables from PDF/HTML to Excel")
    parser.add_argument("--pdf", required=True, help="Path to a PDF file, a directory of PDFs, or a .txt file containing PDF paths")
    parser.add_argument("--output", required=True, help="Path to save the output Excel file (or directory for batch mode)")
    parser.add_argument("--headers", help="Comma-separated custom column names")
    parser.add_argument("--table-idx", default="all", help="Table index to extract (0-based integer, 'first', or 'all')")
    
    parser.add_argument("--db-path", help="Path to zotero.sqlite database (optional)")
    parser.add_argument("--firecrawl-key", help="Firecrawl API Key (optional)")
    parser.add_argument("--springer-key", help="Springer Nature Full Text (TDM) API Key (optional)")
    parser.add_argument("--online-only", action="store_true", help="Extract online only, do not fall back to PDF")
    parser.add_argument("--pdf-only", action="store_true", help="Skip online extraction and extract from PDF directly")
    parser.add_argument("--skip-supplementary", action="store_true", help="Skip extraction of supplementary/appendix tables")
    parser.add_argument("--single-file", action="store_true", help="Save all extracted tables into a single Excel file with multiple sheets")
    parser.add_argument("--enable-llm", action="store_true", help="Enable LLM table reasoner for complex hierarchical headers and recovery")
    parser.add_argument(
        "--mineru-popo",
        choices=["off", "auto", "on"],
        default=None,
        help="Optional MinerU-Popo post-processing hook (default off; 'auto' enables when CUDA or Apple Silicon M-series is detected)",
    )
    parser.add_argument(
        "--enable-popo",
        action="store_true",
        help="Shorthand to enable optional MinerU-Popo post-processing hook (hardware-aware auto mode unless MINERU_POPO_ENABLED=on)",
    )
    
    # 生态与增强引擎联动选项 (可选开关，默认关闭或自动)
    parser.add_argument("--sync-zotero", action="store_true", help="Enable PyZotero & Zotero-Better-Notes ecosystem sync (attach .xlsx and create preview note, default disabled)")
    parser.add_argument("--zotero-api-key", help="Zotero Web API Key for PyZotero sync")
    parser.add_argument("--zotero-user-id", help="Zotero User ID / Library ID for PyZotero sync")
    parser.add_argument("--ocr-engine", choices=["auto", "paddleocr", "docling", "mineru"], default="auto", help="OCR engine preference")

    parser.add_argument("--cnki-strategy", choices=["auto", "scrapling", "playwright"], default="auto",
                        help="CNKI extraction strategy: 'auto' (try both), 'scrapling', 'playwright'")
    parser.add_argument("--headed", action="store_true", help="Launch Playwright in headed mode")
    parser.add_argument("--user-data-dir", help="Path to browser user profile data directory")
    parser.add_argument(
        "--install-bsk",
        action="store_true",
        help="Ensure the BrowserSkill (bsk) CLI dependency is installed for Windows/macOS/Linux before extracting",
    )
    parser.add_argument(
        "--no-bsk",
        action="store_true",
        help="Disable BrowserSkill (bsk) fallback during online extraction",
    )
    parser.add_argument("--workers", type=int, default=4, help="Number of worker threads for batch mode")
    parser.add_argument("--sequential", action="store_true", help="Disable single-item race mode")
    parser.add_argument("--doi", help="Pre-resolved DOI")
    parser.add_argument("--url", help="Pre-resolved URL")
    parser.add_argument("--title", help="Pre-resolved paper Title")
    
    args = parser.parse_args()

    if getattr(args, 'no_bsk', False) and getattr(args, 'install_bsk', False):
        parser.error("--no-bsk cannot be combined with --install-bsk")

    if getattr(args, 'no_bsk', False):
        os.environ["ZTE_DISABLE_BROWSERSKILL"] = "1"
    elif getattr(args, 'install_bsk', False) or (
        not getattr(args, 'pdf_only', False)
        and (os.environ.get("ZTE_AUTO_INSTALL_BSK") or "").strip().lower() in ("1", "true", "yes")
    ):
        try:
            try:
                from .browserskill_setup import install_browserskill
            except ImportError:
                from browserskill_setup import install_browserskill
            bsk_info = install_browserskill(run_doctor=False)
            print(f"[BrowserSkill Setup] {bsk_info.get('message', 'ready')}")
        except Exception as exc:
            print(f"[BrowserSkill Setup Warning] {exc}")
    
    if isinstance(getattr(args, 'headers', None), str):
        args.headers = [h.strip() for h in args.headers.split(',') if h.strip()]

    if getattr(args, 'ocr_engine', None) and args.ocr_engine != 'auto':
        os.environ["OCR_ENGINE"] = args.ocr_engine

    if getattr(args, 'mineru_popo', None):
        os.environ["MINERU_POPO_ENABLED"] = args.mineru_popo
    elif getattr(args, 'enable_popo', False):
        os.environ["MINERU_POPO_ENABLED"] = "auto"

    if getattr(args, 'springer_key', None):
        os.environ["SPRINGER_API_KEY"] = str(args.springer_key).strip()

    def _normalize_bare_doi_to_url(raw_val: str) -> Optional[str]:
        s = str(raw_val or "").strip()
        if not s:
            return None
        if s.lower().startswith("doi:"):
            s = s[4:].strip()
        if re.match(r"^10\.\d{4,9}/\S+$", s):
            return f"https://doi.org/{s}"
        return None

    pdf_input = args.pdf
    pdf_list = []

    if os.path.isfile(pdf_input):
        if pdf_input.lower().endswith(".pdf"):
            pdf_list = [pdf_input]
        elif pdf_input.lower().endswith(".txt"):
            try:
                with open(pdf_input, "r", encoding="utf-8", errors="ignore") as f:
                    for line_no, line in enumerate(f, start=1):
                        line_str = line.strip().strip('"').strip("'")
                        if not line_str or line_str.startswith("#"):
                            continue
                        if os.path.isfile(line_str) and line_str.lower().endswith(".pdf"):
                            pdf_list.append(line_str)
                        elif line_str.startswith(("http://", "https://")):
                            pdf_list.append(line_str)
                        else:
                            doi_url = _normalize_bare_doi_to_url(line_str)
                            if doi_url:
                                pdf_list.append(doi_url)
                            else:
                                print(f"[Warning] .txt 清单第 {line_no} 行路径不存在或非 PDF/DOI，已跳过: {line_str}")
            except Exception as e:
                print(f"Error reading path list file {pdf_input}: {e}")
                sys.exit(1)
        else:
            print(f"Error: 不支持的文件格式 '{os.path.splitext(pdf_input)[1]}'。本技能仅支持 PDF 文件 (.pdf)、清单文件 (.txt) 或 PDF 目录。")
            sys.exit(1)
    elif os.path.isdir(pdf_input):
        import glob
        pdf_list = sorted(glob.glob(os.path.join(pdf_input, "**", "*.pdf"), recursive=True))
        if not pdf_list:
            pdf_list = sorted(glob.glob(os.path.join(pdf_input, "*.pdf")))
    else:
        # 支持直接传入在线文献 URL 或裸 DOI（如 10.1007/s00126-020-00994-x）
        if pdf_input.startswith(("http://", "https://")):
            pdf_list = [pdf_input]
        else:
            doi_url = _normalize_bare_doi_to_url(pdf_input)
            if doi_url:
                pdf_list = [doi_url]
                if not getattr(args, 'doi', None):
                    args.doi = doi_url[len("https://doi.org/"):]
            else:
                print(f"Error: 指定的路径或文件不存在: {pdf_input}")
                sys.exit(1)

    if not pdf_list:
        print(f"Error: 未在指定输入路径找到任何有效 PDF 文件: {pdf_input}")
        sys.exit(1)

    if len(pdf_list) == 1:
        target = pdf_list[0]
        cli_plan = {}
        if getattr(args, 'doi', None):
            cli_plan['doi'] = args.doi
        if getattr(args, 'url', None):
            cli_plan['url'] = args.url
        if getattr(args, 'title', None):
            cli_plan['title'] = args.title
        print(f"Processing PDF target: {target}")
        success = process_single_pdf(target, args, plan=(cli_plan or None))
        print(f"\nCompleted! Processed 1 file: {'Success' if success else 'Failed'}")
        return 0 if success else 1
    else:
        workers = getattr(args, 'workers', 4) or 4
        print(f"=== Starting batch extraction of {len(pdf_list)} PDF files (workers={workers}) ===")
        success_count = 0
        fail_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
            future_to_pdf = {executor.submit(process_single_pdf, p, args, is_batch=True): p for p in pdf_list}
            for fut in concurrent.futures.as_completed(future_to_pdf):
                p = future_to_pdf[fut]
                try:
                    res = fut.result()
                    if res:
                        success_count += 1
                        print(f"[Batch Success] {os.path.basename(p)}")
                    else:
                        fail_count += 1
                        print(f"[Batch Failed] {os.path.basename(p)}")
                except Exception as e:
                    fail_count += 1
                    print(f"[Batch Error] {os.path.basename(p)}: {e}")
        print(f"\nBatch Completed! Total: {len(pdf_list)}, Success: {success_count}, Failed: {fail_count}")
        return 1 if fail_count else 0

if __name__ == "__main__":
    sys.exit(main())
