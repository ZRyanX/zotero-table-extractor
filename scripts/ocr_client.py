#!/usr/bin/env python3
"""
ocr_client.py — PaddleOCR 在线 API 客户端（支持 PP-StructureV3 与 PaddleOCR-VL-1.6）。

通过 AIStudio 在线 API (https://paddleocr.aistudio-app.com/api/v2/ocr/jobs) 调度：
1. PP-StructureV3: 用于前置版面分析、表格定位与切图提取；
2. PaddleOCR-VL-1.6: 用于后置高精度多模态 VLM 表格结构化解析；
3. 两阶段串联流水线 (run_ppstructure_vlm_pipeline): PP-StructureV3 先定位表格 -> PaddleOCR-VL-1.6 精细解析。
"""

import io
import json
import os
import re
import sys
import glob
import time
import shutil
import tempfile
import threading
import zipfile
import subprocess
import collections
from contextlib import contextmanager
from typing import List, Dict, Any, Optional, Union, Tuple, Set

import logging
import requests
import pandas as pd
try:
    import numpy as np
except ImportError:
    np = None

logger = logging.getLogger(__name__)

try:
    import pymupdf as fitz
except ImportError:
    import fitz
sys.modules['fitz'] = fitz

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    from .common import load_config, clean_text, clean_latex_and_ocr, TABLE_LABEL_RE, format_table_label, table_labels_equivalent
except ImportError:
    from common import load_config, clean_text, clean_latex_and_ocr, TABLE_LABEL_RE, format_table_label, table_labels_equivalent

try:
    from .table_postprocess import parse_structured_vlm_content, should_promote_first_row, is_default_or_unnamed_columns, read_html_preserving_text
except ImportError:
    try:
        from table_postprocess import parse_structured_vlm_content, should_promote_first_row, is_default_or_unnamed_columns, read_html_preserving_text
    except ImportError:
        parse_structured_vlm_content = None
        should_promote_first_row = None
        is_default_or_unnamed_columns = None

try:
    from .pdf_page_filter import page_may_contain_tables
except ImportError:
    try:
        from pdf_page_filter import page_may_contain_tables
    except ImportError:
        page_may_contain_tables = None


# ===========================================================================
# 在线 API 常量
# ===========================================================================

JOB_URL = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"

OPTIONAL_PAYLOAD = {
    "useDocOrientationClassify": False,
    "useDocUnwarping": False,
    "useChartRecognition": False,
}


def get_optional_payload(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """
    根据本地文档方向检测器可用性动态生成 optionalPayload。
    - 当本地 Tier 1/2 doc_orientation_detector 可用时，保持 useDocOrientationClassify=False，
      避免与本地无损校准发生二次重复翻转；
    - 当本地模型缺失或 ONNX 运行时不可用 (优雅降级) 时，动态将 useDocOrientationClassify 置为 True，
      确保旋转扫描页在云端仍有方向纠偏防线。
    """
    payload = dict(OPTIONAL_PAYLOAD)
    if config:
        if "USE_DOC_ORIENTATION_CLASSIFY" in config:
            payload["useDocOrientationClassify"] = bool(config["USE_DOC_ORIENTATION_CLASSIFY"])
            return payload
        if "useDocOrientationClassify" in config:
            payload["useDocOrientationClassify"] = bool(config["useDocOrientationClassify"])
            return payload

    local_available = False
    try:
        try:
            from .doc_orientation_detector import get_orientation_detector
        except ImportError:
            from doc_orientation_detector import get_orientation_detector
        detector = get_orientation_detector()
        if detector is not None and detector.is_available():
            local_available = True
    except Exception:
        local_available = False

    if not local_available:
        payload["useDocOrientationClassify"] = True
    return payload


def _sleep_cancel_aware(seconds: float, cancel_event=None) -> bool:
    """可响应取消事件的休眠函数，若收到取消信号返回 True。"""
    steps = max(1, int(seconds * 2))
    for _ in range(steps):
        if cancel_event is not None and cancel_event.is_set():
            return True
        time.sleep(seconds / steps)
    return False


# ===========================================================================
# MinerU 官方 API 客户端与多云视觉容灾集成
# ===========================================================================

def format_page_ranges(page_ranges: Optional[Union[str, List[int]]]) -> Optional[str]:
    """格式化页码范围参数，兼容整数列表 (0-based) 与字符串范围 (如 '1-3,5')。"""
    if not page_ranges:
        return None
    if isinstance(page_ranges, str):
        return page_ranges.strip()
    if isinstance(page_ranges, (list, tuple, set)):
        if not page_ranges:
            return None
        # 内部页码集合统一为 0-based 索引，无条件转换为 MinerU 官方要求的 1-based 页码
        sorted_p = [p + 1 for p in sorted(set(int(p) for p in page_ranges))]
        ranges = []
        start = sorted_p[0]
        end = sorted_p[0]
        for p in sorted_p[1:]:
            if p == end + 1:
                end = p
            else:
                ranges.append(f"{start}-{end}" if start != end else f"{start}")
                start = end = p
        ranges.append(f"{start}-{end}" if start != end else f"{start}")
        return ",".join(ranges)
    return str(page_ranges)


def _count_requested_pages(page_ranges: Optional[Union[str, List[int]]], default_total: int) -> int:
    """计算实际请求提取的目标页数（兼容 0-based 列表或 '1-3,5' 字符串范围）。"""
    if not page_ranges:
        return default_total
    if isinstance(page_ranges, (list, tuple, set)):
        return len(set(page_ranges)) if page_ranges else default_total
    if isinstance(page_ranges, str):
        pages_set = set()
        for part in page_ranges.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                try:
                    s_p, e_p = part.split("-", 1)
                    s_i, e_i = int(s_p.strip()), int(e_p.strip())
                    if e_i >= s_i > 0:
                        pages_set.update(range(s_i, e_i + 1))
                except Exception:
                    pass
            elif part.isdigit():
                pages_set.add(int(part))
        if pages_set:
            return len(pages_set)
    return default_total


def _extract_polymorphic_text(val: Any) -> str:
    """多态文本提取辅助函数：统一兼容字符串、字典、字典列表或多层嵌套。"""
    if not val:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, dict):
        txt = (
            val.get("text") or
            val.get("content") or
            val.get("title") or
            val.get("caption") or
            val.get("raw") or
            val.get("value") or
            ""
        )
        if txt:
            return str(txt).strip()
        nested = val.get("children") or val.get("blocks") or val.get("items") or val.get("paragraphs") or val.get("lines") or val.get("spans")
        if nested:
            return _extract_polymorphic_text(nested)
        parts = [str(v).strip() for v in val.values() if isinstance(v, (str, int, float)) and str(v).strip()]
        return " ".join(parts).strip()
    if isinstance(val, (list, tuple, set)):
        parts = []
        for sub in val:
            txt = _extract_polymorphic_text(sub)
            if txt:
                parts.append(txt)
        return " ".join(parts).strip()
    return str(val).strip()


def _make_columns_unique(cols: List[str]) -> List[str]:
    """生成绝对唯一的列名列表，杜绝重名冲突。"""
    seen = set()
    unique_cols = []
    for idx, c in enumerate(cols):
        candidate = c if (c and str(c).strip()) else f"Col_{idx+1}"
        if candidate not in seen:
            seen.add(candidate)
            unique_cols.append(candidate)
        else:
            k = 1
            new_name = f"{candidate}_{k}"
            while new_name in seen:
                k += 1
                new_name = f"{candidate}_{k}"
            seen.add(new_name)
            unique_cols.append(new_name)
    return unique_cols


SUB_MAP = str.maketrans('0123456789+-=()aehijklmnoprstuvx', '₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ')
SUP_MAP = str.maketrans('0123456789+-−=()ni', '⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻⁼⁽⁾ⁿⁱ')

def _convert_sub_sup(text: str) -> str:
    """将 HTML 中的 <sub>/<sup> 标签转换为高保真 Unicode 上下标，确保 pd.read_html 及导出时学术符号完整。"""
    text = re.sub(r'<sub>(.*?)</sub>', lambda m: m.group(1).translate(SUB_MAP), text, flags=re.IGNORECASE)
    text = re.sub(r'<sup>(.*?)</sup>', lambda m: m.group(1).translate(SUP_MAP), text, flags=re.IGNORECASE)
    return text


def _parse_mineru_table_html(table_html_or_md: str) -> List[pd.DataFrame]:
    """将 MinerU 返回的 table_body (HTML 或 Markdown) 安全解析为 DataFrame 列表。"""
    if not isinstance(table_html_or_md, str):
        if isinstance(table_html_or_md, dict):
            table_html_or_md = (
                table_html_or_md.get("html") or
                table_html_or_md.get("body") or
                table_html_or_md.get("markdown") or
                table_html_or_md.get("text") or
                ""
            )
        table_html_or_md = str(table_html_or_md) if table_html_or_md is not None else ""
    if not table_html_or_md or not table_html_or_md.strip():
        return []
    content = table_html_or_md.strip()

    if "<table" in content.lower():
        try:
            converted_content = _convert_sub_sup(content)
            # 锁定单元格为 str，避免自动将样号 001、范围 10-20、编码等误转为数值/日期
            dfs = read_html_preserving_text(converted_content)
            cleaned_dfs = []
            for df in dfs:
                if df is None or df.empty:
                    continue
                # 规范化并展开 MultiIndex 复合表头
                if isinstance(df.columns, pd.MultiIndex):
                    flat_cols = []
                    for col_tuple in df.columns:
                        parts = []
                        for p in col_tuple:
                            if p is None:
                                continue
                            p_str = clean_latex_and_ocr(clean_text(str(p))).strip()
                            # 仅过滤系统生成的 unnamed 或纯数字列标签如 col_1，保护真实词汇如 Color, Cold, Column
                            if p_str and not re.match(r'^(?:unnamed\b|col[_\s]*\d+$)', p_str, re.IGNORECASE) and p_str.lower() not in ('nan', 'none'):
                                if not parts or p_str != parts[-1]:
                                    parts.append(p_str)
                        flat_cols.append('_'.join(parts) if parts else '')
                    df.columns = _make_columns_unique(flat_cols)
                else:
                    # 检查是否为未识别出 <th> 的默认数字列名 (0, 1, 2...)
                    if is_default_or_unnamed_columns is not None:
                        is_default_int_cols = df.attrs.get('header_source') != 'explicit' and is_default_or_unnamed_columns(df.columns)
                    else:
                        is_default_int_cols = (
                            isinstance(df.columns, pd.RangeIndex) or
                            list(df.columns) == list(range(len(df.columns))) or
                            [str(c).strip() for c in df.columns] == [str(i) for i in range(len(df.columns))]
                        )
                    if is_default_int_cols:
                        promote = should_promote_first_row(df) if should_promote_first_row is not None else False
                        if promote:
                            first_row = [clean_latex_and_ocr(clean_text(str(x))).strip() for x in df.iloc[0]]
                            df = df.iloc[1:].reset_index(drop=True)
                            df.columns = _make_columns_unique(first_row)
                        else:
                            cols = [f"Col_{i+1}" for i in range(len(df.columns))]
                            df.columns = cols
                    else:
                        cols = [
                            clean_latex_and_ocr(clean_text(str(c))).strip()
                            if pd.notna(c) and not re.match(r'^(?:unnamed\b|col[_\s]*\d+$|none$|nan$)', str(c).strip(), re.IGNORECASE)
                            else f"Col_{i+1}"
                            for i, c in enumerate(df.columns)
                        ]
                        df.columns = _make_columns_unique(cols)
                cleaned_dfs.append(df)
            if cleaned_dfs:
                return cleaned_dfs
        except Exception:
            pass

    # Markdown 表格降级解析
    if parse_structured_vlm_content is not None:
        return parse_structured_vlm_content(content)
    return []


class HostHeaderSSLAdapter(requests.adapters.HTTPAdapter):
    """确保在通过直连 IP 访问时，TLS SNI 与证书校验严格绑定至原始目标主机名。"""
    def __init__(self, host: str, **kwargs):
        self.expected_host = host
        super().__init__(**kwargs)

    def init_poolmanager(self, *args, **kwargs):
        kwargs['assert_hostname'] = self.expected_host
        kwargs['server_hostname'] = self.expected_host
        super().init_poolmanager(*args, **kwargs)

    def proxy_manager_for(self, proxy, **proxy_kwargs):
        # HTTPS target identity must survive HTTP CONNECT / SOCKS pooling too.
        proxy_kwargs['assert_hostname'] = self.expected_host
        proxy_kwargs['server_hostname'] = self.expected_host
        return super().proxy_manager_for(proxy, **proxy_kwargs)


def download_resilient_asset(url: str, timeout: int = 60) -> Optional[bytes]:
    """
    高可用弹性下载器，专为 OpenXLab CDN 与代理/TUN 环境网络加固。
    1. 首选标准 requests.get 下载；
    2. 若触发 SSL_ERROR_SYSCALL、UNEXPECTED_EOF_WHILE_READING、ConnectionError 或握手中断：
       自动通过 AliDNS / Tencent DoH 获取真实公网 CDN 节点 IP，并以原始 Host 直连重试（保持 TLS 身份校验）；
    3. 成功下载后返回 bytes 数据，失败返回 None。
    """
    if not url or not isinstance(url, str) or not url.startswith(("http://", "https://")):
        return None

    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code == 200 and resp.content:
            return resp.content
    except Exception as e_direct:
        logger.debug(f"[ResilientDownloader] 直连下载异常: {e_direct}，启动 DNS-over-HTTPS 与 IP 旁路降级...")

    from urllib.parse import urlparse
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        return None
    path = parsed.path
    if parsed.query:
        path += "?" + parsed.query

    ips = []
    # 1. 尝试 AliDNS DoH
    try:
        doh = requests.get(f"https://223.5.5.5/resolve?name={host}&type=A", timeout=3).json()
        for ans in doh.get("Answer", []):
            if ans.get("type") == 1 and ans.get("data"):
                ips.append(ans["data"])
    except Exception:
        pass

    # 2. 尝试 Tencent DoH
    if not ips:
        try:
            doh = requests.get(f"https://doh.pub/resolve?name={host}&type=A", timeout=3).json()
            for ans in doh.get("Answer", []):
                if ans.get("type") == 1 and ans.get("data"):
                    ips.append(ans["data"])
        except Exception:
            pass

    # 仅尝试当前域名经 DoH 解析出的公网节点 IP，严格禁止跨域硬编码固定 IP 兜底，并强制保留原始主机名的 TLS 证书校验
    for ip in ips[:4]:
        try:
            authority = f"{ip}:{parsed.port}" if parsed.port else ip
            direct_url = f"{parsed.scheme}://{authority}{path}"
            headers = {"Host": parsed.netloc}
            with requests.Session() as session:
                session.mount(f"{parsed.scheme}://{authority}/", HostHeaderSSLAdapter(host))
                r = session.get(direct_url, headers=headers, timeout=timeout)
            if r.status_code == 200 and r.content:
                logger.debug(f"[ResilientDownloader] 通过直连 IP {ip} 成功下载资产 ({len(r.content)} bytes)")
                return r.content
        except Exception as e_ip:
            logger.debug(f"[ResilientDownloader] 直连 IP {ip} 失败: {e_ip}")
            continue

    return None


class DirArchive:
    """
    目录归档适配器，模拟 zipfile.ZipFile 核心接口 (namelist, read, close, getinfo, infolist, context manager)。
    允许直接将已解压目录（如 mineru-open-api CLI 生成的输出目录）送入
    extract_mineru_structured_archive 进行无缝结构化解析，省去任何中转打包步骤。
    """
    def __init__(self, dir_path: str):
        self.dir_path = os.path.abspath(dir_path)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def namelist(self) -> List[str]:
        if not os.path.isdir(self.dir_path):
            return []
        names = []
        for root, dirs, files in os.walk(self.dir_path):
            for f in sorted(files):
                rel = os.path.relpath(os.path.join(root, f), self.dir_path)
                names.append(rel.replace("\\", "/"))
        return names

    def read(self, name: str) -> bytes:
        norm = name.replace("\\", "/").lstrip("/")
        # 防止目录穿越
        target = os.path.abspath(os.path.join(self.dir_path, os.path.normpath(norm)))
        if not target.startswith(self.dir_path):
            raise ValueError(f"Directory traversal detected in DirArchive: {name}")

        full_path = target
        if not os.path.isfile(full_path):
            base = os.path.basename(norm)
            found = False
            for root, dirs, files in os.walk(self.dir_path):
                if base in files:
                    full_path = os.path.join(root, base)
                    found = True
                    break
            if not found:
                raise FileNotFoundError(f"File not found in archive directory: {name}")
        with open(full_path, "rb") as f:
            return f.read()

    def getinfo(self, name: str):
        norm = name.replace("\\", "/").lstrip("/")
        target = os.path.abspath(os.path.join(self.dir_path, os.path.normpath(norm)))
        if not os.path.isfile(target):
            base = os.path.basename(norm)
            for root, dirs, files in os.walk(self.dir_path):
                if base in files:
                    target = os.path.join(root, base)
                    break
        if not os.path.isfile(target):
            raise KeyError(f"There is no item named {name!r} in the archive")
        ZipInfoMock = collections.namedtuple("ZipInfoMock", ["filename", "file_size"])
        rel = os.path.relpath(target, self.dir_path).replace("\\", "/")
        return ZipInfoMock(filename=rel, file_size=os.path.getsize(target))

    def infolist(self):
        return [self.getinfo(n) for n in self.namelist()]

    def close(self):
        pass


def extract_mineru_structured_archive(archive_input: Any) -> List[pd.DataFrame]:
    """
    从 MinerU 解析结果的 ZIP 包或解压目录中深度提取结构化表格：
    1. 支持 ZipFile、bytes、BytesIO、本地 ZIP 路径、远程 ZIP URL 以及解压目录 (mineru-open-api CLI 产物)；
    2. 动态匹配 JSON 索引文件：优先匹配 *content_list*.json, *middle*.json, *structured_content*.json 等；
    3. 提取结构化字段：table_body (HTML/Markdown), bbox, polymorphic table_caption, table_footnote；
    4. 安全解析 HTML / 表格至 DataFrame，干净展平 MultiIndex 多级复合表头，并锁定原始数据类型；
    5. 完整绑定元数据至 df.attrs ('extractor': 'mineru_api', 'page_idx', 'bbox', 'table_title', 'table_footnote')。
    """
    zf = None
    should_close = False
    try:
        if isinstance(archive_input, (zipfile.ZipFile, DirArchive)):
            zf = archive_input
        elif isinstance(archive_input, (bytes, bytearray)):
            zf = zipfile.ZipFile(io.BytesIO(archive_input))
            should_close = True
        elif isinstance(archive_input, io.BytesIO):
            zf = zipfile.ZipFile(archive_input)
            should_close = True
        elif isinstance(archive_input, str):
            if archive_input.startswith(("http://", "https://")):
                content = download_resilient_asset(archive_input, timeout=120)
                if not content:
                    print(f"[MinerU] 下载 ZIP 产物包失败 (URL: {archive_input})")
                    return []
                zf = zipfile.ZipFile(io.BytesIO(content))
                should_close = True
            elif os.path.isdir(archive_input):
                zf = DirArchive(archive_input)
                should_close = False
            elif os.path.exists(archive_input):
                zf = zipfile.ZipFile(archive_input)
                should_close = True
            else:
                return []
        else:
            return []

        names = zf.namelist()

        def _find_table_body_and_box(obj: Any) -> Tuple[Optional[str], Optional[list]]:
            if not obj:
                return None, None
            if isinstance(obj, str):
                if "<table" in obj.lower() or "\n|" in obj or obj.strip().startswith("|"):
                    return obj.strip(), None
                return None, None
            if isinstance(obj, list):
                for child in obj:
                    body, bbox = _find_table_body_and_box(child)
                    if body:
                        return body, bbox
                return None, None
            if isinstance(obj, dict):
                bbox = obj.get("bbox") or obj.get("box") or obj.get("rect")
                # Direct body keys
                for k in ("table_body", "html", "table_html", "body"):
                    val = obj.get(k)
                    if isinstance(val, str) and val.strip():
                        return val.strip(), bbox
                    elif isinstance(val, dict):
                        sub_b, sub_box = _find_table_body_and_box(val)
                        if sub_b:
                            return sub_b, bbox or sub_box

                # Content key
                c = obj.get("content")
                if isinstance(c, str) and c.strip():
                    if "<table" in c.lower() or "\n|" in c or c.strip().startswith("|"):
                        return c.strip(), bbox
                elif isinstance(c, (dict, list)):
                    sub_b, sub_box = _find_table_body_and_box(c)
                    if sub_b:
                        return sub_b, bbox or sub_box

                # Table block check
                obj_type = str(obj.get("type", "")).lower()
                if obj_type in ("table", "table_body"):
                    for k in ("markdown", "text", "raw"):
                        val = obj.get(k)
                        if isinstance(val, str) and val.strip() and ("<table" in val.lower() or "\n|" in val or val.strip().startswith("|")):
                            return val.strip(), bbox

                # Deep search in blocks / lines / spans / elements
                for child_k in ("blocks", "lines", "spans", "elements"):
                    children = obj.get(child_k)
                    if isinstance(children, list):
                        for child in children:
                            sub_b, sub_box = _find_table_body_and_box(child)
                            if sub_b:
                                return sub_b, bbox or sub_box

                return None, bbox
            return None, None

        def _collect_table_candidates(data: Any, inherited_page: Optional[int] = None) -> List[Tuple[dict, Optional[int]]]:
            results = []
            if not data:
                return results

            if isinstance(data, list):
                is_nested_pages = any(isinstance(elem, list) for elem in data) if data else False
                is_page_dict_list = all(isinstance(elem, dict) and any(k in elem for k in ("blocks", "preproc_blocks", "elements", "tables")) for elem in data) if data else False
                for idx, elem in enumerate(data):
                    page = idx if ((is_nested_pages or is_page_dict_list) and inherited_page is None) else inherited_page
                    results.extend(_collect_table_candidates(elem, page))
                return results

            if isinstance(data, dict):
                curr_page = inherited_page
                raw_p = data.get("page_idx")
                if raw_p is None:
                    p_no = data.get("page_no")
                    if isinstance(p_no, int) and p_no > 0:
                        curr_page = p_no - 1
                    elif isinstance(p_no, str):
                        try:
                            curr_page = max(0, int(p_no) - 1)
                        except Exception:
                            pass
                else:
                    try:
                        curr_page = int(raw_p)
                    except Exception:
                        pass

                # 1. pages tree (docvortex / middle v2)
                if "pages" in data and isinstance(data["pages"], list):
                    for pg_i, pg in enumerate(data["pages"]):
                        p_idx = pg.get("page_idx")
                        if p_idx is None:
                            p_no = pg.get("page_no")
                            p_idx = (p_no - 1) if (isinstance(p_no, int) and p_no > 0) else (curr_page if curr_page is not None else pg_i)
                        blocks = pg.get("blocks", []) or pg.get("content", [])
                        results.extend(_collect_table_candidates(blocks, p_idx))
                    return results

                # 2. pdf_info tree
                if "pdf_info" in data and isinstance(data["pdf_info"], list):
                    for pg_i, p_info in enumerate(data["pdf_info"]):
                        p_idx = p_info.get("page_idx")
                        if p_idx is None:
                            p_no = p_info.get("page_no")
                            p_idx = (p_no - 1) if (isinstance(p_no, int) and p_no > 0) else (curr_page if curr_page is not None else pg_i)
                        blocks = p_info.get("preproc_blocks", []) + p_info.get("blocks", []) + p_info.get("tables", [])
                        results.extend(_collect_table_candidates(blocks, p_idx))
                    return results

                # 3. dict itself as table item (evaluated before generic container keys to protect block-level bbox & metadata)
                item_type = str(data.get("type", "")).lower()
                has_table_attr = any(k in data for k in ("table_body", "table_html"))
                if item_type in ("table", "table_body") or has_table_attr:
                    results.append((data, curr_page))
                    return results

                # 4. generic container keys
                for container_k in ("content_list", "elements", "blocks", "tables", "data"):
                    val = data.get(container_k)
                    if isinstance(val, (list, dict)):
                        sub = _collect_table_candidates(val, curr_page)
                        if sub:
                            results.extend(sub)
                            return results

            return results

        def _extract_page_size_from_dict(d):
            if not isinstance(d, dict):
                return None
            for k in ("page_size", "size", "pagesize"):
                val = d.get(k)
                if isinstance(val, (list, tuple)) and len(val) >= 2:
                    try:
                        w, h = float(val[0]), float(val[1])
                        if w > 0 and h > 0:
                            return (w, h)
                    except Exception:
                        pass
            w = d.get("page_w") or d.get("width") or d.get("w")
            h = d.get("page_h") or d.get("height") or d.get("h")
            if w is not None and h is not None:
                try:
                    w, h = float(w), float(h)
                    if w > 0 and h > 0:
                        return (w, h)
                except Exception:
                    pass
            return None

        # 收集所有 JSON 文件并按优先级排序
        json_candidates = []
        for name in names:
            base = os.path.basename(name)
            if base.startswith('.') or '__MACOSX' in name:
                continue
            if not base.lower().endswith('.json'):
                continue
            if re.search(r'content_list', base, re.IGNORECASE):
                priority = 1
            elif re.search(r'middle', base, re.IGNORECASE):
                priority = 3
            elif re.search(r'structured_content', base, re.IGNORECASE):
                priority = 2
            else:
                # 官方 CLI 产物如 paper.json / coordinate.json 为最终结构化结果，优先级高于中间态 middle.json
                priority = 1
            json_candidates.append((priority, name))

        json_candidates.sort(key=lambda x: (x[0], len(x[1])))

        # 预先扫描各 JSON (特别是 middle.json / pdf_info / pages) 提取页面物理尺寸
        known_page_sizes = {}
        for _, jname in json_candidates:
            try:
                raw_scan = zf.read(jname)
                scan_data = json.loads(raw_scan.decode('utf-8', errors='replace'))
                if isinstance(scan_data, dict):
                    layout = scan_data.get('extensions', {}).get('docvortex_layout', {})
                    for pg in layout.get('pages', []):
                        if isinstance(pg, dict) and pg.get('page_idx') is not None and pg.get('width_pt') and pg.get('height_pt'):
                            known_page_sizes[int(pg['page_idx'])] = [pg['width_pt'], pg['height_pt']]
                    for p_info in scan_data.get("pdf_info", []):
                        if isinstance(p_info, dict):
                            pidx = p_info.get("page_idx")
                            if pidx is None:
                                p_no = p_info.get("page_no")
                                if isinstance(p_no, int) and p_no > 0:
                                    pidx = p_no - 1
                            ps = _extract_page_size_from_dict(p_info)
                            if pidx is not None and ps:
                                known_page_sizes[int(pidx)] = ps
                    for pg in scan_data.get("pages", []):
                        if isinstance(pg, dict):
                            pidx = pg.get("page_idx")
                            if pidx is None:
                                p_no = pg.get("page_no")
                                if isinstance(p_no, int) and p_no > 0:
                                    pidx = p_no - 1
                            ps = _extract_page_size_from_dict(pg)
                            if pidx is not None and ps:
                                known_page_sizes[int(pidx)] = ps
            except Exception:
                pass

        # 逐个尝试候选 JSON，具有优雅降级回退
        all_candidate_tables = []
        for _, json_name in json_candidates:
            try:
                raw_bytes = zf.read(json_name)
                data = json.loads(raw_bytes.decode('utf-8', errors='replace'))
                raw_items = _collect_table_candidates(data)
                if not raw_items:
                    continue

                # Determine units from the payload contract, not a paper title.
                schema = data.get('schema', '') if isinstance(data, dict) else ''
                modern_layout = isinstance(data, dict) and 'docvortex_layout' in data.get('extensions', {})
                unit_bbox = schema in ('docvortex.middle', 'docvortex.model') or modern_layout
                if isinstance(data, dict) and 'pdf_info' in data:
                    coord_format = 'points'  # legacy middle JSON
                elif unit_bbox:
                    coord_format = 'norm_1000'  # normalize modern 0..1 below
                elif isinstance(data, list):
                    coord_format = 'norm_1000'  # content list V1/V2, any basename
                elif re.search(r'(?:^|_)middle(?:_json)?\.json$', os.path.basename(json_name), re.I):
                    coord_format = 'points'  # legacy wrapped middle without schema
                else:
                    coord_format = 'norm_1000'
                extracted_dfs = []
                for item, default_page in raw_items:
                    try:
                        table_body, box = _find_table_body_and_box(item)
                        if not table_body:
                            continue
                        if unit_bbox and box:
                            box = [float(v) * 1000 for v in box]

                        raw_p = item.get("page_idx")
                        if raw_p is None:
                            p_no = item.get("page_no")
                            if isinstance(p_no, int) and p_no > 0:
                                page_idx = p_no - 1
                            elif isinstance(p_no, str):
                                try:
                                    page_idx = max(0, int(p_no) - 1)
                                except Exception:
                                    page_idx = default_page
                            else:
                                page_idx = default_page
                        else:
                            try:
                                page_idx = int(raw_p)
                            except Exception:
                                page_idx = default_page

                        content_obj = {}
                        container_children = item.get("content") or item.get("blocks") or []
                        if isinstance(container_children, dict):
                            content_obj = container_children
                        elif isinstance(container_children, list):
                            for c_elem in container_children:
                                if isinstance(c_elem, dict):
                                    elem_type = str(c_elem.get("type", "")).lower()
                                    if "caption" in elem_type or "title" in elem_type:
                                        content_obj.setdefault("table_caption", c_elem)
                                    elif "footnote" in elem_type or "note" in elem_type:
                                        content_obj.setdefault("table_footnote", c_elem)
                                    for k in ("table_caption", "caption", "title", "table_footnote", "footnote", "footnotes", "label", "is_continuation"):
                                        if k in c_elem:
                                            content_obj.setdefault(k, c_elem[k])

                        raw_caption = (
                            item.get("table_caption") or item.get("caption") or item.get("title") or
                            content_obj.get("table_caption") or content_obj.get("caption") or content_obj.get("title")
                        )
                        caption = _extract_polymorphic_text(raw_caption)

                        raw_footnote = (
                            item.get("table_footnote") or item.get("footnote") or item.get("footnotes") or
                            content_obj.get("table_footnote") or content_obj.get("footnote") or content_obj.get("footnotes")
                        )
                        footnote = _extract_polymorphic_text(raw_footnote)

                        raw_lbl = item.get("label") or item.get("table_label") or content_obj.get("label") or content_obj.get("table_label")
                        label = format_table_label(str(raw_lbl)) if raw_lbl else ""
                        if not label and caption:
                            m_lbl = TABLE_LABEL_RE.search(caption)
                            if m_lbl:
                                label = format_table_label(m_lbl.group(0))

                        is_continuation = bool(
                            item.get("is_continuation") or
                            content_obj.get("is_continuation") or
                            re.search(r'(?:续表|接上表|续上表|（续）|\(续\)|continued|cont\'?d|\(cont\b|cont\.)', caption, re.IGNORECASE)
                        )

                        dfs = _parse_mineru_table_html(table_body)
                        for df in dfs:
                            if df is not None and not df.empty:
                                df.attrs['extractor'] = 'mineru_api'
                                if isinstance(table_body, str) and '<table' in table_body.lower():
                                    df.attrs['raw_html'] = table_body
                                df.attrs['page_idx'] = page_idx
                                df.attrs['bbox'] = box
                                if page_idx in known_page_sizes:
                                    df.attrs['page_size'] = known_page_sizes[page_idx]
                                df.attrs['bbox_format'] = coord_format
                                df.attrs['coord_format'] = coord_format
                                df.attrs['table_title'] = caption
                                df.attrs['table_footnote'] = footnote
                                df.attrs['footnotes'] = [footnote] if footnote else []
                                if label:
                                    df.attrs['label'] = label
                                if is_continuation:
                                    df.attrs['is_continuation'] = True
                                if isinstance(zf, DirArchive):
                                    df.attrs['mineru_source'] = 'cli'
                                extracted_dfs.append(df)
                    except Exception as e_item:
                        logger.debug(f"[MinerU] 解析单个 item 异常已跳过: {e_item}")
                        continue

                if extracted_dfs:
                    all_candidate_tables.append((json_name, extracted_dfs))
            except Exception as e_json:
                logger.debug(f"[MinerU] 解析候选 JSON {json_name} 失败，尝试下一候选: {e_json}")
                continue

        if all_candidate_tables:
            if len(all_candidate_tables) == 1:
                return all_candidate_tables[0][1]

            # 跨表示融合多文件结果：取最大表示或融合非重复表格，补齐单一 JSON 遗漏的表格
            def _calc_valid_cells(df):
                if df is None or df.empty:
                    return 0
                return sum(1 for v in df.values.flatten() if pd.notna(v) and str(v).strip() not in ('', 'nan', 'none'))

            def _normalize_mineru_bbox_to_1000(bbox, bbox_format=None, page_size=None):
                if not bbox or len(bbox) < 4:
                    return None
                try:
                    x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                except Exception:
                    return None

                # 确保坐标顺序正常: min, min, max, max
                x0, x1 = min(x0, x1), max(x0, x1)
                y0, y1 = min(y0, y1), max(y0, y1)

                if bbox_format == 'norm_1000':
                    return [x0, y0, x1, y1]

                # Check if coordinates are in 0..1 range
                if max(x0, y0, x1, y1) <= 1.0 and max(x0, y0, x1, y1) > 0:
                    return [x0 * 1000.0, y0 * 1000.0, x1 * 1000.0, y1 * 1000.0]

                # Points format: normalize using page_size
                pw, ph = 595.28, 841.89
                if page_size and len(page_size) >= 2:
                    try:
                        w, h = float(page_size[0]), float(page_size[1])
                        if w > 0 and h > 0:
                            pw, ph = w, h
                    except Exception:
                        pass

                # Detect rotated/transposed page orientation
                if x1 > pw and x1 <= ph and y1 <= pw:
                    pw, ph = ph, pw

                return [x0 / pw * 1000.0, y0 / ph * 1000.0, x1 / pw * 1000.0, y1 / ph * 1000.0]

            def _is_same_mineru_table(t1, t2):
                l1 = t1.attrs.get('label')
                l2 = t2.attrs.get('label')
                p1 = t1.attrs.get('page_idx')
                p2 = t2.attrs.get('page_idx')

                fmt_l1 = format_table_label(l1) if l1 else None
                fmt_l2 = format_table_label(l2) if l2 else None

                # 0. 明确表号冲突：若两者均具有明确且不同的表号（如 Table 1 vs Table 2），绝非同一张表
                if fmt_l1 and fmt_l2 and not table_labels_equivalent(fmt_l1, fmt_l2):
                    return False

                # 若两表处于明确不同的页面，绝非同一张表
                if p1 is not None and p2 is not None and p1 != p2:
                    return False

                # 1. 明确表号相同（含中英文双语等价表号 Table 5 vs 表5）
                if fmt_l1 and fmt_l2 and table_labels_equivalent(fmt_l1, fmt_l2):
                    return True

                # 2. 同页且空间 IoU 高 (统一归一化为 0-1000 坐标系后再计算 IoU，杜绝 points 与 norm_1000 混淆误删)
                if (p1 is None or p2 is None or p1 == p2):
                    b1 = t1.attrs.get('bbox')
                    b2 = t2.attrs.get('bbox')
                    ps1 = t1.attrs.get('page_size') or known_page_sizes.get(p1)
                    ps2 = t2.attrs.get('page_size') or known_page_sizes.get(p2)
                    nb1 = _normalize_mineru_bbox_to_1000(b1, t1.attrs.get('bbox_format'), ps1)
                    nb2 = _normalize_mineru_bbox_to_1000(b2, t2.attrs.get('bbox_format'), ps2)
                    if nb1 and nb2 and len(nb1) >= 4 and len(nb2) >= 4:
                        inter = max(0.0, min(nb1[2], nb2[2]) - max(nb1[0], nb2[0])) * max(0.0, min(nb1[3], nb2[3]) - max(nb1[1], nb2[1]))
                        a1 = max(0.0, (nb1[2] - nb1[0]) * (nb1[3] - nb1[1]))
                        a2 = max(0.0, (nb2[2] - nb2[0]) * (nb2[3] - nb2[1]))
                        union = a1 + a2 - inter
                        if union > 0 and (inter / union) >= 0.3:
                            return True

                # 3. 同页 (或页码未知) 且数据单元格高重合度 (仅限表号无冲突时)
                if (p1 is None or p2 is None or p1 == p2) and (not fmt_l1 or not fmt_l2):
                    c1 = set(str(v).strip().lower() for v in t1.values.flatten() if pd.notna(v) and str(v).strip() not in ('', 'nan', 'none'))
                    c2 = set(str(v).strip().lower() for v in t2.values.flatten() if pd.notna(v) and str(v).strip() not in ('', 'nan', 'none'))
                    if c1 and c2:
                        overlap = len(c1 & c2) / max(1, min(len(c1), len(c2)))
                        if overlap >= 0.5:
                            return True

                return False

            master_dfs = list(all_candidate_tables[0][1])
            for _, dfs in all_candidate_tables[1:]:
                for new_t in dfs:
                    dup_idx = None
                    for idx, existing_t in enumerate(master_dfs):
                        if _is_same_mineru_table(existing_t, new_t):
                            dup_idx = idx
                            break
                    if dup_idx is not None:
                        existing_t = master_dfs[dup_idx]
                        if _calc_valid_cells(new_t) > _calc_valid_cells(existing_t):
                            for k, v in existing_t.attrs.items():
                                if k not in new_t.attrs or not new_t.attrs[k]:
                                    new_t.attrs[k] = v
                            master_dfs[dup_idx] = new_t
                        else:
                            for k, v in new_t.attrs.items():
                                if k not in existing_t.attrs or not existing_t.attrs[k]:
                                    existing_t.attrs[k] = v
                    else:
                        master_dfs.append(new_t)

            if master_dfs:
                def _table_sort_key(d):
                    p = d.attrs.get('page_idx', 0)
                    if p is None:
                        p = 0
                    box = d.attrs.get('bbox')
                    top = box[1] if (box and len(box) >= 2) else 0
                    return (p, top)
                master_dfs.sort(key=_table_sort_key)
                return master_dfs

        # 若未从 JSON 解析出表格，优雅回退至从 .md 文件解析
        md_files = [n for n in names if n.lower().endswith('.md') and not os.path.basename(n).startswith('.') and '__MACOSX' not in n]
        if md_files:
            chosen_md = md_files[0]
            for n in md_files:
                if os.path.basename(n).lower() in ("output.md", "auto.md", "full.md"):
                    chosen_md = n
                    break
            md_text = zf.read(chosen_md).decode('utf-8', errors='replace')
            if parse_structured_vlm_content is not None:
                dfs = parse_structured_vlm_content(md_text)
                for df in dfs:
                    if df is not None and not df.empty:
                        df.attrs['extractor'] = 'mineru_api'
                        if isinstance(zf, DirArchive):
                            df.attrs['mineru_source'] = 'cli'
                return dfs

        return []
    except Exception as e:
        print(f"[MinerU] 解析结构化 ZIP 产物包失败: {e}")
        return []
    finally:
        if should_close and zf is not None:
            try:
                zf.close()
            except Exception:
                pass


def _detect_pdf_needs_ocr(
    file_path: str,
    page_ranges: Optional[Union[str, List[int]]] = None,
) -> bool:
    """Detect whether a local image or target PDF pages require OCR (scanned/low-text/large raster table)."""
    if not file_path or not isinstance(file_path, str):
        return False
    low = file_path.lower()
    if low.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")):
        return True
    if not low.endswith(".pdf") or not os.path.exists(file_path) or fitz is None:
        return False
    try:
        with fitz.open(file_path) as doc:
            n_pages = len(doc)
            if n_pages == 0:
                return False
            target_pages: List[int] = []
            if page_ranges is not None:
                parsed_ranges = _parse_page_ranges_zero_based(page_ranges)
                if parsed_ranges:
                    target_pages = [p for p in parsed_ranges if 0 <= p < n_pages]
                elif isinstance(page_ranges, (list, tuple, set)):
                    for p in page_ranges:
                        if isinstance(p, int) and 0 <= p < n_pages:
                            target_pages.append(p)
            if not target_pages:
                target_pages = list(range(min(n_pages, 20)))
            for p_idx in target_pages:
                pg = doc[p_idx]
                txt = (pg.get_text("text") or "").strip()
                if len(txt) < 40:
                    return True
                page_area = max(1.0, float(pg.rect.width * pg.rect.height))
                try:
                    img_infos = pg.get_images(full=True)
                except Exception:
                    img_infos = []
                if img_infos:
                    max_img_ratio = 0.0
                    for info in img_infos:
                        xref = info[0]
                        try:
                            for r in pg.get_image_rects(xref):
                                ratio = (r.width * r.height) / page_area
                                if ratio > max_img_ratio:
                                    max_img_ratio = ratio
                        except Exception:
                            pass
                    if max_img_ratio >= 0.25 and len(txt) < 250:
                        return True
    except Exception:
        return False
    return False


def _has_structured_tables_in_md(md_text: Optional[str]) -> bool:
    """Return True if Markdown/HTML output contains at least one structured table."""
    if not md_text or not isinstance(md_text, str):
        return False
    if re.search(r'<table\b', md_text, re.IGNORECASE):
        return True
    if re.search(r'\|[^\n]+\|\s*\r?\n\s*\|[\s:\-|]+\|', md_text):
        return True
    return False


def _split_markdown_by_pages(mineru_md: str) -> List[Dict[str, Any]]:
    """Split combined Markdown by <!-- Page N --> markers so multi-page failover keeps real page_idx."""
    if not mineru_md:
        return [{"page_idx": 0, "markdown": "", "images": {}}]
    matches = list(re.finditer(r'<!--\s*Page\s*(\d+)\s*-->', mineru_md, re.IGNORECASE))
    if not matches:
        return [{"page_idx": 0, "markdown": mineru_md, "images": {}}]
    pages: List[Dict[str, Any]] = []
    for idx, m in enumerate(matches):
        page_num = max(0, int(m.group(1)) - 1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(mineru_md)
        chunk = mineru_md[start:end].strip()
        if chunk:
            pages.append({"page_idx": page_num, "markdown": chunk, "images": {}})
    return pages or [{"page_idx": 0, "markdown": mineru_md, "images": {}}]


class MinerUClient:
    """
    MinerU 官方云端 API 客户端 (mineru.net)。
    官方提供每日 1,000 页免费提取额度，用于多云双活与百度 AIStudio 队列熔断兜底。
    集成零 Token Agent 备用 API 与结构化高精表格抽取。
    """
    def __init__(self, api_key: str = "", api_base: str = "https://mineru.net"):
        self.api_key = api_key or os.getenv("MINERU_API_KEY", "")
        self.api_base = (api_base or os.getenv("MINERU_API_BASE", "https://mineru.net") or "https://mineru.net").rstrip("/")
        self._agent_tasks: Set[str] = set()
        self._single_tasks: Set[str] = set()

    def submit_task(
        self,
        file_path: str,
        is_ocr: Optional[bool] = None,
        enable_table: bool = True,
        enable_formula: bool = True,
        page_ranges: Optional[Union[str, List[int]]] = None,
        pages: Optional[Union[str, List[int]]] = None,
        model_version: Optional[str] = None,
    ) -> Optional[str]:
        """
        提交解析任务至 MinerU API，返回 batch_id 或 task_id。
        支持本地 PDF / 图片文件及远程 URL，支持 page_ranges/pages 指定页码范围。
        未配置 MINERU_API_KEY 时，自动对 <=10MB 且 <=20 页的文档走 Agent API 零 Token 备用提取。
        """
        if page_ranges is None and pages is not None:
            page_ranges = pages
        page_ranges_str = format_page_ranges(page_ranges)
        if is_ocr is None:
            if isinstance(file_path, str) and file_path.startswith(("http://", "https://")):
                is_ocr = True
            else:
                is_ocr = _detect_pdf_needs_ocr(file_path, page_ranges)
        resolved_model = model_version or os.getenv("MINERU_MODEL")
        if not resolved_model:
            try:
                resolved_model = (load_config() or {}).get("MINERU_MODEL")
            except Exception:
                resolved_model = None
        if not resolved_model or str(resolved_model).lower() == "auto":
            resolved_model = "vlm"

        if not self.api_key:
            # 零 Token Agent 备用 API 触发检查 (文件大小 <= 10MB 且请求目标页数 <= 20)
            is_eligible = False
            file_size_bytes = 0
            page_count = 1
            if isinstance(file_path, str) and os.path.exists(file_path):
                file_size_bytes = os.path.getsize(file_path)
                if file_path.lower().endswith(".pdf"):
                    try:
                        with fitz.open(file_path) as doc:
                            page_count = len(doc)
                    except Exception:
                        page_count = 1
                effective_pages = _count_requested_pages(page_ranges, page_count)
                if file_size_bytes <= 10 * 1024 * 1024 and effective_pages <= 20:
                    is_eligible = True

            if is_eligible:
                print(f"[MinerU Agent API] 未配置 MINERU_API_KEY，且文件满足免费额度限制 (大小: {file_size_bytes / (1024*1024):.2f}MB <= 10MB, 请求页数: {_count_requested_pages(page_ranges, page_count)} <= 20)，触发零 Token Agent 备用 API 提交...")
                return self._submit_agent_task(file_path, page_ranges=page_ranges_str, backend=resolved_model)
            else:
                print("[MinerU] 提示: 未配置 MINERU_API_KEY，无法提交任务")
                return None

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        # 远程 URL 方式
        if isinstance(file_path, str) and file_path.startswith(("http://", "https://")):
            url = f"{self.api_base}/api/v4/extract/task"
            payload = {
                "url": file_path,
                "is_ocr": bool(is_ocr),
                "enable_table": enable_table,
                "enable_formula": enable_formula,
                "model": resolved_model,
                "model_version": resolved_model
            }
            if page_ranges_str:
                payload["page_ranges"] = page_ranges_str
            try:
                resp = requests.post(url, json=payload, headers=headers, timeout=60)
                if resp.status_code == 200:
                    data = resp.json().get("data", {})
                    task_id = data.get("task_id") or data.get("batch_id")
                    if task_id:
                        self._single_tasks.add(str(task_id))
                    return task_id
                else:
                    print(f"[MinerU] URL 任务提交失败 status={resp.status_code}: {resp.text[:200]}")
                    return None
            except Exception as e:
                print(f"[MinerU] URL 任务提交异常: {e}")
                return None

        # 本地文件方式：注册批量上传并 PUT 到 OSS
        if not os.path.exists(file_path):
            print(f"[MinerU] 文件不存在: {file_path}")
            return None

        batch_url = f"{self.api_base}/api/v4/file-urls/batch"
        filename = os.path.basename(file_path)
        file_item = {"name": filename}
        if page_ranges_str:
            file_item["page_ranges"] = page_ranges_str
        payload = {
            "files": [file_item],
            "model_version": resolved_model,
            "enable_formula": enable_formula,
            "enable_table": enable_table,
            "is_ocr": bool(is_ocr)
        }
        if page_ranges_str:
            payload["page_ranges"] = page_ranges_str

        try:
            resp = requests.post(batch_url, json=payload, headers=headers, timeout=60)
            if resp.status_code != 200:
                print(f"[MinerU] 批量上传注册失败 status={resp.status_code}: {resp.text[:200]}")
                return None
            res_json = resp.json()
            data = res_json.get("data", {}) if "data" in res_json else res_json
            batch_id = data.get("batch_id") or data.get("id") or res_json.get("batch_id")
            
            # 获取上传链接
            upload_url = None
            if "file_urls" in data and isinstance(data["file_urls"], list) and data["file_urls"]:
                upload_url = data["file_urls"][0]
            elif "files" in data and isinstance(data["files"], list) and data["files"]:
                upload_url = data["files"][0].get("upload_url")
            elif "files" in res_json and isinstance(res_json["files"], list) and res_json["files"]:
                upload_url = res_json["files"][0].get("upload_url")

            if not upload_url:
                print(f"[MinerU] 未从响应中获得上传 URL: {res_json}")
                return None

            # 上传文件内容 (注意: Content-Type 置空以防止签名冲突)
            with open(file_path, "rb") as f:
                put_headers = {"Content-Type": ""}
                put_resp = requests.put(upload_url, data=f, headers=put_headers, timeout=120)
                if put_resp.status_code not in (200, 201):
                    print(f"[MinerU] 文件上传 OSS 失败 status={put_resp.status_code}")
                    return None

            return batch_id
        except Exception as e:
            print(f"[MinerU] 提交任务异常: {e}")
            return None

    def _submit_agent_task(
        self,
        file_path: str,
        page_ranges: Optional[str] = None,
        backend: Optional[str] = None,
    ) -> Optional[str]:
        """向 MinerU 零 Token Agent 备用 API (/api/v1/agent/parse/file) 提交轻量任务。
        按照官方协议：POST JSON 获取预签名上传 URL -> PUT 二进制上传 -> 返回 task_id。
        """
        agent_url = f"{self.api_base}/api/v1/agent/parse/file"
        try:
            filename = os.path.basename(file_path)
            pref_backend = backend or os.getenv("MINERU_AGENT_BACKEND") or os.getenv("MINERU_MODEL") or "vlm"
            if str(pref_backend).lower() == "auto":
                pref_backend = "vlm"
            headers = {"Content-Type": "application/json"}
            backends_to_try = [pref_backend] if pref_backend == "pipeline" else [pref_backend, "pipeline"]
            resp = None
            for b_name in backends_to_try:
                payload = {
                    "filename": filename,
                    "file_name": filename,
                    "backend": b_name,
                    "return_md": True,
                }
                if page_ranges:
                    payload["page_range"] = page_ranges
                resp = requests.post(agent_url, json=payload, headers=headers, timeout=120)
                if resp.status_code == 200 or resp.status_code not in (400, 422):
                    break
            if resp is not None and resp.status_code == 200:
                res_json = resp.json()
                data = res_json.get("data")
                task_id = None
                upload_url = None
                if isinstance(data, dict):
                    task_id = data.get("task_id") or data.get("batch_id") or res_json.get("task_id") or res_json.get("batch_id")
                    upload_url = data.get("file_url") or data.get("upload_url") or data.get("url") or res_json.get("file_url") or res_json.get("upload_url") or res_json.get("url")
                elif isinstance(data, str):
                    task_id = data
                elif data is None:
                    task_id = res_json.get("task_id") or res_json.get("batch_id")
                    upload_url = res_json.get("file_url") or res_json.get("upload_url") or res_json.get("url")

                if upload_url:
                    with open(file_path, "rb") as f:
                        put_headers = {"Content-Type": ""}
                        put_resp = requests.put(upload_url, data=f, headers=put_headers, timeout=120)
                        if isinstance(getattr(put_resp, 'status_code', None), int) and put_resp.status_code not in (200, 201):
                            print(f"[MinerU Agent API] 文件上传失败 status={put_resp.status_code}")
                            return None

                if task_id:
                    self._agent_tasks.add(str(task_id))
                    return str(task_id)
            print(f"[MinerU Agent API] 提交失败 status={resp.status_code}: {resp.text[:200]}")
        except Exception as e:
            print(f"[MinerU Agent API] 提交异常: {e}")
        return None

    def poll_task(self, task_id: str, timeout: int = 600, cancel_event=None) -> Dict[str, Any]:
        """
        轮询 MinerU 任务状态，直至完成或超时。
        """
        if not task_id:
            return {"success": False, "error": "invalid_args"}

        timeout_env = os.getenv("MINERU_POLL_TIMEOUT")
        if timeout_env:
            try:
                timeout = int(timeout_env)
            except Exception:
                pass
        else:
            try:
                from common import load_config
                _cfg = load_config()
                if _cfg.get("MINERU_POLL_TIMEOUT"):
                    timeout = int(_cfg.get("MINERU_POLL_TIMEOUT"))
            except Exception:
                pass

        is_agent_task = (str(task_id) in self._agent_tasks) or (not self.api_key)
        is_single_task = (str(task_id) in getattr(self, '_single_tasks', set()))
        headers = {
            "Content-Type": "application/json"
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        task_query_url = f"{self.api_base}/api/v4/extract/task/{task_id}"
        if is_agent_task:
            query_url = f"{self.api_base}/api/v1/agent/parse/{task_id}"
        elif is_single_task:
            query_url = task_query_url
        else:
            query_url = f"{self.api_base}/api/v4/extract-results/batch/{task_id}"

        start_time = time.time()
        print(f"[MinerU] 任务已提交 (ID: {task_id})，开始轮询结果...")

        while True:
            if cancel_event is not None and cancel_event.is_set():
                print("[MinerU] 收到取消信号，中止轮询")
                return {"success": False, "error": "cancelled"}

            if time.time() - start_time > timeout:
                print(f"[MinerU] 任务轮询超时 ({timeout}s)")
                return {"success": False, "error": "timeout"}

            try:
                resp = requests.get(query_url, headers=headers, timeout=30)
                if not is_agent_task and query_url != task_query_url:
                    switch_to_single = False
                    if resp.status_code == 404:
                        switch_to_single = True
                    elif resp.status_code == 200:
                        try:
                            rj = resp.json()
                            code = rj.get("code")
                            data_field = rj.get("data")
                            if code not in (0, 200, None) or (not data_field and rj.get("state") is None):
                                switch_to_single = True
                        except Exception:
                            pass
                    if switch_to_single:
                        resp_single = requests.get(task_query_url, headers=headers, timeout=30)
                        resp = resp_single
                        query_url = task_query_url
                        self._single_tasks.add(str(task_id))
            except Exception as e:
                print(f"[MinerU] 轮询网络异常: {e}")
                if _sleep_cancel_aware(5, cancel_event):
                    return {"success": False, "error": "cancelled"}
                continue

            if resp.status_code != 200:
                print(f"[MinerU] 轮询状态码非 200: {resp.status_code}")
                if _sleep_cancel_aware(5, cancel_event):
                    return {"success": False, "error": "cancelled"}
                continue

            res_json = resp.json()
            code = res_json.get("code")
            msg = res_json.get("msg") or res_json.get("message")
            if code not in (0, 200, None):
                print(f"[MinerU] 任务执行失败: code={code}, msg={msg}")
                return {"success": False, "state": "failed", "error": msg or f"API error code {code}"}

            data = res_json.get("data")
            if data is None:
                data = {}
            elif isinstance(data, str):
                data = {"markdown": data, "state": "done"}
            state = data.get("state") or data.get("status") or res_json.get("state")
            error_msg = data.get("message") or data.get("errorMsg") or data.get("err_msg")

            extract_results = data.get("extract_result") or data.get("extract_results") or []
            if isinstance(extract_results, list) and extract_results:
                first_res = extract_results[0]
                if isinstance(first_res, dict):
                    state = first_res.get("state") or first_res.get("status") or state
                    if not error_msg:
                        error_msg = first_res.get("err_msg") or first_res.get("message") or first_res.get("errorMsg")

            if state in ("done", "success") or (is_agent_task and (
                data.get("markdown") or data.get("full_zip_url") or data.get("markdown_url") or
                (isinstance(extract_results, list) and extract_results and isinstance(extract_results[0], dict) and (
                    extract_results[0].get("markdown") or extract_results[0].get("markdown_url") or extract_results[0].get("full_zip_url")
                ))
            )):
                print("[MinerU] 任务解析成功！")
                return {"success": True, "state": "done", "data": data}
            elif state in ("failed", "error"):
                error_msg = error_msg or "Unknown failure"
                print(f"[MinerU] 任务执行失败: {error_msg}")
                return {"success": False, "state": "failed", "error": error_msg}
            else:
                if _sleep_cancel_aware(5, cancel_event):
                    return {"success": False, "error": "cancelled"}

    def parse_mineru_table_result(self, result_data: Any) -> str:
        """
        解析 MinerU 返回的产物，提取 Markdown 字符串。
        """
        if not result_data:
            return ""

        if isinstance(result_data, str):
            if "\n|" in result_data or result_data.strip().startswith("#"):
                return result_data
            if result_data.startswith(("http://", "https://")) and ".zip" in result_data:
                return self._download_and_extract_md(result_data)

        if isinstance(result_data, dict):
            if "markdown" in result_data and result_data["markdown"]:
                return result_data["markdown"]

            md_url = result_data.get("markdown_url")
            if md_url:
                try:
                    md_b = download_resilient_asset(md_url, timeout=60)
                    if md_b:
                        return md_b.decode("utf-8", errors="replace")
                except Exception:
                    pass

            extract_results = result_data.get("extract_result") or result_data.get("extract_results") or []
            if isinstance(extract_results, list) and extract_results:
                first_res = extract_results[0]
                if isinstance(first_res, dict):
                    if "markdown" in first_res and first_res["markdown"]:
                        return first_res["markdown"]
                    first_md_url = first_res.get("markdown_url")
                    if first_md_url:
                        try:
                            md_b = download_resilient_asset(first_md_url, timeout=60)
                            if md_b:
                                return md_b.decode("utf-8", errors="replace")
                        except Exception:
                            pass
                    if "full_zip_url" in first_res and first_res["full_zip_url"]:
                        return self._download_and_extract_md(first_res["full_zip_url"])

            zip_url = result_data.get("result_url") or result_data.get("full_zip_url")
            if zip_url:
                return self._download_and_extract_md(zip_url)

        return ""

    def parse_mineru_structured_result(self, result_data: Any) -> List[pd.DataFrame]:
        """
        从 MinerU 任务返回数据中解析结构化表格 DataFrames：
        支持 ZIP URL 下载解压，或直接解析 JSON 数据中的 content_list。
        """
        if not result_data:
            return []

        if isinstance(result_data, (bytes, bytearray, io.BytesIO)):
            return extract_mineru_structured_archive(result_data)

        if isinstance(result_data, str):
            if result_data.startswith(("http://", "https://")):
                dfs = extract_mineru_structured_archive(result_data)
                if dfs:
                    return dfs
            if os.path.exists(result_data) and result_data.lower().endswith(".zip"):
                return extract_mineru_structured_archive(result_data)
            if ("\n|" in result_data or "<table" in result_data.lower()) and parse_structured_vlm_content is not None:
                dfs = parse_structured_vlm_content(result_data)
                for df in dfs:
                    if df is not None and not df.empty:
                        df.attrs['extractor'] = 'mineru_api'
                return dfs

        if isinstance(result_data, dict):
            extract_results = result_data.get("extract_result") or result_data.get("extract_results") or []
            if isinstance(extract_results, list) and extract_results:
                first_res = extract_results[0]
                if isinstance(first_res, dict):
                    # 1. 优先解析含完整坐标 (page_idx/bbox)、表题与表注的结构化 ZIP 归档或内联 JSON
                    zip_url = first_res.get("full_zip_url") or first_res.get("result_url") or first_res.get("zip_url")
                    if zip_url:
                        dfs = extract_mineru_structured_archive(zip_url)
                        if dfs:
                            return dfs
                    if "content_list" in first_res or "pdf_info" in first_res or "elements" in first_res:
                        bio = io.BytesIO()
                        with zipfile.ZipFile(bio, 'w') as zf:
                            zf.writestr("content_list.json", json.dumps(first_res))
                        bio.seek(0)
                        dfs = extract_mineru_structured_archive(bio)
                        if dfs:
                            return dfs
                    # 2. 回退至 markdown_url 或直接内联 markdown
                    first_md_url = first_res.get("markdown_url")
                    if first_md_url:
                        try:
                            md_b = download_resilient_asset(first_md_url, timeout=60)
                            if md_b:
                                text = md_b.decode("utf-8", errors="replace")
                                dfs = parse_structured_vlm_content(text) if parse_structured_vlm_content is not None else []
                                for df in dfs:
                                    if df is not None and not df.empty:
                                        df.attrs['extractor'] = 'mineru_api'
                                if dfs:
                                    return dfs
                        except Exception:
                            pass
                    if "markdown" in first_res and first_res["markdown"] and parse_structured_vlm_content is not None:
                        dfs = parse_structured_vlm_content(first_res["markdown"])
                        for df in dfs:
                            if df is not None and not df.empty:
                                df.attrs['extractor'] = 'mineru_api'
                        if dfs:
                            return dfs

            zip_url = result_data.get("result_url") or result_data.get("full_zip_url") or result_data.get("zip_url")
            if zip_url:
                dfs = extract_mineru_structured_archive(zip_url)
                if dfs:
                    return dfs

            if "content_list" in result_data or "pdf_info" in result_data or "elements" in result_data:
                bio = io.BytesIO()
                with zipfile.ZipFile(bio, 'w') as zf:
                    zf.writestr("content_list.json", json.dumps(result_data))
                bio.seek(0)
                dfs = extract_mineru_structured_archive(bio)
                if dfs:
                    return dfs

            md_url = result_data.get("markdown_url")
            if md_url:
                try:
                    md_b = download_resilient_asset(md_url, timeout=60)
                    if md_b:
                        text = md_b.decode("utf-8", errors="replace")
                        dfs = parse_structured_vlm_content(text) if parse_structured_vlm_content is not None else []
                        for df in dfs:
                            if df is not None and not df.empty:
                                df.attrs['extractor'] = 'mineru_api'
                        if dfs:
                            return dfs
                except Exception:
                    pass

            if "markdown" in result_data and result_data["markdown"] and parse_structured_vlm_content is not None:
                dfs = parse_structured_vlm_content(result_data["markdown"])
                for df in dfs:
                    if df is not None and not df.empty:
                        df.attrs['extractor'] = 'mineru_api'
                return dfs

        return []

    def _download_and_extract_md(self, zip_url: str) -> str:
        try:
            content = download_resilient_asset(zip_url, timeout=120)
            if not content:
                print(f"[MinerU] 下载 ZIP 结果包失败")
                return ""
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                md_files = [n for n in zf.namelist() if n.lower().endswith(".md")]
                if md_files:
                    chosen = md_files[0]
                    for name in md_files:
                        base = os.path.basename(name).lower()
                        if base in ("output.md", "auto.md", "full.md"):
                            chosen = name
                            break
                    md_bytes = zf.read(chosen)
                    return md_bytes.decode("utf-8", errors="replace")
        except Exception as e:
            print(f"[MinerU] 解压提取 Markdown 失败: {e}")
        return ""


def mineru_submit_task(
    file_path: str,
    config: Optional[dict] = None,
    page_ranges: Optional[Union[str, List[int]]] = None,
) -> Optional[str]:
    """快捷提交 MinerU 任务。"""
    if config is None:
        config = load_config()
    client = MinerUClient(
        api_key=config.get("MINERU_API_KEY", ""),
        api_base=config.get("MINERU_API_BASE", "https://mineru.net")
    )
    return client.submit_task(file_path, page_ranges=page_ranges)


def mineru_poll_task(task_id: str, config: Optional[dict] = None, timeout: int = 600, cancel_event=None) -> Dict[str, Any]:
    """快捷轮询 MinerU 任务。"""
    if config is None:
        config = load_config()
    client = MinerUClient(
        api_key=config.get("MINERU_API_KEY", ""),
        api_base=config.get("MINERU_API_BASE", "https://mineru.net")
    )
    return client.poll_task(task_id, timeout=timeout, cancel_event=cancel_event)


def parse_mineru_table_result(result_data: Any) -> str:
    """解析 MinerU 产物并返回 Markdown 字符串。"""
    client = MinerUClient()
    return client.parse_mineru_table_result(result_data)


def parse_mineru_structured_result(result_data: Any) -> List[pd.DataFrame]:
    """解析 MinerU 产物并返回结构化 DataFrame 列表。"""
    client = MinerUClient()
    return client.parse_mineru_structured_result(result_data)


def find_mineru_cli_binary(custom_path: Optional[str] = None) -> Optional[str]:
    """探测系统中的 mineru-open-api CLI 可执行文件路径。"""
    if custom_path and str(custom_path).strip():
        cp = str(custom_path).strip()
        if os.path.isfile(cp) and (os.name == "nt" or os.access(cp, os.X_OK)):
            return os.path.abspath(cp)
        # 若传入自定义路径但文件不存在或不可执行，不应返回无效路径，继续降级检查环境变量与系统候选路径

    env_cli = os.getenv("MINERU_CLI_PATH", "").strip()
    if env_cli and os.path.isfile(env_cli) and (os.name == "nt" or os.access(env_cli, os.X_OK)):
        return os.path.abspath(env_cli)

    which_bin = shutil.which("mineru-open-api")
    if which_bin:
        return which_bin

    home = os.path.expanduser("~")
    candidates = [
        *glob.glob(os.path.join(home, ".nvm", "versions", "node", "*", "bin", "mineru-open-api")),
        os.path.join(home, ".npm-global", "bin", "mineru-open-api"),
        os.path.join(home, ".bun", "bin", "mineru-open-api"),
        "/usr/local/bin/mineru-open-api",
        "/opt/homebrew/bin/mineru-open-api",
        os.path.join(home, "go", "bin", "mineru-open-api"),
        os.path.join(os.getenv("GOPATH", os.path.join(home, "go")), "bin", "mineru-open-api"),
        os.path.join(os.getenv("APPDATA", ""), "npm", "mineru-open-api.cmd"),
        os.path.join(home, "go", "bin", "mineru-open-api.exe"),
    ]
    for cand in candidates:
        if cand and os.path.isfile(cand) and (os.name == "nt" or os.access(cand, os.X_OK)):
            return os.path.abspath(cand)

    return None


def is_mineru_cli_available(config: Optional[dict] = None) -> bool:
    """检查 mineru-open-api CLI 是否可用且未被显式禁用。"""
    cli_mode = str((config or {}).get("MINERU_USE_CLI", os.getenv("MINERU_USE_CLI", "auto"))).lower().strip()
    if cli_mode in ("false", "0", "api", "no", "disabled"):
        return False
    cfg_path = (config or {}).get("MINERU_CLI_PATH") if config else None
    return find_mineru_cli_binary(cfg_path) is not None


def resolve_mineru_token(config: Optional[dict] = None) -> str:
    """
    按优先级解析 MinerU Token / API Key：
    1. 传入或加载的 config 中的 MINERU_TOKEN / MINERU_API_KEY；
    2. 环境变量 MINERU_TOKEN / MINERU_API_KEY；
    3. 官方 Open API CLI 配置文件 (~/.mineru/config.yaml)。
    """
    if config:
        for k in ("MINERU_TOKEN", "MINERU_API_KEY"):
            val = config.get(k)
            if val and str(val).strip():
                return str(val).strip()

    for env_k in ("MINERU_TOKEN", "MINERU_API_KEY"):
        env_val = os.getenv(env_k)
        if env_val and env_val.strip():
            return env_val.strip()

    cfg_yaml = os.path.expanduser("~/.mineru/config.yaml")
    if os.path.isfile(cfg_yaml):
        try:
            with open(cfg_yaml, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line.startswith("token:"):
                        tok = line.split(":", 1)[1].strip().strip('"').strip("'")
                        if tok:
                            return tok
        except Exception:
            pass
    return ""


class MinerUCLIClient:
    """
    MinerU 官方 Open API CLI 客户端 (mineru-open-api)。
    依托官方发布的 Open API CLI，直接由系统命令行承担：
    1. 自动化文档上传（包括批次任务注册与 OSS 传输）；
    2. 异步状态跟踪与轮询；
    3. 结果产物包自动下载与解压；
    将原本多步易碎的 HTTP 请求大幅精简为单次命令行调用，并完美保留结构化表格解析与多维元数据注入。
    """
    def __init__(
        self,
        cli_path: Optional[str] = None,
        api_key: str = "",
        api_base: str = "https://mineru.net"
    ):
        self.cli_path = find_mineru_cli_binary(cli_path)
        self.api_key = api_key or resolve_mineru_token()
        self.api_base = (api_base or os.getenv("MINERU_API_BASE", "https://mineru.net") or "https://mineru.net").rstrip("/")

    def is_available(self) -> bool:
        """检查 mineru-open-api 可执行文件是否存在且可用。"""
        return self.cli_path is not None and os.path.exists(self.cli_path)

    def extract(
        self,
        file_path: str,
        output_dir: Optional[str] = None,
        formats: str = "json,md",
        page_ranges: Optional[Union[str, List[int]]] = None,
        pages: Optional[Union[str, List[int]]] = None,
        model: Optional[str] = None,
        timeout: int = 600,
        cancel_event=None,
        is_ocr: bool = False,
        enable_table: bool = True,
        enable_formula: bool = True,
    ) -> Dict[str, Any]:
        """
        通过 mineru-open-api extract 执行高精度结构化抽取。
        自动上传、轮询、下载并解压到目标目录，解析出 List[pd.DataFrame] 及完整 Markdown。
        具备管道防死锁保护与针对 CDN 断流 (TLS EOF) 的弹性自愈机制。
        """
        if not self.is_available():
            return {"success": False, "error": "mineru-open-api binary not found", "dfs": [], "markdown": ""}

        if cancel_event is not None and cancel_event.is_set():
            return {"success": False, "error": "cancelled", "dfs": [], "markdown": ""}

        if not os.path.exists(file_path) and not file_path.startswith(("http://", "https://")):
            return {"success": False, "error": f"File not found: {file_path}", "dfs": [], "markdown": ""}

        if os.path.isfile(file_path) and os.path.getsize(file_path) < 30:
            return {"success": False, "error": "file size < 30B, invalid document", "dfs": [], "markdown": ""}

        if page_ranges is None and pages is not None:
            page_ranges = pages
        page_ranges_str = format_page_ranges(page_ranges)

        temp_dir_obj = None
        if not output_dir:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix="mineru_cli_")
            target_out = temp_dir_obj.name
        else:
            target_out = os.path.abspath(output_dir)
            os.makedirs(target_out, exist_ok=True)

        target_file = os.path.abspath(file_path) if os.path.exists(file_path) else file_path
        cmd = [self.cli_path, "extract", target_file, "-o", target_out, "-f", formats]
        if page_ranges_str:
            cmd.extend(["--pages", page_ranges_str])
        if model:
            cmd.extend(["--model", model])
        if timeout:
            cmd.extend(["--timeout", str(int(timeout))])
        if self.api_key:
            cmd.extend(["--token", self.api_key])
        if self.api_base and self.api_base != "https://mineru.net":
            cmd.extend(["--base-url", self.api_base])
        if is_ocr:
            cmd.append("--ocr")
        if enable_table:
            cmd.append("--table")
        else:
            cmd.append("--table=false")
        if not enable_formula:
            cmd.append("--formula=false")

        env = os.environ.copy()
        if self.api_key:
            env["MINERU_TOKEN"] = self.api_key
        if self.api_base and self.api_base != "https://mineru.net":
            env["MINERU_BASE_URL"] = self.api_base

        try:
            print(f"[MinerU CLI] 启动命令: {' '.join(cmd[:6])} ...")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env
            )

            stdout, stderr = "", ""
            start_t = time.time()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return {"success": False, "error": "cancelled", "dfs": [], "markdown": ""}

                remaining = timeout - (time.time() - start_t)
                if remaining <= 0:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return {"success": False, "error": f"timeout ({timeout}s)", "dfs": [], "markdown": ""}

                try:
                    stdout, stderr = proc.communicate(timeout=min(0.5, max(0.1, remaining)))
                    break
                except subprocess.TimeoutExpired:
                    continue

            if proc.returncode != 0:
                err_msg = stderr.strip() or stdout.strip() or f"exit code {proc.returncode}"
                # 检查是否为下载 ZIP 时的 CDN 断流 / 网络抖动异常：若是，从 stderr 提取 URL 自动自愈下载解压
                cdn_url_match = re.search(r'Get "(https://[^"]+\.zip)":', err_msg)
                recovered = False
                if cdn_url_match:
                    cdn_zip_url = cdn_url_match.group(1)
                    print(f"[MinerU CLI] 捕获 CLI 下载 ZIP 时的 CDN 断流，启动弹性直连自愈: {cdn_zip_url}")
                    zip_bytes = download_resilient_asset(cdn_zip_url, timeout=120)
                    if zip_bytes:
                        try:
                            with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
                                zf.extractall(target_out)
                            recovered = True
                            print("[MinerU CLI] 弹性自愈解压产物包成功！")
                        except Exception as e_unzip:
                            logger.debug(f"[MinerU CLI] 自愈解压异常: {e_unzip}")

                if not recovered:
                    print(f"[MinerU CLI] 执行失败 (code={proc.returncode}): {err_msg[:200]}")
                    return {"success": False, "error": err_msg, "dfs": [], "markdown": ""}

            # 成功解析：从 target_out 目录中直接解析结构化表格 (复用 DirArchive)
            dfs = extract_mineru_structured_archive(target_out)
            for df in dfs:
                if df is not None and hasattr(df, "attrs"):
                    df.attrs.setdefault("extractor", "mineru_api")
                    df.attrs["mineru_source"] = "cli"
            dfs = _remap_mineru_subset_dfs(dfs, page_ranges, file_path=file_path)

            md_text = self._read_markdown_from_dir(target_out) or stdout
            md_text = _remap_mineru_subset_markdown(md_text, page_ranges)

            return {
                "success": True,
                "output_dir": target_out if output_dir else None,
                "dfs": dfs,
                "markdown": md_text,
                "error": None
            }
        except Exception as e:
            print(f"[MinerU CLI] 运行异常: {e}")
            return {"success": False, "error": str(e), "dfs": [], "markdown": ""}
        finally:
            if temp_dir_obj and not output_dir:
                try:
                    temp_dir_obj.cleanup()
                except Exception:
                    pass

    def flash_extract(
        self,
        file_path: str,
        output_dir: Optional[str] = None,
        page_ranges: Optional[Union[str, List[int]]] = None,
        pages: Optional[Union[str, List[int]]] = None,
        timeout: int = 300,
        cancel_event=None,
        is_ocr: bool = False,
        enable_table: bool = True,
        enable_formula: bool = True,
        language: str = "ch",
    ) -> Dict[str, Any]:
        """
        通过 mineru-open-api flash-extract 执行零 Token 快速抽取 (<=10MB, <=20页)。
        具备管道防死锁保护与针对 Markdown CDN 断流的弹性自愈机制。
        """
        if not self.is_available():
            return {"success": False, "error": "mineru-open-api binary not found", "dfs": [], "markdown": ""}

        if cancel_event is not None and cancel_event.is_set():
            return {"success": False, "error": "cancelled", "dfs": [], "markdown": ""}

        if not os.path.exists(file_path) and not file_path.startswith(("http://", "https://")):
            return {"success": False, "error": f"File not found: {file_path}", "dfs": [], "markdown": ""}

        if os.path.isfile(file_path) and os.path.getsize(file_path) < 30:
            return {"success": False, "error": "file size < 30B, invalid document", "dfs": [], "markdown": ""}

        if page_ranges is None and pages is not None:
            page_ranges = pages
        page_ranges_str = format_page_ranges(page_ranges)

        temp_dir_obj = None
        if not output_dir:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix="mineru_flash_")
            target_out = temp_dir_obj.name
        else:
            target_out = os.path.abspath(output_dir)
            os.makedirs(target_out, exist_ok=True)

        target_file = os.path.abspath(file_path) if os.path.exists(file_path) else file_path
        cmd = [self.cli_path, "flash-extract", target_file, "-o", target_out]
        if page_ranges_str:
            cmd.extend(["--pages", page_ranges_str])
        if timeout:
            cmd.extend(["--timeout", str(int(timeout))])
        if is_ocr:
            cmd.append("--ocr")
        if enable_table:
            cmd.append("--table")
        else:
            cmd.append("--table=false")
        if not enable_formula:
            cmd.append("--formula=false")
        if language and language != "ch":
            cmd.extend(["--language", language])
        if self.api_key:
            cmd.extend(["--token", self.api_key])
        if self.api_base and self.api_base != "https://mineru.net":
            cmd.extend(["--base-url", self.api_base])

        env = os.environ.copy()
        if self.api_key:
            env["MINERU_TOKEN"] = self.api_key
        if self.api_base and self.api_base != "https://mineru.net":
            env["MINERU_BASE_URL"] = self.api_base

        try:
            print(f"[MinerU CLI] 启动 flash-extract: {' '.join(cmd[:5])} ...")
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env
            )

            stdout, stderr = "", ""
            start_t = time.time()
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return {"success": False, "error": "cancelled", "dfs": [], "markdown": ""}

                remaining = timeout - (time.time() - start_t)
                if remaining <= 0:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    return {"success": False, "error": f"timeout ({timeout}s)", "dfs": [], "markdown": ""}

                try:
                    stdout, stderr = proc.communicate(timeout=min(0.5, max(0.1, remaining)))
                    break
                except subprocess.TimeoutExpired:
                    continue

            if proc.returncode != 0:
                err_msg = stderr.strip() or stdout.strip() or f"exit code {proc.returncode}"
                cdn_url_match = re.search(r'Get "(https://[^"]+(?:\.md|\.zip|full\.md))":', err_msg)
                recovered = False
                if cdn_url_match:
                    cdn_url = cdn_url_match.group(1)
                    print(f"[MinerU CLI] 捕获 flash-extract 下载 Markdown 时的 CDN 断流，启动弹性直连自愈: {cdn_url}")
                    asset_bytes = download_resilient_asset(cdn_url, timeout=120)
                    if asset_bytes:
                        try:
                            if cdn_url.endswith(".zip"):
                                with zipfile.ZipFile(io.BytesIO(asset_bytes)) as zf:
                                    zf.extractall(target_out)
                            else:
                                with open(os.path.join(target_out, "output.md"), "wb") as f_out:
                                    f_out.write(asset_bytes)
                            recovered = True
                            print("[MinerU CLI] flash 弹性自愈 Markdown 成功！")
                        except Exception as e_rec:
                            logger.debug(f"[MinerU CLI] flash 自愈异常: {e_rec}")

                if not recovered:
                    return {"success": False, "error": err_msg, "dfs": [], "markdown": ""}

            md_text = _remap_mineru_subset_markdown(self._read_markdown_from_dir(target_out) or stdout, page_ranges)
            dfs = []
            if parse_structured_vlm_content is not None and md_text:
                try:
                    dfs = parse_structured_vlm_content(md_text)
                    for df in dfs:
                        if df is not None and hasattr(df, "attrs"):
                            df.attrs["extractor"] = "mineru_api"
                            df.attrs["mineru_source"] = "cli_flash"
                    dfs = _remap_mineru_subset_dfs(dfs, page_ranges, file_path=file_path)
                except Exception:
                    dfs = []

            return {
                "success": True,
                "output_dir": target_out if output_dir else None,
                "dfs": dfs,
                "markdown": md_text,
                "error": None
            }
        except Exception as e:
            return {"success": False, "error": str(e), "dfs": [], "markdown": ""}
        finally:
            if temp_dir_obj and not output_dir:
                try:
                    temp_dir_obj.cleanup()
                except Exception:
                    pass

    def _read_markdown_from_dir(self, directory: str) -> str:
        """从输出目录中寻找并读取 Markdown 文件内容。"""
        if not os.path.isdir(directory):
            return ""
        for root, dirs, files in os.walk(directory):
            for f in sorted(files):
                if f.lower().endswith(".md"):
                    try:
                        with open(os.path.join(root, f), "r", encoding="utf-8", errors="replace") as fp:
                            return fp.read()
                    except Exception:
                        pass
        return ""


mineru_cli_client = MinerUCLIClient()


_AISTUDIO_SEMAPHORE_LOCK = threading.Lock()
_AISTUDIO_SEMAPHORE_CAP: Optional[int] = None
_AISTUDIO_SEMAPHORE: Optional[threading.BoundedSemaphore] = None


def _get_aistudio_semaphore(config: Optional[dict] = None) -> Tuple[threading.BoundedSemaphore, int]:
    """Return process-wide BoundedSemaphore limiting concurrent Baidu AIStudio jobs."""
    global _AISTUDIO_SEMAPHORE_CAP, _AISTUDIO_SEMAPHORE
    raw_cap = (config or {}).get("AISTUDIO_MAX_CONCURRENCY") or os.getenv("AISTUDIO_MAX_CONCURRENCY")
    try:
        cap = max(1, int(raw_cap)) if raw_cap else 2
    except Exception:
        cap = 2
    with _AISTUDIO_SEMAPHORE_LOCK:
        if _AISTUDIO_SEMAPHORE is None or _AISTUDIO_SEMAPHORE_CAP != cap:
            _AISTUDIO_SEMAPHORE = threading.BoundedSemaphore(cap)
            _AISTUDIO_SEMAPHORE_CAP = cap
        return _AISTUDIO_SEMAPHORE, cap


class _CrossProcessMinerUSlot:
    """跨进程 MinerU 并发限流槽（默认上限 2，缓解多 worker 批处理轰炸共享云端队列导致批量轮询超时）。"""

    def __init__(self, config: Optional[dict] = None, wait_timeout: float = 20.0, cancel_event=None):
        raw_cap = os.getenv("MINERU_MAX_CONCURRENCY") or (config or {}).get("MINERU_MAX_CONCURRENCY")
        try:
            self.cap = int(raw_cap) if raw_cap not in (None, "") else 2
        except Exception:
            self.cap = 2
        self.wait_timeout = max(0.0, float(wait_timeout or 0.0))
        self.cancel_event = cancel_event
        self._fh = None
        self._lock_mode = None

    def _try_lock_file(self, fh) -> bool:
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                self._lock_mode = "win"
                return True
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._lock_mode = "posix"
                return True
        except Exception:
            return False

    def __enter__(self):
        if self.cap <= 0 or os.getenv("ZTE_DISABLE_MINERU_LOCK") == "1":
            return self
        lock_dir = tempfile.gettempdir()
        deadline = time.monotonic() + self.wait_timeout
        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                return self
            for slot_idx in range(self.cap):
                lock_path = os.path.join(lock_dir, f"zte_mineru_slot_{slot_idx}.lock")
                fh = None
                try:
                    fh = open(lock_path, "a+b")
                    if fh.tell() == 0:
                        fh.write(b"0")
                        fh.flush()
                    if self._try_lock_file(fh):
                        self._fh = fh
                        return self
                    fh.close()
                except Exception:
                    if fh is not None:
                        try:
                            fh.close()
                        except Exception:
                            pass
            if time.monotonic() >= deadline:
                return self
            if _sleep_cancel_aware(0.25, self.cancel_event):
                return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._fh is not None:
            try:
                if self._lock_mode == "win":
                    import msvcrt
                    self._fh.seek(0)
                    msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
                elif self._lock_mode == "posix":
                    import fcntl
                    fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None
        return False


def compute_adaptive_ocr_timeout(
    file_path: str,
    base_timeout: int = 600,
    page_ranges: Optional[Union[str, List[int]]] = None,
    config: Optional[dict] = None,
) -> int:
    """Relax OCR/MinerU polling timeout for large PDFs and dissertations (>=40 pages)."""
    if base_timeout != 600:
        return base_timeout
    if page_ranges is not None:
        if isinstance(page_ranges, (list, tuple, set)) and 0 < len(page_ranges) < 40:
            return base_timeout
        if isinstance(page_ranges, str) and page_ranges.strip():
            return base_timeout
    if not isinstance(file_path, str) or not file_path.lower().endswith(".pdf") or not os.path.isfile(file_path):
        return base_timeout
    raw_cap = (config or {}).get("LARGE_PDF_MAX_TIMEOUT") or os.getenv("LARGE_PDF_MAX_TIMEOUT")
    try:
        max_timeout = max(base_timeout, int(raw_cap)) if raw_cap else 2400
    except Exception:
        max_timeout = 2400
    page_count = 0
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz
        with fitz.open(file_path) as doc:
            page_count = len(doc)
    except Exception:
        page_count = 0
    if page_count >= 40:
        return min(max_timeout, max(base_timeout, 600 + (page_count - 30) * 15))
    return base_timeout


def call_mineru_api(
    file_path: str,
    config: Optional[dict] = None,
    timeout: int = 600,
    cancel_event=None,
    page_ranges: Optional[Union[str, List[int]]] = None,
    pages: Optional[Union[str, List[int]]] = None,
    is_ocr: Optional[bool] = None,
) -> str:
    """
    通过 MinerU 进行高保真多模态解析并返回 Markdown 表格字符串。
    支持 Open API CLI 双引擎调度与优雅 REST API 回退。
    """
    if page_ranges is None and pages is not None:
        page_ranges = pages
    explicit_config = config if isinstance(config, dict) else None
    if config is None:
        config = load_config()
    timeout = compute_adaptive_ocr_timeout(file_path, base_timeout=timeout, page_ranges=page_ranges, config=config)

    token = resolve_mineru_token(config)
    api_base = config.get("MINERU_API_BASE", "https://mineru.net") or "https://mineru.net"
    cli_mode = str(config.get("MINERU_USE_CLI", os.getenv("MINERU_USE_CLI", "auto"))).lower().strip()
    should_try_cli = cli_mode in ("auto", "cli", "true", "1") and is_mineru_cli_available(config)
    need_ocr = _detect_pdf_needs_ocr(file_path, page_ranges) if is_ocr is None else bool(is_ocr)
    cfg_model = config.get("MINERU_MODEL") or "vlm"
    if str(cfg_model).lower() == "auto":
        cfg_model = "vlm"
    allow_flash = bool(config.get("MINERU_ENABLE_FLASH_EXTRACT", True))

    eff_file_path, temp_mineru_subset, mineru_subset_pages, empty_sel = _build_pdf_subset(
        file_path,
        page_ranges,
        prefix="mineru_subset_",
        min_total_pages=8,
        min_file_bytes=10 * 1024 * 1024,
        max_page_ratio=0.75,
    )
    if empty_sel:
        return ""
    used_phys_subset = bool(temp_mineru_subset and mineru_subset_pages)
    if used_phys_subset:
        print(f"[MinerU] 大文档子集裁剪优化: 仅上传 {len(mineru_subset_pages)} 个目标页 (替代整本上传)")
    eff_page_ranges = None if used_phys_subset else page_ranges
    remap_target = mineru_subset_pages if used_phys_subset else page_ranges

    _api_t0 = time.monotonic()
    _total_timeout_s = max(1.0, float(timeout))
    slot_wait = min(15.0, max(2.0, _total_timeout_s * 0.25))
    mineru_slot = _CrossProcessMinerUSlot(config=config, wait_timeout=slot_wait, cancel_event=cancel_event)
    mineru_slot.__enter__()
    try:
        _rem_after_slot = _total_timeout_s - (time.monotonic() - _api_t0)
        if _rem_after_slot <= 1.0:
            print("[MinerU] 等待并发槽位后剩余预算不足，跳过本次调用")
            return ""
        _cli_timed_out = False
        if should_try_cli:
            cli_client = MinerUCLIClient(
                cli_path=config.get("MINERU_CLI_PATH"),
                api_key=token,
                api_base=api_base
            )
            try:
                print("[MinerU] 检测到 mineru-open-api CLI，通过官方 CLI 抽取 Markdown...")
                _cli_budget = max(1, int(_rem_after_slot)) if _rem_after_slot >= 1.0 else _rem_after_slot
                used_flash = False
                if not token and allow_flash and isinstance(eff_file_path, str) and os.path.exists(eff_file_path) and os.path.getsize(eff_file_path) <= 10 * 1024 * 1024:
                    used_flash = True
                    cli_res = cli_client.flash_extract(
                        file_path=eff_file_path,
                        page_ranges=eff_page_ranges,
                        timeout=_cli_budget,
                        cancel_event=cancel_event,
                        is_ocr=need_ocr,
                    )
                else:
                    cli_res = cli_client.extract(
                        file_path=eff_file_path,
                        formats="json,md",
                        page_ranges=eff_page_ranges,
                        model=cfg_model,
                        timeout=_cli_budget,
                        cancel_event=cancel_event,
                        is_ocr=need_ocr,
                    )
                if cli_res.get("success"):
                    md = _remap_mineru_subset_markdown(cli_res.get("markdown") or "", remap_target, force_subset=used_phys_subset)
                    cli_dfs = _remap_mineru_subset_dfs(cli_res.get("dfs") or [], remap_target, file_path=file_path, force_subset=used_phys_subset)
                    has_tables = _has_structured_tables_in_md(md) or bool(cli_dfs)
                    if used_flash and not has_tables and cli_mode == "auto":
                        print("[MinerU CLI] flash-extract 未返回结构化表格（可能仅输出占位符），继续回退至 REST Agent API...")
                    else:
                        if cli_dfs and (
                            not _has_structured_tables_in_md(md)
                            or (
                                not re.search(r'<!--\s*Page\s*\d+\s*-->', md, re.IGNORECASE)
                                and any(isinstance(d.attrs.get("page_idx"), int) and d.attrs.get("raw_html") for d in cli_dfs if d is not None)
                            )
                        ):
                            rendered_md = _dfs_to_page_markdown(cli_dfs)
                            if rendered_md:
                                md = rendered_md
                        if md:
                            print("[MinerU CLI] Markdown 抽取成功！")
                        return md
                elif cli_res.get("error") == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
                    print("[MinerU CLI] 任务已取消，终止执行")
                    return ""
                elif "timeout" in str(cli_res.get("error") or "").lower():
                    _cli_timed_out = True
                    print(f"[MinerU CLI] 执行超时 ({cli_res.get('error')})，跳过重复 REST 提交以免耗尽预算")
                    return ""
                elif cli_mode in ("cli", "true", "1"):
                    print(f"[MinerU CLI] 任务未成功 (强制 CLI 模式): {cli_res.get('error')}")
                    return ""
                else:
                    print(f"[MinerU CLI] CLI 执行异常 ({cli_res.get('error')})，自动平滑回退至官方 Python REST API...")
            except Exception as e_cli:
                if cancel_event is not None and cancel_event.is_set():
                    return ""
                if cli_mode in ("cli", "true", "1"):
                    raise e_cli
                print(f"[MinerU CLI] 运行异常: {e_cli}，自动平滑回退至官方 Python REST API...")

        if _cli_timed_out or (cancel_event is not None and cancel_event.is_set()):
            return ""
        _rest_rem = _total_timeout_s - (time.monotonic() - _api_t0)
        if _rest_rem < 5.0 and should_try_cli:
            print(f"[MinerU] CLI 回退后剩余预算不足 ({_rest_rem:.1f}s)，跳过重复 REST 提交")
            return ""

        client = MinerUClient(api_key=token, api_base=api_base)
        submit_kwargs: Dict[str, Any] = {"page_ranges": eff_page_ranges}
        if is_ocr is not None:
            submit_kwargs["is_ocr"] = bool(is_ocr)
        if explicit_config and explicit_config.get("MINERU_MODEL") and str(explicit_config.get("MINERU_MODEL")).lower() != "auto":
            submit_kwargs["model_version"] = cfg_model
        task_id = client.submit_task(eff_file_path, **submit_kwargs)
        if not task_id:
            return ""
        _poll_timeout = max(1, int(_rest_rem)) if _rest_rem >= 1.0 else max(1, int(_total_timeout_s))
        poll_res = client.poll_task(task_id, timeout=_poll_timeout, cancel_event=cancel_event)
        if not poll_res.get("success"):
            return ""
        poll_data = poll_res.get("data", {})
        md = client.parse_mineru_table_result(poll_data)
        if not _has_structured_tables_in_md(md) or not re.search(r'<!--\s*Page\s*\d+\s*-->', md or "", re.IGNORECASE):
            struct_dfs = _remap_mineru_subset_dfs(
                client.parse_mineru_structured_result(poll_data),
                remap_target,
                file_path=file_path,
                force_subset=used_phys_subset,
            )
            if struct_dfs and (
                not _has_structured_tables_in_md(md)
                or any(isinstance(d.attrs.get("page_idx"), int) and d.attrs.get("raw_html") for d in struct_dfs if d is not None)
            ):
                rendered_md = _dfs_to_page_markdown(struct_dfs)
                if rendered_md:
                    return rendered_md
        return _remap_mineru_subset_markdown(md, remap_target, force_subset=used_phys_subset)
    finally:
        mineru_slot.__exit__(None, None, None)
        if temp_mineru_subset and os.path.exists(temp_mineru_subset):
            try:
                os.remove(temp_mineru_subset)
            except Exception:
                pass


def call_mineru_structured_api(
    file_path: str,
    config: Optional[dict] = None,
    timeout: int = 600,
    cancel_event=None,
    page_ranges: Optional[Union[str, List[int]]] = None,
    pages: Optional[Union[str, List[int]]] = None,
    is_ocr: Optional[bool] = None,
    _chunked: bool = False,
) -> List[pd.DataFrame]:
    """
    通过 MinerU 进行高保真多模态解析，直接返回高质量结构化 DataFrame 列表。
    支持 Open API CLI 双引擎调度、大子集自动分块提交与优雅 REST API 回退。
    """
    if page_ranges is None and pages is not None:
        page_ranges = pages
    explicit_config = config if isinstance(config, dict) else None
    if config is None:
        config = load_config()
    timeout = compute_adaptive_ocr_timeout(file_path, base_timeout=timeout, page_ranges=page_ranges, config=config)

    # 超大目标页集（如 30–75 页学位论文表页）按 20 页分块提交，避免单次云端大任务队列超时导致全盘丢失
    if (
        not _chunked
        and page_ranges is not None
        and isinstance(file_path, str)
        and file_path.lower().endswith(".pdf")
        and os.path.isfile(file_path)
    ):
        req_pages_all = _parse_page_ranges_zero_based(page_ranges)
        try:
            chunk_sz = max(10, int(os.getenv("MINERU_CHUNK_PAGES") or (config or {}).get("MINERU_CHUNK_PAGES") or 20))
        except Exception:
            chunk_sz = 20
        if len(req_pages_all) > max(24, chunk_sz) and float(timeout) >= 45.0:
            chunks = [req_pages_all[i:i + chunk_sz] for i in range(0, len(req_pages_all), chunk_sz)]
            print(f"[MinerU] 大子集分块提交优化: 将 {len(req_pages_all)} 个目标页拆分为 {len(chunks)} 批（每批 <= {chunk_sz} 页）提交")
            t_start_ch = time.monotonic()
            combined_dfs: List[pd.DataFrame] = []
            for ch_idx, ch_pages in enumerate(chunks):
                if cancel_event is not None and cancel_event.is_set():
                    break
                rem_ch = float(timeout) - (time.monotonic() - t_start_ch)
                if rem_ch < 15.0:
                    print(f"[MinerU] 分块总预算将耗尽 (剩余 {int(rem_ch)}s)，优雅返回前 {ch_idx} 批已提取的 {len(combined_dfs)} 个表格")
                    break
                rem_chunks = max(1, len(chunks) - ch_idx)
                per_ch_t = int(max(20.0, min(rem_ch, max(35.0, rem_ch / rem_chunks * 1.35))))
                ch_dfs = call_mineru_structured_api(
                    file_path,
                    config=explicit_config if explicit_config is not None else config,
                    timeout=per_ch_t,
                    cancel_event=cancel_event,
                    page_ranges=ch_pages,
                    is_ocr=is_ocr,
                    _chunked=True,
                )
                if ch_dfs:
                    combined_dfs.extend(ch_dfs)
            return combined_dfs

    token = resolve_mineru_token(config)
    api_base = config.get("MINERU_API_BASE", "https://mineru.net") or "https://mineru.net"
    cli_mode = str(config.get("MINERU_USE_CLI", os.getenv("MINERU_USE_CLI", "auto"))).lower().strip()
    should_try_cli = cli_mode in ("auto", "cli", "true", "1") and is_mineru_cli_available(config)
    need_ocr = _detect_pdf_needs_ocr(file_path, page_ranges) if is_ocr is None else bool(is_ocr)
    cfg_model = config.get("MINERU_MODEL") or "vlm"
    if str(cfg_model).lower() == "auto":
        cfg_model = "vlm"
    allow_flash = bool(config.get("MINERU_ENABLE_FLASH_EXTRACT", True))

    eff_file_path, temp_mineru_subset, mineru_subset_pages, empty_sel = _build_pdf_subset(
        file_path,
        page_ranges,
        prefix="mineru_struct_subset_",
        min_total_pages=8,
        min_file_bytes=10 * 1024 * 1024,
        max_page_ratio=0.75,
    )
    if empty_sel:
        return []
    used_phys_subset = bool(temp_mineru_subset and mineru_subset_pages)
    if used_phys_subset:
        print(f"[MinerU] 大文档子集裁剪优化: 仅上传 {len(mineru_subset_pages)} 个目标页进行结构化抽取 (替代整本上传)")
    eff_page_ranges = None if used_phys_subset else page_ranges
    remap_target = mineru_subset_pages if used_phys_subset else page_ranges

    _api_t0 = time.monotonic()
    _total_timeout_s = max(1.0, float(timeout))
    slot_wait = min(15.0, max(2.0, _total_timeout_s * 0.25))
    mineru_slot = _CrossProcessMinerUSlot(config=config, wait_timeout=slot_wait, cancel_event=cancel_event)
    mineru_slot.__enter__()
    try:
        _rem_after_slot = _total_timeout_s - (time.monotonic() - _api_t0)
        if _rem_after_slot <= 1.0:
            print("[MinerU] 等待并发槽位后剩余预算不足，跳过本次结构化调用")
            return []
        _cli_timed_out = False
        if should_try_cli:
            cli_client = MinerUCLIClient(
                cli_path=config.get("MINERU_CLI_PATH"),
                api_key=token,
                api_base=api_base
            )
            try:
                print("[MinerU] 检测到 mineru-open-api CLI，通过官方 CLI 执行结构化抽取（免去手动上传、轮询与解压）...")
                _cli_budget = max(1, int(_rem_after_slot)) if _rem_after_slot >= 1.0 else _rem_after_slot
                used_flash = False
                if not token and allow_flash and isinstance(eff_file_path, str) and os.path.exists(eff_file_path) and os.path.getsize(eff_file_path) <= 10 * 1024 * 1024:
                    used_flash = True
                    cli_res = cli_client.flash_extract(
                        file_path=eff_file_path,
                        page_ranges=eff_page_ranges,
                        timeout=_cli_budget,
                        cancel_event=cancel_event,
                        is_ocr=need_ocr,
                    )
                else:
                    cli_res = cli_client.extract(
                        file_path=eff_file_path,
                        formats="json,md",
                        page_ranges=eff_page_ranges,
                        model=cfg_model,
                        timeout=_cli_budget,
                        cancel_event=cancel_event,
                        is_ocr=need_ocr,
                    )
                if cli_res.get("success"):
                    extracted_dfs = _remap_mineru_subset_dfs(
                        cli_res.get("dfs", []),
                        remap_target,
                        file_path=file_path,
                        force_subset=used_phys_subset,
                    )
                    if used_flash and not extracted_dfs and cli_mode == "auto":
                        print("[MinerU CLI] flash-extract 未产生活性结构化表格（仅 Markdown 占位符），继续回退至 REST Agent API...")
                    else:
                        if extracted_dfs:
                            print(f"[MinerU CLI] 抽取成功，获得 {len(extracted_dfs)} 个结构化表格")
                        else:
                            print("[MinerU CLI] 抽取完成，文档未包含结构化表格")
                        return extracted_dfs
                elif cli_res.get("error") == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
                    print("[MinerU CLI] 任务已取消，终止执行")
                    return []
                elif "timeout" in str(cli_res.get("error") or "").lower():
                    _cli_timed_out = True
                    print(f"[MinerU CLI] 执行超时 ({cli_res.get('error')})，跳过重复 REST 提交以免耗尽预算")
                    return []
                elif cli_mode in ("cli", "true", "1"):
                    print(f"[MinerU CLI] 任务未成功 (强制 CLI 模式): {cli_res.get('error')}")
                    return []
                else:
                    print(f"[MinerU CLI] CLI 执行异常 ({cli_res.get('error')})，自动平滑回退至官方 Python REST API...")
            except Exception as e_cli:
                if cancel_event is not None and cancel_event.is_set():
                    return []
                if cli_mode in ("cli", "true", "1"):
                    raise e_cli
                print(f"[MinerU CLI] 运行异常: {e_cli}，自动平滑回退至官方 Python REST API...")

        if _cli_timed_out or (cancel_event is not None and cancel_event.is_set()):
            return []
        _rest_rem = _total_timeout_s - (time.monotonic() - _api_t0)
        if _rest_rem < 5.0 and should_try_cli:
            print(f"[MinerU] CLI 回退后剩余预算不足 ({_rest_rem:.1f}s)，跳过重复 REST 提交")
            return []

        client = MinerUClient(api_key=token, api_base=api_base)
        submit_kwargs: Dict[str, Any] = {"page_ranges": eff_page_ranges}
        if is_ocr is not None:
            submit_kwargs["is_ocr"] = bool(is_ocr)
        if explicit_config and explicit_config.get("MINERU_MODEL") and str(explicit_config.get("MINERU_MODEL")).lower() != "auto":
            submit_kwargs["model_version"] = cfg_model
        task_id = client.submit_task(eff_file_path, **submit_kwargs)
        if not task_id:
            return []
        _poll_timeout = max(1, int(_rest_rem)) if _rest_rem >= 1.0 else max(1, int(_total_timeout_s))
        poll_res = client.poll_task(task_id, timeout=_poll_timeout, cancel_event=cancel_event)
        if not poll_res.get("success"):
            return []
        return _remap_mineru_subset_dfs(
            client.parse_mineru_structured_result(poll_res.get("data", {})),
            remap_target,
            file_path=file_path,
            force_subset=used_phys_subset,
        )
    finally:
        mineru_slot.__exit__(None, None, None)
        if temp_mineru_subset and os.path.exists(temp_mineru_subset):
            try:
                os.remove(temp_mineru_subset)
            except Exception:
                pass


# 全局默认 MinerU 客户端实例
mineru_client = MinerUClient()


def _has_cached_hf_repo(hub_cache: str, repo_folder: str) -> bool:
    snap_root = os.path.join(hub_cache, repo_folder, "snapshots")
    if not os.path.isdir(snap_root):
        return False
    try:
        for rev in os.listdir(snap_root):
            rev_dir = os.path.join(snap_root, rev)
            if os.path.isdir(rev_dir) and os.listdir(rev_dir):
                return True
    except OSError:
        return False
    return False


@contextmanager
def _docling_hf_offline_if_cached():
    """Avoid network stalls in huggingface_hub when Docling HF models are already cached locally."""
    env_flag = os.environ.get("HF_HUB_OFFLINE", "").strip().lower()
    if env_flag in ("0", "false", "no"):
        yield
        return

    hc = None
    prev_attr = None
    prev_env = os.environ.get("HF_HUB_OFFLINE")
    activated = False
    try:
        import huggingface_hub.constants as hc_mod
        hc = hc_mod
        hub_cache = str(getattr(hc, "HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub")))
        required = (
            "models--docling-project--docling-layout-heron",
            "models--docling-project--docling-models",
        )
        if all(_has_cached_hf_repo(hub_cache, repo) for repo in required):
            prev_attr = getattr(hc, "HF_HUB_OFFLINE", False)
            hc.HF_HUB_OFFLINE = True
            os.environ["HF_HUB_OFFLINE"] = "1"
            activated = True
    except Exception:
        hc = None
    try:
        yield
    finally:
        if activated and hc is not None:
            try:
                hc.HF_HUB_OFFLINE = prev_attr
            except Exception:
                pass
            if prev_env is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_env


def _parse_page_ranges_zero_based(
    page_ranges: Optional[Union[str, List[int], Tuple[int, ...], set]]
) -> List[int]:
    """Parse 0-based int collections or 1-based MinerU page_ranges strings (e.g. '2,4-5') into sorted 0-based indices."""
    if not page_ranges:
        return []
    pages_set: Set[int] = set()
    if isinstance(page_ranges, (list, tuple, set)):
        for p in page_ranges:
            try:
                pi = int(p)
                if pi >= 0:
                    pages_set.add(pi)
            except Exception:
                pass
    elif isinstance(page_ranges, str):
        for part in page_ranges.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                try:
                    s_p, e_p = part.split("-", 1)
                    s_i, e_i = int(s_p.strip()), int(e_p.strip())
                    if e_i >= s_i > 0:
                        pages_set.update(p - 1 for p in range(s_i, e_i + 1))
                except Exception:
                    pass
            elif part.isdigit():
                val = int(part)
                if val > 0:
                    pages_set.add(val - 1)
    return sorted(pages_set)


def _should_remap_subset_indices(found_zero_based: List[int], req_pages: List[int]) -> bool:
    """Return True only when extracted 0-based page indices appear subset-relative rather than document-relative."""
    if not req_pages or not found_zero_based:
        return False
    req_set = set(req_pages)
    if len(req_pages) == 1:
        return all(p == 0 for p in found_zero_based) and req_pages[0] != 0
    return (
        all(0 <= p < len(req_pages) for p in found_zero_based)
        and any(p not in req_set for p in found_zero_based)
        and max(found_zero_based) < max(req_pages)
    )


def _build_pdf_subset(
    pdf_path: str,
    pages: Optional[Union[str, List[int], Tuple[int, ...], set]],
    prefix: str = "pdf_subset_",
    min_total_pages: int = 0,
    min_file_bytes: int = 0,
    max_page_ratio: Optional[float] = None,
) -> Tuple[str, Optional[str], Optional[List[int]], bool]:
    """
    将本地 PDF 按指定 0-indexed 页码裁剪为轻量临时子集 PDF，避免整本上传云端导致解析与轮询超时。

    返回 `(effective_path, temp_subset_path, subset_pages, empty_selection)`:
    - 若 `pages` 过滤后没有任何合法页码，`empty_selection=True`；
    - 若满足裁剪条件且 `0 < len(valid_pages) < total_pages`，返回临时子集路径及原始 0-indexed 页码列表；
    - 否则返回 `(pdf_path, None, None, False)`。
    """
    if not pages or not isinstance(pdf_path, str) or not pdf_path.lower().endswith(".pdf") or not os.path.isfile(pdf_path):
        return pdf_path, None, None, False

    req_pages = _parse_page_ranges_zero_based(pages)
    if not req_pages:
        return pdf_path, None, None, False

    doc_full = None
    doc_sub = None
    temp_subset = None
    try:
        doc_full = fitz.open(pdf_path)
        total_pages = len(doc_full)
        if total_pages == 0:
            return pdf_path, None, None, True

        valid_pages = [p for p in req_pages if 0 <= p < total_pages]
        if not valid_pages:
            return pdf_path, None, None, True

        if len(valid_pages) >= total_pages:
            return pdf_path, None, None, False

        file_size = os.path.getsize(pdf_path) if os.path.isfile(pdf_path) else 0
        if min_total_pages > 0 or min_file_bytes > 0:
            if total_pages <= min_total_pages and file_size <= min_file_bytes:
                return pdf_path, None, None, False
        if (
            max_page_ratio is not None
            and total_pages <= 35
            and file_size <= (min_file_bytes or 10 * 1024 * 1024)
            and (len(valid_pages) / max(1, total_pages)) > max_page_ratio
        ):
            return pdf_path, None, None, False

        doc_sub = fitz.open()
        for p in valid_pages:
            doc_sub.insert_pdf(doc_full, from_page=p, to_page=p)
        fd, temp_subset = tempfile.mkstemp(prefix=prefix, suffix=".pdf")
        os.close(fd)
        doc_sub.save(temp_subset)
        return temp_subset, temp_subset, valid_pages, False
    except Exception as e:
        if temp_subset and os.path.exists(temp_subset):
            try:
                os.remove(temp_subset)
            except Exception:
                pass
        print(f"[PDF-Subset] 生成子集 PDF 跳过 ({prefix}): {e}")
        return pdf_path, None, None, False
    finally:
        if doc_sub is not None:
            try:
                doc_sub.close()
            except Exception:
                pass
        if doc_full is not None:
            try:
                doc_full.close()
            except Exception:
                pass


def _remap_mineru_subset_markdown(
    md: Optional[str],
    page_ranges: Optional[Union[str, List[int], Tuple[int, ...], set]],
    force_subset: bool = False,
) -> str:
    if not md or not isinstance(md, str):
        return md or ""
    req_pages = _parse_page_ranges_zero_based(page_ranges)
    if not req_pages:
        return md
    marker_re = re.compile(r'<!--\s*Page\s*(\d+)\s*-->', re.IGNORECASE)
    matches = marker_re.findall(md)
    if not matches:
        if len(req_pages) == 1:
            return f"<!-- Page {req_pages[0] + 1} -->\n{md}"
        return md
    found_zero = [max(0, int(m) - 1) for m in matches]
    if not force_subset and not _should_remap_subset_indices(found_zero, req_pages):
        return md
    return _remap_subset_page_markers(md, req_pages)


def _remap_mineru_subset_dfs(
    dfs: Optional[List[pd.DataFrame]],
    page_ranges: Optional[Union[str, List[int], Tuple[int, ...], set]],
    file_path: Optional[str] = None,
    force_subset: bool = False,
) -> List[pd.DataFrame]:
    """
    Remap subset-relative df.attrs['page_idx'] (and update page_size from original PDF)
    when MinerU extracts a proper subset via page_ranges and returns 0..len(req)-1 indices.
    """
    if not dfs:
        return dfs if dfs is not None else []
    req_pages = _parse_page_ranges_zero_based(page_ranges)
    if not req_pages:
        return dfs

    found_indices: List[int] = []
    for df in dfs:
        if df is None or not hasattr(df, "attrs"):
            continue
        p_idx = df.attrs.get("page_idx")
        if isinstance(p_idx, bool):
            continue
        if isinstance(p_idx, int):
            found_indices.append(p_idx)

    remap_needed = True if force_subset else _should_remap_subset_indices(found_indices, req_pages)
    single_missing = (len(req_pages) == 1)

    page_sizes: Dict[int, List[float]] = {}
    if (remap_needed or single_missing) and isinstance(file_path, str) and os.path.isfile(file_path):
        try:
            doc = fitz.open(file_path)
            try:
                for p_target in req_pages:
                    if 0 <= p_target < len(doc):
                        rect = doc[p_target].rect
                        page_sizes[p_target] = [float(rect.width), float(rect.height)]
            finally:
                doc.close()
        except Exception:
            pass

    for df in dfs:
        if df is None or not hasattr(df, "attrs"):
            continue
        p_idx = df.attrs.get("page_idx")
        new_p = None
        if p_idx is None and single_missing:
            new_p = req_pages[0]
        elif remap_needed and isinstance(p_idx, int) and not isinstance(p_idx, bool) and 0 <= p_idx < len(req_pages):
            new_p = req_pages[p_idx]

        if new_p is not None:
            df.attrs["page_idx"] = new_p
            if new_p in page_sizes:
                df.attrs["page_size"] = list(page_sizes[new_p])

    return dfs


def _remap_subset_page_markers(md: Optional[str], subset_pages: Optional[List[int]]) -> str:
    """Remap subset 1-based <!-- Page K --> markers (or unmarked subset text) back to original 0-based PDF pages."""
    if not md or not isinstance(md, str) or not subset_pages:
        return md or ""
    marker_re = re.compile(r'<!--\s*Page\s*(\d+)\s*-->', re.IGNORECASE)
    if marker_re.search(md):
        def _repl(match):
            sub_idx = max(0, int(match.group(1)) - 1)
            orig_idx = subset_pages[sub_idx] if sub_idx < len(subset_pages) else sub_idx
            return f"<!-- Page {orig_idx + 1} -->"
        return marker_re.sub(_repl, md)
    return f"<!-- Page {subset_pages[0] + 1} -->\n{md}"


def _dfs_to_page_markdown(dfs: List[pd.DataFrame]) -> str:
    """Render structured MinerU DataFrames back into page-marked HTML/Markdown preserving titles & footnotes."""
    if not dfs:
        return ""
    chunks = []
    last_page = None
    for df in dfs:
        if df is None or df.empty:
            continue
        p_idx = df.attrs.get("page_idx")
        parts = []
        if isinstance(p_idx, int) and p_idx >= 0 and p_idx != last_page:
            parts.append(f"<!-- Page {p_idx + 1} -->")
            last_page = p_idx
        title = str(df.attrs.get("table_title") or "").strip()
        if title:
            parts.append(title)
        raw_html = df.attrs.get("raw_html") or df.attrs.get("html")
        if isinstance(raw_html, str) and "<table" in raw_html.lower():
            parts.append(raw_html.strip())
        else:
            parts.append(df.to_html(index=False))
        footnote = str(df.attrs.get("table_footnote") or "").strip()
        if footnote:
            parts.append(footnote)
        if parts:
            chunks.append("\n".join(parts))
    return "\n\n".join(chunks)


def is_mineru_available(
    config: Optional[dict] = None,
    file_path: Optional[str] = None,
    pages: Optional[Union[str, List[int]]] = None,
    page_ranges: Optional[Union[str, List[int]]] = None,
) -> bool:
    """
    检查 MinerU 是否可用：
    1. 配置了有效 Token (MINERU_TOKEN / MINERU_API_KEY / ~/.mineru/config.yaml)；
    2. 或本地安装了 mineru-open-api CLI 且文件符合零 Token flash-extract 条件 (文件存在、<=10MB 且请求目标页数 <=20 页)；
    3. 或文件符合官方零 Token 备用 Agent API 条件 (文件存在、<=10MB 且请求目标页数 <=20 页)。
    """
    if config is None:
        try:
            config = load_config()
        except Exception:
            config = {}

    key = resolve_mineru_token(config)
    if key:
        return True

    target_ranges = page_ranges if page_ranges is not None else pages

    # 未配置 Token 时：仅当文件存在且满足 <=10MB, 请求页数 <=20 页时可用 (支持 flash-extract 或 Agent API)
    if file_path and isinstance(file_path, str) and os.path.exists(file_path):
        try:
            if os.path.getsize(file_path) <= 10 * 1024 * 1024:
                if file_path.lower().endswith(".pdf"):
                    with fitz.open(file_path) as doc:
                        effective_pages = _count_requested_pages(target_ranges, len(doc))
                        if effective_pages <= 20:
                            return True
                else:
                    return True
        except Exception:
            pass
        return False

    # 若未提供 file_path 且无 Token，若 CLI 就绪则整体视为可用 (可随时处理合规小文件)
    if is_mineru_cli_available(config):
        return True

    return False


# ===========================================================================
# 核心：通用 AIStudio 异步作业调用与轮询
# ===========================================================================

def call_paddleocr_job(
    file_path: str,
    model: str,
    config: Optional[dict] = None,
    timeout: int = 600,
    cancel_event=None,
    pages: Optional[Union[str, List[int]]] = None,
    page_ranges: Optional[Union[str, List[int]]] = None,
    allow_mineru_failover: bool = True,
) -> Dict[str, Any]:
    """
    通用 AIStudio 作业调用底层函数。支持 PP-StructureV3 / PaddleOCR-VL-1.6 等任意模型。
    支持本地文件路径或公开可访问的 HTTP(S) URL。
    当 AIStudio 发生队列已满 (status=400 队列已满) 或超时时，无缝自动故障转移至 MinerU API。

    返回字典：
    {
        "success": bool,
        "model": str,
        "jsonl_url": str,
        "combined_markdown": str,
        "pages": List[Dict[str, Any]], # 每页 layoutParsingResults: markdown text, images dict, outputImages dict
        "error": Optional[str]
    }
    """
    if cancel_event is not None and cancel_event.is_set():
        return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}

    if config is None:
        config = load_config()
    timeout = compute_adaptive_ocr_timeout(
        file_path,
        base_timeout=timeout,
        page_ranges=page_ranges if page_ranges is not None else pages,
        config=config,
    )

    token = (
        os.getenv("PADDLEOCR_ACCESS_TOKEN")
        or config.get("PADDLEOCR_ACCESS_TOKEN")
        or config.get("PADDLEOCR_MCP_AISTUDIO_ACCESS_TOKEN")
        or config.get("PADDLEOCR_VL_TOKEN")
        or ""
    )
    def _make_failover_result(mineru_md: str) -> Dict[str, Any]:
        return {
            "success": True,
            "model": "mineru",
            "jsonl_url": "",
            "combined_markdown": mineru_md,
            "pages": _split_markdown_by_pages(mineru_md),
            "error": None,
            "failover": True
        }

    target_ranges = page_ranges if page_ranges is not None else pages

    def _call_mineru_failover(failover_timeout: Optional[int] = None) -> str:
        eff_t = timeout if failover_timeout is None else max(15, int(failover_timeout))
        if target_ranges is not None:
            return call_mineru_api(
                file_path, config=config, timeout=eff_t, cancel_event=cancel_event, page_ranges=target_ranges
            )
        return call_mineru_api(file_path, config=config, timeout=eff_t, cancel_event=cancel_event)

    def _can_mineru_for_target() -> bool:
        if target_ranges is not None:
            return is_mineru_available(config, file_path, page_ranges=target_ranges)
        return is_mineru_available(config, file_path)

    if not token:
        # 若未配置百度 Token 但 MinerU 可用（配置了 key 或符合 Agent 免费额度），直接平滑切换
        if allow_mineru_failover and _can_mineru_for_target():
            print(f"[{model}] 提示: 未配置百度 AIStudio Token，自动切换至 MinerU API 解析...")
            mineru_md = _call_mineru_failover()
            if mineru_md:
                return _make_failover_result(mineru_md)
        print(f"[{model}] 错误: 未配置 Token (PADDLEOCR_ACCESS_TOKEN 环境变量或 config.json)")
        return {"success": False, "model": model, "error": "no_token", "combined_markdown": "", "pages": []}

    engine_pref = (config.get("OCR_ENGINE") or os.environ.get("OCR_ENGINE") or "auto").lower()
    can_mineru_failover = bool(allow_mineru_failover) and _can_mineru_for_target() and engine_pref in ("auto", "mineru")

    aistudio_sem, aistudio_cap = _get_aistudio_semaphore(config)
    acquired = aistudio_sem.acquire(blocking=False)
    if not acquired:
        if can_mineru_failover:
            print(f"[{model}] 百度 AIStudio 并发槽位已满 (上限={aistudio_cap})，并行分流至 MinerU API 减轻云端压力...")
            mineru_md = _call_mineru_failover()
            if mineru_md:
                return _make_failover_result(mineru_md)
        while not acquired:
            if cancel_event is not None and cancel_event.is_set():
                return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}
            acquired = aistudio_sem.acquire(timeout=0.5)

    try:
        return _call_paddleocr_job_unlocked(
            file_path=file_path,
            model=model,
            config=config,
            timeout=timeout,
            cancel_event=cancel_event,
            token=token,
            target_ranges=target_ranges,
            can_mineru_failover=can_mineru_failover,
            _make_failover_result=_make_failover_result,
            _call_mineru_failover=_call_mineru_failover,
        )
    finally:
        if acquired:
            aistudio_sem.release()


def _call_paddleocr_job_unlocked(
    file_path: str,
    model: str,
    config: dict,
    timeout: int,
    cancel_event,
    token: str,
    target_ranges,
    can_mineru_failover: bool,
    _make_failover_result,
    _call_mineru_failover,
) -> Dict[str, Any]:

    headers = {
        "Authorization": f"bearer {token}",
    }

    is_url = isinstance(file_path, str) and file_path.startswith(("http://", "https://"))
    file_display = file_path if is_url else os.path.basename(file_path)
    print(f"[{model}] 正在通过在线 API 提交: {file_display}...")

    if not is_url and not os.path.exists(file_path):
        print(f"[{model}] 文件不存在: {file_path}")
        return {"success": False, "model": model, "error": "file_not_found", "combined_markdown": "", "pages": []}

    # 提交作业（紧凑队列退避：最多等待 11s 即快速收口，避免在 AIStudio 队列满上干耗 110s；支持无故障转移熔断）
    retry_waits = [3, 8]
    submit_t0 = time.monotonic()
    job_id = None
    for attempt, wait_time in enumerate(retry_waits):
        if cancel_event is not None and cancel_event.is_set():
            return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}
        if attempt > 0 and (time.monotonic() - submit_t0) >= max(5.0, float(timeout) * 0.5):
            break
        try:
            opt_payload = get_optional_payload(config)
            if is_url:
                h = dict(headers)
                h["Content-Type"] = "application/json"
                payload = {
                    "fileUrl": file_path,
                    "model": model,
                    "optionalPayload": opt_payload
                }
                job_response = requests.post(JOB_URL, json=payload, headers=h, timeout=120)
            else:
                data = {
                    "model": model,
                    "optionalPayload": json.dumps(opt_payload)
                }
                with open(file_path, "rb") as f:
                    files = {"file": f}
                    job_response = requests.post(JOB_URL, headers=headers, data=data, files=files, timeout=120)
        except Exception as e:
            print(f"[{model}] 提交作业失败: {e}")
            is_net_err = isinstance(e, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)) or "timeout" in str(e).lower() or "connection" in str(e).lower()
            if is_net_err and can_mineru_failover:
                print(f"[{model}] 百度 AIStudio 提交网络异常/超时，触发多云熔断，自动切换至 MinerU API...")
                mineru_md = _call_mineru_failover()
                if mineru_md:
                    return _make_failover_result(mineru_md)
            return {"success": False, "model": model, "error": str(e), "combined_markdown": "", "pages": []}

        if job_response.status_code == 200:
            resp_data = job_response.json().get("data", {})
            job_id = resp_data.get("jobId")
            break
        elif job_response.status_code == 400 and "队列已满" in job_response.text:
            if can_mineru_failover:
                print(f"[{model}] 遇到百度 AIStudio 队列已满 (status=400 队列已满)，立即触发多云双活熔断，无缝切换至 MinerU API...")
                mineru_md = _call_mineru_failover()
                if mineru_md:
                    return _make_failover_result(mineru_md)
            print(f"[{model}] 队列已满, 等待 {wait_time}s 后重试 ({attempt+1}/{len(retry_waits)})...")
            if _sleep_cancel_aware(wait_time, cancel_event):
                return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}
            continue
        else:
            print(f"[{model}] 提交作业失败, status={job_response.status_code}: {job_response.text[:200]}")
            if job_response.status_code in (500, 502, 503, 504) and can_mineru_failover:
                print(f"[{model}] 百度 AIStudio 服务端异常 (status={job_response.status_code})，触发多云熔断，自动切换至 MinerU API...")
                mineru_md = _call_mineru_failover()
                if mineru_md:
                    return _make_failover_result(mineru_md)
            return {"success": False, "model": model, "error": f"status_{job_response.status_code}", "combined_markdown": "", "pages": []}
    else:
        print(f"[{model}] 提交作业重试 {len(retry_waits)} 次后仍失败")
        if can_mineru_failover:
            print(f"[{model}] 百度 AIStudio 多次重试未成功，无缝切换至 MinerU API...")
            mineru_md = _call_mineru_failover()
            if mineru_md:
                return _make_failover_result(mineru_md)
        return {"success": False, "model": model, "error": "max_retries_exceeded", "combined_markdown": "", "pages": []}

    if not job_id:
        return {"success": False, "model": model, "error": "no_job_id", "combined_markdown": "", "pages": []}
    print(f"[{model}] 作业已提交, jobId={job_id}, 开始轮询结果...")

    # 轮询结果
    start_time = time.time()
    while True:
        if cancel_event is not None and cancel_event.is_set():
            print(f"[{model}] 收到取消信号，中止轮询")
            return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}

        if time.time() - start_time > timeout:
            print(f"[{model}] 轮询超时 ({timeout}s)，跳过")
            if can_mineru_failover and not (cancel_event is not None and cancel_event.is_set()):
                fo_timeout = min(45, max(15, int(timeout // 2)))
                print(f"[{model}] 百度 AIStudio 轮询超时，无缝切换至 MinerU API (限时 {fo_timeout}s)...")
                mineru_md = _call_mineru_failover(failover_timeout=fo_timeout)
                if mineru_md:
                    return _make_failover_result(mineru_md)
            return {"success": False, "model": model, "error": "timeout", "combined_markdown": "", "pages": []}

        try:
            result_response = requests.get(f"{JOB_URL}/{job_id}", headers=headers, timeout=30)
        except Exception as e:
            print(f"[{model}] 轮询请求异常: {e}")
            if _sleep_cancel_aware(5, cancel_event):
                return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}
            continue

        if result_response.status_code != 200:
            print(f"[{model}] 轮询失败, status={result_response.status_code}")
            if _sleep_cancel_aware(5, cancel_event):
                return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}
            continue

        resp_json = result_response.json()
        data = resp_json.get("data", {})
        state = data.get("state")

        if state == "pending":
            if _sleep_cancel_aware(3, cancel_event):
                return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}
        elif state == "running":
            try:
                total_pages = data.get("extractProgress", {}).get("totalPages", 0)
                extracted_pages = data.get("extractProgress", {}).get("extractedPages", 0)
                print(f"[{model}] 运行中: {extracted_pages}/{total_pages} 页")
            except Exception:
                pass
            if _sleep_cancel_aware(5, cancel_event):
                return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}
        elif state == "done":
            jsonl_url = data.get("resultUrl", {}).get("jsonUrl", "")
            print(f"[{model}] 作业完成, 获取结果: {jsonl_url[:60]}...")
            return _download_and_parse_jsonl(jsonl_url, model)
        elif state == "failed":
            error_msg = data.get("errorMsg", "unknown")
            print(f"[{model}] 作业失败: {error_msg}")
            if can_mineru_failover:
                print(f"[{model}] 百度 AIStudio 任务失败 ({error_msg})，无缝切换至 MinerU API...")
                mineru_md = _call_mineru_failover()
                if mineru_md:
                    return _make_failover_result(mineru_md)
            return {"success": False, "model": model, "error": error_msg, "combined_markdown": "", "pages": []}
        else:
            if _sleep_cancel_aware(5, cancel_event):
                return {"success": False, "model": model, "error": "cancelled", "combined_markdown": "", "pages": []}


def _download_and_parse_jsonl(jsonl_url: str, model: str = "") -> Dict[str, Any]:
    """
    下载 JSONL 结果并解析每页 Markdown、切图字典 (res['markdown']['images']) 与整体布局。
    """
    try:
        resp = requests.get(jsonl_url, timeout=120)
        resp.raise_for_status()
    except Exception as e:
        print(f"[{model}] 下载结果失败: {e}")
        return {"success": False, "model": model, "error": str(e), "combined_markdown": "", "pages": []}

    lines = resp.text.strip().split('\n')
    all_markdown = []
    pages_data = []

    for line_idx, line in enumerate(lines):
        line = line.strip()
        if not line:
            continue
        try:
            result = json.loads(line).get("result", {})
            layout_results = result.get("layoutParsingResults", [])
            for res_idx, res in enumerate(layout_results):
                md_text = res.get("markdown", {}).get("text", "")
                images_dict = res.get("markdown", {}).get("images", {})
                output_images = res.get("outputImages", {})
                if md_text:
                    all_markdown.append(md_text)

                # 优先提取真实物理页码，避免多 layout 块导致按循环自增错位
                p_val = (
                    res.get("page_index") or res.get("page_idx") or res.get("page_num") or
                    result.get("page_index") or result.get("page_num") or result.get("page_idx")
                )
                if p_val is not None:
                    try:
                        resolved_page_idx = int(p_val)
                    except (ValueError, TypeError):
                        resolved_page_idx = line_idx
                else:
                    resolved_page_idx = line_idx

                pages_data.append({
                    "page_idx": resolved_page_idx,
                    "markdown": md_text,
                    "images": images_dict,
                    "output_images": output_images,
                    "res": res,
                })
        except Exception as e:
            print(f"[{model}] 解析 JSONL 行失败: {e}")
            continue

    combined = "\n\n".join(all_markdown)
    print(f"[{model}] 合并 {len(all_markdown)} 页 Markdown, 总长度 {len(combined)} 字符")
    return {
        "success": True,
        "model": model,
        "jsonl_url": jsonl_url,
        "combined_markdown": combined,
        "pages": pages_data,
        "error": None
    }


# ===========================================================================
# PP-StructureV3 专用接口与切图定位
# ===========================================================================

def call_pp_structure_v3_api(
    file_path: str,
    config: Optional[dict] = None,
    timeout: int = 600,
    cancel_event=None,
    allow_mineru_failover: bool = True,
) -> Dict[str, Any]:
    """
    调用 PP-StructureV3 在线 API 进行版面分析与表格定位。
    """
    if config is None:
        config = load_config()
    model = config.get("PP_STRUCTURE_MODEL", "PP-StructureV3")
    return call_paddleocr_job(
        file_path,
        model=model,
        config=config,
        timeout=timeout,
        cancel_event=cancel_event,
        allow_mineru_failover=allow_mineru_failover,
    )


def extract_pp_structure_table_crops(
    pdf_path: str,
    config: Optional[dict] = None,
    cancel_event=None,
    pages: Optional[List[int]] = None,
    timeout: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    通过 PP-StructureV3 提取 PDF 中所有表格的图像切图 Crop 和页面上下文。
    当指定 `pages` 子集时，优先裁剪出仅含目标页面的轻量子集 PDF 提交云端，避免整本上传引发轮询超时。
    返回结构与原 extract_table_crops_from_pdf 兼容：
    [
        {
            "page_index": int,
            "table_index": int,
            "crop_bbox": None,
            "score": 0.95,
            "has_caption": bool,
            "has_footnote": bool,
            "image": PIL.Image or None,
            "image_url": str,
            "markdown": str,
            "page_text": str,
        },
        ...
    ]
    """
    if cancel_event is not None and cancel_event.is_set():
        return []
    if config is None:
        config = load_config()

    target_file, temp_subset, subset_pages, empty_sel = _build_pdf_subset(
        pdf_path,
        pages,
        prefix="ppstruct_crops_",
    )
    if empty_sel:
        return []

    if timeout is None:
        raw_t = (config or {}).get("PP_STRUCTURE_CROP_TIMEOUT") or os.getenv("PP_STRUCTURE_CROP_TIMEOUT")
        try:
            eff_timeout = max(30, int(raw_t)) if raw_t else (120 if subset_pages else 180)
        except Exception:
            eff_timeout = 120 if subset_pages else 180
    else:
        eff_timeout = max(15, int(timeout))

    if temp_subset and subset_pages:
        print(f"[PP-StructureV3] 子集裁剪优化: 仅提交 {len(subset_pages)} 个待补扫页 {[p+1 for p in subset_pages]} (替代整本上传)")

    try:
        # 切图定位仅依赖 PP-StructureV3 的版面图像切图，禁止在队列满/超时时盲目故障转移至仅产 Markdown 的 MinerU
        try:
            res = call_pp_structure_v3_api(
                target_file,
                config=config,
                timeout=eff_timeout,
                cancel_event=cancel_event,
                allow_mineru_failover=False,
            )
        except TypeError:
            res = call_pp_structure_v3_api(target_file, config=config, timeout=eff_timeout, cancel_event=cancel_event)
    finally:
        if temp_subset and os.path.exists(temp_subset):
            try:
                os.remove(temp_subset)
            except Exception:
                pass

    if not res.get("success") or not res.get("pages"):
        return []

    crops = []
    table_re = re.compile(r'(?:<table|\|[^\n]+\|[^\n]+\||\|[\s:\-|]+\|)', re.IGNORECASE)
    caption_re = re.compile(r'(?:表|Table)\s*\d+', re.IGNORECASE)

    for p_info in res["pages"]:
        if cancel_event is not None and cancel_event.is_set():
            break

        sub_p_idx = p_info["page_idx"]
        if subset_pages is not None:
            if not isinstance(sub_p_idx, int) or sub_p_idx < 0 or sub_p_idx >= len(subset_pages):
                continue
            p_idx = subset_pages[sub_p_idx]
        else:
            p_idx = sub_p_idx
            if pages is not None and p_idx not in pages:
                continue
        md = p_info.get("markdown", "")
        images = p_info.get("images", {})  # dict { "table_1.png": "http..." }

        # 从 images 字典中找出表格切图
        tbl_img_urls = []
        for img_name, img_url in images.items():
            if "table" in img_name.lower() or "tab" in img_name.lower() or len(images) == 1:
                tbl_img_urls.append((img_name, img_url))

        # 若未从文件名匹配到 table，但该页 markdown 包含表格特征且有切图
        if not tbl_img_urls and (table_re.search(md) or caption_re.search(md)):
            for img_name, img_url in images.items():
                tbl_img_urls.append((img_name, img_url))

        # 下载切图
        for t_idx, (img_name, img_url) in enumerate(tbl_img_urls):
            if cancel_event is not None and cancel_event.is_set():
                break
            pil_img = None
            if Image is not None:
                try:
                    img_resp = requests.get(img_url, timeout=30)
                    if img_resp.status_code == 200:
                        pil_img = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
                except Exception as e:
                    print(f"[PP-StructureV3] 下载切图 {img_name} 失败: {e}")

            has_cap = bool(caption_re.search(md))
            crops.append({
                "page_index": p_idx,
                "table_index": t_idx,
                "crop_bbox": None,
                "score": 0.95,
                "has_caption": has_cap,
                "has_footnote": False,
                "image": pil_img,
                "image_url": img_url,
                "markdown": md,
                "page_text": md,
            })

    print(f"[PP-StructureV3] 成功从 PDF 中定位并提取出 {len(crops)} 个表格切图区域。")
    return crops


# ===========================================================================
# PaddleOCR-VL-1.6 专用接口与双阶段融合管线
# ===========================================================================

def call_paddleocr_vl_online_api(
    file_path: str,
    config: Optional[dict] = None,
    timeout: int = 600,
    cancel_event=None,
    pages: Optional[Union[str, List[int]]] = None,
    page_ranges: Optional[Union[str, List[int]]] = None,
    allow_mineru_failover: bool = True,
) -> str:
    """
    通过 AIStudio 在线 API 调用 PaddleOCR-VL-1.6。
    支持多云双活与容灾回退：
    - 若配置 OCR_ENGINE="mineru"，直接调用 MinerU API；
    - 若配置 OCR_ENGINE="auto"，优先调用 PaddleOCR-VL，在队列已满或超时时无缝自动切换至 MinerU API（当 allow_mineru_failover=True）。
    支持传整个 PDF 文件或单页图片文件 / 图像 URL。
    返回合并后的 Markdown 字符串。
    """
    if pages is None and page_ranges is not None:
        pages = page_ranges
    if page_ranges is None and pages is not None:
        page_ranges = pages
    if config is None:
        config = load_config()

    engine = (config.get("OCR_ENGINE") or os.environ.get("OCR_ENGINE") or "auto").lower()
    if engine == "mineru":
        return call_mineru_api(file_path, config=config, timeout=timeout, cancel_event=cancel_event, page_ranges=page_ranges, pages=pages)
    if engine == "docling":
        return call_docling_table_extractor(file_path, config=config, cancel_event=cancel_event, pages=pages)

    model = config.get("PADDLEOCR_MCP_MODEL", "PaddleOCR-VL-1.6")
    job_kwargs: Dict[str, Any] = {"allow_mineru_failover": allow_mineru_failover}
    if pages is not None or page_ranges is not None:
        job_kwargs["pages"] = pages
        job_kwargs["page_ranges"] = page_ranges
    res = call_paddleocr_job(file_path, model=model, config=config, timeout=timeout, cancel_event=cancel_event, **job_kwargs)
    md = res.get("combined_markdown", "")
    if allow_mineru_failover and not md and is_mineru_available(config, file_path) and not res.get("failover") and engine in ("auto", "mineru"):
        print("[Dual-Cloud Failover] AIStudio 未返回有效解析结果，尝试 MinerU API 进行视觉兜底...")
        md = call_mineru_api(file_path, config=config, timeout=timeout, cancel_event=cancel_event, page_ranges=page_ranges, pages=pages)
    return md


def run_ppstructure_vlm_pipeline(
    pdf_path: str,
    pages: Optional[List[int]] = None,
    cancel_event=None,
    config: Optional[dict] = None,
    timeout: Optional[int] = None,
    allow_mineru_failover: bool = True,
) -> str:
    """
    PP-StructureV3 + PaddleOCR-VL-1.6 两阶段融合提取管线：
    1. 第一阶段（定位）：由 PP-StructureV3 快速分析版面，识别表格所在页面、提取表格区域切图（Crop）；
    2. 第二阶段（精细解析）：将表格切图（或目标页）受控并发送入 PaddleOCR-VL-1.6 进行多模态精细解析；
    3. 产出合并后的结构化 Markdown（全程受预算与取消信号约束）。
    """
    if config is None:
        config = load_config()

    if cancel_event is not None and cancel_event.is_set():
        return ""

    t0 = time.time()
    try:
        raw_budget = timeout if timeout is not None else float(
            (config or {}).get("PP_VLM_BUDGET_SEC") or os.getenv("PP_VLM_BUDGET_SEC") or 120
        )
        total_budget = max(0.1, float(raw_budget)) if timeout is not None else max(20.0, float(raw_budget))
    except Exception:
        total_budget = 120.0

    def _rem_sec() -> float:
        return max(0.0, total_budget - (time.time() - t0))

    engine = (config.get("OCR_ENGINE") or os.environ.get("OCR_ENGINE") or "auto").lower()
    if engine == "mineru":
        print("[PP-StructureV3 -> VLM] 检测到 OCR_ENGINE='mineru'，直接调用 MinerU API 解析...")
        return call_mineru_api(
            pdf_path, config=config, timeout=int(max(30, min(600, total_budget))),
            cancel_event=cancel_event, page_ranges=pages,
        )

    # 1. 前置定位：PP-StructureV3 版面分析与表格切图定位
    print(f"[PP-StructureV3 -> VLM] 阶段 1: 正在使用 PP-StructureV3 进行版面分析与表格定位...")
    target_file, temp_subset, subset_pages, empty_sel = _build_pdf_subset(
        pdf_path,
        pages,
        prefix="ppstruct_subset_",
    )
    if empty_sel:
        return ""

    stage1_timeout = int(max(20, min(120, _rem_sec())))
    try:
        try:
            pp_res = call_pp_structure_v3_api(
                target_file, config=config, timeout=stage1_timeout,
                cancel_event=cancel_event, allow_mineru_failover=allow_mineru_failover,
            )
        except TypeError:
            pp_res = call_pp_structure_v3_api(target_file, config=config, timeout=stage1_timeout, cancel_event=cancel_event)
    finally:
        if temp_subset and os.path.exists(temp_subset):
            try:
                os.remove(temp_subset)
            except Exception:
                pass

    pp_md = pp_res.get("combined_markdown", "")
    if subset_pages and pp_md:
        pp_md = _remap_subset_page_markers(pp_md, subset_pages)
    pages_data = pp_res.get("pages", [])

    # 若阶段 1 发生 MinerU 双活故障转移且已获得解析结果，直接产出结果，避免重复冗余请求
    if pp_res.get("failover") and pp_md:
        print("[PP-StructureV3 -> VLM] 阶段 1 已通过 MinerU 双活容灾成功解析，直接产出结果")
        return pp_md

    # 收集包含表格的页面与切图 URL
    table_pages = set()
    table_crop_images = []
    pp_page_mds: Dict[int, str] = {}
    for p_info in pages_data:
        sub_p_idx = p_info["page_idx"]
        orig_p_idx = subset_pages[sub_p_idx] if (subset_pages and 0 <= sub_p_idx < len(subset_pages)) else sub_p_idx
        md = p_info.get("markdown", "")
        images = p_info.get("images", {})
        has_table = bool(re.search(r'(?:<table|\|[^\n]+\|[^\n]+\||\|[\s:\-|]+\||(?:表|Table)\s*\d+)', md, re.IGNORECASE))
        if has_table and md:
            pp_page_mds[orig_p_idx] = md
        if has_table or images:
            table_pages.add(orig_p_idx)
            explicit_table_crops = [
                (img_name, img_url)
                for img_name, img_url in images.items()
                if "table" in img_name.lower() or "tab" in img_name.lower()
            ]
            if explicit_table_crops:
                for img_name, img_url in explicit_table_crops:
                    table_crop_images.append((orig_p_idx, img_name, img_url))
            elif images:
                # 当仅有一个切图或有多张切图但命名泛化 (如 img_0.png) 时，排除明显非表格图示，避免遗漏多切图页
                for img_name, img_url in images.items():
                    if len(images) == 1 or not re.search(
                        r'(?:^|[_-])(?:fig|figure|chart|formula|equation|logo|icon|seal|stamp)(?:[_.\-]|$)',
                        img_name,
                        re.IGNORECASE,
                    ):
                        table_crop_images.append((orig_p_idx, img_name, img_url))

    if pages:
        for p in pages:
            table_pages.add(p)

    sorted_pages = sorted(list(table_pages))
    print(f"[PP-StructureV3 -> VLM] 定位到 {len(sorted_pages)} 个候选表格页面: {[p+1 for p in sorted_pages]}, {len(table_crop_images)} 个表格切图")

    if cancel_event is not None and cancel_event.is_set():
        return pp_md

    # 2. 后置解析：优先将切图受控并发送给 PaddleOCR-VL-1.6 进行针对性 VLM 解析，未覆盖页补全扫描
    vlm_mds = []
    crop_covered_pages = set()
    if table_crop_images and _rem_sec() >= 10.0:
        max_crops = int(os.getenv("PADDLEOCR_MAX_CROPS", "12") or 12)
        if len(table_crop_images) > max_crops:
            table_crop_images = table_crop_images[:max_crops]
        try:
            crop_workers = max(1, min(3, int(os.getenv("PADDLEOCR_CROP_CONCURRENCY", "3")), len(table_crop_images)))
        except Exception:
            crop_workers = min(3, len(table_crop_images))
        print(f"[PP-StructureV3 -> VLM] 阶段 2: 正在将 {len(table_crop_images)} 个表格切图提交 PaddleOCR-VL-1.6 精细解析 (并发={crop_workers})...")

        def _eval_crop(item_tuple):
            orig_p_idx, img_name, img_url = item_tuple
            if (cancel_event is not None and cancel_event.is_set()) or _rem_sec() < 5.0:
                return orig_p_idx, ""
            try:
                c_timeout = int(max(15, min(60, _rem_sec())))
                try:
                    crop_job = call_paddleocr_job(
                        img_url, model="PaddleOCR-VL-1.6", config=config,
                        timeout=c_timeout, cancel_event=cancel_event,
                        allow_mineru_failover=allow_mineru_failover,
                    )
                except TypeError:
                    crop_job = call_paddleocr_job(
                        img_url, model="PaddleOCR-VL-1.6", config=config,
                        timeout=c_timeout, cancel_event=cancel_event,
                    )
                c_md = crop_job.get("combined_markdown", "")
                if c_md and not re.search(r'<!--\s*Page\s*\d+\s*-->', c_md, re.IGNORECASE):
                    c_md = f"<!-- Page {orig_p_idx + 1} -->\n{c_md}"
                return orig_p_idx, c_md
            except Exception as e:
                print(f"[PP-StructureV3 -> VLM] 切图 {img_name} VLM 解析异常: {e}")
                return orig_p_idx, ""

        ordered_outputs = []
        if crop_workers <= 1 or len(table_crop_images) == 1:
            for item_t in table_crop_images:
                if (cancel_event is not None and cancel_event.is_set()) or _rem_sec() < 5.0:
                    break
                ordered_outputs.append(_eval_crop(item_t))
        else:
            from concurrent.futures import ThreadPoolExecutor
            vlm_timed_out = False
            pool = ThreadPoolExecutor(max_workers=crop_workers)
            try:
                first_fut = pool.submit(_eval_crop, table_crop_images[0])
                fast_done = False
                try:
                    ordered_outputs.append(first_fut.result(timeout=0.05))
                    fast_done = True
                except Exception:
                    fast_done = False
                if fast_done:
                    for item_t in table_crop_images[1:]:
                        if (cancel_event is not None and cancel_event.is_set()) or _rem_sec() < 5.0:
                            break
                        ordered_outputs.append(_eval_crop(item_t))
                else:
                    futs = [first_fut] + [pool.submit(_eval_crop, item_t) for item_t in table_crop_images[1:]]
                    for fut in futs:
                        wait_s = max(0.2, _rem_sec() + 1.0)
                        try:
                            ordered_outputs.append(fut.result(timeout=wait_s))
                        except Exception:
                            vlm_timed_out = True
            finally:
                try:
                    pool.shutdown(wait=not vlm_timed_out, cancel_futures=vlm_timed_out)
                except TypeError:
                    pool.shutdown(wait=not vlm_timed_out)

        for orig_p_idx, c_md in ordered_outputs:
            if c_md:
                vlm_mds.append(c_md)
                crop_covered_pages.add(orig_p_idx)

    remaining_pages = [p for p in sorted_pages if p not in crop_covered_pages]
    if remaining_pages and not (cancel_event is not None and cancel_event.is_set()) and _rem_sec() >= 15.0:
        print(f"[PP-StructureV3 -> VLM] 阶段 2: 针对剩余 {len(remaining_pages)} 个目标页面提交 PaddleOCR-VL-1.6 识别...")
        try:
            rem_md = run_paddleocr_vl(
                pdf_path, pages=remaining_pages, config=config,
                cancel_event=cancel_event, timeout=_rem_sec(),
                allow_mineru_failover=allow_mineru_failover,
            )
        except TypeError:
            rem_md = run_paddleocr_vl(pdf_path, pages=remaining_pages, config=config, cancel_event=cancel_event)
        if rem_md:
            vlm_mds.append(rem_md)
        else:
            for orig_p_idx in remaining_pages:
                if orig_p_idx in pp_page_mds:
                    p_md_seg = pp_page_mds[orig_p_idx]
                    if not re.search(r'<!--\s*Page\s*\d+\s*-->', p_md_seg, re.IGNORECASE):
                        p_md_seg = f"<!-- Page {orig_p_idx + 1} -->\n{p_md_seg}"
                    vlm_mds.append(p_md_seg)
    elif remaining_pages:
        for orig_p_idx in remaining_pages:
            if orig_p_idx in pp_page_mds:
                p_md_seg = pp_page_mds[orig_p_idx]
                if not re.search(r'<!--\s*Page\s*\d+\s*-->', p_md_seg, re.IGNORECASE):
                    p_md_seg = f"<!-- Page {orig_p_idx + 1} -->\n{p_md_seg}"
                vlm_mds.append(p_md_seg)

    if vlm_mds:
        combined_vlm_md = "\n\n".join(vlm_mds)
        print(f"[PP-StructureV3 -> VLM] PaddleOCR-VL-1.6 成功完成精细解析！")
        return combined_vlm_md

    # 兜底返回 PP-StructureV3 自身的 Markdown
    return pp_md or ""


# ===========================================================================
# 兼容与辅助接口
# ===========================================================================

call_paddleocr_vl_online = call_paddleocr_vl_online_api

def call_paddleocr_vl_via_uvx(file_path: str, config: dict, cancel_event=None) -> str:
    """[已废弃兼容接口] 统一转向 call_paddleocr_vl_online_api。"""
    timeout = 1200 if str(file_path).lower().endswith('.pdf') else 120
    return call_paddleocr_vl_online_api(file_path, config=config, timeout=timeout, cancel_event=cancel_event)


def crops_to_temp_images(crop_items: list) -> list:
    """将裁剪出的表格图片存为临时 PNG 文件路径列表。"""
    image_paths = []
    for i, item in enumerate(crop_items):
        img = item.get("image")
        if img is None:
            continue
        fd, temp_img_path = tempfile.mkstemp(prefix=f"table_crop_{i}_", suffix=".png")
        os.close(fd)
        img.save(temp_img_path, format="PNG")
        image_paths.append(temp_img_path)
    return image_paths


def run_paddleocr_vl(
    pdf_path: str,
    pages=None,
    cancel_event=None,
    enable_doclayout: bool = True,
    config: Optional[dict] = None,
    timeout: Optional[float] = None,
    allow_mineru_failover: bool = True,
) -> str:
    """
    PaddleOCR-VL 识别入口。
    - 若指定 pages，优先按连续页码打包轻量子 PDF 提交在线 API；完成全部目标块后不再盲目整本上传。
    - 全程受 timeout / PADDLEOCR_VL_BUDGET_SEC 与 cancel_event 约束。
    """
    if config is None:
        config = load_config()
    engine = (config.get("OCR_ENGINE") or os.environ.get("OCR_ENGINE") or "auto").lower()
    if engine == "docling":
        return call_docling_table_extractor(pdf_path, pages=pages, config=config, cancel_event=cancel_event)
    if engine == "mineru":
        m_t = int(max(30, min(600, float(timeout)))) if timeout is not None else 600
        return call_mineru_api(pdf_path, page_ranges=pages, pages=pages, config=config, timeout=m_t, cancel_event=cancel_event)

    if cancel_event is not None and cancel_event.is_set():
        return ""

    _vl_t0 = time.time()
    try:
        if timeout is not None:
            _vl_budget_s = max(15.0, float(timeout))
        else:
            _vl_budget_s = max(20.0, float(os.getenv("PADDLEOCR_VL_BUDGET_SEC", "180")))
    except Exception:
        _vl_budget_s = 180.0

    def _rem_vl() -> float:
        return max(0.0, _vl_budget_s - (time.time() - _vl_t0))

    # 0. 若显式指定了页面列表，按连续页码切片为多页子 PDF 提交（完整保留跨页上下文）
    explicit_pages_done = False
    joined_blocks = ""
    if pages is not None:
        try:
            doc_full = fitz.open(pdf_path)
            target_pages = sorted(list(set(p for p in pages if 0 <= p < len(doc_full))))
            if target_pages:
                # 将连续页码合并为篇章块（例如 [28, 29] 合并为连续 2 页 PDF 提交，避免跨页断裂）
                page_blocks = []
                curr_block = []
                for p in target_pages:
                    if not curr_block or p == curr_block[-1] + 1:
                        curr_block.append(p)
                    else:
                        page_blocks.append(curr_block)
                        curr_block = [p]
                if curr_block:
                    page_blocks.append(curr_block)

                print(f"[OCR] 将 {len(target_pages)} 个目标页组织为 {len(page_blocks)} 个连续 PDF 块提交 PaddleOCR-VL: {[ [p+1 for p in b] for b in page_blocks ]}")
                block_mds = []
                blocks_attempted = 0
                for block in page_blocks:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if _rem_vl() < 8.0:
                        print(f"[OCR] PaddleOCR-VL 分块总耗时已达 {int(_vl_budget_s)}s 预算上限，提前结束剩余分块提交")
                        break
                    blocks_attempted += 1
                    # 生成连续子 PDF
                    doc_sub = fitz.open()
                    for p in block:
                        doc_sub.insert_pdf(doc_full, from_page=p, to_page=p)
                    fd, temp_sub_pdf = tempfile.mkstemp(prefix=f"paddle_block_p{block[0]+1}_p{block[-1]+1}_", suffix=".pdf")
                    os.close(fd)
                    doc_sub.save(temp_sub_pdf)
                    doc_sub.close()
                    try:
                        blk_timeout = int(max(15, min(120, _rem_vl())))
                        try:
                            b_md = call_paddleocr_vl_online_api(
                                temp_sub_pdf, config=config, timeout=blk_timeout,
                                cancel_event=cancel_event, allow_mineru_failover=allow_mineru_failover,
                            )
                        except TypeError:
                            b_md = call_paddleocr_vl_online_api(temp_sub_pdf, config=config, timeout=blk_timeout, cancel_event=cancel_event)
                        if b_md:
                            block_mds.append(_remap_subset_page_markers(b_md, block))
                    finally:
                        if os.path.exists(temp_sub_pdf):
                            try:
                                os.remove(temp_sub_pdf)
                            except Exception:
                                pass
                doc_full.close()
                if block_mds:
                    joined_blocks = "\n\n".join(block_mds)
                    # 显式指定目标页且云端已返回这些页的识别文本时，严禁再把整本 PDF 或同页 PNG 重复上传云端
                    if _has_structured_tables_in_md(joined_blocks) or blocks_attempted >= len(page_blocks) or _rem_vl() < 10.0:
                        return joined_blocks
                explicit_pages_done = True
                if (cancel_event is not None and cancel_event.is_set()) or _rem_vl() < 10.0:
                    return joined_blocks
            else:
                doc_full.close()
                return ""
        except Exception as e:
            print(f"[OCR Notice] 连续块 PaddleOCR-VL 识别异常: {e}")

    # 1. 仅在未指定 pages（整本模式）且预算充足时，将整个 PDF 提交在线 API
    full_md = ""
    if not explicit_pages_done and not (cancel_event is not None and cancel_event.is_set()) and _rem_vl() >= 10.0:
        print(f"[OCR] 正在将整个 PDF 提交 PaddleOCR-VL-1.6 在线 API 识别: {pdf_path}")
        full_timeout = int(max(20, min(180, _rem_vl())))
        try:
            full_md = call_paddleocr_vl_online_api(
                pdf_path, config=config, timeout=full_timeout,
                cancel_event=cancel_event, pages=pages,
                allow_mineru_failover=allow_mineru_failover,
            )
        except TypeError:
            full_md = call_paddleocr_vl_online_api(pdf_path, config=config, timeout=full_timeout, cancel_event=cancel_event, pages=pages)

        if full_md and parse_structured_vlm_content is not None:
            try:
                dfs = parse_structured_vlm_content(full_md)
                if dfs and len(dfs) > 0:
                    print(f"[OCR] PaddleOCR-VL 在线 API 成功识别并抽取出 {len(dfs)} 个结构化表格！")
                    return full_md
            except Exception:
                pass
        if full_md and _has_structured_tables_in_md(full_md):
            return full_md

    # 补充保障：仅当预算充足且前序调用未覆盖时，对少量候选页逐页渲染图像识别
    page_mds = []
    if not (cancel_event is not None and cancel_event.is_set()) and _rem_vl() >= 15.0:
        try:
            doc = fitz.open(pdf_path)
            iter_pages = (
                sorted(set(p for p in pages if 0 <= p < len(doc)))
                if pages is not None
                else list(range(len(doc)))
            )
            if len(iter_pages) > 8:
                iter_pages = iter_pages[:8]
            if len(doc) >= 1 and iter_pages:
                print(f"[OCR] 正在尝试对 PDF 候选页面逐页进行 PaddleOCR-VL 图像识别...")
                for page_idx in iter_pages:
                    if (cancel_event is not None and cancel_event.is_set()) or _rem_vl() < 10.0:
                        break
                    page = doc[page_idx]
                    page_text = page.get_text("text")
                    if pages is None and page_may_contain_tables and not page_may_contain_tables(page_text):
                        continue

                    mat = fitz.Matrix(200 / 72.0, 200 / 72.0)
                    pix = page.get_pixmap(matrix=mat, alpha=False)
                    fd, temp_page_img = tempfile.mkstemp(prefix=f"paddle_page_{page_idx}_", suffix=".png")
                    os.close(fd)
                    try:
                        pix.save(temp_page_img)
                        print(f"[OCR] 正在对 PDF 第 {page_idx+1} 页执行 PaddleOCR-VL 识别...")
                        p_timeout = int(max(15, min(60, _rem_vl())))
                        try:
                            p_md = call_paddleocr_vl_online_api(
                                temp_page_img, config=config, timeout=p_timeout,
                                cancel_event=cancel_event, allow_mineru_failover=allow_mineru_failover,
                            )
                        except TypeError:
                            p_md = call_paddleocr_vl_online_api(temp_page_img, config=config, timeout=p_timeout, cancel_event=cancel_event)
                        if p_md:
                            if not re.search(r'<!--\s*Page\s*\d+\s*-->', p_md, re.IGNORECASE):
                                p_md = f"<!-- Page {page_idx + 1} -->\n{p_md}"
                            page_mds.append(p_md)
                    finally:
                        if os.path.exists(temp_page_img):
                            try:
                                os.remove(temp_page_img)
                            except Exception:
                                pass

            doc.close()
            if page_mds:
                joined_pages = "\n\n".join(page_mds)
                if _has_structured_tables_in_md(joined_pages):
                    return joined_pages
        except Exception as e:
            print(f"[OCR Notice] 逐页 PaddleOCR-VL 识别提示: {e}")

    # 离线备用降级：当 PaddleOCR 在线服务无结果或仅返回纯文本无表格且配置了 Docling 备用、且剩余预算充足/页数可控时启动
    best_md_so_far = full_md or joined_blocks or ("\n\n".join(page_mds) if page_mds else "")
    _docling_page_ok = (pages is not None and len(pages) <= 6)
    if (
        not _has_structured_tables_in_md(best_md_so_far)
        and (config is None or config.get("DOCLING_OFFLINE_FALLBACK", True))
        and not (cancel_event is not None and cancel_event.is_set())
        and _rem_vl() >= 20.0
        and _docling_page_ok
    ):
        try:
            print("[OCR Fallback] PaddleOCR 未返回表格，尝试启动 IBM Docling (TableFormer) 离线备用提取...")
            docling_md = call_docling_table_extractor(pdf_path, pages=pages, config=config, cancel_event=cancel_event)
            if docling_md:
                print("[OCR Fallback] ✓ Docling (TableFormer) 离线备用提取成功完成！")
                return docling_md
        except Exception as e_d:
            print(f"[OCR Fallback Notice] Docling 备用提取异常: {e_d}")

    return best_md_so_far or ""


# ===========================================================================
# 4. IBM Docling (TableFormer) 离线表格提取备用引擎
# ===========================================================================

_DOCLING_CHECKED = False
_DOCLING_AVAILABLE = False


def is_docling_available() -> bool:
    """检查当前环境中是否安装并可用 IBM Docling。"""
    global _DOCLING_CHECKED, _DOCLING_AVAILABLE
    if not _DOCLING_CHECKED:
        try:
            from docling.document_converter import DocumentConverter
            _DOCLING_AVAILABLE = True
        except ImportError:
            _DOCLING_AVAILABLE = False
        except Exception:
            _DOCLING_AVAILABLE = False
        _DOCLING_CHECKED = True
    return _DOCLING_AVAILABLE


_DOCLING_CONVERTER_CACHE: Dict[Tuple[bool, int], Any] = {}


def extract_via_docling(
    pdf_path: str,
    pages: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
    cancel_event=None,
) -> List[Dict[str, Any]]:
    """
    使用 IBM Docling (内置 TableFormer) 提取 PDF 表格（离线高精度备用方案）。

    专为以下场景设计：
    1. 保持 PP-StructureV3 + PaddleOCR-VL 为首选云端主引擎的前提下，
       将 Docling 作为无网络/无 Token/在线服务限流故障时的离线备用；
    2. 深度处理跨栏复杂学术表格、合并单元格及跨页续表。

    返回标准化表格列表:
    [
        {
            'df': pd.DataFrame,
            'page_idx': int (0-indexed),
            'table_idx': int,
            'bbox': [x0, y0, x1, y1] or None,
        },
        ...
    ]
    """
    if not os.path.exists(pdf_path):
        return []

    if cancel_event is not None and cancel_event.is_set():
        return []

    if not is_docling_available():
        logger.debug("[Docling] docling 未安装，跳过 Docling 离线表格提取")
        return []

    if config is None:
        config = load_config() if callable(load_config) else {}

    if not config.get("DOCLING_ENABLED", True):
        logger.debug("[Docling] DOCLING_ENABLED 为 False，跳过")
        return []

    results = []
    effective_pdf = pdf_path
    temp_slice = None

    try:
        from docling.document_converter import DocumentConverter, PdfFormatOption
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions

        # 若指定了特定候选页面且 fitz 可用，为提升速度生成原子子 PDF 仅解析目标页
        page_index_map = None
        if pages is not None and fitz is not None:
            try:
                doc = fitz.open(pdf_path)
                total_p = len(doc)
                valid_pages = [p for p in pages if 0 <= p < total_p]
                if valid_pages and len(valid_pages) < total_p:
                    fd, temp_slice = tempfile.mkstemp(prefix="docling_slice_", suffix=".pdf")
                    os.close(fd)
                    sub_doc = fitz.open()
                    page_index_map = {}
                    for sub_idx, orig_p in enumerate(valid_pages):
                        sub_doc.insert_pdf(doc, from_page=orig_p, to_page=orig_p)
                        page_index_map[sub_idx] = orig_p
                    sub_doc.save(temp_slice)
                    sub_doc.close()
                    effective_pdf = temp_slice
                doc.close()
            except Exception as e_slice:
                logger.debug(f"[Docling] 创建页面切片失败，将全文档解析: {e_slice}")
                effective_pdf = pdf_path

        # 根据页面文字层与图像智能决定是否启用 OCR (扫描件/无文本层/包含潜在图片表格时启用 OCR，纯矢量文字页则禁用 OCR 以加速)
        needs_ocr = False
        try:
            with fitz.open(effective_pdf) as check_doc:
                for p_check in check_doc:
                    text_len = len(p_check.get_text("text").strip())
                    if text_len <= 50:
                        needs_ocr = True
                        break
                    # 正文虽可搜索，但若页面内嵌入较大栅格图像 (图片表格/扫描插图)，亦须启用 OCR；跳过微小图标/期刊 Logo
                    images = p_check.get_images(full=True)
                    if images:
                        for img_info in images:
                            img_w, img_h = img_info[2], img_info[3]
                            if (img_w >= 160 and img_h >= 80) or (img_w * img_h >= 16000):
                                needs_ocr = True
                                break
                    if needs_ocr:
                        break
        except Exception:
            needs_ocr = True

        if config and ("do_ocr" in config or "DO_OCR" in config):
            needs_ocr = bool(config.get("do_ocr", config.get("DO_OCR", needs_ocr)))

        images_scale = float(config.get("DOCLING_IMAGES_SCALE", 2.0)) if config else 2.0
        cache_key = (bool(needs_ocr), round(images_scale, 2), id(DocumentConverter))
        converter = _DOCLING_CONVERTER_CACHE.get(cache_key)
        if converter is None:
            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_table_structure = True
            pipeline_options.do_ocr = needs_ocr
            if hasattr(pipeline_options, "images_scale"):
                pipeline_options.images_scale = images_scale
            try:
                from docling.datamodel.pipeline_options import AcceleratorOptions, AcceleratorDevice
                if hasattr(pipeline_options, "accelerator_options"):
                    pipeline_options.accelerator_options = AcceleratorOptions(
                        num_threads=int((config or {}).get("DOCLING_NUM_THREADS", 4)),
                        device=AcceleratorDevice.AUTO,
                    )
            except Exception:
                pass
            try:
                from docling.datamodel.pipeline_options import TableFormerMode
                if hasattr(pipeline_options, "table_structure_options") and pipeline_options.table_structure_options is not None:
                    pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE
                    if hasattr(pipeline_options.table_structure_options, "do_cell_matching"):
                        pipeline_options.table_structure_options.do_cell_matching = True
            except Exception:
                pass

            format_opts = {
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
            if hasattr(InputFormat, "IMAGE"):
                try:
                    from docling.document_converter import ImageFormatOption
                    format_opts[InputFormat.IMAGE] = ImageFormatOption(pipeline_options=pipeline_options)
                except Exception:
                    pass

            with _docling_hf_offline_if_cached():
                converter = DocumentConverter(format_options=format_opts)
            _DOCLING_CONVERTER_CACHE[cache_key] = converter

        with _docling_hf_offline_if_cached():
            conv_res = converter.convert(effective_pdf)
        if not conv_res or not conv_res.document:
            return []

        doc_item = conv_res.document
        tables = getattr(doc_item, "tables", [])
        if not tables:
            return []

        for tbl_idx, tbl in enumerate(tables):
            if cancel_event is not None and cancel_event.is_set():
                break

            try:
                df = tbl.export_to_dataframe(doc=doc_item)
            except TypeError:
                df = tbl.export_to_dataframe()
            if df is None or df.empty or len(df) < 1:
                continue

            # 导出官方 HTML 以完整保留 rowspan / colspan 跨行跨列结构
            if hasattr(tbl, "export_to_html"):
                try:
                    raw_html = tbl.export_to_html(doc_item)
                except Exception:
                    try:
                        raw_html = tbl.export_to_html()
                    except Exception:
                        raw_html = None
                if isinstance(raw_html, str):
                    df.attrs["raw_html"] = raw_html

            # 获取页码与边界框坐标并归一化坐标原点
            p_idx = page_index_map.get(0) if (page_index_map and len(page_index_map) == 1) else None
            bbox = None
            if hasattr(tbl, "prov") and tbl.prov:
                first_prov = tbl.prov[0]
                raw_page_no = getattr(first_prov, "page_no", 1)  # 1-indexed
                sub_page_idx = max(0, raw_page_no - 1)
                if page_index_map is not None:
                    p_idx = page_index_map.get(sub_page_idx, sub_page_idx)
                else:
                    p_idx = sub_page_idx

                raw_bbox = getattr(first_prov, "bbox", None)
                if raw_bbox:
                    l = getattr(raw_bbox, "l", 0.0)
                    t = getattr(raw_bbox, "t", 0.0)
                    r = getattr(raw_bbox, "r", 0.0)
                    b = getattr(raw_bbox, "b", 0.0)
                    coord_origin = getattr(raw_bbox, "coord_origin", "BOTTOMLEFT")
                    page_h = 792.0
                    try:
                        with fitz.open(pdf_path) as orig_doc:
                            if p_idx is not None and 0 <= p_idx < len(orig_doc):
                                page_h = orig_doc[p_idx].rect.height
                    except Exception:
                        pass

                    coord_origin_name = getattr(coord_origin, "name", str(coord_origin))
                    if "BOTTOMLEFT" in str(coord_origin).upper() or str(coord_origin_name).upper() == "BOTTOMLEFT":
                        y0 = min(page_h - t, page_h - b)
                        y1 = max(page_h - t, page_h - b)
                        bbox = [float(l), float(y0), float(r), float(y1)]
                    else:
                        bbox = [float(l), float(min(t, b)), float(r), float(max(t, b))]

            # 获取表标题/说明
            caption = ""
            try:
                caption = tbl.caption_text(doc_item) or ""
            except Exception:
                caption = ""

            df.attrs["extractor"] = "docling_tableformer"
            df.attrs["page_idx"] = p_idx
            if bbox is not None:
                df.attrs["bbox"] = bbox
            if caption:
                df.attrs["table_title"] = caption

            results.append({
                "df": df,
                "page_idx": p_idx,
                "table_idx": tbl_idx,
                "bbox": bbox,
            })

    except Exception as e:
        logger.warning(f"[Docling] Docling 提取异常: {e}")
    finally:
        if temp_slice and os.path.exists(temp_slice):
            try:
                os.remove(temp_slice)
            except Exception:
                pass

    if results:
        print(f"[Docling] TableFormer 离线备用成功提取到 {len(results)} 个表格")
    return results


def call_docling_table_extractor(
    pdf_path: str,
    pages: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
    cancel_event=None,
    return_dfs: bool = False,
) -> Union[str, List[Dict[str, Any]]]:
    """
    通过 Docling 离线提取表格。
    当 return_dfs=True 时直接返回含 DataFrame、page_idx、bbox 的结构化列表；
    默认导出为保留 HTML/Markdown 的字符串，供旧接口兼容。
    """
    tbls = extract_via_docling(pdf_path, pages=pages, config=config, cancel_event=cancel_event)
    if return_dfs:
        return tbls
    if not tbls:
        return ""

    md_blocks = []
    for idx, item in enumerate(tbls):
        df = item.get("df")
        if df is None or df.empty:
            continue
        p = item.get("page_idx")
        title = df.attrs.get("table_title", f"Table {idx+1}")
        raw_html = df.attrs.get("raw_html")
        if raw_html and isinstance(raw_html, str) and "<table" in raw_html.lower():
            table_md = raw_html
        else:
            try:
                table_md = df.to_markdown(index=False)
            except Exception:
                cols = [str(c) for c in df.columns]
                lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
                for _, r_data in df.iterrows():
                    lines.append("| " + " | ".join(str(v).replace("\n", " ").strip() for v in r_data.values) + " |")
                table_md = "\n".join(lines)
        page_marker = f"<!-- Page {p+1} -->\n" if p is not None else ""
        page_str = f"Page {p+1}" if p is not None else "Page unknown"
        block = f"{page_marker}### Table {idx+1} ({page_str}): {title}\n\n{table_md}\n"
        md_blocks.append(block)

    return "\n\n".join(md_blocks)


# ===========================================================================
# OCR-Hub 多引擎聚合网关与可插拔后端注册表 (Backend Registry)
# ===========================================================================

class OCRBackend:
    """抽象 OCR 提取后端基类。"""
    name: str = "base"

    def get_capabilities(self) -> Dict[str, bool]:
        return {
            "tables": True,
            "formulas": False,
            "autorotate": False,
            "crops": False,
        }

    def probe_health(self) -> Dict[str, Any]:
        return {"status": "healthy", "latency_ms": 0.0, "message": "OK"}

    def extract(self, file_path: str, **kwargs) -> Any:
        raise NotImplementedError


class PaddleOCRVLBackend(OCRBackend):
    name = "paddleocr_vl"

    def get_capabilities(self) -> Dict[str, bool]:
        return {"tables": True, "formulas": True, "autorotate": True, "crops": True}

    def probe_health(self) -> Dict[str, Any]:
        try:
            cfg = load_config() or {}
        except Exception:
            cfg = {}
        token = (
            os.getenv("PADDLEOCR_ACCESS_TOKEN")
            or os.getenv("PADDLEOCR_MCP_AISTUDIO_ACCESS_TOKEN")
            or cfg.get("PADDLEOCR_ACCESS_TOKEN")
            or cfg.get("PADDLEOCR_MCP_AISTUDIO_ACCESS_TOKEN")
            or cfg.get("PADDLEOCR_VL_TOKEN")
            or ""
        )
        if str(token).strip().lower() in ("", "your-aistudio-access-token"):
            token = ""
        healthy = bool(token)
        return {
            "status": "healthy" if healthy else "unauthenticated",
            "message": "Token configured" if healthy else "Missing AIStudio token"
        }

    def extract(self, file_path: str, **kwargs) -> str:
        return call_paddleocr_vl_online_api(file_path, **kwargs)


class MinerUBackend(OCRBackend):
    name = "mineru"

    def get_capabilities(self) -> Dict[str, bool]:
        return {
            "tables": True,
            "formulas": True,
            "autorotate": True,
            "crops": False,
            "dense_tables": True,
            "wireless_tables": True,
            "cli_supported": True,
        }

    def probe_health(self) -> Dict[str, Any]:
        try:
            cfg = load_config()
        except Exception:
            cfg = {}
        token = resolve_mineru_token(cfg)
        cli_avail = is_mineru_cli_available(cfg)
        cli_bin = find_mineru_cli_binary(cfg.get("MINERU_CLI_PATH")) if cli_avail else None

        if cli_avail and token:
            return {
                "status": "healthy",
                "message": f"mineru-open-api CLI ready ({cli_bin}) with API Token",
                "cli_available": True,
                "cli_path": cli_bin,
            }
        elif cli_avail:
            return {
                "status": "healthy",
                "message": f"mineru-open-api CLI ready ({cli_bin}) (supports flash-extract & CLI token)",
                "cli_available": True,
                "cli_path": cli_bin,
            }
        elif token:
            return {
                "status": "healthy",
                "message": "REST API client configured (mineru-open-api CLI not installed)",
                "cli_available": False,
            }
        else:
            return {
                "status": "agent_fallback",
                "message": "Using Agent API fallback (<=10MB, <=20 pages; install mineru-open-api CLI for enhanced extraction)",
                "cli_available": False,
            }

    def extract(self, file_path: str, **kwargs) -> Any:
        if "page_ranges" not in kwargs and "pages" in kwargs:
            kwargs["page_ranges"] = kwargs.pop("pages")
        explicit_structured = "structured" in kwargs
        structured = kwargs.pop("structured", True)
        if "config" not in kwargs:
            kwargs["config"] = getattr(self, "config", None) or load_config()
        if structured:
            res_s = call_mineru_structured_api(file_path, **kwargs)
            if res_s or explicit_structured:
                return res_s
        return call_mineru_api(file_path, **kwargs)


def extract_tables_with_fallback(
    file_path: str,
    pages: Optional[List[int]] = None,
    config: Optional[dict] = None,
    cancel_event=None,
) -> str:
    """
    多引擎表格 OCR/VLM 兜底提取入口：
    按可用性依次尝试 PaddleOCR-VL / MinerU 双云通道 -> IBM Docling (TableFormer) -> TeleOCR。
    返回包含 Markdown / HTML 表格的文本。
    """
    if config is None:
        try:
            config = load_config()
        except Exception:
            config = {}
    if cancel_event is not None and cancel_event.is_set():
        return ""

    # 1. PaddleOCR-VL / MinerU 统一入口（内含 Docling 离线备用）
    try:
        md = run_paddleocr_vl(file_path, pages=pages, cancel_event=cancel_event)
        if md and md.strip():
            return md
    except Exception as e_vl:
        logger.debug(f"[OCR Fallback] run_paddleocr_vl 提示: {e_vl}")

    # 2. 显式尝试 Docling 离线提取
    try:
        docling_md = call_docling_table_extractor(file_path, pages=pages, config=config, cancel_event=cancel_event)
        if docling_md and str(docling_md).strip():
            return str(docling_md)
    except Exception as e_doc:
        logger.debug(f"[OCR Fallback] call_docling_table_extractor 提示: {e_doc}")

    # 3. 尝试 TeleOCR
    try:
        tele = TeleOCRBackend()
        if tele.client.is_available():
            tele_md = tele.extract(file_path, pages=pages, cancel_event=cancel_event)
            if tele_md and tele_md.strip():
                return tele_md
    except Exception as e_tele:
        logger.debug(f"[OCR Fallback] TeleOCR 提示: {e_tele}")

    return ""


class TeleOCRClient:
    """TeleOCR (vLLM / OpenAI-compatible Vision API) 客户端。"""

    def __init__(self, api_base: str = "", model: str = "TeleOCR", api_key: str = ""):
        try:
            cfg = load_config()
        except Exception:
            cfg = {}
        self.api_base = (api_base or os.getenv("TELEOCR_API_BASE", "") or cfg.get("TELEOCR_API_BASE", "")).rstrip("/")
        self.model = model or os.getenv("TELEOCR_MODEL", "") or cfg.get("TELEOCR_MODEL", "TeleOCR")
        self.api_key = api_key or os.getenv("TELEOCR_API_KEY", "") or cfg.get("TELEOCR_API_KEY", "")

    def is_available(self) -> bool:
        return bool(self.api_base)

    def extract_from_image(self, img_bytes: bytes) -> str:
        if not self.is_available() or not img_bytes:
            return ""
        import base64
        b64 = base64.b64encode(img_bytes).decode("utf-8")
        url = f"{self.api_base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract all tables from this image as Markdown tables."},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                    ]
                }
            ],
            "temperature": 0.0,
        }
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=60)
            if resp.status_code == 200:
                data = resp.json()
                return data.get("choices", [{}])[0].get("message", {}).get("content", "")
        except Exception as e:
            logger.debug(f"[TeleOCR] 请求异常: {e}")
        return ""


class TeleOCRBackend(OCRBackend):
    name = "teleocr"

    def __init__(self):
        self.client = TeleOCRClient()

    def get_capabilities(self) -> Dict[str, bool]:
        return {"tables": True, "formulas": False, "autorotate": True, "crops": True}

    def probe_health(self) -> Dict[str, Any]:
        healthy = self.client.is_available()
        return {
            "status": "healthy" if healthy else "offline",
            "message": "Endpoint configured" if healthy else "TELEOCR_API_BASE not set"
        }

    def extract(self, file_path: str, **kwargs) -> str:
        if not self.client.is_available() or not os.path.exists(file_path):
            return ""
        low = file_path.lower()
        if low.endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")):
            try:
                with open(file_path, "rb") as f:
                    return self.client.extract_from_image(f.read())
            except Exception as e:
                logger.debug(f"[TeleOCR] 图像提取异常: {e}")
                return ""
        if low.endswith(".pdf") and fitz is not None:
            pages = kwargs.get("pages")
            cancel_event = kwargs.get("cancel_event")
            try:
                doc = fitz.open(file_path)
                target_pages = pages if pages is not None else range(len(doc))
                md_blocks = []
                for p_idx in target_pages:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    if 0 <= p_idx < len(doc):
                        pix = doc[p_idx].get_pixmap(dpi=200)
                        img_bytes = pix.tobytes("png")
                        page_md = self.client.extract_from_image(img_bytes)
                        if page_md:
                            md_blocks.append(f"### Page {p_idx+1}\n\n{page_md}")
                doc.close()
                return "\n\n".join(md_blocks)
            except Exception as e_pdf:
                logger.debug(f"[TeleOCR] PDF 提取异常: {e_pdf}")
                return ""
        return ""


class DoclingBackend(OCRBackend):
    name = "docling"

    def get_capabilities(self) -> Dict[str, bool]:
        return {"tables": True, "formulas": False, "autorotate": False, "crops": False}

    def probe_health(self) -> Dict[str, Any]:
        avail = is_docling_available()
        return {
            "status": "healthy" if avail else "uninstalled",
            "message": "docling installed" if avail else "docling library not installed"
        }

    def extract(self, file_path: str, **kwargs) -> Any:
        if kwargs.pop("structured", False) or kwargs.get("return_dfs", False):
            kwargs.pop("return_dfs", None)
            return extract_via_docling(file_path, **kwargs)
        return call_docling_table_extractor(file_path, **kwargs)


class RapidTableBackend(OCRBackend):
    name = "rapid_table"

    def get_capabilities(self) -> Dict[str, bool]:
        return {"tables": True, "formulas": False, "autorotate": False, "crops": True, "offline": True}

    def probe_health(self) -> Dict[str, Any]:
        try:
            from .rapid_table_extractor import is_rapid_table_available
        except ImportError:
            try:
                from rapid_table_extractor import is_rapid_table_available
            except ImportError:
                is_rapid_table_available = lambda: False
        avail = is_rapid_table_available()
        return {
            "status": "healthy" if avail else "uninstalled",
            "message": "rapid_table available" if avail else "rapid_table not installed"
        }

    def extract(self, file_path: str, **kwargs) -> Any:
        try:
            from .rapid_table_extractor import extract_via_rapid_table
        except ImportError:
            try:
                from rapid_table_extractor import extract_via_rapid_table
            except ImportError:
                extract_via_rapid_table = lambda *args, **kwargs: []
        return extract_via_rapid_table(file_path, **kwargs)


class OCRBackendRegistry:
    """OCR-Hub 引擎聚合注册表与能力探测总控。"""

    def __init__(self):
        self.backends: Dict[str, OCRBackend] = {
            "paddleocr_vl": PaddleOCRVLBackend(),
            "mineru": MinerUBackend(),
            "teleocr": TeleOCRBackend(),
            "docling": DoclingBackend(),
            "rapid_table": RapidTableBackend(),
        }

    def register(self, backend: OCRBackend):
        self.backends[backend.name] = backend

    def get_backend(self, name: str) -> Optional[OCRBackend]:
        return self.backends.get(name)

    def get_capabilities(self, name: Optional[str] = None) -> Dict[str, Any]:
        """动态发现并返回 capabilities 清单。"""
        if name:
            b = self.backends.get(name)
            return b.get_capabilities() if b else {}
        return {k: v.get_capabilities() for k, v in self.backends.items()}

    def probe_health(self, name: Optional[str] = None) -> Dict[str, Any]:
        """对各引擎执行健康探测。"""
        if name:
            b = self.backends.get(name)
            return b.probe_health() if b else {"status": "unknown"}
        return {k: v.probe_health() for k, v in self.backends.items()}

    def dispatch(self, capability: str = "tables", prefer: Optional[str] = None) -> Optional[OCRBackend]:
        """根据需求能力动态调度可用且健康的最佳后端。"""
        if prefer and prefer in self.backends:
            b = self.backends[prefer]
            h = b.probe_health()
            if h.get("status") == "healthy" and b.get_capabilities().get(capability, False):
                return b

        for name, b in self.backends.items():
            if b.get_capabilities().get(capability, False):
                h = b.probe_health()
                if h.get("status") == "healthy":
                    return b

        return None


# 全局注册表单例
_ocr_registry = None

def get_ocr_registry() -> OCRBackendRegistry:
    global _ocr_registry
    if _ocr_registry is None:
        _ocr_registry = OCRBackendRegistry()
    return _ocr_registry

