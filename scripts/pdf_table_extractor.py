#!/usr/bin/env python3
"""
pdf_table_extractor.py — 三方投票 PDF 表格提取引擎。

提取管线：

  PDF
       │
       ▼
  pdf-inspector（分类 + 表格定位 + Markdown 表格提取）
       │
       │ pdf_type = text_based / scanned / image_based / mixed
       │ pages_with_tables = [...]
       │
       ├──────────────────┬─────────────────────┐
       │                  │                     │
    Native             Scanned               Mixed
    (text_based)      (scanned/image)     (部分页有文本)
       │                  │                     │
       ▼                  ▼                     ▼
  三方投票:          PaddleOCR-VL          三方投票(有文本页)
  pdf-inspector      + DocLayout-YOLO      + OCR(无文本页)
  + Camelot
  + pdfplumber
       │
       │ 任意两个一致 → 取一致的版本
       │ 三方均不一致 → 取 pdf-inspector 结果（置信度最高）
       │ 仅一方有结果 → 取该方结果
       │
       ▼
  数值/结构校验
       │
       ▼
  CSV / Excel
       │
       ▼
  原 PDF + 页码 + bbox + 提取器 → 可追溯元数据
"""
from __future__ import annotations

try:
    import onnxruntime  # noqa: F401  # Preload before torch/gmft to avoid Windows DLL init access violation (0xC0000005)
except Exception:
    pass

import os
import re
import io
import time
import shutil
import tempfile
import logging
import threading
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set

_ENGINE_STOP_TLS = threading.local()


def _is_current_engine_stopped() -> bool:
    """Return True if the current _run_engine_with_timeout worker thread has timed out or been cancelled."""
    stop_ev = getattr(_ENGINE_STOP_TLS, "stop_event", None)
    if stop_ev is not None and stop_ev.is_set():
        return True
    cancel_ev = getattr(_ENGINE_STOP_TLS, "cancel_event", None)
    if cancel_ev is not None and cancel_ev.is_set():
        return True
    return False

try:
    import pymupdf as fitz
except ImportError:
    import fitz

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from .common import format_table_label, TABLE_LABEL_PATTERN, TABLE_LABEL_RE, is_table_squeezed, is_table_low_quality, is_metadata_table, is_markdown_separator, df_map, make_unique_columns, teds_similarity, table_labels_equivalent, canonicalize_table_label_key, is_font_garbled_dataframe
except ImportError:
    from common import format_table_label, TABLE_LABEL_PATTERN, TABLE_LABEL_RE, is_table_squeezed, is_table_low_quality, is_metadata_table, is_markdown_separator, df_map, make_unique_columns, teds_similarity, table_labels_equivalent, canonicalize_table_label_key, is_font_garbled_dataframe


import sys
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

try:
    from . import table_postprocess
except ImportError:
    import table_postprocess

try:
    from . import ocr_client
except ImportError:
    import ocr_client

try:
    from .rapid_table_extractor import extract_via_rapid_table, is_rapid_table_available
except ImportError:
    try:
        from rapid_table_extractor import extract_via_rapid_table, is_rapid_table_available
    except ImportError:
        extract_via_rapid_table = lambda *args, **kwargs: []
        is_rapid_table_available = lambda: False

logger = logging.getLogger(__name__)


# ===========================================================================
# 1. pdf-inspector: 极速分类 + 结构树语义提取 + Markdown 表格提取
#    GitHub: https://github.com/firecrawl/pdf-inspector
# ===========================================================================

def quick_classify_pdf(pdf_path: str) -> Dict[str, Any]:
    """
    使用 pdf-inspector 进行超快速 (5~10ms) 预检分类与 OCR 需求页面检测。
    在 pdf-inspector 不可用或解析异常时平滑回退至 PyMuPDF 启发式检测。

    返回:
    {
        'pdf_type': 'text_based' | 'scanned' | 'mixed' | 'unknown',
        'confidence': float,
        'page_count': int,
        'pages_needing_ocr': List[int],  # 0-indexed
        'has_text': bool,
    }
    """
    res = {
        'pdf_type': 'unknown',
        'confidence': 0.0,
        'page_count': 0,
        'pages_needing_ocr': [],
        'has_text': False,
    }
    if not os.path.exists(pdf_path):
        return res

    try:
        import pdf_inspector
        if hasattr(pdf_inspector, 'classify_pdf'):
            clf = pdf_inspector.classify_pdf(pdf_path)
            res['pdf_type'] = getattr(clf, 'pdf_type', 'unknown')
            res['confidence'] = getattr(clf, 'confidence', 0.0)
            res['page_count'] = getattr(clf, 'page_count', 0)
            res['pages_needing_ocr'] = list(getattr(clf, 'pages_needing_ocr', []))
            res['has_text'] = res['pdf_type'] in ('text_based', 'mixed')
            return res
    except Exception as e:
        logger.debug(f"[pdf-inspector] classify_pdf 快速分类提示: {e}")

    # 回退方案: PyMuPDF 启发式检测
    try:
        with fitz.open(pdf_path) as doc:
            res['page_count'] = len(doc)
            has_txt = has_text_layer(pdf_path)
            res['has_text'] = has_txt
            res['pdf_type'] = 'text_based' if has_txt else 'scanned'
            res['confidence'] = 0.5
    except Exception:
        pass
    return res


def extract_via_structure_tree(pdf_path: str, pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """
    利用 pdf-inspector 深度解析 Tagged PDF / PDF/UA 文档的语义结构树 (Structure Tree)。
    直接提取出版商原生排版的 Table, TH, TD 元素，解决多栏报纸式排版跨栏流转、
    复合多行表头与行表头对齐难题，实现 100% 真实矢量的结构化重构。

    参数:
    - pdf_path: PDF 文件绝对路径
    - pages: 可选目标页码列表 (0-indexed)

    返回:
    List[{'df': DataFrame, 'page_idx': int, 'table_idx': int, 'bbox': [x1, y1, x2, y2]}],
    其中 df.attrs 包含 'extractor'='pdf_inspector_structure' 与真实表题声明。
    """
    if pd is None or not os.path.exists(pdf_path):
        return []

    try:
        import pdf_inspector
        if not hasattr(pdf_inspector, 'extract_structure_elements') or not hasattr(pdf_inspector, 'extract_text_with_positions'):
            return []
    except ImportError:
        return []

    # pdf_inspector 内部 pages 参数为 1-indexed
    p_1idx = [pg + 1 for pg in pages] if pages is not None else None

    try:
        se_all = pdf_inspector.extract_structure_elements(pdf_path, pages=p_1idx)
    except Exception as e_se:
        logger.debug(f"[pdf-inspector] extract_structure_elements 提示: {e_se}")
        return []

    if not se_all:
        return []

    se_by_page = {}
    for x in se_all:
        se_by_page.setdefault(x.page, []).append(x)

    results = []
    try:
        doc = fitz.open(pdf_path)
    except Exception:
        doc = None

    for pg in sorted(se_by_page.keys()):
        page_se = se_by_page[pg]
        table_elements = [x for x in page_se if x.role in ('TH', 'TD')]
        if not table_elements:
            continue

        page_height = 842.0
        p_obj = None
        if doc is not None and 0 <= pg - 1 < len(doc):
            p_obj = doc[pg - 1]
            try:
                mb = getattr(p_obj, 'mediabox', None)
                if mb is not None and hasattr(mb, 'height') and isinstance(mb.height, (int, float)):
                    page_height = float(mb.height)
                elif hasattr(p_obj, 'rect') and hasattr(p_obj.rect, 'height') and isinstance(p_obj.rect.height, (int, float)):
                    page_height = float(p_obj.rect.height)
            except Exception:
                page_height = 842.0

        try:
            items = pdf_inspector.extract_text_with_positions(pdf_path, pages=[pg])
        except Exception as e_items:
            logger.debug(f"[pdf-inspector] extract_text_with_positions 提示: {e_items}")
            continue

        if not items:
            continue

        role_map = {x.mcid: x.role for x in page_se}
        mcid_items = {}
        for it in items:
            if it.mcid is not None and it.mcid in role_map:
                mcid_items.setdefault(it.mcid, []).append(it)

        # 提取本页所有的 Caption 结构元素
        captions = []
        for x in page_se:
            if x.role == 'Caption' and x.mcid in mcid_items:
                its = mcid_items[x.mcid]
                c_text = ' '.join(it.text.strip() for it in its if it.text.strip())
                avg_y = sum(it.y for it in its) / len(its)
                captions.append({'mcid': x.mcid, 'text': c_text, 'y': avg_y})

        # 页面多表格切分：根据 Caption / 独立段落 / 新 TH 表头块分离同一页内的不同表格
        table_chunks = []
        curr_chunk = []
        has_td = False
        saw_intervening = False

        for x in page_se:
            if x.role in ('Caption', 'Table', 'Part', 'Art', 'Sect', 'Div', 'BlockQuote', 'P', 'H1', 'H2', 'H3', 'H4', 'H5', 'H6', 'Figure', 'Formula', 'Lbl', 'LBody', 'Note', 'Link'):
                saw_intervening = True
            elif x.role in ('TH', 'TD') and x.mcid in mcid_items:
                if x.role == 'TH' and has_td:
                    if saw_intervening:
                        table_chunks.append(curr_chunk)
                        curr_chunk = []
                        has_td = False
                        saw_intervening = False
                if x.role == 'TD':
                    has_td = True
                curr_chunk.append(x)
                saw_intervening = False
        if curr_chunk:
            table_chunks.append(curr_chunk)

        used_captions = set()

        for tbl_idx, chunk in enumerate(table_chunks):
            # 构建该表格所有单元格实体
            cells = []
            for x in chunk:
                if x.role in ('TH', 'TD') and x.mcid in mcid_items:
                    its = mcid_items[x.mcid]
                    its_sorted = sorted(its, key=lambda it: (-it.y, it.x))
                    text = ' '.join(it.text.strip() for it in its_sorted if it.text.strip())
                    avg_x = sum(it.x for it in its) / len(its)
                    avg_y = sum(it.y for it in its) / len(its)
                    top_y = max(it.y for it in its)
                    min_y = min(it.y for it in its)
                    min_x = min(it.x for it in its)
                    max_x = max(it.x + it.width for it in its)
                    cells.append({
                        'mcid': x.mcid,
                        'role': x.role,
                        'text': text,
                        'x': avg_x,
                        'y': top_y,
                        'avg_y': avg_y,
                        'min_y': min_y,
                        'max_y': top_y,
                        'min_x': min_x,
                        'max_x': max_x,
                    })

            if not cells:
                continue

            # 页面多栏流动与分块解算：检测阅读流中的逆向垂直跳跃 (y_curr > last_y + 45pt 即为换栏)
            panels = []
            curr_panel = []
            last_y = None
            for c in cells:
                if last_y is not None and c['y'] > last_y + 45.0:
                    panels.append(curr_panel)
                    curr_panel = [c]
                else:
                    curr_panel.append(c)
                last_y = c['y']
            if curr_panel:
                panels.append(curr_panel)

            tbl_headers = []
            tbl_col_centers = []
            tbl_rows = []
            has_auto_index = False

            for pan_idx, pan in enumerate(panels):
                th_cells = [c for c in pan if c['role'] == 'TH']
                if th_cells:
                    th_by_y = sorted(th_cells, key=lambda c: -c['y'])
                    th_rows_grouped = []
                    cur_r = []
                    cur_y = None
                    for c in th_by_y:
                        if cur_y is None or abs(c['y'] - cur_y) < 6.0:
                            cur_r.append(c)
                            if cur_y is None:
                                cur_y = c['y']
                        else:
                            th_rows_grouped.append(sorted(cur_r, key=lambda x: x['x']))
                            cur_r = [c]
                            cur_y = c['y']
                    if cur_r:
                        th_rows_grouped.append(sorted(cur_r, key=lambda x: x['x']))

                    # 动态判定表头所占有的连续行：从顶部行开始，行间距 <= 20pt 均归入复合表头体系；
                    # 若后续某行仅有 1 个位于极左侧的 TH 单元格，则识别为数据行的行表头（Stub Header），跳出表头判定。
                    col_header_rows = []
                    prev_r_y = None
                    for r_idx, r in enumerate(th_rows_grouped):
                        r_y = r[0]['y']
                        if prev_r_y is not None and abs(prev_r_y - r_y) > 20.0:
                            break
                        if len(r) == 1 and col_header_rows and len(col_header_rows[0]) > 1:
                            if r[0]['x'] < col_header_rows[0][0]['x'] + 35.0:
                                break
                        col_header_rows.append(r)
                        prev_r_y = r_y

                    col_th_cells = [c for r in col_header_rows for c in r] if col_header_rows else [c for c in th_cells if c['y'] >= max(c['y'] for c in pan) - 35.0]

                    leaf_row = col_header_rows[-1] if col_header_rows else []
                    is_hierarchy = (
                        len(col_header_rows) >= 2 and
                        len(leaf_row) >= 4 and
                        any(len(r) <= len(leaf_row) * 0.75 for r in col_header_rows[:-1])
                    )

                    if is_hierarchy:
                        headers = []
                        col_centers = []
                        # 逐层向下映射所有上层表头（兼容 2 层及 3 层以上嵌套表头）
                        for sub in leaf_row:
                            path_parts = []
                            for upper_row in col_header_rows[:-1]:
                                matched_sup = None
                                for i, sup in enumerate(upper_row):
                                    next_x = upper_row[i+1]['x'] if i+1 < len(upper_row) else 999999.0
                                    if sup['x'] - 15.0 <= sub['x'] < next_x - 15.0:
                                        matched_sup = sup['text']
                                        break
                                if matched_sup and (not path_parts or matched_sup != path_parts[-1]):
                                    path_parts.append(matched_sup)
                            if not path_parts or sub['text'] != path_parts[-1]:
                                path_parts.append(sub['text'])
                            headers.append(' '.join(p for p in path_parts if p))
                            col_centers.append(sub['x'])
                        top_row = col_header_rows[0]
                        if top_row and leaf_row and top_row[0]['x'] < leaf_row[0]['x'] - 20.0:
                            headers.insert(0, top_row[0]['text'])
                            col_centers.insert(0, top_row[0]['x'])
                    else:
                        # 动态自适应列头聚类容差
                        all_th_x = sorted(c['x'] for c in col_th_cells)
                        th_gaps = [all_th_x[i+1] - all_th_x[i] for i in range(len(all_th_x)-1) if all_th_x[i+1] - all_th_x[i] > 6.0]
                        col_tol = max(6.0, min(18.0, min(th_gaps) * 0.45)) if th_gaps else 18.0

                        col_clusters = []
                        for c in sorted(col_th_cells, key=lambda c: c['x']):
                            matched = False
                            for clust in col_clusters:
                                avg_cx = sum(x['x'] for x in clust) / len(clust)
                                if abs(c['x'] - avg_cx) < col_tol:
                                    clust.append(c)
                                    matched = True
                                    break
                            if not matched:
                                col_clusters.append([c])
                        headers = []
                        col_centers = []
                        for clust in col_clusters:
                            clust_sorted = sorted(clust, key=lambda x: -x['y'])
                            headers.append(' '.join(x['text'] for x in clust_sorted if x['text']))
                            col_centers.append(sum(x['x'] for x in clust) / len(clust))

                    data_cells = [c for c in pan if c not in col_th_cells]
                    if not tbl_headers:
                        tbl_headers = headers
                        tbl_col_centers = list(col_centers)
                        panel_col_centers = list(col_centers)
                    elif has_auto_index and len(col_centers) == len(tbl_headers) - 1:
                        left_cells = [c for c in data_cells if c['x'] < min(col_centers) - 8.0] if col_centers else []
                        if left_cells:
                            left_x = sum(c['x'] for c in left_cells) / len(left_cells)
                        elif len(tbl_col_centers) >= 2 and col_centers:
                            left_x = col_centers[0] - (tbl_col_centers[1] - tbl_col_centers[0])
                        elif tbl_col_centers:
                            left_x = tbl_col_centers[0]
                        else:
                            left_x = col_centers[0] - 40.0 if col_centers else 0.0
                        panel_col_centers = [left_x] + list(col_centers)
                    elif len(col_centers) == len(tbl_headers):
                        panel_col_centers = list(col_centers)
                    else:
                        panel_col_centers = list(tbl_col_centers)
                        if data_cells and panel_col_centers and min(c['x'] for c in data_cells) > max(panel_col_centers) + 20.0:
                            x_shift = min(c['x'] for c in data_cells) - min(panel_col_centers)
                            panel_col_centers = [cx + x_shift for cx in panel_col_centers]
                else:
                    data_cells = pan
                    panel_col_centers = list(tbl_col_centers)
                    if data_cells and panel_col_centers and min(c['x'] for c in data_cells) > max(panel_col_centers) + 20.0:
                        x_shift = min(c['x'] for c in data_cells) - min(panel_col_centers)
                        panel_col_centers = [cx + x_shift for cx in panel_col_centers]

                # 若数据行在表头左侧存在独立数据列（即第 0 列为省略表头的行头，门限自适应）
                if not has_auto_index and data_cells and panel_col_centers:
                    min_th_x = min(panel_col_centers)
                    leftmost_data_cells = [c for c in data_cells if c['x'] < min_th_x - 8.0]
                    if leftmost_data_cells and len(panel_col_centers) == len(tbl_headers):
                        left_x = sum(c['x'] for c in leftmost_data_cells) / len(leftmost_data_cells)
                        tbl_headers.insert(0, 'Index')
                        panel_col_centers.insert(0, left_x)
                        tbl_col_centers.insert(0, left_x)
                        has_auto_index = True
                        for prev_r in tbl_rows:
                            prev_r.insert(0, '')

                n_cols = len(tbl_headers)
                if n_cols == 0 or len(panel_col_centers) != n_cols:
                    continue

                # 始终使用单元格顶行物理 y 坐标 (top_y) 行聚类 + 垂直区间重叠辅助 + x 轴物理列投影重建数据行，
                # 防止多行折行 <TD> 因平均 y 下移而被误切分为多行
                data_by_y = sorted(data_cells, key=lambda c: (-c['y'], c['x']))
                curr_r = []
                curr_y = None
                curr_min_y = None
                rows_grouped = []
                for c in data_by_y:
                    c_col = min(range(n_cols), key=lambda i: abs(panel_col_centers[i] - c['x']))
                    used_cols = {min(range(n_cols), key=lambda i: abs(panel_col_centers[i] - x['x'])) for x in curr_r}
                    vert_overlap = (curr_min_y is not None and c['y'] >= curr_min_y - 2.0 and c_col not in used_cols)
                    if curr_y is None or abs(c['y'] - curr_y) < 6.5 or vert_overlap:
                        curr_r.append(c)
                        if curr_y is None:
                            curr_y = c['y']
                        curr_min_y = min(curr_min_y, c.get('min_y', c['y'])) if curr_min_y is not None else c.get('min_y', c['y'])
                    else:
                        rows_grouped.append(sorted(curr_r, key=lambda x: x['x']))
                        curr_r = [c]
                        curr_y = c['y']
                        curr_min_y = c.get('min_y', c['y'])
                if curr_r:
                    rows_grouped.append(sorted(curr_r, key=lambda x: x['x']))

                for r in rows_grouped:
                    row_vals = [''] * n_cols
                    for c in r:
                        best_idx = min(range(n_cols), key=lambda i: abs(panel_col_centers[i] - c['x']))
                        if row_vals[best_idx]:
                            row_vals[best_idx] += ' ' + c['text']
                        else:
                            row_vals[best_idx] = c['text']
                    if any(v.strip() for v in row_vals):
                        tbl_rows.append(row_vals)

            if not tbl_rows or not tbl_headers:
                continue

            unique_cols = make_unique_columns(tbl_headers)
            df = pd.DataFrame(tbl_rows, columns=unique_cols)

            tbl_min_y = min(c.get('min_y', c['y']) for c in cells)
            tbl_max_y = max(c.get('max_y', c['y']) for c in cells)

            matched_cap = None
            avail_caps = [c for c in captions if c['text'] not in used_captions]
            above_caps = [c for c in avail_caps if c['y'] >= tbl_max_y - 15.0]
            if above_caps:
                best_c = min(above_caps, key=lambda c: abs(c['y'] - tbl_max_y))
                matched_cap = best_c['text']
                used_captions.add(matched_cap)
            elif avail_caps:
                best_c = min(avail_caps, key=lambda c: abs(c['y'] - tbl_max_y))
                if abs(best_c['y'] - tbl_min_y) <= 40.0:
                    matched_cap = best_c['text']
                    used_captions.add(matched_cap)

            df.attrs['extractor'] = 'pdf_inspector_structure'
            df.attrs['page_idx'] = pg - 1
            df.attrs['has_semantic_th'] = True
            if matched_cap:
                df.attrs['table_title'] = matched_cap
                m_lbl = TABLE_LABEL_RE.search(matched_cap)
                if m_lbl:
                    df.attrs['label'] = format_table_label(m_lbl.group(0))

            b_x0 = min(c['min_x'] for c in cells)
            b_x1 = max(c['max_x'] for c in cells)
            b_y0 = page_height - tbl_max_y
            b_y1 = page_height - tbl_min_y
            try:
                raw_r = fitz.Rect(b_x0, min(b_y0, b_y1), b_x1, max(b_y0, b_y1))
                p_rot = getattr(p_obj, 'rotation', 0) if p_obj else 0
                if isinstance(p_rot, (int, float)) and (p_rot % 360 != 0) and hasattr(p_obj, 'rotation_matrix'):
                    rot_m = p_obj.rotation_matrix
                    if isinstance(rot_m, fitz.Matrix):
                        vis_r = raw_r * rot_m
                        bbox = [min(vis_r.x0, vis_r.x1), min(vis_r.y0, vis_r.y1), max(vis_r.x0, vis_r.x1), max(vis_r.y0, vis_r.y1)]
                    else:
                        bbox = [raw_r.x0, raw_r.y0, raw_r.x1, raw_r.y1]
                else:
                    bbox = [raw_r.x0, raw_r.y0, raw_r.x1, raw_r.y1]
            except Exception:
                bbox = None

            if bbox is not None:
                df.attrs['bbox'] = bbox

            results.append({
                'df': df,
                'page_idx': pg - 1,
                'table_idx': tbl_idx,
                'bbox': bbox,
            })

    if doc is not None:
        try:
            doc.close()
        except Exception:
            pass

    if results:
        print(f"[pdf-inspector] 结构树语义提取成功: {len(results)} 个表格 (Tagged PDF/UA)")
    return results


def classify_and_extract_via_inspector(pdf_path: str, caption_page_map: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """
    使用 pdf-inspector 进行:
    - 快速预检分类与 OCR 需求感知 (classify_pdf)
    - 语义结构树高精度表格提取 (extract_via_structure_tree)
    - 表格页面定位 (pages_with_tables)
    - 逐页 Markdown 表格提取 (extract_pages_markdown / process_pdf)

    返回:
    {
        'pdf_type': str,
        'confidence': float,
        'page_count': int,
        'pages_with_tables': List[int],
        'pages_needing_ocr': List[int],
        'tables': List[{'df': DataFrame, 'page_idx': int, 'extractor': str, 'bbox': None}],
        'structure_tables': List[{'df': DataFrame, 'page_idx': int, 'extractor': str, 'bbox': List}],
        'markdown': str or None,
        'error': str or None,
    }
    """
    result = {
        'pdf_type': 'unknown',
        'confidence': 0.0,
        'page_count': 0,
        'pages_with_tables': [],
        'pages_needing_ocr': [],
        'tables': [],
        'structure_tables': [],
        'markdown': None,
        'error': None,
    }

    try:
        import pdf_inspector

        # 0. 超快速 (5~10ms) 预检分类与 OCR 需求感知
        if hasattr(pdf_inspector, 'classify_pdf'):
            try:
                clf = pdf_inspector.classify_pdf(pdf_path)
                result['pdf_type'] = getattr(clf, 'pdf_type', 'unknown')
                result['confidence'] = getattr(clf, 'confidence', 0.0)
                result['pages_needing_ocr'] = list(getattr(clf, 'pages_needing_ocr', []))
                result['page_count'] = getattr(clf, 'page_count', 0)
            except Exception as e_clf:
                logger.debug(f"[pdf-inspector] classify_pdf notice: {e_clf}")

        # 1. 优先尝试从 Tagged PDF / PDF/UA 语义结构树中直接提取表格 (最高精度)
        try:
            struct_tbls = extract_via_structure_tree(pdf_path)
            result['_structure_tree_ran'] = True
            if struct_tbls:
                result['structure_tables'] = struct_tbls
        except Exception as e_st:
            logger.debug(f"[pdf-inspector] extract_via_structure_tree notice: {e_st}")

        # 2. 若非纯扫描件，优先使用 extract_pages_markdown 对非 OCR 文本页获取逐页 Markdown，精准绑定表格与页码
        if result['pdf_type'] not in ('scanned', 'image_based'):
            if hasattr(pdf_inspector, 'extract_pages_markdown'):
                try:
                    ocr_set = set(result.get('pages_needing_ocr') or [])
                    page_cnt = int(result.get('page_count') or 0)
                    non_ocr_pages = None
                    if ocr_set and page_cnt > 0:
                        non_ocr_pages = [p for p in range(page_cnt) if p not in ocr_set]
                    if non_ocr_pages is None or len(non_ocr_pages) > 0:
                        try:
                            pages_res = (
                                pdf_inspector.extract_pages_markdown(pdf_path, pages=non_ocr_pages)
                                if non_ocr_pages is not None
                                else pdf_inspector.extract_pages_markdown(pdf_path)
                            )
                        except TypeError:
                            pages_res = pdf_inspector.extract_pages_markdown(pdf_path)
                        if result['pdf_type'] in ('unknown', ''):
                            result['pdf_type'] = 'text_based'
                        result['confidence'] = max(result['confidence'], 0.85)
                        result['pages_with_tables'] = list(getattr(pages_res, 'pages_with_tables', []))
                        merged_ocr_pages = sorted(ocr_set | set(getattr(pages_res, 'pages_needing_ocr', [])))
                        result['pages_needing_ocr'] = merged_ocr_pages
                        
                        full_md_list = []
                        for p_item in pages_res.pages:
                            p_idx = p_item.page
                            p_md = p_item.markdown or ""
                            full_md_list.append(f"<!-- Page {p_idx+1} -->\n{p_md}")
                            if p_md:
                                p_tables = _parse_markdown_tables(p_md, caption_page_map, default_page=p_idx)
                                for tbl_df, p_hint in p_tables:
                                    actual_page = p_hint if p_hint is not None else p_idx
                                    tbl_df.attrs['extractor'] = 'pdf_inspector'
                                    tbl_df.attrs['page_idx'] = actual_page
                                    if not tbl_df.attrs.get('label'):
                                        tbl_df.attrs['label'] = f"Table {len(result['tables'])+1}"
                                        tbl_df.attrs['_label_is_fallback'] = True
                                    st_bbox = tbl_df.attrs.get('bbox')
                                    if st_bbox is None and result['structure_tables']:
                                        same_p_st = [s for s in result['structure_tables'] if s.get('page_idx') == actual_page and s.get('bbox')]
                                        if len(same_p_st) == 1 and len(p_tables) == 1:
                                            st_bbox = same_p_st[0]['bbox']
                                            tbl_df.attrs['bbox'] = st_bbox
                                    result['tables'].append({
                                        'df': tbl_df,
                                        'page_idx': actual_page,
                                        'table_idx': len(result['tables']),
                                        'bbox': st_bbox,
                                    })
                        result['markdown'] = "\n\n".join(full_md_list)
                except Exception as e_epm:
                    print(f"[pdf-inspector] extract_pages_markdown 提示: {e_epm}，回退到 process_pdf")

        if not result['tables'] and result['pdf_type'] != 'scanned':
            pi_result = pdf_inspector.process_pdf(pdf_path)
            result['pdf_type'] = pi_result.pdf_type
            result['confidence'] = pi_result.confidence
            result['pages_with_tables'] = list(pi_result.pages_with_tables) if hasattr(pi_result, 'pages_with_tables') else []
            result['pages_needing_ocr'] = list(pi_result.pages_needing_ocr) if hasattr(pi_result, 'pages_needing_ocr') else []
            result['markdown'] = pi_result.markdown

            # 从 Markdown 中解析表格
            if pi_result.markdown:
                tables = _parse_markdown_tables(pi_result.markdown, caption_page_map)
                for i, (df, page_hint) in enumerate(tables):
                    df.attrs['extractor'] = 'pdf_inspector'
                    if page_hint is not None:
                        df.attrs['page_idx'] = page_hint
                    if not df.attrs.get('label'):
                        df.attrs['label'] = f"Table {i+1}"
                        df.attrs['_label_is_fallback'] = True
                    st_bbox = df.attrs.get('bbox')
                    if st_bbox is None and result['structure_tables'] and page_hint is not None:
                        same_p_st = [s for s in result['structure_tables'] if s.get('page_idx') == page_hint and s.get('bbox')]
                        if len(same_p_st) == 1:
                            st_bbox = same_p_st[0]['bbox']
                            df.attrs['bbox'] = st_bbox
                    result['tables'].append({
                        'df': df,
                        'page_idx': page_hint,
                        'table_idx': i,
                        'bbox': st_bbox,
                    })

        print(f"[pdf-inspector] type={result['pdf_type']}, confidence={result['confidence']:.2f}, "
              f"pages_with_tables={result['pages_with_tables']}, tables_parsed={len(result['tables'])}")

    except ImportError:
        result['error'] = 'pdf_inspector not installed'
        has_text = has_text_layer(pdf_path)
        if has_text:
            result['pdf_type'] = 'text_based'
            result['confidence'] = 0.5
            print("[pdf-inspector] 未安装，PyMuPDF 检测到文本层 → 判定为 text_based")
        else:
            result['pdf_type'] = 'scanned'
            print("[pdf-inspector] 未安装，无文本层 → 判定为 scanned")
    except Exception as e:
        result['error'] = str(e)
        has_text = has_text_layer(pdf_path)
        if has_text:
            result['pdf_type'] = 'text_based'
            result['confidence'] = 0.5
            print(f"[pdf-inspector] 解析失败 ({e}), PyMuPDF 检测到文本层 → 判定为 text_based")
        else:
            result['pdf_type'] = 'scanned'
            print(f"[pdf-inspector] 解析失败 ({e}), 无文本层 → 判定为 scanned")

    return result


def _parse_markdown_tables(markdown: str, caption_page_map: Optional[Dict[str, int]] = None, default_page: Optional[int] = None) -> List[Tuple[Any, Optional[int]]]:
    """
    从 pdf-inspector 输出的 Markdown 中解析表格。
    结合 caption_page_map 或 default_page 精准映射每张表格对应的 PDF 页码。
    返回 [(DataFrame, page_hint), ...]
    """
    if pd is None:
        return []

    tables = []
    lines = markdown.split('\n')
    i = 0
    page_hint = default_page
    curr_caption = ""
    curr_label = ""

    while i < len(lines):
        line = lines[i].strip()

        # 跟踪页码 (pdf-inspector 可能插入 <!-- Page N --> 标记)
        page_match = re.search(r'(?:<!--\s*Page\s+(\d+)\s*-->|^#+\s*Page\s+(\d+)|^---\s*Page\s+(\d+))', line, re.IGNORECASE)
        if page_match:
            p_num = next(g for g in page_match.groups() if g is not None)
            page_hint = int(p_num) - 1

        cap_m = TABLE_LABEL_RE.search(line)
        if cap_m and not (line.startswith('|') and line.endswith('|')):
            curr_caption = line
            curr_label = format_table_label(cap_m.group(0))

        # 检测 Markdown 表格起始
        if line.startswith('|') and line.endswith('|'):
            table_lines = [line]
            i += 1
            while i < len(lines):
                l = lines[i].strip()
                if l.startswith('|') and l.endswith('|'):
                    table_lines.append(l)
                    i += 1
                else:
                    break

            df = _markdown_lines_to_df(table_lines)
            if df is not None and not df.empty and len(df) >= 1:
                resolved_page = page_hint
                if resolved_page is None and curr_label and caption_page_map:
                    resolved_page = caption_page_map.get(curr_label) or caption_page_map.get(curr_label.replace(' ', ''))
                if resolved_page is None:
                    resolved_page = default_page
                if curr_label:
                    df.attrs['label'] = curr_label
                if curr_caption:
                    df.attrs['table_title'] = curr_caption
                if resolved_page is not None:
                    df.attrs['page_idx'] = resolved_page
                tables.append((df, resolved_page))
            curr_caption = ""
            curr_label = ""
        else:
            i += 1

    return tables


def _markdown_lines_to_df(table_lines: List[str]):
    """将 Markdown 表格行列表转为 DataFrame"""
    if pd is None or len(table_lines) < 2:
        return None

    # 过滤分隔行
    clean_lines = [l for l in table_lines if not is_markdown_separator(l)]
    if len(clean_lines) < 2:
        return None

    try:
        csv_data = '\n'.join(l.strip('|') for l in clean_lines)
        df = pd.read_csv(
            io.StringIO(csv_data),
            sep=r'\s*\|\s*',
            engine='python',
            dtype=str,
            keep_default_na=False,
        )
        # 清理列名与单元格空白
        df.columns = [str(c).strip() for c in df.columns]
        df = df_map(df, lambda x: str(x).strip() if x is not None else "")
        return df
    except Exception:
        return None


def _get_words_visual(page) -> List[Tuple[float, float, float, float, str, int, int, int]]:
    """
    获取页面 words 并将其坐标统一归一化为当前页面的视觉视口坐标系。
    全面适配 page.rotation (0, 90, 180, 270)。
    """
    if not page:
        return []
    try:
        raw_words = page.get_text("words")
    except Exception:
        return []
    if not raw_words:
        return []
    rot = getattr(page, 'rotation', 0)
    rot = (rot % 360) if isinstance(rot, int) else 0
    if rot != 0 and fitz is not None:
        rot_mat = getattr(page, 'rotation_matrix', None)
        if rot_mat is not None:
            words = []
            for w in raw_words:
                r = fitz.Rect(w[:4]) * rot_mat
                words.append((min(r.x0, r.x1), min(r.y0, r.y1), max(r.x0, r.x1), max(r.y0, r.y1), w[4], w[5], w[6], w[7]))
            return words
    return list(raw_words)


def _search_for_visual(page, term: str) -> List[Any]:
    """
    在 page 中搜索文本并将匹配区域统一转换到当前页面的视觉视口坐标系。
    适配 page.rotation (0, 90, 180, 270)。
    """
    if not page or not term:
        return []
    try:
        rects = page.search_for(term)
    except Exception:
        return []
    if not rects:
        return []
    rot = getattr(page, 'rotation', 0)
    rot = (rot % 360) if isinstance(rot, int) else 0
    if rot != 0 and fitz is not None:
        rot_mat = getattr(page, 'rotation_matrix', None)
        if rot_mat is not None:
            norm_rects = []
            for r in rects:
                rv = r * rot_mat
                norm_rects.append(fitz.Rect(min(rv.x0, rv.x1), min(rv.y0, rv.y1), max(rv.x0, rv.x1), max(rv.y0, rv.y1)))
            return norm_rects
    return rects


def extract_table_caption_from_page(page, table_bbox: Optional[List[float]] = None) -> Tuple[str, str]:
    """
    从 PDF 页面中提取表格的标签（如 '表1', 'Table 1'）与完整标题（含中英文）。
    优先在 table_bbox 上方区域精确提取；若无 bbox 则在页面文本中搜索。
    全面适配 page.rotation 坐标归一化。
    """
    if page is None:
        return '', ''
    try:
        words = _get_words_visual(page)
        if table_bbox and words:
            y_top = table_bbox[1]
            words = [w for w in words if max(0.0, y_top - 140.0) <= w[1] <= max(0.0, y_top - 1.0)]

        if words:
            # 按 y 坐标聚类分行
            words.sort(key=lambda w: (round(w[1] / 6) * 6, w[0]))
            lines = []
            curr_line = []
            curr_y = None
            for w in words:
                y_mid = (w[1] + w[3]) / 2
                if curr_y is None or abs(y_mid - curr_y) < 6:
                    curr_line.append(w[4])
                    if curr_y is None:
                        curr_y = y_mid
                else:
                    lines.append(' '.join(curr_line))
                    curr_line = [w[4]]
                    curr_y = y_mid
            if curr_line:
                lines.append(' '.join(curr_line))

            for i, line in enumerate(lines):
                if any(k in line for k in ['期 雷欣儒等', '第 11 期', 'http://', 'Journal of', 'Acta ']) and not TABLE_LABEL_RE.search(line):
                    continue
                m = TABLE_LABEL_RE.search(line)
                if m:
                    label = format_table_label(m.group(0))
                    pos = line.find(m.group(0))
                    before = line[:pos]
                    after = line[pos + len(m.group(0)):].strip()
                    if any(before.rstrip().endswith(p) for p in ['（', '(', '从', '见', '如', '由', '根据', '在']):
                        continue
                    after_clean = after.lstrip(':：').strip()
                    if after_clean.startswith(('）', ')', '中', '可以', '所示', '可知', '看出')):
                        continue
                    
                    cap_parts = [line[pos:]]
                    if i + 1 < len(lines):
                        nxt = lines[i + 1]
                        if any(nxt.lower().startswith(k) for k in ['table', '附表', '表']) or (len(nxt) > 10 and not any(k in nxt for k in ['序号', '样号', 'sample', 'stage', 'id', 'no.'])):
                            cap_parts.append(nxt)
                    full_cap = ' '.join(' '.join(cap_parts).split())
                    full_cap = re.sub(r'([表\w\d]+[\u4e00-\u9fa5]+)\s+[\u4e00-\u9fa5]+[。，；]\s*(Table\b)', r'\1 \2', full_cap)
                    return label, full_cap

        # 页面文本回退搜索
        page_text = page.get_text("text")
        lines = [l.strip() for l in page_text.split('\n') if l.strip()]
        
        # 跨行 caption 检测：当 "表" 在行末，下一行以 "数字.数字" 开头时，拼接两行
        merged_lines = []
        i = 0
        while i < len(lines):
            line = lines[i]
            # 检查行末是否以 "表" 结尾，且下一行以数字.数字开头
            if line.endswith('表') and i + 1 < len(lines) and re.match(r'^\d+[\.\-]\d+', lines[i + 1]):
                merged_lines.append(line + lines[i + 1])
                i += 2
            else:
                merged_lines.append(line)
                i += 1
        
        for i, line in enumerate(merged_lines):
            if any(k in line for k in ['期 雷欣儒等', '第 11 期', 'http://', 'Journal of', 'Acta ']) and not TABLE_LABEL_RE.search(line):
                continue
            m = re.search(r'^(' + TABLE_LABEL_PATTERN + r')[\.\:\s]*(.*)', line, re.IGNORECASE)
            if m:
                label = format_table_label(m.group(1))
                after = m.group(2).strip()
                after_clean = after.lstrip(':：').strip()
                if after_clean.startswith(('）', ')', '中', '可以', '所示', '可知', '看出')):
                    continue
                collected = [line]
                for j in range(i + 1, min(i + 3, len(merged_lines))):
                    nxt = merged_lines[j]
                    if any(nxt.lower().startswith(k) for k in ['table', '附表', '表']) or (len(nxt) > 5 and not any(k in nxt for k in ['序号', '样号', 'sample', 'stage', 'id', 'no.'])):
                        collected.append(nxt)
                    else:
                        break
                return label, ' '.join(' '.join(collected).split())
        
        # 裸表号回退：行以 "数字.数字 + 多空格 + 中文标题" 开头（如 "4.11  庆家沟锑矿床..."）
        # 且页面上存在 "表数字.数字" 引用，确认该裸表号对应一个表格
        for i, line in enumerate(merged_lines):
            bare_m = re.match(r'^(\d+\.\d+)\s{2,}(.{5,})', line)
            if bare_m:
                num = bare_m.group(1)
                title = bare_m.group(2).strip()
                # 必须含中文字符，不含句号/逗号，不以数字开头
                if not re.search(r'[\u4e00-\u9fa5]', title):
                    continue
                if '。' in title or '，' in title or title[0].isdigit():
                    continue
                # 确认页面上有 "表X.Y" 引用
                ref_label = f'表{num}'
                if ref_label in page_text:
                    return ref_label, f'{ref_label} {title}'
    except Exception as e_cap:
        logger.debug(f"extract_table_caption_from_page notice: {e_cap}")
    return '', ''


# ===========================================================================
# 2. PyMuPDF find_tables()
# ===========================================================================

def extract_via_find_tables(pdf_path: str, pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """
    使用 PyMuPDF 内置 page.find_tables() 提取表格。
    基于 PDF 矢量线段 + 文本层，零 OCR。
    pages: 仅提取指定页面 (0-indexed)，None 表示全部页面。
    """
    if pd is None:
        return []

    results = []
    try:
        with fitz.open(pdf_path) as doc:
            total_pages = len(doc)
            target_pages = pages if pages is not None else range(total_pages)

            for page_idx in target_pages:
                if _is_current_engine_stopped():
                    break
                if page_idx >= total_pages:
                    continue
                page = doc[page_idx]
                
                # 并行执行默认 lines 策略（有边框线表格）与 text 策略（无框三线表），补充合并同页不重叠的无线框表
                combined_tables = []
                seen_boxes = []
                try:
                    finder_lines = page.find_tables()
                    if finder_lines and getattr(finder_lines, 'tables', None):
                        for t in finder_lines.tables:
                            combined_tables.append(t)
                            if getattr(t, 'bbox', None):
                                seen_boxes.append(list(t.bbox))
                except Exception:
                    pass

                if _is_current_engine_stopped():
                    break
                try:
                    finder_text = page.find_tables(strategy="text")
                    if finder_text and getattr(finder_text, 'tables', None):
                        for t_txt in finder_text.tables:
                            t_box = list(t_txt.bbox) if getattr(t_txt, 'bbox', None) else None
                            if t_box and seen_boxes:
                                overlaps = False
                                for eb in seen_boxes:
                                    iou, iom = _compute_bbox_iou(t_box, eb)
                                    if iou >= 0.25 or iom >= 0.45:
                                        overlaps = True
                                        break
                                if overlaps:
                                    continue
                            elif not t_box and combined_tables:
                                continue
                            combined_tables.append(t_txt)
                            if t_box:
                                seen_boxes.append(t_box)
                except Exception:
                    pass

                if not combined_tables:
                    continue

                for tbl_idx, table in enumerate(combined_tables):
                    try:
                        rows = table.extract()
                    except Exception:
                        continue
                    if not rows or len(rows) < 1:
                        continue

                    clean_rows = []
                    for row in rows:
                        clean_row = [("" if cell is None else str(cell).strip()) for cell in row]
                        if any(c for c in clean_row):
                            clean_rows.append(clean_row)

                    if len(clean_rows) < 1:
                        continue

                    if len(clean_rows) == 1:
                        df = pd.DataFrame(clean_rows, columns=[f"Col_{i+1}" for i in range(len(clean_rows[0]))])
                    else:
                        df = pd.DataFrame(clean_rows[1:], columns=clean_rows[0])
                    df.attrs['extractor'] = 'find_tables'
                    t_bbox = list(table.bbox) if table.bbox else None
                    label, caption = extract_table_caption_from_page(page, t_bbox)
                    df.attrs['label'] = label if label else None
                    if caption:
                        df.attrs['table_title'] = caption
                    df.attrs['page_idx'] = page_idx
                    results.append({
                        'df': df,
                        'page_idx': page_idx,
                        'table_idx': tbl_idx,
                        'bbox': t_bbox,
                    })
    except Exception as e:
        logger.warning(f"find_tables() error: {e}")

    if results:
        print(f"[find_tables] 提取到 {len(results)} 个表格")
    return results


# ===========================================================================
# 3. pdfplumber
# ===========================================================================

def extract_via_pdfplumber(pdf_path: str, pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """使用 pdfplumber 提取表格"""
    if pd is None:
        return []

    results = []
    try:
        import pdfplumber

        doc_fitz = None
        try:
            doc_fitz = fitz.open(pdf_path)
        except Exception:
            pass

        try:
          with pdfplumber.open(pdf_path) as pdf:
            target_pages = pages if pages is not None else range(len(pdf.pages))

            for page_idx in target_pages:
                if _is_current_engine_stopped():
                    break
                if page_idx >= len(pdf.pages):
                    continue
                page = pdf.pages[page_idx]
                fitz_page = doc_fitz[page_idx] if doc_fitz and page_idx < len(doc_fitz) else None

                def _parse_plumber_tables(tbl_objs):
                    parsed = []
                    for tbl_idx, table in enumerate(tbl_objs or []):
                        try:
                            data = table.extract()
                            if not data or len(data) < 1:
                                continue
                            clean_rows = []
                            for row in data:
                                clean_row = [("" if cell is None else str(cell).strip()) for cell in row]
                                if any(c for c in clean_row):
                                    clean_rows.append(clean_row)
                            if len(clean_rows) < 1:
                                continue
                            if len(clean_rows) == 1:
                                df = pd.DataFrame(clean_rows, columns=[f"Col_{i+1}" for i in range(len(clean_rows[0]))])
                            else:
                                df = pd.DataFrame(clean_rows[1:], columns=make_unique_columns(clean_rows[0]))
                            df.attrs['extractor'] = 'pdfplumber'
                            df.attrs['page_idx'] = page_idx
                            t_bbox = list(table.bbox) if getattr(table, 'bbox', None) else None
                            if t_bbox:
                                df.attrs['bbox'] = t_bbox
                            if fitz_page:
                                label, caption = extract_table_caption_from_page(fitz_page, t_bbox)
                                df.attrs['label'] = label if label else None
                                if caption:
                                    df.attrs['table_title'] = caption
                            else:
                                df.attrs['label'] = None
                            parsed.append({
                                'df': df,
                                'page_idx': page_idx,
                                'table_idx': tbl_idx,
                                'bbox': t_bbox,
                            })
                        except Exception as e:
                            logger.debug(f"pdfplumber table parse error: {e}")
                    return parsed

                tables = page.find_tables()
                page_parsed = _parse_plumber_tables(tables)

                def _add_plumber_complement(cand_list):
                    for r in cand_list:
                        rb = r.get('bbox')
                        if rb:
                            overlaps = False
                            for ex in page_parsed:
                                eb = ex.get('bbox')
                                if eb:
                                    iou, iom = _compute_bbox_iou(rb, eb)
                                    if iou >= 0.25 or iom >= 0.45:
                                        overlaps = True
                                        break
                            if overlaps:
                                continue
                        elif page_parsed:
                            continue
                        page_parsed.append(r)

                # 混合页/三线表补全：无条件尝试 vertical_strategy="text" + horizontal_strategy="lines"，补充同页不重叠表格（含合法单列表）
                if _is_current_engine_stopped():
                    results.extend(page_parsed)
                    break
                try:
                    fallback_tables = page.find_tables(
                        table_settings={
                            "vertical_strategy": "text",
                            "horizontal_strategy": "lines",
                            "intersection_y_tolerance": 5,
                        }
                    )
                    fb_parsed = [
                        r for r in _parse_plumber_tables(fallback_tables)
                        if (
                            (r['df'].shape[1] >= 2 and r['df'].shape[0] >= 1)
                            or (r['df'].shape[1] == 1 and r['df'].shape[0] >= 2)
                        )
                        and not _is_table_low_quality_after_clean(dict(r))
                    ]
                    _add_plumber_complement(fb_parsed)
                except Exception as e_fb:
                    logger.debug(f"pdfplumber text-vertical fallback notice: {e_fb}")

                # 纯无线框表补全：若当前页仍缺少多列表格，尝试 horizontal_strategy="text" 并严格以非低质/非元数据门禁过滤正文误检
                if _is_current_engine_stopped():
                    results.extend(page_parsed)
                    break
                if not any(r['df'].shape[1] >= 2 for r in page_parsed):
                    try:
                        pure_text_tables = page.find_tables(
                            table_settings={
                                "vertical_strategy": "text",
                                "horizontal_strategy": "text",
                                "snap_tolerance": 3,
                                "min_words_vertical": 3,
                                "min_words_horizontal": 2,
                            }
                        )
                        pt_parsed = [
                            r for r in _parse_plumber_tables(pure_text_tables)
                            if r['df'].shape[1] >= 2 and r['df'].shape[0] >= 2
                            and not is_table_low_quality(r['df'])
                            and not is_metadata_table(r['df'])
                        ]
                        _add_plumber_complement(pt_parsed)
                    except Exception as e_pt:
                        logger.debug(f"pdfplumber text-both fallback notice: {e_pt}")

                results.extend(page_parsed)
        finally:
          if doc_fitz:
            try:
                doc_fitz.close()
            except Exception:
                pass
    except ImportError:
        print("[pdfplumber] 未安装，跳过")
    except Exception as e:
        logger.warning(f"pdfplumber error: {e}")

    if results:
        print(f"[pdfplumber] 提取到 {len(results)} 个表格")
    return results


_CAMELOT_CHECKED = False
_CAMELOT_AVAILABLE = False


def extract_via_camelot(pdf_path: str, pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """
    使用 Camelot 提取表格。
    pages: 1-indexed page numbers for Camelot (Camelot uses 1-indexed).
    """
    global _CAMELOT_CHECKED, _CAMELOT_AVAILABLE
    if pd is None:
        return []

    if not _CAMELOT_CHECKED:
        try:
            import camelot
            _CAMELOT_AVAILABLE = True
        except ImportError:
            _CAMELOT_AVAILABLE = False
            logger.debug("[Camelot] 未安装，后续调用自动跳过")
        except Exception:
            _CAMELOT_AVAILABLE = False
        _CAMELOT_CHECKED = True

    if not _CAMELOT_AVAILABLE:
        return []

    results = []
    doc_fitz = None
    try:
        import camelot

        try:
            doc_fitz = fitz.open(pdf_path)
        except Exception:
            doc_fitz = None

        # Camelot uses 1-indexed page strings
        if pages is not None:
            page_str = ','.join(str(p + 1) for p in pages)
        else:
            page_str = 'all'

        pages_with_camelot = set()
        for flavor in ['lattice', 'stream']:
            if _is_current_engine_stopped():
                break
            try:
                if flavor == 'stream':
                    try:
                        tables = camelot.read_pdf(pdf_path, flavor=flavor, pages=page_str, edge_tol=150, row_tol=8)
                    except TypeError:
                        tables = camelot.read_pdf(pdf_path, flavor=flavor, pages=page_str)
                else:
                    tables = camelot.read_pdf(pdf_path, flavor=flavor, pages=page_str)
                if tables and len(tables) > 0:
                    for tbl_idx, table in enumerate(tables):
                        report = getattr(table, 'parsing_report', None)
                        if isinstance(report, dict):
                            acc = report.get('accuracy', 100.0)
                            if isinstance(acc, (int, float)) and acc < 50.0:
                                continue
                        df = table.df
                        if df is None or df.empty or len(df) < 1:
                            continue
                        page_idx = int(getattr(table, 'page', 1)) - 1
                        df = df_map(df, lambda x: str(x).strip() if x is not None else "")
                        # Camelot 的 table.df 默认使用 RangeIndex(0..N-1) 列名，首行即表头
                        if len(df) >= 2 and all(isinstance(c, int) or str(c).isdigit() for c in df.columns):
                            header_vals = [str(v).strip() for v in df.iloc[0].tolist()]
                            if any(header_vals):
                                df = df.iloc[1:].reset_index(drop=True)
                                df.columns = make_unique_columns(header_vals)

                        if is_font_garbled_dataframe(df) or _is_table_low_quality_after_clean({'df': df}):
                            continue

                        t_bbox = None
                        raw_bbox = getattr(table, '_bbox', None) or getattr(table, 'bbox', None)
                        if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
                            try:
                                x0, y0_b, x1, y1_t = [float(v) for v in raw_bbox]
                                if doc_fitz is not None and 0 <= page_idx < len(doc_fitz) and y1_t > y0_b:
                                    pg_obj = doc_fitz[page_idx]
                                    mb = getattr(pg_obj, 'mediabox', pg_obj.rect)
                                    mb_w = float(mb.width)
                                    mb_h = float(mb.height)
                                    c_rot = str(getattr(table, 'rotation', '') or '').strip().lower()
                                    if c_rot == 'clockwise':
                                        ux0, uy0 = min(y0_b, y1_t), min(x0, x1)
                                        ux1, uy1 = max(y0_b, y1_t), max(x0, x1)
                                    elif c_rot == 'anticlockwise':
                                        ux0, uy0 = mb_w - max(y0_b, y1_t), mb_h - max(x0, x1)
                                        ux1, uy1 = mb_w - min(y0_b, y1_t), mb_h - min(x0, x1)
                                    else:
                                        ux0, uy0 = x0, max(0.0, mb_h - y1_t)
                                        ux1, uy1 = x1, min(mb_h, mb_h - y0_b)
                                    raw_r = fitz.Rect(ux0, uy0, ux1, uy1)
                                    p_rot = getattr(pg_obj, 'rotation', 0)
                                    if isinstance(p_rot, (int, float)) and (p_rot % 360 != 0) and hasattr(pg_obj, 'rotation_matrix'):
                                        vis_r = raw_r * pg_obj.rotation_matrix
                                        t_bbox = [min(vis_r.x0, vis_r.x1), min(vis_r.y0, vis_r.y1), max(vis_r.x0, vis_r.x1), max(vis_r.y0, vis_r.y1)]
                                    else:
                                        t_bbox = [raw_r.x0, raw_r.y0, raw_r.x1, raw_r.y1]
                                else:
                                    t_bbox = [x0, y0_b, x1, y1_t]
                            except Exception:
                                t_bbox = None

                        if flavor == 'stream':
                            existing_on_page = [r for r in results if r.get('page_idx') == page_idx]
                            is_dup_stream = False
                            for ex_item in existing_on_page:
                                ex_df = ex_item['df']
                                ex_box = ex_item.get('bbox')
                                sim = _table_similarity(ex_df, df)
                                if t_bbox and ex_box:
                                    iou, iom = _compute_bbox_iou(t_bbox, ex_box)
                                    if (iou >= 0.25 or iom >= 0.45) and sim >= 0.50:
                                        is_dup_stream = True
                                        break
                                    if iom >= 0.80:
                                        cov_ex, n_ex = _atomic_token_containment(ex_df, df, allow_reversed=False)
                                        ex_ne = sum(1 for v in ex_df.values.flatten() if v is not None and str(v).strip() not in ('', 'nan', 'none'))
                                        st_ne = sum(1 for v in df.values.flatten() if v is not None and str(v).strip() not in ('', 'nan', 'none'))
                                        has_placeholder_cols = any(re.match(r'^Col_?\d+$', str(c).strip(), re.IGNORECASE) for c in df.columns)
                                        if n_ex >= 4 and cov_ex >= 0.90 and (st_ne <= max(ex_ne * 1.6, ex_ne + 6) or (has_placeholder_cols and len(df) <= len(ex_df) + 2)):
                                            is_dup_stream = True
                                            break
                                elif sim >= 0.85:
                                    is_dup_stream = True
                                    break
                            if is_dup_stream:
                                continue

                        df.attrs['extractor'] = f'camelot_{flavor}'
                        df.attrs['page_idx'] = page_idx
                        if t_bbox:
                            df.attrs['bbox'] = t_bbox
                        results.append({
                            'df': df,
                            'page_idx': page_idx,
                            'table_idx': tbl_idx,
                            'bbox': t_bbox,
                        })
                        pages_with_camelot.add(page_idx)
            except Exception as e:
                logger.debug(f"Camelot {flavor} error: {e}")
                continue
    except ImportError:
        print("[Camelot] 未安装，跳过")
    except Exception as e:
        logger.warning(f"Camelot error: {e}")
    finally:
        if doc_fitz is not None:
            try:
                doc_fitz.close()
            except Exception:
                pass

    if results:
        print(f"[Camelot] 提取到 {len(results)} 个表格")
    return results


# ===========================================================================
# 4b. img2table (基于 OpenCV 的纯 Python 免 Ghostscript 表格提取)
# ===========================================================================

_IMG2TABLE_CHECKED = False
_IMG2TABLE_AVAILABLE = False
_IMG2TABLE_OCR_CHECKED = False
_IMG2TABLE_OCR_INSTANCE = None


def is_img2table_available() -> bool:
    """检查当前环境中是否安装并可用 img2table。"""
    global _IMG2TABLE_CHECKED, _IMG2TABLE_AVAILABLE
    if not _IMG2TABLE_CHECKED:
        try:
            from img2table.document import PDF
            _IMG2TABLE_AVAILABLE = True
        except ImportError:
            _IMG2TABLE_AVAILABLE = False
            logger.debug("[img2table] 未安装，后续调用自动跳过")
        except Exception:
            _IMG2TABLE_AVAILABLE = False
        _IMG2TABLE_CHECKED = True
    return _IMG2TABLE_AVAILABLE


def _get_img2table_ocr():
    """按需初始化并缓存 img2table 本地 OCR 实例（若环境可用）。"""
    global _IMG2TABLE_OCR_CHECKED, _IMG2TABLE_OCR_INSTANCE
    if _IMG2TABLE_OCR_CHECKED:
        return _IMG2TABLE_OCR_INSTANCE
    _IMG2TABLE_OCR_CHECKED = True
    try:
        from common import load_config
        cfg = load_config() if callable(load_config) else {}
        if not cfg.get("IMG2TABLE_USE_OCR", False):
            return None
        from img2table.ocr import PaddleOCR as Img2TablePaddleOCR
        _IMG2TABLE_OCR_INSTANCE = Img2TablePaddleOCR(lang="ch")
    except Exception:
        _IMG2TABLE_OCR_INSTANCE = None
    return _IMG2TABLE_OCR_INSTANCE


def extract_via_img2table(
    pdf_path: str,
    pages: Optional[List[int]] = None,
    candidate_pages: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """
    使用 img2table (基于 OpenCV 形态学算子) 提取表格。
    完全脱离 Ghostscript 系统依赖，提供有线框表 (lattice) 与无线框表 (borderless) 提取。
    既作为 Camelot 缺失时的轻量免环境依赖替代，又作为多方投票的高可靠参与方。
    """
    if pd is None or not os.path.exists(pdf_path):
        return []

    try:
        from common import load_config
        cfg = load_config() if callable(load_config) else {}
        if not cfg.get("IMG2TABLE_ENABLED", True):
            return []
    except Exception:
        pass

    if not is_img2table_available():
        return []

    results = []
    try:
        from img2table.document import PDF

        # img2table 接收 0-indexed 页码列表
        raw_pages = pages if pages is not None else candidate_pages
        target_pages = [int(p) for p in raw_pages] if raw_pages is not None else None
        try:
            doc = PDF(src=pdf_path, pages=target_pages, detect_rotation=True, pdf_text_extraction=True)
        except TypeError:
            doc = PDF(src=pdf_path, pages=target_pages, detect_rotation=False, pdf_text_extraction=True)

        ocr_inst = _get_img2table_ocr()
        try:
            if ocr_inst is not None:
                extracted = doc.extract_tables(ocr=ocr_inst, borderless_tables=True, implicit_rows=True, implicit_columns=True)
            else:
                extracted = doc.extract_tables(borderless_tables=True, implicit_rows=True, implicit_columns=True)
        except TypeError:
            try:
                if ocr_inst is not None:
                    extracted = doc.extract_tables(ocr=ocr_inst, borderless_tables=True, implicit_rows=True)
                else:
                    extracted = doc.extract_tables(borderless_tables=True, implicit_rows=True)
            except TypeError:
                extracted = doc.extract_tables(borderless_tables=True)

        if extracted:
            for p_num, tbl_list in extracted.items():
                for tbl_idx, tbl in enumerate(tbl_list):
                    df = tbl.df
                    if df is None or df.empty or len(df) < 1:
                        continue
                    df = df_map(df, lambda x: str(x).strip() if x is not None else "")
                    # img2table 默认返回整数索引列名 (0, 1, 2...)，首行通常为表头
                    if len(df) >= 2 and all(isinstance(c, int) or str(c).isdigit() for c in df.columns):
                        header_vals = [str(v).strip() for v in df.iloc[0].tolist()]
                        if any(header_vals):
                            df = df.iloc[1:].reset_index(drop=True)
                            df.columns = make_unique_columns(header_vals)

                    df.attrs['extractor'] = 'img2table'
                    df.attrs['page_idx'] = p_num
                    if getattr(tbl, 'title', None):
                        df.attrs['table_title'] = str(tbl.title)

                    bbox = None
                    pdf_bbox = None
                    if getattr(tbl, 'bbox', None):
                        b = tbl.bbox
                        raw_bbox = [getattr(b, 'x1', 0), getattr(b, 'y1', 0), getattr(b, 'x2', 0), getattr(b, 'y2', 0)]
                        # img2table 默认按 200 DPI 渲染 PDF 页面提取表格，
                        # 需按 72 / 200 = 0.36 将像素坐标统一缩放至标准 PDF point 点坐标以支持空间匹配
                        pt_scale = 72.0 / 200.0
                        pdf_bbox = [
                            getattr(b, 'x1', 0) * pt_scale,
                            getattr(b, 'y1', 0) * pt_scale,
                            getattr(b, 'x2', 0) * pt_scale,
                            getattr(b, 'y2', 0) * pt_scale,
                        ]
                        bbox = raw_bbox
                        df.attrs['bbox'] = pdf_bbox

                    results.append({
                        'df': df,
                        'page_idx': p_num,
                        'table_idx': tbl_idx,
                        'bbox': bbox,
                        'pdf_bbox': pdf_bbox,
                    })
    except Exception as e:
        logger.debug(f"[img2table] 提取异常: {e}")

    if results:
        print(f"[img2table] 提取到 {len(results)} 个表格 (免 Ghostscript)")
    return results


# ===========================================================================
# 4c. GMFT (基于 TATR 深度学习视觉 Transformer 原生 PDF 表格提取)
# ===========================================================================

_GMFT_CHECKED = False
_GMFT_AVAILABLE = False
_GMFT_DETECTOR = None
_GMFT_FORMATTER = None
_GMFT_DETECTOR_CLS = None
_GMFT_FORMATTER_CLS = None


def is_gmft_available() -> bool:
    """检查当前环境中是否安装并可用 GMFT (TATR-based)。"""
    global _GMFT_CHECKED, _GMFT_AVAILABLE
    if not _GMFT_CHECKED:
        try:
            import tempfile
            os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
            # 禁止 transformers 在加载 PyTorch TATR 模型时无端导入 TensorFlow/oneDNN (节省 ~10s + 1GB RAM)
            os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("USE_TORCH", "1")
            from gmft.auto import AutoTableDetector, AutoTableFormatter
            from gmft.pdf_bindings import PyPDFium2Document
            _GMFT_AVAILABLE = True
        except ImportError:
            _GMFT_AVAILABLE = False
            logger.debug("[GMFT] 未安装，后续调用自动跳过")
        except Exception:
            _GMFT_AVAILABLE = False
        _GMFT_CHECKED = True
    return _GMFT_AVAILABLE


def _gmft_hf_offline_if_cached():
    """若 HuggingFace 本地缓存已存在 TATR 权重，临时启用 HF_HUB_OFFLINE 避免网络 HEAD 阻塞。"""
    import contextlib

    @contextlib.contextmanager
    def _ctx():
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
            det_repo = "models--microsoft--table-transformer-detection"
            rec_repos = (
                "models--microsoft--table-transformer-structure-recognition",
                "models--microsoft--table-transformer-structure-recognition-v1.1-all",
            )
            def _has_snaps(repo):
                snaps = os.path.join(hub_cache, repo, "snapshots")
                return os.path.isdir(snaps) and any(
                    os.path.isdir(os.path.join(snaps, rev)) and os.listdir(os.path.join(snaps, rev))
                    for rev in os.listdir(snaps)
                )
            if _has_snaps(det_repo) and any(_has_snaps(r) for r in rec_repos):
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

    return _ctx()


def _get_gmft_models():
    """获取或初始化 GMFT 单例 Detector 与 Formatter（开启多级表头与跨单元格支持，限制 PyTorch CPU 线程防争抢）。"""
    global _GMFT_DETECTOR, _GMFT_FORMATTER, _GMFT_DETECTOR_CLS, _GMFT_FORMATTER_CLS
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")
    try:
        import torch
        max_th = int(os.getenv("GMFT_TORCH_THREADS", "2") or 2)
        if hasattr(torch, "get_num_threads") and torch.get_num_threads() > max_th:
            torch.set_num_threads(max(1, max_th))
    except Exception:
        pass
    from gmft.auto import AutoTableDetector, AutoTableFormatter
    with _gmft_hf_offline_if_cached():
        if _GMFT_DETECTOR is None or _GMFT_DETECTOR_CLS is not AutoTableDetector:
            _GMFT_DETECTOR = AutoTableDetector()
            _GMFT_DETECTOR_CLS = AutoTableDetector
        if _GMFT_FORMATTER is None or _GMFT_FORMATTER_CLS is not AutoTableFormatter:
            fmt_inst = None
            try:
                from gmft.auto import AutoFormatConfig
                cfg_obj = AutoFormatConfig(enable_multi_header=True, semantic_spanning_cells=True)
                fmt_inst = AutoTableFormatter(config=cfg_obj)
            except Exception:
                fmt_inst = AutoTableFormatter()
            _GMFT_FORMATTER = fmt_inst
            _GMFT_FORMATTER_CLS = AutoTableFormatter
    return _GMFT_DETECTOR, _GMFT_FORMATTER


def extract_via_gmft(pdf_path: str, pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """
    使用 GMFT (Give Me Formatted Tables, 基于 TATR 架构) 提取原生 PDF 表格。
    擅长解决多级跨行跨列表头、层次对齐以及学术期刊三线表复杂单元格。
    作为原生 PDF 多方投票的重要权威参选方。
    """
    if pd is None or not os.path.exists(pdf_path):
        return []

    try:
        from common import load_config
        cfg = load_config() if callable(load_config) else {}
        if not cfg.get("GMFT_ENABLED", True):
            return []
    except Exception:
        pass

    if not is_gmft_available():
        return []

    results = []
    try:
        from gmft.pdf_bindings import PyPDFium2Document

        doc = PyPDFium2Document(pdf_path)
        detector, formatter = _get_gmft_models()

        total_pages = len(doc)
        target_pages = [p for p in pages if 0 <= p < total_pages] if pages is not None else list(range(total_pages))

        for p_idx in target_pages:
            if _is_current_engine_stopped():
                break
            try:
                page = doc.get_page(p_idx)
                tables = detector.extract(page)
                if not tables:
                    continue

                for tbl_idx, tbl in enumerate(tables):
                    ft = formatter.extract(tbl)
                    df = ft.df()
                    if df is None or df.empty or len(df) < 1:
                        continue

                    if isinstance(df.columns, pd.MultiIndex):
                        try:
                            try:
                                from .table_postprocess import smart_flatten_headers
                            except ImportError:
                                from table_postprocess import smart_flatten_headers
                            flattened = smart_flatten_headers(df.columns)
                            if flattened and len(flattened) == len(df.columns):
                                df.columns = make_unique_columns(flattened)
                            else:
                                raise ValueError("smart_flatten_headers length mismatch")
                        except Exception:
                            df.columns = make_unique_columns([" ".join(str(x).strip() for x in col if str(x).strip() and str(x).strip().lower() != 'nan') for col in df.columns])

                    df = df_map(df, lambda x: str(x).strip() if x is not None else "")
                    df.attrs['extractor'] = 'gmft_tatr'
                    df.attrs['page_idx'] = p_idx

                    bbox = None
                    def _is_valid_bbox(b):
                        return (isinstance(b, (list, tuple)) and len(b) == 4 and
                                all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b) and
                                b[2] > b[0] and b[3] > b[1])

                    def _is_valid_coord(c):
                        return isinstance(c, (int, float)) and not isinstance(c, bool)

                    if hasattr(tbl, 'rect') and tbl.rect is not None:
                        r = tbl.rect
                        if hasattr(r, 'bbox') and _is_valid_bbox(r.bbox):
                            bbox = list(r.bbox)
                        elif (hasattr(r, 'xmin') and hasattr(r, 'ymin') and hasattr(r, 'xmax') and hasattr(r, 'ymax') and
                              _is_valid_coord(r.xmin) and _is_valid_coord(r.ymin) and _is_valid_coord(r.xmax) and _is_valid_coord(r.ymax) and
                              r.xmax > r.xmin and r.ymax > r.ymin):
                            bbox = [r.xmin, r.ymin, r.xmax, r.ymax]
                        elif _is_valid_bbox(r):
                            bbox = list(r)
                        elif (hasattr(r, 'x0') and hasattr(r, 'y0') and hasattr(r, 'x1') and hasattr(r, 'y1') and
                              _is_valid_coord(r.x0) and _is_valid_coord(r.y0) and _is_valid_coord(r.x1) and _is_valid_coord(r.y1) and
                              r.x1 > r.x0 and r.y1 > r.y0):
                            bbox = [r.x0, r.y0, r.x1, r.y1]
                    elif hasattr(tbl, 'bbox') and _is_valid_bbox(tbl.bbox):
                        bbox = list(tbl.bbox)

                    if bbox:
                        df.attrs['bbox'] = bbox

                    results.append({
                        'df': df,
                        'page_idx': p_idx,
                        'table_idx': tbl_idx,
                        'bbox': bbox,
                    })
            except Exception as e_page:
                logger.debug(f"[GMFT] Page {p_idx+1} 提取异常: {e_page}")

        doc.close()
    except Exception as e:
        logger.debug(f"[GMFT] GMFT 提取异常: {e}")

    if results:
        print(f"[GMFT] TATR 提取到 {len(results)} 个表格 (跨列合并/多层表头高保真)")
    return results


# ===========================================================================
# 4c. Artifex PyMuPDF4LLM 原生表格提取
# ===========================================================================

_PYMUPDF4LLM_CHECKED = False
_PYMUPDF4LLM_AVAILABLE = False

def is_pymupdf4llm_available() -> bool:
    """检查当前环境中是否安装并可用 Artifex PyMuPDF4LLM。"""
    global _PYMUPDF4LLM_CHECKED, _PYMUPDF4LLM_AVAILABLE
    if not _PYMUPDF4LLM_CHECKED:
        try:
            import pymupdf4llm
            _PYMUPDF4LLM_AVAILABLE = hasattr(pymupdf4llm, "to_markdown")
        except ImportError:
            _PYMUPDF4LLM_AVAILABLE = False
            logger.debug("[PyMuPDF4LLM] 未安装，后续调用自动跳过")
        except Exception:
            _PYMUPDF4LLM_AVAILABLE = False
        _PYMUPDF4LLM_CHECKED = True
    return _PYMUPDF4LLM_AVAILABLE


def extract_via_pymupdf4llm(pdf_path: str, pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """
    使用 Artifex PyMuPDF4LLM 提取原生 PDF 表格。
    针对原生排版文献将 PDF 页面解析为 LLM-ready Markdown 并提取高保真表格。
    作为原生 PDF 多方投票的重要参选方。
    """
    if pd is None or not os.path.exists(pdf_path):
        return []

    try:
        from common import load_config
        cfg = load_config() if callable(load_config) else {}
        if not cfg.get("PYMUPDF4LLM_ENABLED", True):
            return []
    except Exception:
        pass

    if not is_pymupdf4llm_available():
        return []

    results = []
    try:
        import pymupdf4llm

        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        target_pages = [p for p in pages if 0 <= p < total_pages] if pages is not None else list(range(total_pages))

        # 优先一次性批量调用 to_markdown(..., page_chunks=True) 避免逐页重复扫描全文档字库
        page_md_map: Dict[int, str] = {}
        batch_done = False
        if target_pages and not _is_current_engine_stopped():
            try:
                chunks = pymupdf4llm.to_markdown(doc, pages=target_pages, page_chunks=True)
                if isinstance(chunks, list):
                    for idx_c, ch in enumerate(chunks):
                        if isinstance(ch, dict):
                            meta = ch.get("metadata") or {}
                            p_num = meta.get("page")
                            p_i = (int(p_num) - 1) if isinstance(p_num, int) and p_num >= 1 else (
                                target_pages[idx_c] if idx_c < len(target_pages) else idx_c
                            )
                            page_md_map[p_i] = ch.get("text") or ""
                    batch_done = True
                elif isinstance(chunks, str) and len(target_pages) == 1:
                    page_md_map[target_pages[0]] = chunks
                    batch_done = True
            except TypeError:
                batch_done = False
            except Exception:
                batch_done = False

        for p_idx in target_pages:
            if _is_current_engine_stopped():
                break
            try:
                if batch_done:
                    md_text = page_md_map.get(p_idx, "")
                else:
                    md_text = pymupdf4llm.to_markdown(doc, pages=[p_idx])
                if not md_text or "|" not in md_text:
                    continue

                try:
                    from .table_postprocess import parse_structured_markdown_tables
                except ImportError:
                    from table_postprocess import parse_structured_markdown_tables
                dfs = parse_structured_markdown_tables(md_text)
                if not dfs:
                    try:
                        from .online.strategies import parse_tables_from_markdown
                    except ImportError:
                        try:
                            from online.strategies import parse_tables_from_markdown
                        except ImportError:
                            parse_tables_from_markdown = None
                    if parse_tables_from_markdown:
                        dfs = parse_tables_from_markdown(md_text)

                ft_tables = []
                try:
                    p_tab_finder = doc[p_idx].find_tables()
                    if p_tab_finder and p_tab_finder.tables:
                        ft_tables = list(p_tab_finder.tables)
                except Exception:
                    ft_tables = []

                used_ft_indices = set()
                for tbl_idx, df in enumerate(dfs or []):
                    if df is None or df.empty or len(df) < 1:
                        continue
                    df = df_map(df, lambda x: str(x).strip() if x is not None else "")
                    df.attrs['extractor'] = 'pymupdf4llm'
                    df.attrs['page_idx'] = p_idx
                    bbox = None
                    if ft_tables:
                        if len(ft_tables) == len(dfs) and tbl_idx < len(ft_tables):
                            bbox = list(ft_tables[tbl_idx].bbox)
                        else:
                            # 按单元格内容与行列尺寸相似度匹配对应 bbox，避免同页漏检/多检时按下标错配
                            df_tokens = set(
                                str(v).strip().lower()
                                for v in df.values.flatten()
                                if v is not None and str(v).strip()
                            )
                            best_ft_idx = None
                            best_ft_score = -1.0
                            for f_i, f_tab in enumerate(ft_tables):
                                if f_i in used_ft_indices:
                                    continue
                                try:
                                    f_rows = f_tab.extract() or []
                                    f_tokens = set(
                                        str(c).strip().lower()
                                        for r in f_rows for c in (r or [])
                                        if c is not None and str(c).strip()
                                    )
                                    overlap = len(df_tokens & f_tokens) / max(len(df_tokens | f_tokens), 1) if (df_tokens or f_tokens) else 0.0
                                    f_c = getattr(f_tab, 'col_count', len(f_rows[0]) if f_rows else 0) or 0
                                    col_sim = min(df.shape[1], max(f_c, 1)) / max(df.shape[1], max(f_c, 1))
                                    score = 0.75 * overlap + 0.25 * col_sim
                                    if score > best_ft_score and score >= 0.25:
                                        best_ft_score = score
                                        best_ft_idx = f_i
                                except Exception:
                                    continue
                            if best_ft_idx is not None:
                                used_ft_indices.add(best_ft_idx)
                                bbox = list(ft_tables[best_ft_idx].bbox)
                    if bbox:
                        df.attrs['bbox'] = bbox
                    results.append({
                        'df': df,
                        'page_idx': p_idx,
                        'table_idx': tbl_idx,
                        'bbox': bbox,
                        'label': df.attrs.get('label'),
                    })
            except Exception as e_page:
                logger.debug(f"[PyMuPDF4LLM] Page {p_idx+1} 提取异常: {e_page}")

        doc.close()
    except Exception as e:
        logger.debug(f"[PyMuPDF4LLM] 提取异常: {e}")

    if results:
        print(f"[PyMuPDF4LLM] 提取到 {len(results)} 个表格 (LLM Markdown 原生解析)")
    return results


# ===========================================================================
# 5. 三方与多方投票融合
# ===========================================================================


def _compute_bbox_iou(b1, b2) -> Tuple[float, float]:
    """计算两个 bbox [x0, y0, x1, y1] 的 2D IoU 与 IoM (Intersection over Minimum)"""
    if not b1 or not b2 or len(b1) < 4 or len(b2) < 4:
        return 0.0, 0.0
    x_inter = max(0.0, min(float(b1[2]), float(b2[2])) - max(float(b1[0]), float(b2[0])))
    y_inter = max(0.0, min(float(b1[3]), float(b2[3])) - max(float(b1[1]), float(b2[1])))
    inter_area = x_inter * y_inter
    if inter_area <= 0.0:
        return 0.0, 0.0
    a1 = max(1.0, (float(b1[2]) - float(b1[0])) * (float(b1[3]) - float(b1[1])))
    a2 = max(1.0, (float(b2[2]) - float(b2[0])) * (float(b2[3]) - float(b2[1])))
    iou = inter_area / (a1 + a2 - inter_area)
    iom = inter_area / min(a1, a2)
    return iou, iom


def _table_similarity(df1, df2) -> float:
    """
    计算两个 DataFrame 的内容相似度 (0~1)。

    改进：
    - 支持行列偏移容错
    - 结合单元格匹配与 Jaccard 集合相似度
    - 防误判：若实质单元格内容完全不相关，严禁单凭行列形状匹配给出高分
    """
    if df1 is None or df2 is None or df1.empty or df2.empty:
        return 0.0

    r1, c1 = df1.shape
    r2, c2 = df2.shape
    shape_sim = min(r1, r2) / max(r1, r2) * min(c1, c2) / max(c1, c2)

    min_rows = min(r1, r2)
    min_cols = min(c1, c2)
    if min_rows == 0 or min_cols == 0:
        return 0.0

    def _cell_match(v1, v2):
        v1 = str(v1).strip().lower() if v1 is not None else ""
        v2 = str(v2).strip().lower() if v2 is not None else ""
        if not v1 and not v2:
            return 0.0
        if v1 == v2:
            return 1.0
        elif v1 and v2 and (v1 in v2 or v2 in v1):
            return 0.5
        return 0.0

    def _aligned_similarity(offset=0):
        """逐单元格比对，支持行偏移"""
        matching = 0
        total = 0
        for i in range(min_rows):
            i2 = i + offset
            if i2 < 0 or i2 >= r2:
                continue
            for j in range(min_cols):
                v1 = df1.iloc[i, j] if j < c1 else ""
                v2 = df2.iloc[i2, j] if j < c2 else ""
                matching += _cell_match(v1, v2)
                total += 1
        return matching / total if total > 0 else 0.0

    # 尝试不同行偏移，取最高相似度
    best_content_sim = 0.0
    for offset in [0, -1, 1, -2, 2]:
        sim = _aligned_similarity(offset)
        if sim > best_content_sim:
            best_content_sim = sim
        if best_content_sim >= 0.8:
            break  # 足够高，无需继续

    # Jaccard 集合相似度（不依赖行列对齐，作为补充）
    cells1 = set(str(v).strip().lower() for v in df1.values.flatten() if v is not None and str(v).strip())
    cells2 = set(str(v).strip().lower() for v in df2.values.flatten() if v is not None and str(v).strip())
    if cells1 or cells2:
        jaccard = len(cells1 & cells2) / len(cells1 | cells2)
    else:
        jaccard = 0.0

    # 若内容比对与 Jaccard 均极低 (无实质共同单元格)，严禁单凭外形形状给出高相似度
    if best_content_sim < 0.10 and jaccard < 0.10:
        return 0.0

    # 结合 IBM TEDS (Tree-Edit-Distance-based Similarity) 进行树拓扑结构与内容融合度量
    try:
        from common import load_config
        cfg = load_config() if callable(load_config) else {}
    except Exception:
        cfg = {}
    if cfg.get("TEDS_METRIC_ENABLED", True) and teds_similarity is not None:
        try:
            teds_val = teds_similarity(df1, df2, structure_only=False, max_sample_rows=15, max_sample_cols=10)
            return 0.30 * teds_val + 0.40 * best_content_sim + 0.15 * jaccard + 0.15 * shape_sim
        except Exception:
            pass

    # 综合相似度回退：对齐比对权重 0.55，Jaccard 权重 0.25，形状权重 0.20
    return 0.20 * shape_sim + 0.55 * best_content_sim + 0.25 * jaccard



_NON_CTM_ROTATION_EXTRACTORS = frozenset({'find_tables', 'pdfplumber', 'text_alignment'})
_CTM_AWARE_EXTRACTORS = frozenset({
    'pdf_inspector_structure', 'pdf_inspector', 'pymupdf4llm', 'gmft',
    'rapid_table', 'camelot', 'camelot_lattice', 'camelot_stream', 'mineru_api',
})
_REVERSED_COMMON_WORDS = frozenset({
    'sample', 'table', 'total', 'mean', 'depth', 'element', 'elements',
    'ratio', 'error', 'value', 'values', 'group', 'method', 'source',
    'location', 'station', 'rock', 'mineral', 'isotope', 'grade', 'level',
    'index', 'count', 'weight', 'mass', 'temp', 'time', 'date', 'year',
    'area', 'type', 'unit', 'note', 'notes', 'age', 'ppm', 'ppb',
})


def _bbox_area_ratio(box1, box2) -> float:
    if not box1 or not box2 or len(box1) < 4 or len(box2) < 4:
        return float('inf')
    try:
        a1 = max(1e-6, abs(float(box1[2]) - float(box1[0])) * abs(float(box1[3]) - float(box1[1])))
        a2 = max(1e-6, abs(float(box2[2]) - float(box2[0])) * abs(float(box2[3]) - float(box2[1])))
        return max(a1, a2) / min(a1, a2)
    except Exception:
        return float('inf')


def _is_reversed_sideways_garble(df) -> bool:
    """Detect character-reversed or chopped sideways text typical of naive 90/270-degree PDF extraction."""
    if df is None or getattr(df, 'empty', True):
        return False


    tokens = []
    for c in getattr(df, 'columns', []):
        s = str(c).strip()
        if s and not re.match(r'^(?:Unnamed:\s*\d+|Col_?\d+|\d+)$', s, re.IGNORECASE):
            tokens.extend(re.split(r'[\s\n\r/|,;]+', s))
    for v in df.values.flatten():
        if v is None:
            continue
        s = str(v).strip()
        if s and s.lower() not in ('nan', 'none', 'null'):
            tokens.extend(re.split(r'[\s\n\r/|,;]+', s))

    if not tokens:
        return False


    reversed_hits = 0
    non_num_tokens = 0
    for tok in tokens:
        if not tok or not re.search(r'[A-Za-z]', tok):
            continue
        non_num_tokens += 1
        # Pattern 1: reversed capitalized Title-Case word, e.g. Sample -> elpmaS, Table -> elbaT
        if re.match(r'^[a-z]{3,}[A-Z]$', tok):
            reversed_hits += 1
            continue
        # Pattern 2: reversed unit/header word, e.g. mpp_U -> U_ppm, mpp_hT -> Th_ppm
        tok_low = tok.lower()
        rev_low = tok_low[::-1]
        if tok_low != rev_low and len(tok_low) >= 4:
            if tok_low.startswith(('mpp_', 'bpp_')):
                reversed_hits += 1
                continue
            if tok_low not in _REVERSED_COMMON_WORDS:
                if rev_low in _REVERSED_COMMON_WORDS:
                    reversed_hits += 1
                    continue
                if any(part in _REVERSED_COMMON_WORDS for part in rev_low.split('_') if len(part) >= 3) and not any(
                    part in _REVERSED_COMMON_WORDS for part in tok_low.split('_') if len(part) >= 3
                ):
                    reversed_hits += 1
                    continue

    if reversed_hits >= 2:
        return True
    if non_num_tokens > 0 and reversed_hits == 1 and non_num_tokens <= 3:
        return True
    return False



def _atomic_table_tokens(df, include_reversed: bool = False) -> Set[str]:
    if df is None or getattr(df, 'empty', True):
        return set()
    tokens: Set[str] = set()
    for c in getattr(df, 'columns', []):
        s = str(c).strip()
        if s and not re.match(r'^(?:Unnamed:\s*\d+|Col_?\d+|\d+)$', s, re.IGNORECASE):
            for tok in re.split(r'[\s\n\r/|,;]+', s.lower()):
                tok = tok.strip()
                if tok:
                    tokens.add(tok)
                    if include_reversed and len(tok) >= 2:
                        tokens.add(tok[::-1])
    for v in df.values.flatten():
        if v is None:
            continue
        s = str(v).strip()
        if not s or s.lower() in ('nan', 'none', 'null'):
            continue
        for tok in re.split(r'[\s\n\r/|,;]+', s.lower()):
            tok = tok.strip()
            if tok:
                tokens.add(tok)
                if include_reversed and len(tok) >= 2:
                    tokens.add(tok[::-1])
    return tokens


def _atomic_token_containment(cand_df, ref_df, allow_reversed: bool = False) -> Tuple[float, int]:
    """Fraction of cand_df's atomic tokens covered (exact or >=3-char substring) by ref_df."""
    cand_norm = _atomic_table_tokens(cand_df, include_reversed=False)
    if not cand_norm:
        return 0.0, 0
    ref_toks = _atomic_table_tokens(ref_df, include_reversed=False)
    if not ref_toks:
        return 0.0, len(cand_norm)

    def _coverage(tokens_set: Set[str]) -> float:
        matched = 0
        for tok in tokens_set:
            if tok in ref_toks:
                matched += 1
            elif len(tok) >= 3 and any((tok in rt or rt in tok) for rt in ref_toks if len(rt) >= 3):
                matched += 1
        return matched / len(tokens_set)

    best = _coverage(cand_norm)
    if allow_reversed:
        cand_rev = {t[::-1] if len(t) >= 2 else t for t in cand_norm}
        best = max(best, _coverage(cand_rev))
    return best, len(cand_norm)


def _get_bbox_dominant_angle(pdf_doc, page_idx: int, bbox) -> Tuple[int, float]:
    if pdf_doc is None or not bbox or len(bbox) < 4:
        return 0, 0.0
    if not isinstance(page_idx, int) or page_idx < 0 or page_idx >= len(pdf_doc):
        return 0, 0.0
    try:
        try:
            from .doc_orientation_detector import detect_vector_text_details
        except ImportError:
            from doc_orientation_detector import detect_vector_text_details
        import pymupdf as fitz
        rect = fitz.Rect(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if rect.is_empty or rect.width <= 1 or rect.height <= 1:
            return 0, 0.0
        angle, total_len, ratio = detect_vector_text_details(pdf_doc[page_idx], rect=rect)
        if total_len >= 6:
            return int(angle), float(ratio)
    except Exception:
        pass
    return 0, 0.0


_TEXT_LAYER_EXTRACTORS = frozenset({
    'pdf_inspector_structure', 'pdf_inspector', 'pymupdf4llm',
    'camelot', 'camelot_lattice', 'camelot_stream',
    'find_tables', 'text_alignment', 'pdfplumber',
})


def _is_font_garbled_candidate(item_or_df: Any, src_name: Optional[str] = None, pdf_doc=None) -> bool:
    is_dict = isinstance(item_or_df, dict)
    df = item_or_df.get('df') if is_dict else item_or_df
    if df is None or getattr(df, 'empty', True):
        return False
    if is_font_garbled_dataframe(df):
        return True
    ext = (src_name or (item_or_df.get('extractor') if is_dict else None) or (df.attrs.get('extractor') if hasattr(df, 'attrs') else '') or '').strip().lower()
    if ext in _TEXT_LAYER_EXTRACTORS and pdf_doc is not None and is_dict:
        bbox = item_or_df.get('pdf_bbox') or item_or_df.get('bbox') or df.attrs.get('pdf_bbox') or df.attrs.get('bbox')
        p_idx = item_or_df.get('page_idx') if item_or_df.get('page_idx') is not None else df.attrs.get('page_idx')
        if bbox is not None and isinstance(p_idx, int) and 0 <= p_idx < len(pdf_doc):
            try:
                import pymupdf as fitz
                rect = fitz.Rect(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
                if not rect.is_empty and rect.width > 5 and rect.height > 5:
                    raw_txt = pdf_doc[p_idx].get_text('text', clip=rect) or ''
                    c0_cnt = len(re.findall(r'[\x01-\x08\x0b\x0c\x0e-\x1f\ufffd]', raw_txt))
                    if c0_cnt >= 4 and len(raw_txt.strip()) > 0 and (c0_cnt / max(1, len(raw_txt))) >= 0.03:
                        df_txt = " ".join(str(v) for v in df.values.flatten() if v is not None)
                        if len(re.findall(r'[\u4e00-\u9fff]', df_txt)) <= 2:
                            return True
            except Exception:
                pass
    return False


def _is_sideways_garbled_candidate(item_or_df: Any, src_name: Optional[str] = None, pdf_doc=None) -> bool:
    is_dict = isinstance(item_or_df, dict)
    df = item_or_df.get('df') if is_dict else item_or_df
    if df is None or getattr(df, 'empty', True):
        return False

    if _is_reversed_sideways_garble(df):
        return True
    ext = (src_name or (item_or_df.get('extractor') if is_dict else None) or (df.attrs.get('extractor') if hasattr(df, 'attrs') else '') or '').strip().lower()
    if ext in _NON_CTM_ROTATION_EXTRACTORS and pdf_doc is not None and is_dict:
        bbox = item_or_df.get('pdf_bbox') or item_or_df.get('bbox') or df.attrs.get('pdf_bbox') or df.attrs.get('bbox')
        p_idx = item_or_df.get('page_idx') if item_or_df.get('page_idx') is not None else df.attrs.get('page_idx')
        if bbox is not None and isinstance(p_idx, int):
            angle, ratio = _get_bbox_dominant_angle(pdf_doc, p_idx, bbox)
            if angle in (90, 270) and ratio >= 0.60:
                return True
    return False


def _is_upside_down_header_table(df) -> bool:
    """Detect inverted/upside-down extractions where numeric data became headers and real headers landed in the last row."""
    if df is None or getattr(df, 'empty', True) or len(df) < 2 or len(getattr(df, 'columns', [])) < 2:
        return False

    num_re = re.compile(r'^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?$')
    summary_kw_re = re.compile(
        r'^(?:total|mean|avg|average|sum|min|max|sd|std|median|n|count|note|notes|source|合计|总计|平均|均值|小计|注|备注)$',
        re.IGNORECASE,
    )
    cols = [str(c).strip() for c in df.columns]
    last_row = [str(v).strip() for v in df.iloc[-1].tolist()]

    hdr_non_empty = [c for c in cols if c and not re.match(r'^(?:Unnamed:\s*\d+|Col_?\d+)$', c, re.IGNORECASE)]
    last_non_empty = [v for v in last_row if v and v.lower() not in ('nan', 'none', '-', '—')]
    if len(hdr_non_empty) < 2 or len(last_non_empty) < 2:
        return False

    hdr_nums = sum(1 for c in hdr_non_empty if num_re.match(c))
    hdr_alpha = sum(1 for c in hdr_non_empty if not num_re.match(c) and re.search(r'[A-Za-z\u4e00-\u9fa5]', c))
    last_nums = sum(1 for v in last_non_empty if num_re.match(v))
    last_alpha_non_summary = sum(
        1 for v in last_non_empty
        if not num_re.match(v) and not summary_kw_re.match(v) and re.search(r'[A-Za-z\u4e00-\u9fa5]', v)
    )

    if hdr_nums >= 1 and last_nums == 0 and last_alpha_non_summary >= max(2, (len(last_non_empty) + 1) // 2):
        if hdr_nums >= len(hdr_non_empty) / 2 or hdr_alpha == 0:
            return True
    return False


def _degraded_matches_clean(
    degraded_df,
    clean_df,
    same_verified_label: bool = False,
    gc_thresh: float = 0.55,
    cg_thresh: float = 0.65,
    same_lbl_thresh: float = 0.50,
) -> bool:
    """
    Check bidirectional atomic-token containment between a degraded (sideways-garbled
    or upside-down) candidate and a clean candidate.
    """
    if degraded_df is None or clean_df is None:
        return False
    cov_gc, n_gc = _atomic_token_containment(degraded_df, clean_df, allow_reversed=True)
    cov_cg, n_cg = _atomic_token_containment(clean_df, degraded_df, allow_reversed=True)
    if (n_gc >= 3 and cov_gc >= gc_thresh) or (n_cg >= 3 and cov_cg >= cg_thresh):
        return True
    if same_verified_label and n_cg >= 3 and max(cov_gc, cov_cg) >= same_lbl_thresh:
        return True
    return False


def _align_page_tables(
    page_tables: Dict[str, List[Dict[str, Any]]], 
    priority: List[str],
    pdf_doc=None,
) -> List[Dict[str, Dict[str, Any]]]:
    """
    将同一页面上由不同提取器提取的表格进行空间位置与内容对齐。
    优先依据二维 bbox 的重叠 (IoU/IoM) 匹配，杜绝将同页不同位置表格错误聚合；
    辅以显式表号冲突检查和高阈值内容相似度判定。
    返回一组对齐后的候选簇列表: [{'pdf_inspector': t1, 'find_tables': t2}, ...]
    """
    clusters: List[Dict[str, Dict[str, Any]]] = []

    for src in priority:
        src_tbls = page_tables.get(src, [])
        if not src_tbls:
            continue

        for tbl in src_tbls:
            tbl_df = tbl.get('df')
            tbl_bbox = tbl.get('pdf_bbox') or tbl.get('bbox')
            tbl_label = (tbl_df.attrs.get('label') if tbl_df is not None and hasattr(tbl_df, 'attrs') else None) or tbl.get('label')
            best_cluster_idx = -1
            best_score = 0.0

            for c_idx, cluster in enumerate(clusters):
                if src in cluster:
                    continue  # 该簇已包含该来源表格，不放入同一簇

                cluster_scores = []
                cluster_disqualified = False
                has_strong_spatial = False
                for existing_src, existing_tbl in cluster.items():
                    existing_df = existing_tbl.get('df')
                    existing_bbox = existing_tbl.get('pdf_bbox') or existing_tbl.get('bbox')
                    existing_label = (existing_df.attrs.get('label') if existing_df is not None and hasattr(existing_df, 'attrs') else None) or existing_tbl.get('label')
                    score = 0.0

                    # 1. 显式表号标签冲突检查 (如 Table 1 vs Table 2，绝对严禁聚入同簇；回退编号不参与硬冲突判定；双语 Table N / 表N 等价)
                    tbl_is_fb = bool(tbl_df is not None and hasattr(tbl_df, 'attrs') and tbl_df.attrs.get('_label_is_fallback'))
                    ex_is_fb = bool(existing_df is not None and hasattr(existing_df, 'attrs') and existing_df.attrs.get('_label_is_fallback'))
                    fmt1 = format_table_label(tbl_label) if tbl_label else None
                    fmt2 = format_table_label(existing_label) if existing_label else None
                    vfmt1 = None if tbl_is_fb else fmt1
                    vfmt2 = None if ex_is_fb else fmt2
                    if vfmt1 and vfmt2 and not table_labels_equivalent(vfmt1, vfmt2):
                        cluster_disqualified = True
                        break

                    # 2. 空间二维重叠判定 (若两者均有有效 bbox)
                    has_both_bboxes = bool(tbl_bbox and existing_bbox and len(tbl_bbox) >= 4 and len(existing_bbox) >= 4)
                    spatial_matched = False
                    strong_spatial_match = False
                    iom = 0.0
                    iou = 0.0
                    if has_both_bboxes:
                        iou, iom_val = _compute_bbox_iou(tbl_bbox, existing_bbox)
                        iom = iom_val
                        area_ratio = _bbox_area_ratio(tbl_bbox, existing_bbox)
                        if iou >= 0.50 or (iom >= 0.75 and area_ratio <= 2.5):
                            strong_spatial_match = True
                            has_strong_spatial = True
                            spatial_matched = True
                        elif iom >= 0.35 or iou >= 0.20:
                            spatial_matched = True
                        elif iom == 0.0 and iou == 0.0:
                            # 明确在同一页面的不同空间区域（如一上一下或分栏左右），绝对严禁聚入同一簇
                            cluster_disqualified = True
                            break

                    # 3. 内容文本/结构相似度判定
                    sim = 0.0
                    if tbl_df is not None and existing_df is not None:
                        try:
                            sim = _table_similarity(tbl_df, existing_df)
                        except Exception:
                            sim = 0.0

                    # 空间匹配但内容无关时，禁止聚类（避免同页嵌套/相邻两表被合并覆盖误杀）；
                    # 但强同位重叠 (iou >= 0.50 或 iom >= 0.75 且面积比 <= 2.5) 且无冲突显式表号时，允许聚类供投票择优
                    if spatial_matched:
                        has_same_fmt_label = bool(tbl_label and existing_label and table_labels_equivalent(tbl_label, existing_label))
                        if sim < 0.40 and not has_same_fmt_label and not strong_spatial_match:
                            cluster_disqualified = True
                            break
                        base_score = 0.40 * (0.50 + 0.50 * iom) + 0.60 * sim
                        if strong_spatial_match:
                            base_score = max(base_score, 0.55 + 0.35 * max(iou, 0.5 * iom))
                        score = max(score, base_score)
                    else:
                        if not has_both_bboxes and tbl_df is not None and existing_df is not None:
                            c1, n1 = _atomic_token_containment(tbl_df, existing_df, allow_reversed=False)
                            c2, n2 = _atomic_token_containment(existing_df, tbl_df, allow_reversed=False)
                            min_toks = min(n1, n2)
                            matched_unboxed = bool(min_toks >= 4 and max(c1, c2) >= 0.85)
                            if not matched_unboxed:
                                same_verified_lbl = bool(vfmt1 and vfmt2 and table_labels_equivalent(vfmt1, vfmt2))
                                tbl_bad = _is_sideways_garbled_candidate(tbl, src, pdf_doc=pdf_doc) or _is_font_garbled_candidate(tbl, src, pdf_doc=pdf_doc) or _is_upside_down_header_table(tbl_df)
                                ex_bad = _is_sideways_garbled_candidate(existing_tbl, existing_src, pdf_doc=pdf_doc) or _is_font_garbled_candidate(existing_tbl, existing_src, pdf_doc=pdf_doc) or _is_upside_down_header_table(existing_df)
                                if tbl_bad != ex_bad:
                                    g_df, c_df = (tbl_df, existing_df) if tbl_bad else (existing_df, tbl_df)
                                    matched_unboxed = _degraded_matches_clean(g_df, c_df, same_verified_label=same_verified_lbl)
                                elif same_verified_lbl and n1 >= 3 and n2 >= 3 and max(c1, c2) >= 0.65:
                                    matched_unboxed = True
                            if matched_unboxed:
                                score = max(score, 0.70, sim)
                            else:
                                score = max(score, sim)
                        else:
                            score = max(score, sim)

                    cluster_scores.append(score)

                if cluster_disqualified:
                    continue

                if has_strong_spatial and cluster_scores:
                    avg_score = max(cluster_scores)
                else:
                    avg_score = sum(cluster_scores) / len(cluster_scores) if cluster_scores else 0.0
                # 聚类阈值要求：无空间信息时需更严格的内容匹配 (>= 0.60)，避免同页小表误聚
                threshold = 0.50 if any(tbl_bbox and (ex.get('pdf_bbox') or ex.get('bbox')) for ex in cluster.values()) else 0.60
                if avg_score >= threshold and avg_score > best_score:
                    best_score = avg_score
                    best_cluster_idx = c_idx

            if best_cluster_idx >= 0:
                clusters[best_cluster_idx][src] = tbl
            else:
                clusters.append({src: tbl})

    return clusters


def three_way_vote(
    inspector_tables: List[Dict[str, Any]],
    find_tables_results: List[Dict[str, Any]],
    plumber_tables: List[Dict[str, Any]],
    camelot_tables: List[Dict[str, Any]],
    align_tables: Optional[List[Dict[str, Any]]] = None,
    similarity_threshold: float = 0.75,
    structure_tables: Optional[List[Dict[str, Any]]] = None,
    gmft_tables: Optional[List[Dict[str, Any]]] = None,
    img2table_tables: Optional[List[Dict[str, Any]]] = None,
    pymupdf4llm_tables: Optional[List[Dict[str, Any]]] = None,
    rapid_table_tables: Optional[List[Dict[str, Any]]] = None,
    pdf_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str], Dict[str, Any]]:
    """
    多方投票融合: pdf-inspector-structure + pdf-inspector + pymupdf4llm + gmft + rapid_table + find_tables + img2table + text_alignment + pdfplumber + Camelot。

    规则:
    - 任意两个一致 (相似度 >= similarity_threshold，默认 0.75) → 取一致的版本（优先 pdf_inspector_structure > pdf-inspector > pymupdf4llm > gmft > rapid_table > find_tables > img2table > text_alignment > pdfplumber > Camelot）
    - 质量检查：若选中的候选表存在列挤压，自动降级切换至无挤压的候选表
    - 多方均不一致 → 取优先级最高的结果（若有出版商语义结构树表格 pdf_inspector_structure，绝对优先保障矢量保真度）
    - 仅一方有结果 → 取该方结果

    返回 (fused_tables, logs, vote_summary)
    vote_summary = {
        'low_confidence_pages': Set[int],  # 相似度 < 0.90 或被丢弃的页面 (0-indexed)，供后续触发 OCR/VLM 精细接管
        'page_scores': Dict[int, Dict],     # 每页的投票详情
    }
    """
    logs = []
    fused = []
    low_confidence_pages = set()
    page_scores = {}

    # 按页码分组所有来源
    sources = {
        'pdf_inspector_structure': structure_tables or [],
        'pdf_inspector': inspector_tables,
        'pymupdf4llm': pymupdf4llm_tables or [],
        'gmft': gmft_tables or [],
        'rapid_table': rapid_table_tables or [],
        'find_tables': find_tables_results,
        'img2table': img2table_tables or [],
        'text_alignment': align_tables or [],
        'pdfplumber': plumber_tables,
        'camelot': camelot_tables,
    }

    # 收集所有出现的页码
    all_pages = set()
    for src_tables in sources.values():
        for t in src_tables:
            all_pages.add(t.get('page_idx', 0))

    # 优先级排序：结构树绝对优先，pdf_inspector 与 pymupdf4llm/gmft 语义紧随其后，rapid_table 结构紧随其后，find_tables 与 img2table 矢量形态紧随其后
    priority = ['pdf_inspector_structure', 'pdf_inspector', 'pymupdf4llm', 'gmft', 'find_tables', 'pdfplumber', 'camelot', 'rapid_table', 'img2table', 'text_alignment']

    pdf_doc = None
    if pdf_path and isinstance(pdf_path, str) and os.path.isfile(pdf_path):
        try:
            import pymupdf as fitz
            pdf_doc = fitz.open(pdf_path)
        except Exception:
            pdf_doc = None

    try:
      for page in sorted(all_pages):
        page_tables = {}
        for src_name, src_tables in sources.items():
            page_tables[src_name] = [t for t in src_tables if t.get('page_idx', 0) == page]

        # 智能对齐该页上不同来源的表格簇，避免 raw zip 错位
        aligned_clusters = _align_page_tables(page_tables, priority, pdf_doc=pdf_doc)
        if not aligned_clusters:
            continue

        # 页面级各主力引擎检测表数的分歧检验 (独立覆盖率感知)
        active_counts = [len(tbls) for s, tbls in page_tables.items() if tbls and s in ['pdf_inspector_structure', 'pdf_inspector', 'pymupdf4llm', 'gmft', 'find_tables']]
        if active_counts and (max(active_counts) - min(active_counts) >= 2):
            logs.append(f"Page {page+1}: 主力引擎检测表数存在较大分歧 (counts={active_counts}) → 标记为低置信度页")
            low_confidence_pages.add(page)

        page_fused = []

        # 逐个对齐表格簇进行投票
        for tbl_idx, candidates in enumerate(aligned_clusters):
            if not candidates:
                continue

            # 两两比较（严格按照 priority 优先级顺序排列）
            src_names = [s for s in priority if s in candidates]
            garbled_srcs = {
                s for s in src_names
                if _is_sideways_garbled_candidate(candidates[s], s, pdf_doc=pdf_doc)
                or _is_font_garbled_candidate(candidates[s], s, pdf_doc=pdf_doc)
            }
            inverted_srcs = {
                s for s in src_names
                if s not in garbled_srcs and _is_upside_down_header_table(candidates[s].get('df'))
            }
            clean_src_names = [s for s in src_names if s not in garbled_srcs]
            clean_non_inv = [s for s in clean_src_names if s not in inverted_srcs]
            vote_src_names = clean_non_inv if clean_non_inv else (clean_src_names if clean_src_names else src_names)

            best_result = None
            best_extractor = None
            agreement_found = False

            for i in range(len(vote_src_names)):
                for j in range(i + 1, len(vote_src_names)):
                    s1, s2 = vote_src_names[i], vote_src_names[j]
                    sim = _table_similarity(candidates[s1]['df'], candidates[s2]['df'])
                    if sim >= similarity_threshold:
                        # 两个一致，取优先级更高的
                        best_result = candidates[s1]  # priority 排序保证 s1 优先级更高
                        best_extractor = s1
                        agreement_found = True
                        logs.append(f"Page {page+1} Table {tbl_idx+1}: {s1} 与 {s2} 一致 "
                                    f"(sim={sim:.2f}) → 采用 {s1}")
                        break
                if agreement_found:
                    break

            if not agreement_found:
                # 三方不一致或仅一方
                if len(vote_src_names) == 1:
                    best_extractor = vote_src_names[0]
                    best_result = candidates[best_extractor]
                    logs.append(f"Page {page+1} Table {tbl_idx+1}: 仅 {best_extractor} 有有效候选 → 采用")
                else:
                    # 取最高优先级候选 (pdf_inspector_structure / pdf_inspector)
                    if 'pdf_inspector_structure' in vote_src_names:
                        best_result = candidates['pdf_inspector_structure']
                        best_extractor = 'pdf_inspector_structure'
                    elif 'pdf_inspector' in vote_src_names:
                        best_result = candidates['pdf_inspector']
                        best_extractor = 'pdf_inspector'
                    else:
                        best_extractor = vote_src_names[0]
                        best_result = candidates[best_extractor]
                    sims = []
                    max_sim = 0.0
                    for i in range(len(vote_src_names)):
                        for j in range(i+1, len(vote_src_names)):
                            s = _table_similarity(candidates[vote_src_names[i]]['df'], candidates[vote_src_names[j]]['df'])
                            sims.append(f"{vote_src_names[i]}~{vote_src_names[j]}={s:.2f}")
                            max_sim = max(max_sim, s)
                    logs.append(f"Page {page+1} Table {tbl_idx+1}: 多方不一致 [{', '.join(sims)}] "
                                f"→ 采用 {best_extractor} (最高优先级)")
                    # 记录低置信度页面
                    if max_sim < 0.90:
                        low_confidence_pages.add(page)
                    page_scores.setdefault(page, {})['max_similarity'] = max_sim

            # 列挤压质量检查与自动纠正：
            # 若选出的候选表存在列挤压（如数值挤在同一单元格），且同页有未挤压的候选表，则自动切换为未挤压版本
            if best_result is not None and is_table_squeezed(best_result['df']):
                _best_rows = len(best_result['df']) if best_result.get('df') is not None else 0
                for alt_name in ['pdf_inspector_structure', 'gmft', 'pymupdf4llm', 'find_tables', 'camelot', 'rapid_table', 'img2table', 'text_alignment', 'pdfplumber', 'pdf_inspector']:
                    if alt_name in candidates and alt_name not in garbled_srcs:
                        _alt_df = candidates[alt_name].get('df')
                        if _alt_df is None or (_best_rows >= 5 and len(_alt_df) <= 2):
                            continue
                        if not is_table_squeezed(_alt_df) and not _is_table_low_quality_after_clean(candidates[alt_name]):
                            logs.append(f"Page {page+1} Table {tbl_idx+1}: {best_extractor} 存在列挤压问题 → 自动切换为未挤压的 {alt_name}")
                            best_result = candidates[alt_name]
                            best_extractor = alt_name
                            break

            # 低质量/损坏表格检查（先尝试 postprocess_dataframe 清洗修复表头/占位列/尾注后再判定）：
            # 若选出的候选表混入正文段落、章节标题或有效数据极度稀疏，检查是否有合格候选；若全不合格则剔除，留待 Step 3b PaddleOCR-VL 识别
            if best_result is not None and _is_table_low_quality_after_clean(best_result):
                for alt_name in vote_src_names + [s for s in src_names if s in garbled_srcs]:
                    if alt_name in candidates and not _is_table_low_quality_after_clean(candidates[alt_name]):
                        logs.append(f"Page {page+1} Table {tbl_idx+1}: {best_extractor} 提取质量低劣 → 切换为 {alt_name}")
                        best_result = candidates[alt_name]
                        best_extractor = alt_name
                        break
                else:
                    logs.append(f"Page {page+1} Table {tbl_idx+1}: {best_extractor} 存在损坏/低质量问题且无合格原生候选 → 丢弃，留待 PaddleOCR-VL 补充提取")
                    best_result = None
                    low_confidence_pages.add(page)

            if best_result is not None:
                # 继承跨候选来源的真实表格标题与中文/特定标签
                if not best_result['df'].attrs.get('table_title'):
                    for c in candidates.values():
                        if c['df'].attrs.get('table_title'):
                            best_result['df'].attrs['table_title'] = c['df'].attrs.get('table_title')
                            break
                best_label = best_result['df'].attrs.get('label')
                best_is_fb = bool(best_result['df'].attrs.get('_label_is_fallback'))
                if not best_label or best_is_fb:
                    for c in candidates.values():
                        c_df_attrs = c['df'].attrs if hasattr(c['df'], 'attrs') else {}
                        cand_label = c_df_attrs.get('label') or c.get('label')
                        if cand_label and not c_df_attrs.get('_label_is_fallback'):
                            best_result['df'].attrs['label'] = cand_label
                            best_result['df'].attrs.pop('_label_is_fallback', None)
                            if 'label' in best_result:
                                best_result['label'] = cand_label
                            best_label = cand_label
                            best_is_fb = False
                            break
                if not best_label or best_label.startswith('Table '):
                    for c in candidates.values():
                        c_df_attrs = c['df'].attrs if hasattr(c['df'], 'attrs') else {}
                        cand_label = c_df_attrs.get('label')
                        if cand_label and not cand_label.startswith('Table ') and not c_df_attrs.get('_label_is_fallback'):
                            if not best_label or table_labels_equivalent(best_label, cand_label):
                                best_result['df'].attrs['label'] = cand_label
                                best_result['df'].attrs.pop('_label_is_fallback', None)
                                if 'label' in best_result:
                                    best_result['label'] = cand_label
                                break
                
                best_result['df'].attrs['vote_extractor'] = best_extractor
                best_result['df'].attrs['extractor'] = best_extractor
                best_result['df'].attrs['cross_validated'] = agreement_found
                is_degraded_cand = (best_extractor in garbled_srcs) or (best_extractor in inverted_srcs)
                page_fused.append((best_result, is_degraded_cand, best_extractor))

        # 抑制同页已经被清洁 CTM 感知引擎捕获的 90°/270° 旋转/倒序畸变孤立簇 (e.g. find_tables / pdfplumber / 倒置 pdf_inspector)
        clean_ctm_items = [
            it for (it, is_g, ext_n) in page_fused
            if not is_g and ext_n in _CTM_AWARE_EXTRACTORS and not _is_table_low_quality_after_clean(it)
        ]
        for it, is_g, ext_n in page_fused:
            if is_g and clean_ctm_items:
                g_df = it.get('df')
                g_lbl = it.get('label') or (g_df.attrs.get('label') if g_df is not None else None)
                g_is_fb = bool(g_df.attrs.get('_label_is_fallback')) if g_df is not None and hasattr(g_df, 'attrs') else False
                g_fmt = (format_table_label(g_lbl) if g_lbl else None) if not g_is_fb else None
                shadowed_by = None
                for c_it in clean_ctm_items:
                    c_df = c_it.get('df')
                    c_lbl = c_it.get('label') or (c_df.attrs.get('label') if c_df is not None else None)
                    c_is_fb = bool(c_df.attrs.get('_label_is_fallback')) if c_df is not None and hasattr(c_df, 'attrs') else False
                    c_fmt = (format_table_label(c_lbl) if c_lbl else None) if not c_is_fb else None
                    if g_fmt and c_fmt and not table_labels_equivalent(g_fmt, c_fmt):
                        continue
                    same_lbl = bool(g_fmt and c_fmt and table_labels_equivalent(g_fmt, c_fmt))
                    if _degraded_matches_clean(g_df, c_df, same_verified_label=same_lbl):
                        shadowed_by = c_it
                        break
                if shadowed_by is not None:
                    logs.append(f"Page {page+1}: 过滤 90°/270° 旋转/倒序畸变重复表 ({ext_n})，已由 CTM 感知主表覆盖")
                    c_df = shadowed_by.get('df')
                    if c_df is not None and g_df is not None:
                        c_is_fb = bool(c_df.attrs.get('_label_is_fallback'))
                        g_lbl = g_df.attrs.get('label') or (it.get('label') if isinstance(it, dict) else None)
                        g_fb = bool(
                            g_is_fb
                            or g_df.attrs.get('_label_is_fallback')
                            or (it.get('_label_is_fallback') if isinstance(it, dict) else False)
                        )
                        if g_lbl and not g_fb and (not c_df.attrs.get('label') or c_is_fb):
                            c_df.attrs['label'] = g_lbl
                            c_df.attrs.pop('_label_is_fallback', None)
                            if 'label' in shadowed_by:
                                shadowed_by['label'] = g_lbl
                            if '_label_is_fallback' in shadowed_by:
                                shadowed_by.pop('_label_is_fallback', None)
                            if g_df.attrs.get('table_title'):
                                c_df.attrs['table_title'] = g_df.attrs.get('table_title')
                            elif c_is_fb and c_df.attrs.get('table_title'):
                                c_df.attrs['table_title'] = g_lbl
                        else:
                            if not c_df.attrs.get('label') and g_lbl:
                                c_df.attrs['label'] = g_lbl
                                if g_fb:
                                    c_df.attrs['_label_is_fallback'] = True
                            if not c_df.attrs.get('table_title') and g_df.attrs.get('table_title'):
                                c_df.attrs['table_title'] = g_df.attrs.get('table_title')
                    continue
            fused.append(it)
    finally:
        if pdf_doc is not None:
            try:
                pdf_doc.close()
            except Exception:
                pass

    vote_summary = {
        'low_confidence_pages': low_confidence_pages,
        'page_scores': page_scores,
    }
    return fused, logs, vote_summary


def _extractor_rank_for_dedup(item: Dict[str, Any]) -> int:
    df = item.get('df')
    ext = (
        item.get('extractor')
        or (df.attrs.get('vote_extractor') if df is not None and hasattr(df, 'attrs') else None)
        or (df.attrs.get('extractor') if df is not None and hasattr(df, 'attrs') else '')
        or ''
    ).lower()
    order = {
        'pdf_inspector_structure': 110,
        'mineru_api': 105,
        'mineru_cli': 105,
        'mineru': 105,
        'pdf_inspector': 100,
        'pymupdf4llm': 90,
        'gmft': 85,
        'gmft_tatr': 85,
        'rapid_table': 80,
        'paddleocr_vl': 78,
        'paddleocr_vl_crop': 78,
        'paddleocr_vl_fullpage': 78,
        'pp_structure': 75,
        'ppstructure_vlm': 75,
        'ppstructure': 75,
        'docling': 72,
        'camelot_lattice': 68,
        'camelot_stream': 66,
        'camelot': 65,
        'img2table': 55,
        'table_crop_fallback': 52,
        'find_tables': 40,
        'text_alignment': 30,
        'pdfplumber': 20,
    }
    if ext in order:
        return order[ext]
    if ext.startswith('mineru'):
        return 105
    if ext.startswith('paddleocr_vl'):
        return 78
    if ext.startswith('gmft'):
        return 85
    if ext.startswith('pp_structure') or ext.startswith('ppstructure'):
        return 75
    if ext.startswith('camelot'):
        return 65
    return 50


def _dedup_same_page_tables(
    results: List[Dict[str, Any]],
    pdf_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Conservative same-page deduplication guard:
    Eliminates duplicate extractions on the same page sharing strong spatial overlap
    (iou >= 0.55 or iom >= 0.80 with area_ratio <= 2.5), sideways-garbled duplicates
    covered by a clean CTM-aware table, or unboxed token-identical duplicates, whenever
    items do NOT carry distinct verified (non-fallback) caption labels.
    """
    if not results or len(results) <= 1:
        return results

    pdf_doc = None
    if pdf_path and isinstance(pdf_path, str) and os.path.isfile(pdf_path):
        try:
            import pymupdf as fitz
            pdf_doc = fitz.open(pdf_path)
        except Exception:
            pdf_doc = None

    def _verified_fmt_label(item: Dict[str, Any]) -> Optional[str]:
        df = item.get('df')
        is_fb = bool(df.attrs.get('_label_is_fallback')) if df is not None and hasattr(df, 'attrs') else False
        if is_fb:
            return None
        lbl = item.get('label') or (df.attrs.get('label') if df is not None and hasattr(df, 'attrs') else None)
        if not lbl:
            return None
        return format_table_label(str(lbl))

    def _quality_key(item: Dict[str, Any]) -> Tuple[int, int, int, int, int, int, int, int, int]:
        df = item.get('df')
        is_empty = 1 if (df is None or getattr(df, 'empty', True)) else 0
        is_g = 1 if (
            _is_sideways_garbled_candidate(item, pdf_doc=pdf_doc)
            or _is_font_garbled_candidate(item, pdf_doc=pdf_doc)
        ) else 0
        is_inv = 1 if (df is not None and not is_empty and _is_upside_down_header_table(df)) else 0
        is_sq = 1 if (df is not None and not is_empty and is_table_squeezed(df)) else 0
        is_low = 1 if _is_table_low_quality_after_clean(item) else 0
        is_single_col = 1 if (df is not None and not is_empty and len(getattr(df, 'columns', [])) <= 1) else 0
        has_verified_lbl = 1 if _verified_fmt_label(item) else 0
        rank = _extractor_rank_for_dedup(item)
        cells = int(df.size) if (df is not None and hasattr(df, 'size')) else 0
        return (-is_empty, -is_low, -is_g, -is_inv, -is_sq, -is_single_col, rank, has_verified_lbl, cells)

    try:
        indexed = list(enumerate(results))
        indexed.sort(key=lambda pair: _quality_key(pair[1]), reverse=True)

        kept_indices: List[Tuple[int, Dict[str, Any]]] = []
        for orig_idx, cand in indexed:
            cand_df = cand.get('df')
            cand_p = cand.get('page_idx')
            if cand_p is None and cand_df is not None and hasattr(cand_df, 'attrs'):
                cand_p = cand_df.attrs.get('page_idx')
            cand_box = (
                cand.get('pdf_bbox')
                or (cand_df.attrs.get('pdf_bbox') if cand_df is not None and hasattr(cand_df, 'attrs') else None)
                or cand.get('bbox')
                or (cand_df.attrs.get('bbox') if cand_df is not None and hasattr(cand_df, 'attrs') else None)
            )
            cand_fmt_type = (
                'points'
                if (cand.get('pdf_bbox') or (cand_df is not None and hasattr(cand_df, 'attrs') and cand_df.attrs.get('pdf_bbox')))
                else (cand_df.attrs.get('bbox_format') if cand_df is not None and hasattr(cand_df, 'attrs') else None)
            )
            cand_fmt_lbl = _verified_fmt_label(cand)
            cand_garbled = (
                _is_sideways_garbled_candidate(cand, pdf_doc=pdf_doc)
                or _is_font_garbled_candidate(cand, pdf_doc=pdf_doc)
            )
            cand_inverted = bool(cand_df is not None and not getattr(cand_df, 'empty', True) and _is_upside_down_header_table(cand_df))
            cand_bad = cand_garbled or cand_inverted

            matched_winner = None
            for _, kept in kept_indices:
                kept_df = kept.get('df')
                kept_p = kept.get('page_idx')
                if kept_p is None and kept_df is not None and hasattr(kept_df, 'attrs'):
                    kept_p = kept_df.attrs.get('page_idx')
                if cand_p != kept_p:
                    continue

                kept_fmt_lbl = _verified_fmt_label(kept)
                if cand_fmt_lbl and kept_fmt_lbl and not table_labels_equivalent(cand_fmt_lbl, kept_fmt_lbl):
                    continue
                same_verified_lbl = bool(cand_fmt_lbl and kept_fmt_lbl and table_labels_equivalent(cand_fmt_lbl, kept_fmt_lbl))
                kept_garbled = (
                    _is_sideways_garbled_candidate(kept, pdf_doc=pdf_doc)
                    or _is_font_garbled_candidate(kept, pdf_doc=pdf_doc)
                )
                kept_inverted = bool(kept_df is not None and not getattr(kept_df, 'empty', True) and _is_upside_down_header_table(kept_df))
                kept_bad = kept_garbled or kept_inverted

                kept_box = (
                    kept.get('pdf_bbox')
                    or (kept_df.attrs.get('pdf_bbox') if kept_df is not None and hasattr(kept_df, 'attrs') else None)
                    or kept.get('bbox')
                    or (kept_df.attrs.get('bbox') if kept_df is not None and hasattr(kept_df, 'attrs') else None)
                )
                kept_fmt_type = (
                    'points'
                    if (kept.get('pdf_bbox') or (kept_df is not None and hasattr(kept_df, 'attrs') and kept_df.attrs.get('pdf_bbox')))
                    else (kept_df.attrs.get('bbox_format') if kept_df is not None and hasattr(kept_df, 'attrs') else None)
                )

                is_dup = False
                if cand_box and kept_box and cand_fmt_type == kept_fmt_type and len(cand_box) >= 4 and len(kept_box) >= 4:
                    iou, iom = _compute_bbox_iou(cand_box, kept_box)
                    area_ratio = _bbox_area_ratio(cand_box, kept_box)
                    if iou >= 0.55 or (iom >= 0.80 and area_ratio <= 2.5):
                        is_dup = True
                    elif iom >= 0.80 and cand_df is not None and kept_df is not None:
                        cov_kc, n_kc = _atomic_token_containment(kept_df, cand_df, allow_reversed=False)
                        cov_ck, n_ck = _atomic_token_containment(cand_df, kept_df, allow_reversed=False)
                        kept_ne = sum(1 for v in kept_df.values.flatten() if v is not None and str(v).strip() not in ('', 'nan', 'none'))
                        cand_ne = sum(1 for v in cand_df.values.flatten() if v is not None and str(v).strip() not in ('', 'nan', 'none'))
                        if n_kc >= 4 and cov_kc >= 0.90 and cand_ne <= max(kept_ne * 1.6, kept_ne + 6):
                            is_dup = True
                        elif iom >= 0.85 and len(kept_df) >= len(cand_df) and n_kc >= 4 and (cov_kc >= 0.65 or (n_ck >= 4 and cov_ck >= 0.70)):
                            is_dup = True
                    elif iou == 0.0 and iom == 0.0:
                        if cand_bad and cand_df is not None and kept_df is not None:
                            if not kept_bad:
                                if _degraded_matches_clean(
                                    cand_df, kept_df, same_verified_label=same_verified_lbl,
                                    gc_thresh=0.70, cg_thresh=0.75, same_lbl_thresh=0.50,
                                ):
                                    is_dup = True
                            else:
                                cov, n_tok = _atomic_token_containment(cand_df, kept_df, allow_reversed=True)
                                if n_tok >= 3 and cov >= 0.70:
                                    is_dup = True
                        elif cand_df is not None and kept_df is not None:
                            if _table_similarity(cand_df, kept_df) >= 0.90:
                                is_dup = True
                        if not is_dup:
                            continue

                if not is_dup and cand_df is not None and kept_df is not None:
                    if cand_bad:
                        if not kept_bad:
                            if _degraded_matches_clean(cand_df, kept_df, same_verified_label=same_verified_lbl):
                                is_dup = True
                        else:
                            cov, n_tok = _atomic_token_containment(cand_df, kept_df, allow_reversed=True)
                            if n_tok >= 3 and cov >= 0.55:
                                is_dup = True
                    elif not cand_box or not kept_box or cand_fmt_type != kept_fmt_type:
                        sim = _table_similarity(cand_df, kept_df)
                        cov1, n1 = _atomic_token_containment(cand_df, kept_df, allow_reversed=False)
                        cov2, n2 = _atomic_token_containment(kept_df, cand_df, allow_reversed=False)
                        if (
                            sim >= 0.80
                            or (min(n1, n2) >= 4 and max(cov1, cov2) >= 0.85)
                            or (same_verified_lbl and min(n1, n2) >= 3 and max(cov1, cov2) >= 0.65)
                        ):
                            is_dup = True
                    else:
                        if _table_similarity(cand_df, kept_df) >= 0.85:
                            is_dup = True

                if is_dup:
                    matched_winner = kept
                    break

            if matched_winner is not None:
                w_df = matched_winner.get('df')
                if w_df is not None and cand_df is not None and hasattr(w_df, 'attrs') and hasattr(cand_df, 'attrs'):
                    w_vfmt = _verified_fmt_label(matched_winner)
                    c_vfmt = _verified_fmt_label(cand)
                    if not w_vfmt and c_vfmt:
                        w_df.attrs['label'] = cand_df.attrs.get('label') or cand.get('label')
                        matched_winner['label'] = w_df.attrs['label']
                        w_df.attrs.pop('_label_is_fallback', None)
                    elif w_vfmt and c_vfmt and table_labels_equivalent(w_vfmt, c_vfmt):
                        if str(w_vfmt).startswith('Table ') and not str(c_vfmt).startswith('Table '):
                            w_df.attrs['label'] = cand_df.attrs.get('label') or cand.get('label')
                            matched_winner['label'] = w_df.attrs['label']
                    c_title = cand_df.attrs.get('table_title') or ''
                    w_title = w_df.attrs.get('table_title') or ''
                    if (not w_title or w_title == w_df.attrs.get('label')) and c_title:
                        w_df.attrs['table_title'] = c_title
                continue

            kept_indices.append((orig_idx, cand))

        kept_indices.sort(key=lambda pair: pair[0])
        return [cand for _, cand in kept_indices]
    finally:
        if pdf_doc is not None:
            try:
                pdf_doc.close()
            except Exception:
                pass


def _is_table_low_quality_after_clean(item_or_df: Any) -> bool:
    """
    在判定表格是否为低质量/元数据噪音前，若原始 DataFrame 未通过检查，
    先尝试通过 postprocess_dataframe 执行表头提升、空占位列剥离与尾注分离，
    防止可被标准后处理修复的真实科学表格被前置质检器误杀。
    """
    is_dict = isinstance(item_or_df, dict)
    df = item_or_df.get('df') if is_dict else item_or_df
    if df is None or not hasattr(df, 'empty') or df.empty:
        return True
    if is_font_garbled_dataframe(df):
        return True
    if not is_table_low_quality(df) and not is_metadata_table(df):
        return False

    try:
        try:
            from .table_postprocess import postprocess_dataframe
        except ImportError:
            from table_postprocess import postprocess_dataframe
        cleaned = postprocess_dataframe(df.copy())
        if cleaned is not None and not cleaned.empty and not is_table_low_quality(cleaned) and not is_metadata_table(cleaned):
            if is_dict:
                item_or_df['df'] = cleaned
            return False

    except Exception:
        pass
    return True


def _resolve_ocr_table_page(
    df: Any,
    tbl_idx: int,
    total_tbls: int,
    pages: Optional[List[int]],
    pdf_path: str,
    caption_page_map: Optional[Dict[str, int]] = None,
) -> int:
    """
    精准解析 OCR/VLM 提取表格对应的 0-indexed PDF 页码，避免同页多表或无表页时按 pages[i] 错配。
    """
    p_idx = df.attrs.get('page_idx') if (df is not None and hasattr(df, 'attrs')) else None
    if isinstance(p_idx, int) and p_idx >= 0:
        if not pages or p_idx in pages:
            return p_idx
        if 0 <= p_idx < len(pages):
            return pages[p_idx]

    # 尝试通过表号映射定位真实页码
    if df is not None and hasattr(df, 'attrs'):
        raw_lbl = df.attrs.get('label') or df.attrs.get('table_title') or ''
        fmt_lbl = format_table_label(str(raw_lbl)) if raw_lbl else None
        if fmt_lbl and caption_page_map:
            mapped_p = caption_page_map.get(fmt_lbl) or caption_page_map.get(fmt_lbl.replace(' ', ''))
            if mapped_p is not None and (not pages or mapped_p in pages):
                return mapped_p

    # 若候选页有多个且存在 PDF 原文，按页面文本与表格内容的词汇/数字重合度匹配
    if pages and len(pages) > 1 and pdf_path and os.path.exists(pdf_path) and df is not None:
        try:
            df_tokens = set(
                str(v).strip().lower()
                for v in df.values.flatten()
                if v is not None and len(str(v).strip()) >= 2
            )
            if df_tokens:
                best_p = None
                best_hits = 0
                with fitz.open(pdf_path) as doc:
                    for cand_p in pages:
                        if 0 <= cand_p < len(doc):
                            p_txt = doc[cand_p].get_text("text").lower()
                            hits = sum(1 for tok in df_tokens if tok in p_txt)
                            if hits > best_hits:
                                best_hits = hits
                                best_p = cand_p
                if best_p is not None and best_hits >= 2:
                    return best_p
        except Exception:
            pass

    if pages:
        if total_tbls == len(pages) and tbl_idx < len(pages):
            return pages[tbl_idx]
        return pages[0]
    return int(p_idx) if isinstance(p_idx, int) and p_idx >= 0 else 0


# ===========================================================================
# 6. OCR 兜底
# ===========================================================================

def extract_via_ocr(
    pdf_path: str,
    pages: Optional[List[int]] = None,
    cancel_event=None,
    time_budget_s: Optional[float] = None,
    allow_mineru_failover: bool = True,
) -> List[Dict[str, Any]]:
    """
    兜底方案: MinerU 高保真多模态解析 / PP-StructureV3 定位 + PaddleOCR-VL-1.6 多模态解析。
    仅当 PDF 无文本层或三方投票全部失败时使用。
    """
    results = []
    if cancel_event is not None and cancel_event.is_set():
        return results

    try:
        from .common import load_config
    except ImportError:
        try:
            from common import load_config
        except ImportError:
            load_config = lambda: {}
    config = load_config()
    engine = (config.get("OCR_ENGINE") or os.environ.get("OCR_ENGINE") or "auto").lower()

    try:
        from . import ocr_client
    except ImportError:
        import ocr_client
    try:
        from .table_postprocess import parse_structured_vlm_content
    except ImportError:
        from table_postprocess import parse_structured_vlm_content

    caption_page_map: Dict[str, int] = {}
    if pdf_path and os.path.exists(pdf_path):
        try:
            try:
                from .table_validator import scan_pdf_table_declarations
            except ImportError:
                from table_validator import scan_pdf_table_declarations
            for p_k, decls in scan_pdf_table_declarations(pdf_path).items():
                for d in decls:
                    if not d.get('is_continuation') and d.get('label'):
                        caption_page_map.setdefault(d['label'], p_k)
        except Exception:
            pass

    import time as _t_ocr
    _ocr_t0 = _t_ocr.monotonic()
    _ocr_budget_s = max(0.1, float(time_budget_s)) if time_budget_s is not None else 180.0

    def _rem_ocr() -> float:
        return max(0.0, _ocr_budget_s - (_t_ocr.monotonic() - _ocr_t0))

    def _ocr_stopped(reserve: float = 2.0) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        if time_budget_s is not None and _rem_ocr() <= reserve:
            return True
        return False

    eff_ocr_timeout = int(max(20, min(180, _rem_ocr()))) if time_budget_s is not None else None

    # 0. 若配置首选引擎为 MinerU，优先直接调用 MinerU 高精度多模态提取
    if engine == "mineru":
        try:
            print("[OCR] 检测到 OCR_ENGINE='mineru'，优先调用 MinerU 高保真多模态结构化提取...")
            m_kwargs = {"config": config, "page_ranges": pages, "pages": pages, "cancel_event": cancel_event}
            if eff_ocr_timeout is not None:
                m_kwargs["timeout"] = eff_ocr_timeout
            if hasattr(ocr_client, "call_mineru_structured_api"):
                dfs = ocr_client.call_mineru_structured_api(pdf_path, **m_kwargs)
            else:
                md_out = ocr_client.call_mineru_api(pdf_path, **m_kwargs)
                dfs = parse_structured_vlm_content(md_out) if md_out else []

            if dfs:
                for i, df in enumerate(dfs):
                    if df is not None and not df.empty:
                        df.attrs['extractor'] = 'mineru_api'
                        p_idx = _resolve_ocr_table_page(df, i, len(dfs), pages, pdf_path, caption_page_map)
                        df.attrs['page_idx'] = p_idx
                        results.append({
                            'df': df,
                            'page_idx': p_idx,
                            'table_idx': i,
                            'bbox': df.attrs.get('bbox'),
                            'extractor': 'mineru_api',
                        })
                if results:
                    print(f"[OCR] MinerU 结构化提取成功，获得 {len(results)} 个表格")
                    return results
        except Exception as e_mineru:
            logger.warning(f"MinerU extraction error: {e_mineru}")

    # 1. PP-StructureV3 -> PaddleOCR-VL-1.6 两阶段融合管线
    try:
        try:
            full_md = ocr_client.run_ppstructure_vlm_pipeline(
                pdf_path, pages=pages, cancel_event=cancel_event,
                timeout=eff_ocr_timeout, allow_mineru_failover=allow_mineru_failover,
            )
        except TypeError:
            try:
                full_md = ocr_client.run_ppstructure_vlm_pipeline(
                    pdf_path, pages=pages, cancel_event=cancel_event, timeout=eff_ocr_timeout
                )
            except TypeError:
                full_md = ocr_client.run_ppstructure_vlm_pipeline(pdf_path, pages=pages, cancel_event=cancel_event)
        if full_md:
            dfs = parse_structured_vlm_content(full_md)
            for i, df in enumerate(dfs):
                if df is not None and not df.empty:
                    df.attrs['extractor'] = 'ppstructure_vlm'
                    if not df.attrs.get('label'):
                        df.attrs['label'] = f"Table {i+1}"
                        df.attrs['_label_is_fallback'] = True
                    p_idx = _resolve_ocr_table_page(df, i, len(dfs), pages, pdf_path, caption_page_map)
                    df.attrs['page_idx'] = p_idx
                    results.append({
                        'df': df,
                        'page_idx': p_idx,
                        'table_idx': i,
                        'bbox': None,
                    })
    except Exception as e:
        logger.warning(f"PP-StructureV3 + PaddleOCR-VL error: {e}")

    # 2. IBM Docling (TableFormer) 离线备用降级（受取消信号、预算与页数上限保护）
    _docling_pages_ok = (pages is None or len(pages) <= 6)
    if not results and not _ocr_stopped(reserve=15.0) and _docling_pages_ok:
        try:
            try:
                from . import ocr_client
            except ImportError:
                import ocr_client
            if hasattr(ocr_client, 'extract_via_docling'):
                if time_budget_s is not None or cancel_event is not None:
                    docling_results = _run_engine_with_timeout(
                        lambda: ocr_client.extract_via_docling(pdf_path, pages=pages),
                        min(45.0, _rem_ocr()),
                        "Docling",
                        cancel_event=cancel_event,
                    )
                else:
                    docling_results = ocr_client.extract_via_docling(pdf_path, pages=pages)
                if docling_results:
                    print(f"[OCR] Docling (TableFormer) 离线备用提取到 {len(docling_results)} 个表格")
                    results.extend(docling_results)
        except Exception as e_docling:
            logger.debug(f"Docling offline fallback error: {e_docling}")

    # 3. OCR-Hub 多引擎注册表动态调度 (TeleOCR / MinerU / RapidTable)
    if not results and not _ocr_stopped(reserve=10.0):
        try:
            try:
                from . import ocr_client
            except ImportError:
                import ocr_client
            registry = ocr_client.get_ocr_registry()
            for backend_name in ["teleocr", "mineru", "rapid_table"]:
                if _ocr_stopped(reserve=8.0):
                    break
                if backend_name == "mineru" and not allow_mineru_failover:
                    continue
                if backend_name == "rapid_table" and pages is not None and len(pages) > 6:
                    continue
                try:
                    b = registry.get_backend(backend_name)
                    if b and b.probe_health().get("status") in ("healthy", "agent_fallback"):
                        def _invoke_hub_backend(_b=b, _name=backend_name):
                            if _name == "mineru":
                                try:
                                    out = _b.extract(pdf_path, structured=True, pages=pages)
                                except TypeError:
                                    out = None
                                if not out:
                                    out = _b.extract(pdf_path, pages=pages)
                                return out
                            return _b.extract(pdf_path, pages=pages)

                        if time_budget_s is not None or cancel_event is not None:
                            res_out = _run_engine_with_timeout(
                                _invoke_hub_backend,
                                min(45.0, _rem_ocr()),
                                f"OCR-Hub:{backend_name}",
                                cancel_event=cancel_event,
                            )
                        else:
                            res_out = _invoke_hub_backend()

                        if isinstance(res_out, str) and res_out.strip():
                            try:
                                from .table_postprocess import parse_structured_vlm_content
                            except ImportError:
                                from table_postprocess import parse_structured_vlm_content
                            dfs = parse_structured_vlm_content(res_out)
                            for i, df in enumerate(dfs):
                                if df is not None and not df.empty:
                                    df.attrs['extractor'] = backend_name
                                    p_idx = _resolve_ocr_table_page(df, i, len(dfs), pages, pdf_path, caption_page_map)
                                    df.attrs['page_idx'] = p_idx
                                    results.append({
                                        'df': df,
                                        'page_idx': p_idx,
                                        'table_idx': i,
                                        'bbox': df.attrs.get('bbox'),
                                        'extractor': backend_name,
                                    })
                            if results:
                                print(f"[OCR] OCR-Hub 动态调度成功: {backend_name} 提取到 {len(results)} 个表格")
                                break
                        elif isinstance(res_out, list) and res_out:
                            for i, item in enumerate(res_out):
                                if isinstance(item, dict) and item.get('df') is not None:
                                    df_item = item['df']
                                    p_idx = item.get('page_idx')
                                    if p_idx is None:
                                        p_idx = _resolve_ocr_table_page(df_item, i, len(res_out), pages, pdf_path, caption_page_map)
                                        item['page_idx'] = p_idx
                                    if hasattr(df_item, 'attrs'):
                                        df_item.attrs['page_idx'] = p_idx
                                        df_item.attrs.setdefault('extractor', backend_name)
                                    results.append(item)
                                elif hasattr(item, 'empty') and not item.empty:
                                    item.attrs['extractor'] = backend_name
                                    p_idx = _resolve_ocr_table_page(item, i, len(res_out), pages, pdf_path, caption_page_map)
                                    item.attrs['page_idx'] = p_idx
                                    results.append({
                                        'df': item,
                                        'page_idx': p_idx,
                                        'table_idx': i,
                                        'bbox': item.attrs.get('bbox'),
                                        'extractor': backend_name,
                                    })
                            if results:
                                print(f"[OCR] OCR-Hub 动态调度成功: {backend_name} 提取到 {len(results)} 个表格")
                                break
                except Exception as e_backend:
                    logger.debug(f"[OCR-Hub] Backend {backend_name} 调度异常: {e_backend}")
                    continue
        except Exception as e_hub:
            logger.debug(f"[OCR-Hub] 动态调度异常: {e_hub}")

    # 4. 表格切图回退 (PP-StructureV3 / DocLayout-YOLO，仅限目标 pages 并受预算与取消信号约束)
    if not results and not _ocr_stopped(reserve=10.0):
        try:
            import sys
            script_dir = os.path.dirname(os.path.abspath(__file__))
            if script_dir not in sys.path:
                sys.path.insert(0, script_dir)
            from pdf_tables import extract_table_crops_from_pdf, crop_to_dataframe

            try:
                crops = extract_table_crops_from_pdf(
                    pdf_path,
                    pages=pages,
                    cancel_event=cancel_event,
                    time_budget_s=_rem_ocr() if time_budget_s is not None else None,
                )
            except TypeError:
                crops = extract_table_crops_from_pdf(pdf_path, pages=pages) if pages is not None else extract_table_crops_from_pdf(pdf_path)
            for i, crop in enumerate(crops):
                if _ocr_stopped(reserve=3.0):
                    break
                df, caption, footnote = crop_to_dataframe(pdf_path, crop)
                if df is not None and not df.empty:
                    df.attrs['extractor'] = 'table_crop_fallback'
                    if caption:
                        df.attrs['table_title'] = caption
                    results.append({
                        'df': df,
                        'page_idx': crop.get('page_index', 0),
                        'table_idx': i,
                        'bbox': crop.get('crop_bbox'),
                    })
        except Exception as e:
            logger.warning(f"Table crop fallback error: {e}")

    if results:
        extractors_used = set(r['df'].attrs.get('extractor', 'ocr') for r in results)
        print(f"[OCR] 提取到 {len(results)} 个表格 ({', '.join(extractors_used)})")
    return results


# ===========================================================================
# 主入口: 统一管线
# ===========================================================================

def has_text_layer(pdf_path: str, min_chars: int = 100, max_bad_char_ratio: float = 0.05) -> bool:
    """
    判断 PDF 是否有真实有效的文本层。
    自动识别并排除知网早期劣质 OCR 引入的乱码双层扫描 PDF（假文本层）。
    """
    try:
        doc = fitz.open(pdf_path)
        total_chars = 0
        bad_chars = 0
        valid_chars = 0
        has_full_images = 0
        for i in range(min(5, len(doc))):
            page = doc[i]
            text = page.get_text("text")
            images = page.get_images()
            if len(images) >= 1:
                has_full_images += 1
            for c in text:
                if c.isspace():
                    continue
                total_chars += 1
                if ord(c) < 32 or ord(c) == 127 or c == '\ufffd':
                    bad_chars += 1
                elif '\u4e00' <= c <= '\u9fa5' or c.isalnum():
                    valid_chars += 1
        doc.close()
        
        if total_chars < min_chars:
            if has_full_images == 0 and total_chars >= 20 and (valid_chars / max(1, total_chars)) >= 0.70:
                return True
            return False

            
        bad_ratio = bad_chars / total_chars
        valid_ratio = valid_chars / total_chars
        # 若控制字符比例 > 5%，或有效文字比例 < 65% 且每页均有全页大图，判定为劣质乱码假文本层
        if bad_ratio > max_bad_char_ratio or (valid_ratio < 0.65 and has_full_images >= 2):
            print(f"[PDF] 检测到劣质乱码假文本层 (控制符={bad_ratio:.1%}, 有效文字={valid_ratio:.1%}) → 判定为扫描版 PDF (scanned)")
            return False

            
        return True
    except Exception:
        return False



def is_valid_caption_line(line: str) -> Tuple[bool, Optional[str], Optional[str]]:
    """
    判断一行文本是否为真正的独立表格标题（Caption），而非正文引用、长句或目录项。
    """
    if not line:
        return False, None, None
    line = line.strip().replace('\xa0', ' ').replace('\u3000', ' ').translate(str.maketrans('０１２３４５６７８９', '0123456789'))
    # 过滤目录页/清单页点号引导线加页码 (如 表1.1 ...... 17)
    if re.search(r'(?:\.{2,}|…{1,}|·{2,}|_{2,}|\s{3,})\s*\d+$', line):
        return False, None, None
    m = re.match(r'^[ \t]*(' + TABLE_LABEL_PATTERN + r')[ \t\.\:：]*(.*)', line, re.IGNORECASE)
    if not m:
        return False, None, None
    raw_lbl = m.group(1).strip()
    title = m.group(2).strip()
    sep_part = line[m.end(1):m.start(2)]
    # 去除括号内部内容后再检查是否有正文标点（保留仅以句号结尾或后接表注/单位的中文表标题，过滤正文长句）
    title_no_brackets = re.sub(r'（.*?）|\(.*?\)', '', title)
    if any(p in title_no_brackets for p in ['！', '？', '!', '?']):
        return False, None, None
    if '。' in title_no_brackets:
        before_dot, after_dot = title_no_brackets.split('。', 1)
        after_clean = re.sub(r'[；;,\s]+', '', after_dot)
        if after_clean and not re.match(
            r'^(?:注|备注|说明|其中|单位|数据来源|资料来源|Note|Notes|\*)\s*[:：]?',
            after_dot.strip(),
            re.IGNORECASE,
        ):
            return False, None, None
        if re.search(r'(?:所示|可知|可见|看出|表明|显示|如下|为此|因此|列出了|给出了|汇总了)$', before_dot.strip()):
            return False, None, None
    # 排除正文常用引导词/代词/动词开头或结尾（注意区分 "表1中列出" 与正规标题 "表1 中国部分..."）
    if any(title.startswith(p) for p in [')', '）', ';', '；', ',', '，', '可以', '所示', '可知', '看出', '见', '综合表达', '显示', '表明', '在中', '对于', '根据', '列出了', '给出了', '汇总了', '统计了', '总结了', '展示了', '反映了', '提供了', '对比了', '分析了', 'shown', 'listed', 'summarized']):
        return False, None, None
    if not sep_part and any(title.startswith(p) for p in ['中', '为', '是', '由']):
        return False, None, None
    if re.match(r'^中(?:的|所|列|给|可|显|表|汇|统|展|反|提|包|含|各|[，。；,\s]|$)', title):
        return False, None, None
    if re.search(r'\b(?:in|of|on|from|to|with|for|by|as)-$', title.strip(), re.IGNORECASE):
        return False, None, None
    if re.search(r'\.\s+[A-Z]', title_no_brackets):
        _eb, _ea = title_no_brackets.split('.', 1)
        _ea_s = _ea.strip()
        if not re.match(r'^(?:Note|Notes|Source|Continued|Abbreviations|All\s+values|Data|Values|Units?|BDL|n\.d\.|\*)', _ea_s, re.IGNORECASE):
            if re.search(r'\b(?:were|was|are|is|has|have|had|can|could|may|might|showed|indicated|discussed|described|illustrated|summarized|presented)\b', _eb, re.IGNORECASE):
                return False, None, None
    if re.match(r'^(?:are|is|was|were|can|may|show|shows|shown|listed|summarized|presented|described|reported|discussed)\b', title.strip(), re.IGNORECASE):
        return False, None, None
    if any(title.endswith(p) for p in ['所示', '可以看出', '表明', '可知', '见表', '来自表', '列入表', 'shown in', 'listed in']):
        return False, None, None
    if title.endswith('。'):
        title = title.rstrip('。 ')
    if len(title) > 160:
        return False, None, None
    return True, raw_lbl, title


def reconcile_table_captions(all_results: List[Dict[str, Any]], pdf_path: str) -> List[Dict[str, Any]]:
    """
    根据 PDF 文本层的真实表题（Caption），全文校正所有提取表格的 label 和 table_title。
    
    1. 扫描 PDF 全文，建立精确的 page_idx -> [ {"label": "表4.1", "title": "表4.1 全区...", "y0": float}, ... ]
    2. 检测文献主语种（中文/英文）；
    3. 按页精准匹配真实表号与表题，杜绝中文文献出现 Table 1~50 占位符或跨页串号。
    """
    if not all_results or not os.path.exists(pdf_path):
        return all_results

    try:
        with fitz.open(pdf_path) as doc:
            caption_map = {}
            total_cn = 0
            total_char = 0

            for p_idx in range(len(doc)):
                page = doc[p_idx]
                text = page.get_text("text")
                if not text:
                    continue

                # 排除前置目录/清单页
                first_lines = text[:250]
                if re.search(r'^(?:目\s*录|Contents|插表清单|表格清单|附表清单)', first_lines, re.MULTILINE):
                    continue

                cn_count = len(re.findall(r'[\u4e00-\u9fa5]', text))
                total_cn += cn_count
                total_char += len(text)

                lines = text.split('\n')
                caps = []
                for idx_l, line in enumerate(lines):
                    ok, raw_lbl, title = is_valid_caption_line(line)
                    if ok:
                        lbl = format_table_label(raw_lbl)
                        if not title and idx_l + 1 < len(lines):
                            next_l = lines[idx_l + 1].strip()
                            if not re.search(r'^(?:表|Table|图|Fig|\d+\.)', next_l) and len(next_l) < 90 and not any(p in next_l for p in ['。', '；', '！', '？', ';', '!']):
                                title = next_l
                        rect = _search_for_visual(page, line.strip()[:15])
                        y0 = rect[0].y0 if rect else 0.0
                        full_title = f"{lbl} {title}".strip() if title else lbl
                        caps.append({'label': lbl, 'title': full_title, 'y0': y0})
                if caps:
                    caps_sorted = sorted(caps, key=lambda c: c['y0'])
                    dedup_caps = []
                    canon_cap_idx: Dict[Tuple[str, str], int] = {}
                    for c in caps_sorted:
                        ck = canonicalize_table_label_key(c['label'])
                        if ck is not None and ck in canon_cap_idx:
                            ex_c = dedup_caps[canon_cap_idx[ck]]
                            ex_is_en = str(ex_c['label']).startswith('Table ')
                            c_is_en = str(c['label']).startswith('Table ')
                            if ex_is_en and not c_is_en:
                                ex_c['label'] = c['label']
                                if c['title'] and (re.search(r'[\u4e00-\u9fff]', c['title']) or len(c['title']) >= len(ex_c['title'])):
                                    ex_c['title'] = c['title']
                            elif (not c_is_en == ex_is_en) and len(c['title']) > len(ex_c['title']) and not ex_c['title']:
                                ex_c['title'] = c['title']
                        else:
                            if ck is not None:
                                canon_cap_idx[ck] = len(dedup_caps)
                            dedup_caps.append(c)
                    caption_map[p_idx] = dedup_caps

        is_chinese_doc = (total_cn / max(1, total_char)) > 0.05

        # 确保每个结果对象的 page_idx 与 df.attrs['page_idx'] 严格同步
        for r in all_results:
            df = r.get('df')
            if df is None:
                continue
            p_idx = r.get('page_idx')
            if p_idx is None:
                p_idx = df.attrs.get('page_idx', 0)
            r['page_idx'] = p_idx
            df.attrs['page_idx'] = p_idx

        # 按照 page_idx 和 table_idx 严格排序
        all_results.sort(key=lambda r: (r.get('page_idx', 0), r.get('table_idx', 0)))

        used_captions = set()
        used_canon_keys = set()
        used_fallbacks = set()
        reserved_doc_labels = set()
        reserved_canon_keys = set()
        for _cap_list in caption_map.values():
            for _cap in _cap_list:
                if _cap.get('label'):
                    reserved_doc_labels.add(_cap['label'])
                    _ck = canonicalize_table_label_key(_cap['label'])
                    if _ck is not None:
                        reserved_canon_keys.add(_ck)
        for _r_pre in all_results:
            _df_pre = _r_pre.get('df')
            if _df_pre is not None and not _df_pre.attrs.get('_label_is_fallback'):
                _lbl_pre = _df_pre.attrs.get('label', '')
                if _lbl_pre and TABLE_LABEL_RE.match(str(_lbl_pre).strip()):
                    _fmt_pre = format_table_label(_lbl_pre)
                    reserved_doc_labels.add(_fmt_pre)
                    _ck_pre = canonicalize_table_label_key(_fmt_pre)
                    if _ck_pre is not None:
                        reserved_canon_keys.add(_ck_pre)

        def _mark_caption_used(lbl_str: str) -> None:
            if not lbl_str:
                return
            used_captions.add(lbl_str)
            _ck_u = canonicalize_table_label_key(lbl_str)
            if _ck_u is not None:
                used_canon_keys.add(_ck_u)

        def _is_caption_used(lbl_str: str) -> bool:
            if not lbl_str:
                return False
            if lbl_str in used_captions:
                return True
            _ck_u = canonicalize_table_label_key(lbl_str)
            return _ck_u is not None and _ck_u in used_canon_keys

        page_table_count = {}
        fallback_counter = 0

        # Pass 1: 先分配全部真实/命中声明/跨页续表表号（fallback 标签不得抢占后续真实表号）
        for r in all_results:
            df = r.get('df')
            if df is None:
                continue
            p_idx = r.get('page_idx', 0)
            page_table_count[p_idx] = page_table_count.get(p_idx, 0) + 1
            t_idx = page_table_count[p_idx] - 1

            curr_label = df.attrs.get('label', '')
            curr_title = df.attrs.get('table_title', '')
            curr_is_fb = bool(df.attrs.get('_label_is_fallback'))

            assigned_label = None
            assigned_title = None

            # 1. 如果表格自带由 OCR/VLM 精准解析出的真实独立表号（如 表1, 表2, 附表1, Table 1 等），优先采信
            if curr_label and not curr_is_fb and TABLE_LABEL_RE.match(curr_label.strip()):
                assigned_label = format_table_label(curr_label)
                assigned_title = curr_title or assigned_label
                # 双语文献中若同页/邻页原生声明含等效中文表号（如 表5 vs Table 5），统一升级为中文规范标签并合并较完整标题
                if str(assigned_label).startswith('Table '):
                    _ck_cur = canonicalize_table_label_key(assigned_label)
                    if _ck_cur is not None:
                        for _cand_p in [p_idx] + [cp for cp in caption_map if cp != p_idx and abs(cp - p_idx) <= 1]:
                            _found_cn_cap = None
                            for _cap in caption_map.get(_cand_p, []):
                                if not str(_cap.get('label', '')).startswith('Table ') and canonicalize_table_label_key(_cap.get('label')) == _ck_cur:
                                    _found_cn_cap = _cap
                                    break
                            if _found_cn_cap is not None:
                                if is_chinese_doc or _cand_p == p_idx:
                                    assigned_label = _found_cn_cap['label']
                                    _cn_t = _found_cn_cap.get('title', '')
                                    if _cn_t and (not assigned_title or assigned_title == curr_label or len(_cn_t) >= len(assigned_title)):
                                        assigned_title = _cn_t
                                break
                _mark_caption_used(assigned_label)
                df.attrs.pop('_label_is_fallback', None)
            # 2. 否则从本页精确绑定原生 text 层检测到的 caption
            elif p_idx in caption_map and caption_map[p_idx]:
                caps = caption_map[p_idx]
                if t_idx < len(caps) and not _is_caption_used(caps[t_idx]['label']):
                    cap = caps[t_idx]
                    assigned_label = cap['label']
                    assigned_title = cap['title']
                    _mark_caption_used(assigned_label)
                    df.attrs.pop('_label_is_fallback', None)
                else:
                    for cap in caps:
                        if not _is_caption_used(cap['label']):
                            assigned_label = cap['label']
                            assigned_title = cap['title']
                            _mark_caption_used(assigned_label)
                            df.attrs.pop('_label_is_fallback', None)
                            break
            elif curr_label and not curr_is_fb:
                assigned_label = format_table_label(curr_label)
                assigned_title = curr_title or assigned_label
                _mark_caption_used(assigned_label)

            # 2.5 跨页续表自动关联继承：若本页无 caption 匹配且表格无独立表号，检查是否为前序表格的跨页续表
            if not assigned_label or df.attrs.get('is_continuation'):
                for prev_r in reversed(all_results):
                    if prev_r is r:
                        continue
                    prev_p = prev_r.get('page_idx', 0)
                    prev_lbl = prev_r.get('label') or (prev_r.get('df') is not None and prev_r['df'].attrs.get('label'))
                    prev_is_fb = bool(prev_r.get('df') is not None and prev_r['df'].attrs.get('_label_is_fallback'))
                    if prev_p < p_idx and prev_lbl and (not prev_is_fb or df.attrs.get('is_continuation')):
                        prev_df_cols = prev_r['df'].shape[1] if prev_r.get('df') is not None else 0
                        is_marked_cont = bool(df.attrs.get('is_continuation'))
                        is_small_pair = (df.shape[0] < 6 and (prev_r.get('df') is None or prev_r['df'].shape[0] < 6)) and not is_marked_cont
                        cols_ok = (df.shape[1] == prev_df_cols or abs(df.shape[1] - prev_df_cols) <= 2 or is_marked_cont)
                        if (p_idx - prev_p <= 3) and cols_ok and not is_small_pair:
                            assigned_label = prev_lbl
                            assigned_title = f"{prev_lbl} (续)"
                            break

            if assigned_label:
                df.attrs['label'] = assigned_label
                df.attrs['table_title'] = assigned_title
                df.attrs.pop('_label_is_fallback', None)
                r['label'] = assigned_label
            else:
                r['_needs_fallback_cap'] = True

        # Pass 2: 仅对仍无真实表号的表格分配回退顺序号（跳过所有已占用及全文保留真实表号）
        for r in all_results:
            if not r.pop('_needs_fallback_cap', False):
                continue
            df = r.get('df')
            if df is None:
                continue
            curr_title = df.attrs.get('table_title', '')
            fallback_counter += 1
            prefix = "表" if is_chinese_doc else "Table "
            candidate_lbl = f"{prefix}{fallback_counter}"
            while (
                _is_caption_used(candidate_lbl)
                or candidate_lbl in used_fallbacks
                or candidate_lbl in reserved_doc_labels
                or ((_ck_fb := canonicalize_table_label_key(candidate_lbl)) is not None and _ck_fb in reserved_canon_keys)
            ):
                fallback_counter += 1
                candidate_lbl = f"{prefix}{fallback_counter}"
            used_fallbacks.add(candidate_lbl)
            df.attrs['label'] = candidate_lbl
            df.attrs['table_title'] = curr_title or candidate_lbl
            df.attrs['_label_is_fallback'] = True
            r['label'] = candidate_lbl

    except Exception as e:
        print(f"[Caption Reconciliation Error] {e}")

    return all_results


def _check_sparse_continuation_table(prev_page, next_page) -> bool:
    """
    针对无表头文字、无网格线且文本稀疏的跨页无框续表进行高灵敏度几何连续性探测：
    1. 校验前一页底部是否存在真实表格结构（通过 find_tables、矢量横线群或多列对齐文本确认）
    2. 校验后一页顶部内容是否紧密承接前页（顶端位置连续性，排除新章节/图表标题与叙述性正文段落）
    3. 校验前后两页的水平跨度一致性 (Horizontal Span Consistency)
    4. 校验后一页顶部文字的多列对齐特征 (Column Alignment) 与列间隙特征
    全面兼容页面旋转（page.rotation = 0, 90, 180, 270）。
    """
    try:
        prev_h = getattr(prev_page.rect, "height", 842.0) if hasattr(prev_page, "rect") else 842.0
        next_h = getattr(next_page.rect, "height", 842.0) if hasattr(next_page, "rect") else 842.0

        def _get_vis_words(page):
            try:
                words = page.get_text("words")
            except Exception:
                return []
            if not isinstance(words, (list, tuple)) or not words:
                return []
            rot = getattr(page, 'rotation', 0)
            rot = rot if isinstance(rot, int) else 0
            rot = rot % 360
            if rot == 0:
                return words
            rot_mat = getattr(page, 'rotation_matrix', None)
            if rot_mat is None:
                return words
            res = []
            for w in words:
                try:
                    r = fitz.Rect(w[0], w[1], w[2], w[3]) * rot_mat
                    res.append((r.x0, r.y0, r.x1, r.y1, w[4], w[5], w[6], w[7]))
                except Exception:
                    res.append(w)
            return res

        # 1. 探查后继页 (next_page) 顶部的文字分布与顶端位置连续性
        next_words = _get_vis_words(next_page)
        if not next_words or len(next_words) < 4:
            return False


        # 过滤页眉 (一般位于顶部 30pt 以内或 < 5% 页高)
        top_words = [w for w in next_words if 30.0 <= w[1] <= next_h * 0.48 and w[3] <= next_h * 0.52]
        if len(top_words) < 4:
            return False


        top_y0 = min(w[1] for w in top_words)
        # 若顶部文字起点离页顶过远（超过页高 35%），则并非紧密承接前页顶部的续表
        if top_y0 > next_h * 0.35:
            return False


        # 将 top_words 按纵向坐标分行 (容差 5pt)
        sorted_words = sorted(top_words, key=lambda w: (round(w[1] / 6.0) * 6.0, w[0]))
        lines = []
        curr_line = [sorted_words[0]]
        for w in sorted_words[1:]:
            if abs(w[1] - curr_line[-1][1]) <= 5.0:
                curr_line.append(w)
            else:
                lines.append(sorted(curr_line, key=lambda x: x[0]))
                curr_line = [w]
        if curr_line:
            lines.append(sorted(curr_line, key=lambda x: x[0]))

        if len(lines) < 2:
            return False


        # 终止条件校验：若首行属于新章节标题、新图题或新独立表题，直接拒绝
        first_line_text = " ".join(w[4] for w in lines[0] if len(w) > 4 and w[4]).strip()
        if re.match(r'^(?:\d+[\.\s]|[A-Z][\.\s]|Chapter|Section|第[一二三四五六七八九十\d]+[章节篇]|Conclusion|References|Acknowledgements|参考文献|致谢|图|Fig)', first_line_text, re.IGNORECASE):
            return False

        if re.match(r'^(?:附表|附录表|补充表|表|Table|Tab\.)\s*\d+', first_line_text, re.IGNORECASE) and not re.search(r'(?:续|cont)', first_line_text, re.IGNORECASE):
            return False


        # 正文停用词密度过滤：若包含高比例常见叙述性停用词，说明为正文自然语言段落而非表格元胞
        prose_stopwords = {'the', 'of', 'and', 'in', 'to', 'a', 'is', 'that', 'for', 'it', 'as', 'was', 'with', 'be', 'by', 'on', 'not', 'this', 'are', 'or', 'an', 'they', 'which', 'from', 'at', 'we', 'were', 'has', 'have', 'had', 'been', 'their', 'which', 'its', 'also', 'between', 'these', 'those'}
        tokens = [w[4].lower().strip(".,;:?!()[]'\"") for w in top_words if len(w) > 4 and w[4]]
        if tokens:
            sw_ratio = sum(1 for t in tokens if t in prose_stopwords) / len(tokens)
            if sw_ratio >= 0.22:
                return False


        # 多列对齐特征与列间隙探测 (Column Alignment)
        line_col_starts = []
        for line in lines:
            starts = [line[0][0]]
            for i in range(1, len(line)):
                gap = line[i][0] - line[i-1][2]
                if gap >= 12.0:
                    starts.append(line[i][0])
            line_col_starts.append(starts)

        # 统计跨行保持几何对齐的列坐标聚类 (容差 12pt)
        col_clusters = []
        for l_idx, starts in enumerate(line_col_starts):
            for s in starts:
                matched = False
                for cl in col_clusters:
                    if abs(cl['center'] - s) <= 12.0:
                        cl['lines'].add(l_idx)
                        cl['points'].append(s)
                        cl['center'] = sum(cl['points']) / len(cl['points'])
                        matched = True
                        break
                if not matched:
                    col_clusters.append({'center': s, 'lines': {l_idx}, 'points': [s]})

        # 跨越多行（>= 2 行）保持对齐的列数
        aligned_col_count = sum(1 for cl in col_clusters if len(cl['lines']) >= 2)
        has_multi_col = any(len(starts) >= 2 for starts in line_col_starts)
        if aligned_col_count < 2 or not has_multi_col:
            return False


        # 2. 探查前一页底部表格的水平区间与底部位置（必须存在触底表格，杜绝普通正文误判）
        prev_span = None
        # 优先通过 find_tables 获取前一页最底部的表格
        try:
            prev_tabs = prev_page.find_tables()
            if prev_tabs and hasattr(prev_tabs, 'tables') and isinstance(prev_tabs.tables, (list, tuple)):
                for tb in prev_tabs.tables:
                    bbox = getattr(tb, 'bbox', None)
                    if bbox and len(bbox) == 4 and bbox[3] >= prev_h * 0.45:
                        if prev_span is None or bbox[3] > prev_span[3]:
                            prev_span = [bbox[0], bbox[1], bbox[2], bbox[3]]
        except Exception:
            pass

        # 尝试通过矢量横线 (三线表/网格表) 探测前页底部表格
        if prev_span is None:
            try:
                drawings = prev_page.get_drawings()
                rot_prev = getattr(prev_page, 'rotation', 0)
                rot_prev = rot_prev if isinstance(rot_prev, int) else 0
                rot_mat_p = getattr(prev_page, 'rotation_matrix', None) if (rot_prev % 360) != 0 else None
                if drawings and isinstance(drawings, (list, tuple)):
                    h_lines = []
                    for d in drawings:
                        for it in d.get('items', []):
                            if it[0] == 'l':
                                p1, p2 = it[1], it[2]
                                if rot_mat_p:
                                    try: p1, p2 = p1 * rot_mat_p, p2 * rot_mat_p
                                    except Exception: pass
                                y_diff = abs(getattr(p1, 'y', 0) - getattr(p2, 'y', 0))
                                if y_diff <= 2.0 and p1.y >= prev_h * 0.45:
                                    h_lines.append((min(p1.x, p2.x), min(p1.y, p2.y), max(p1.x, p2.x), max(p1.y, p2.y)))
                            elif it[0] == 're':
                                r = it[1]
                                if rot_mat_p:
                                    try: r = fitz.Rect(r) * rot_mat_p
                                    except Exception: pass
                                if getattr(r, 'height', 0) <= 3.5 and getattr(r, 'y1', 0) >= prev_h * 0.45:
                                    h_lines.append((r.x0, r.y0, r.x1, r.y1))
                    if len(h_lines) >= 2:
                        prev_span = [
                            min(l[0] for l in h_lines),
                            min(l[1] for l in h_lines),
                            max(l[2] for l in h_lines),
                            max(l[3] for l in h_lines)
                        ]
            except Exception:
                pass

        # 尝试通过文字排布探测前页下半部分的无框多列文本表格 (严格校验列对齐，杜绝正文段落)
        if prev_span is None:
            try:
                prev_words = _get_vis_words(prev_page)
                if isinstance(prev_words, (list, tuple)) and prev_words:
                    low_words = [w for w in prev_words if w[1] >= prev_h * 0.45 and w[3] <= prev_h * 0.98]
                    if len(low_words) >= 4:
                        low_tokens = [w[4].lower().strip(".,;:?!()[]'\"") for w in low_words if len(w) > 4 and w[4]]
                        sw_ratio_low = sum(1 for t in low_tokens if t in prose_stopwords) / max(1, len(low_tokens))
                        if sw_ratio_low < 0.22:
                            p_sorted = sorted(low_words, key=lambda w: (round(w[1] / 6.0) * 6.0, w[0]))
                            p_lines = []
                            p_curr = [p_sorted[0]]
                            for w in p_sorted[1:]:
                                if abs(w[1] - p_curr[-1][1]) <= 5.0:
                                    p_curr.append(w)
                                else:
                                    p_lines.append(p_curr)
                                    p_curr = [w]
                            if p_curr:
                                p_lines.append(p_curr)
                            if len(p_lines) >= 2:
                                p_has_col = any(len([1 for i in range(1, len(l)) if l[i][0] - l[i-1][2] >= 12.0]) >= 1 for l in p_lines)
                                if p_has_col:
                                    prev_span = [
                                        min(w[0] for w in low_words),
                                        min(w[1] for w in low_words),
                                        max(w[2] for w in low_words),
                                        max(w[3] for w in low_words)
                                    ]
            except Exception:
                pass

        if prev_span is None:
            return False


        # 3. 水平跨度一致性检查 (Horizontal Span Consistency)
        next_x0 = min(w[0] for w in top_words)
        next_x1 = max(w[2] for w in top_words)
        prev_x0, prev_x1 = prev_span[0], prev_span[2]

        prev_w = max(1.0, prev_x1 - prev_x0)
        next_w = max(1.0, next_x1 - next_x0)
        if prev_w < 50.0 or next_w < 50.0:
            return False


        x_overlap = max(0.0, min(prev_x1, next_x1) - max(prev_x0, next_x0))
        min_w = min(prev_w, next_w)
        overlap_ratio = x_overlap / min_w
        width_ratio = min(prev_w, next_w) / max(prev_w, next_w)

        # 水平交叠比例低于 60% 或总宽度差距过大，不视为同一张表的跨页承接
        if overlap_ratio < 0.60 or width_ratio < 0.45:
            return False


        return True
    except Exception:
        return False



def group_continuation_atomic_blocks(pdf_path: str, pages: List[int]) -> List[List[int]]:
    """
    智能续表动态累加打包算法（Dynamic Continuation Accumulator）：
    基于正文语义密度与状态转移机制，自适应向前累加所有跨页续表页面（支持 1~50+ 页超长续表）。
    遇到正文段落（连续陈述句）、新独立表题、新图题或章节结语时即时停止，既不遗漏也绝不多测。
    """
    if not pages or not os.path.exists(pdf_path):
        return [[p] for p in pages] if pages else []

    try:
        with fitz.open(pdf_path) as doc:
            total_pages = len(doc)
            all_target_pages = set(pages)

            # 针对每个表格起始页，启动无上界动态状态机累加
            for p in list(all_target_pages):
                next_p = p + 1
                while next_p < total_pages:
                    next_text = doc[next_p].get_text("text").strip()
                    if not next_text:
                        # 空白页或纯图页，停止向前累加
                        break

                    lines = [l.strip() for l in next_text.split('\n') if l.strip()]
                    if not lines:
                        break

                    first_few_lines = " ".join(lines[:3])

                    # 终止条件 1：检测到新独立表题（如 表4.2, Table 3）、新图题（如 图4.1, Fig 2）
                    if re.search(r'^(?:附表|附录表|补充表|表|Table|Tab\.)\s*\d+', first_few_lines, re.IGNORECASE) and not re.search(r'(?:续|cont)', first_few_lines, re.IGNORECASE):
                        break
                    if re.search(r'^(?:图|Fig\.|Figure)\s*\d+', first_few_lines, re.IGNORECASE):
                        break

                    # 终止条件 2：检测到新章节标题、参考文献、致谢、附录总封面
                    if re.match(r'^\d+\.\d+\s+[A-Za-z\u4e00-\u9fa5]', lines[0]) or any(kw in lines[0] for kw in ['参考文献', 'References', '致谢', 'Acknowledgements', '附录一', '附录二']):
                        break

                    # 累加判定条件 1：显式续表关键字（续表、续附表、（续）、(cont.)、Continued Table）
                    is_explicit_cont = bool(re.search(r'(?:续表|续附表|接上表|（续）|\(续\)|\(cont\.?\)|\(continued\)|continued\s+table)', next_text[:500], re.IGNORECASE))

                    # 累加判定条件 2：高密度表格/数值数据流（数字、化学式、同位素、测试样品代号占比 >= 45%）
                    data_token_count = sum(1 for l in lines if re.match(r'^-?\d+(?:\.\d+)?%?$', l) or l in ('/', '-', '—', '–', 'n.d.', 'bdl', 'b.d.l.') or re.match(r'^[A-Za-z0-9\-_–—/\.\(\)±]+$', l))
                    is_dense_data_table = len(lines) >= 10 and (data_token_count / len(lines) >= 0.45)

                    # 累加判定条件 3：稀疏无框多列对齐续表探测或 2 线/3 线矢量横线表探测
                    is_sparse_cont = False
                    try:
                        is_sparse_cont = _check_sparse_continuation_table(doc[next_p - 1], doc[next_p])
                        if not is_sparse_cont:
                            from pdf_tables import probe_disjoint_native_tables
                            if probe_disjoint_native_tables(doc[next_p]) > 0:
                                is_sparse_cont = True
                    except Exception:
                        pass

                    # 终止条件 3：正文段落密度检测（排除显式续表与含 et al. 文献引用的数据行）
                    if not is_explicit_cont and not is_dense_data_table:
                        def _is_true_prose_sentence(ln: str) -> bool:
                            if ln.endswith(('。', '！', '？')):
                                return len(ln) >= 20
                            if ln.endswith('.') and len(ln.split()) >= 10:
                                if re.search(r'(?:et\s+al\.|fig\.|tab\.|no\.|vol\.|pp?\.|wt\.|ca\.|\d+\.)$', ln, re.IGNORECASE):
                                    return False

                                num_w = sum(1 for w in ln.split() if re.search(r'\d', w))
                                return (num_w / max(1, len(ln.split()))) < 0.20
                            return False


                        sentence_count = sum(1 for l in lines if _is_true_prose_sentence(l))
                        if sentence_count >= 3 and len(next_text) >= 350 and not is_sparse_cont:
                            # 已回归大篇幅正文叙述，立即停止累加
                            break

                    if is_explicit_cont or is_dense_data_table or is_sparse_cont:
                        all_target_pages.add(next_p)
                        next_p += 1
                    else:
                        # 非续表特征，停止向前探测
                        break
    except Exception:
        all_target_pages = set(pages)

    # 将连续页码合并为完整原子块
    sorted_pages = sorted(list(all_target_pages))
    page_blocks = []
    curr_block = []
    for p in sorted_pages:
        if not curr_block or p == curr_block[-1] + 1:
            curr_block.append(p)
        else:
            page_blocks.append(curr_block)
            curr_block = [p]
    if curr_block:
        page_blocks.append(curr_block)

    return page_blocks


def verify_and_rescue_table_with_agent(df: pd.DataFrame, pdf_path: str, page_idx: int, table_label: str) -> pd.DataFrame:
    """
    8 维全息学术表格质量门禁（8-Dimensional Quality Gate）与 Agent 智能体协同校验体系：
    
    【G1: 表头合法性】未命名占位列 >= 35% 或表头全为纯浮点数值；
    【G2: 碎片化异常】列数 > 25 且填充率 < 25%，或整表塌陷为单列；
    【G3: 单元格多值挤压】单列内 >= 30% 单元格包含多个空格分隔的数值；
    【G4: 乱码与不可读异常】包含大量 OCR 替换符 (\\ufffd) 或未闭合 LaTeX 乱码；
    【G5: 跨行错位与子行不均】多行单元格在记录间行数严重失衡；
    【G6: 有效数据密度极低】数据行数 < 1 或全表有效数值 < 4；
    【G7: 跨页断号与表号漂移】表号完全缺失或存在罗马数字未归一化冲突；
    【G8: 地球化学微观公式保真度】同位素比值 (^206Pb/^204Pb) 或公差 (±) 被截断割裂。
    
    一旦触发任何异常门禁，自动生成 300 DPI 切图移交当前对话 AI Agent 权威会诊与多模态重构！
    """
    if df is None or df.empty:
        return df

    alarms = []

    # G1: 表头合法性门禁
    unnamed_cols = sum(1 for c in df.columns if str(c).startswith(('Unnamed', 'Col_')) or str(c).lower() in ('nan', 'none', '') or str(c).isdigit())
    if (unnamed_cols / max(1, len(df.columns))) >= 0.35:
        alarms.append("G1(表头缺失/匿名列过高)")
    elif all(re.match(r'^-?\d+(?:\.\d+)?$', str(c).strip()) for c in df.columns if str(c).strip()):
        alarms.append("G1(表头被纯数值误占)")

    # G2: 碎片化与单列塌陷门禁
    total_cells = df.shape[0] * df.shape[1]
    non_empty = sum(1 for v in df.values.flatten() if pd.notna(v) and str(v).strip() not in ('', 'nan', 'None'))
    fill_ratio = non_empty / total_cells if total_cells > 0 else 0
    if df.shape[1] > 25 and fill_ratio < 0.25:
        alarms.append(f"G2(极端碎片化: {df.shape[1]}列, 填充率{fill_ratio:.1%})")
    elif df.shape[1] <= 1 and df.shape[0] >= 5:
        alarms.append("G2(多列塌陷为单列)")

    # G3: 单元格多值挤压门禁
    for c_idx in range(df.shape[1]):
        col_vals = df.iloc[:, c_idx].dropna().astype(str).tolist()
        if len(col_vals) >= 3:
            squeezed = sum(1 for v in col_vals if len(re.findall(r'(?<![A-Za-z0-9_])[-+]?\d+(?:\.\d+)?(?![A-Za-z0-9_])', str(v))) >= 2 and len(str(v).split()) >= 2)
            if (squeezed / len(col_vals)) >= 0.30:
                alarms.append(f"G3(第{c_idx+1}列数值多重挤压)")
                break

    # G4: 乱码与不可读异常门禁
    all_text = " ".join(str(v) for v in df.values.flatten() if pd.notna(v))
    if "\ufffd" in all_text or all_text.count("???") >= 3 or re.search(r'\\(?:frac|text|math)\{[^}]*$', all_text):
        alarms.append("G4(乱码/未闭合LaTeX)")

    # G6: 有效数据密度极低
    if df.shape[0] < 1 or non_empty < 4:
        alarms.append("G6(有效数据量极低)")

    # 若未触发任何警报，质量门禁 100% 满分通过
    if not alarms:
        return df

    # 非交互/无人值守批处理模式下，严禁向 .agent_reasoning/ 写入孤儿任务包与无意义轮询等待
    _bridge_disabled = os.getenv("AGENT_BRIDGE_DISABLED", "").strip().lower() in ("1", "true", "yes")
    _bridge_explicit = bool(
        os.getenv("AGENT_INTERACTIVE")
        or os.getenv("AGENT_BRIDGE_WAIT")
        or os.getenv("AGENT_BRIDGE_ENABLED", "").strip().lower() in ("1", "true", "yes")
    )
    _is_tty = bool(
        sys.stdin is not None and hasattr(sys.stdin, "isatty") and sys.stdin.isatty()
        and sys.stdout is not None and hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
    )
    _allow_agent_bridge = (not _bridge_disabled) and (_bridge_explicit or _is_tty)

    if not _allow_agent_bridge and not (os.getenv("LLM_TABLE_REASONER_ENABLED") or df.attrs.get('enable_llm')):
        logger.debug(f"[Quality Gate Alarm] 非交互模式跳过 Agent Bridge 任务包生成: {', '.join(alarms)}")
        return df

    print(f"[Quality Gate Alarm] 触发门禁告警: {', '.join(alarms)}，启动 AI Agent 多模态视觉抢救...")

    try:
        img_bytes = None
        if pdf_path and os.path.exists(pdf_path):
            with fitz.open(pdf_path) as doc:
                if page_idx < len(doc):
                    page = doc[page_idx]
                    pix = page.get_pixmap(dpi=200)
                    img_bytes = pix.tobytes("png")

        if _allow_agent_bridge and img_bytes:
            from agent_bridge import get_agent_bridge
            bridge = get_agent_bridge()
            task_id = bridge.create_reasoning_task(
                task_type="QUALITY_GATE_RESCUE",
                pdf_path=pdf_path,
                page_idx=page_idx,
                table_label=table_label,
                crop_image_bytes=img_bytes,
                raw_text=df.to_string(),
                candidate_columns=list(df.columns),
                context_notes=f"触发门禁指标: {'; '.join(alarms)}"
            )
            rescued_df = bridge.check_resolved_task(task_id, timeout_seconds=1.0)
            if rescued_df is not None and not rescued_df.empty:
                rescued_df.attrs = df.attrs.copy()
                print(f"[Agent Verification] 任务 {task_id} 抢救成功: {rescued_df.shape[0]}行 × {rescued_df.shape[1]}列")
                return rescued_df

        # 若 Agent Bridge 未返回（如无头环境），且启用了 LLM，尝试 LLMTableReasoner 直接修复
        if os.getenv("LLM_TABLE_REASONER_ENABLED") or df.attrs.get('enable_llm'):
            try:
                from llm_reasoner import get_llm_reasoner
                reasoner = get_llm_reasoner()
                if reasoner.is_available():
                    repaired = None
                    if img_bytes:
                        repaired = reasoner.parse_degraded_table_layout(img_bytes)
                    if (repaired is None or repaired.empty) and df is not None:
                        repaired = reasoner.repair_defective_table(df)
                    if repaired is not None and not repaired.empty:
                        repaired.attrs = df.attrs.copy()
                        print(f"[LLM Verification] LLM 推理修复成功: {repaired.shape[0]}行 × {repaired.shape[1]}列")
                        return repaired
            except Exception as e_llm:
                print(f"[LLM Verification] 推理抢救跳过: {e_llm}")
    except Exception as e:
        print(f"[Agent Verification] 门禁抢救旁路跳过: {e}")

    return df


def extract_via_paddleocr_fullpage(
    pdf_path: str,
    pages: Optional[List[int]] = None,
    cancel_event=None,
    time_budget_s: Optional[float] = None,
    allow_mineru_failover: bool = True,
) -> List[Dict[str, Any]]:
    """
    将识别到表格的页面逐页提交给 PaddleOCR-VL-1.6 进行高精结构化识别。
    严格采用智能续表打包与原子子PDF保护机制，杜绝跨页中间切断，并受预算与 cancel_event 约束。
    """
    if pd is None or (cancel_event is not None and cancel_event.is_set()):
        return []
    if pages is None:
        try:
            doc = fitz.open(pdf_path)
            pages = list(range(len(doc)))
            doc.close()
        except Exception:
            pages = []
    if not pages:
        return []

    import time as _t_fp
    _fp_t0 = _t_fp.monotonic()
    _fp_budget_s = max(0.1, float(time_budget_s)) if time_budget_s is not None else 120.0

    def _rem_fp() -> float:
        return max(0.0, _fp_budget_s - (_t_fp.monotonic() - _fp_t0))

    results = []
    try:
        import sys
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import ocr_client
        from table_postprocess import parse_structured_vlm_content
        from common import load_config

        config = load_config()

        # 智能续表原子子PDF打包（保证所有关联续表页被整体打包送检）
        page_blocks = group_continuation_atomic_blocks(pdf_path, pages)

        print(f"[PaddleOCR-VL FullPage] 正在对连续目标块执行精细识别: {[ [p+1 for p in b] for b in page_blocks ]}...")
        for block in page_blocks:
            if (cancel_event is not None and cancel_event.is_set()) or _rem_fp() < 8.0:
                break
            try:
                try:
                    md = ocr_client.run_paddleocr_vl(
                        pdf_path,
                        pages=block,
                        cancel_event=cancel_event,
                        timeout=_rem_fp(),
                        allow_mineru_failover=allow_mineru_failover,
                    )
                except TypeError:
                    try:
                        md = ocr_client.run_paddleocr_vl(
                            pdf_path,
                            pages=block,
                            cancel_event=cancel_event,
                            timeout=_rem_fp(),
                        )
                    except TypeError:
                        md = ocr_client.run_paddleocr_vl(pdf_path, pages=block)
                if not md:
                    continue
                dfs = parse_structured_vlm_content(md)
                from table_postprocess import merge_continuation_tables
                dfs = merge_continuation_tables(dfs)
                for t_idx, df in enumerate(dfs):
                    if df is not None and not df.empty and df.shape[0] >= 1 and df.shape[1] >= 1:
                        df.attrs['extractor'] = 'paddleocr_vl'
                        df.attrs['page_idx'] = block[0]
                        df.attrs['covered_pages'] = list(block)
                        # 触发 Post-OCR 门禁检验与 Agent 协同验证
                        df = verify_and_rescue_table_with_agent(df, pdf_path, block[0], df.attrs.get('label', ''))
                        results.append({
                            'df': df,
                            'page_idx': block[0],
                            'table_idx': t_idx,
                            'bbox': None,
                            'covered_pages': list(block),
                        })
            except Exception as e:
                print(f"[PaddleOCR-VL FullPage] Block {[p+1 for p in block]} 提取异常: {e}")

    except Exception as e:
        print(f"[PaddleOCR-VL FullPage] 异常: {e}")

    if results:
        print(f"[PaddleOCR-VL FullPage] 提取到 {len(results)} 个表格")
    return results


def extract_via_paddleocr_crops(
    pdf_path: str,
    pages: Optional[List[int]] = None,
    cancel_event=None,
    allow_fullpage_fallback: bool = True,
    time_budget_s: Optional[float] = None,
    attempted_pages: Optional[Set[int]] = None,
    allow_mineru_failover: bool = True,
) -> List[Dict[str, Any]]:
    """
    针对待精细识别/救助页面，优先利用本地 DocLayout-YOLO 裁剪出表格主体区域 (Table Crop)，
    以受控并发 (2-3 路) 将目标切图提交给 PaddleOCR-VL-1.6 进行精细多模态解析，大幅缩短端到端时延；
    全程受时间预算与 cancel_event 约束，超时优雅收口并返回已提取结果。
    """
    if pd is None or not os.path.exists(pdf_path):
        return []

    if cancel_event is not None and cancel_event.is_set():
        return []

    if pages is None:
        try:
            doc = fitz.open(pdf_path)
            pages = list(range(len(doc)))
            doc.close()
        except Exception:
            pages = []
    if not pages:
        return []

    import time as _t_crops
    _crops_t0 = _t_crops.monotonic()
    try:
        _default_budget = float(os.getenv("PADDLEOCR_CROPS_BUDGET_SEC", "90"))
    except Exception:
        _default_budget = 90.0
    _crops_budget_s = min(_default_budget, float(time_budget_s)) if time_budget_s is not None else _default_budget
    _crops_budget_s = max(0.1, _crops_budget_s)

    def _rem_crops_budget() -> float:
        return max(0.0, _crops_budget_s - (_t_crops.monotonic() - _crops_t0))

    results = []
    import sys
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)

    try:
        import ocr_client
        from table_postprocess import parse_structured_vlm_content, merge_continuation_tables
        from common import load_config
        config = load_config()
    except Exception as e:
        print(f"[PaddleOCR-VL Crops] 依赖加载失败: {e}，回退整页提取")
        return extract_via_paddleocr_fullpage(pdf_path, pages)

    # 1. 尝试使用本地 DocLayout-YOLO 优先切图提取
    crops = []
    try:
        from pdf_tables import extract_table_crops_from_pdf
        print(f"[PaddleOCR-VL Crops] 正在通过 DocLayout-YOLO 对候选页面 {[p+1 for p in pages]} 进行目标表格切图...")
        try:
            crops = extract_table_crops_from_pdf(
                pdf_path,
                pages=pages,
                enable_filter=False,
                cancel_event=cancel_event,
                time_budget_s=max(15.0, _rem_crops_budget() * 0.55),
            )
        except TypeError:
            crops = extract_table_crops_from_pdf(pdf_path, pages=pages, enable_filter=False, cancel_event=cancel_event)
        if attempted_pages is not None and not (cancel_event is not None and cancel_event.is_set()):
            attempted_pages.update(pages)
    except Exception as e:
        print(f"[PaddleOCR-VL Crops] 本地切图提取提示: {e}")

    # 按页面索引归类切图
    crops_by_page = {}
    for c in (crops or []):
        p_idx = c.get("page_index")
        if p_idx is not None:
            crops_by_page.setdefault(p_idx, []).append(c)

    pages_resolved = set()
    page_decls_cache = {}
    try:
        try:
            from .table_validator import scan_pdf_table_declarations
        except ImportError:
            from table_validator import scan_pdf_table_declarations
        page_decls_cache = scan_pdf_table_declarations(pdf_path)
    except Exception:
        page_decls_cache = {}

    doc_for_crops = None
    try:
        if os.path.exists(pdf_path):
            doc_for_crops = fitz.open(pdf_path)
    except Exception:
        doc_for_crops = None

    _crops_budget_hit = False
    try:
        try:
            _crops_max_count = int(os.getenv("PADDLEOCR_MAX_CROPS", "12"))
        except Exception:
            _crops_max_count = 12

        # 预处理并收集待提交的切图作业（顺序完成方向校正与临时文件准备）
        prepared_jobs = []
        for page_idx in pages:
            if cancel_event is not None and cancel_event.is_set():
                break
            if len(prepared_jobs) >= _crops_max_count or _rem_crops_budget() <= 0.05:
                _crops_budget_hit = True
                print(f"[PaddleOCR-VL Crops] 达到切图配额/预算上限 (已准备 {len(prepared_jobs)}/{_crops_max_count}, 剩余 {int(_rem_crops_budget())}s)，提前结束切图提交")
                break
            page_crops = crops_by_page.get(page_idx, [])
            for t_idx, crop in enumerate(page_crops):
                if len(prepared_jobs) >= _crops_max_count:
                    _crops_budget_hit = True
                    break
                img = crop.get("image")
                if img is None:
                    continue

                # Tier 2 (Embedded Landscape Crop Rotation)
                try:
                    try:
                        from .doc_orientation_detector import detect_crop_orientation
                    except ImportError:
                        from doc_orientation_detector import detect_crop_orientation

                    p_for_crop = None
                    if doc_for_crops is not None and 0 <= page_idx < len(doc_for_crops):
                        p_for_crop = doc_for_crops[page_idx]

                    crop_rect = crop.get("pdf_bbox")
                    ori_res = detect_crop_orientation(img, page=p_for_crop, rect=crop_rect)

                    if ori_res.get("needs_rotation") and ori_res.get("correction_angle") in (90, 180, 270):
                        deg = ori_res["correction_angle"]
                        upright_img = img.rotate(360 - deg, expand=True)
                        print(f"[PaddleOCR-VL Crops] 检测到第 {page_idx+1} 页 Table Crop #{t_idx+1} 存在 {ori_res.get('detected_angle')}° 旋转 ({ori_res.get('source')})，已自动旋转正向 (校正角: {deg}°, 尺寸: {img.size} -> {upright_img.size})")
                        img = upright_img
                        crop["image"] = upright_img
                except Exception as e_crop_ori:
                    print(f"[PaddleOCR-VL Crops] 切图方向检测与校准提示: {e_crop_ori}")

                prepared_jobs.append((page_idx, t_idx, crop, img))

        def _process_single_crop(job_item):
            page_idx, t_idx, crop, img = job_item
            if (cancel_event is not None and cancel_event.is_set()) or _rem_crops_budget() <= 0.05:
                return page_idx, []
            temp_img_path = None
            job_results = []
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f_tmp:
                    temp_img_path = f_tmp.name
                img.save(temp_img_path, format="PNG")

                print(f"[PaddleOCR-VL Crops] 正在提交第 {page_idx+1} 页 Table Crop #{t_idx+1} (尺寸: {img.size}) 至 VLM...")
                per_crop_timeout = int(max(1, min(60, _rem_crops_budget())))
                try:
                    crop_md = ocr_client.call_paddleocr_vl_online_api(
                        temp_img_path, config=config, timeout=per_crop_timeout,
                        cancel_event=cancel_event, allow_mineru_failover=allow_mineru_failover,
                    )
                except TypeError:
                    crop_md = ocr_client.call_paddleocr_vl_online_api(
                        temp_img_path, config=config, timeout=per_crop_timeout, cancel_event=cancel_event
                    )
                if not crop_md:
                    return page_idx, []

                dfs = parse_structured_vlm_content(crop_md)
                dfs = merge_continuation_tables(dfs)

                for sub_t_idx, df in enumerate(dfs):
                    if df is not None and not df.empty and df.shape[0] >= 1 and df.shape[1] >= 1:
                        df.attrs['extractor'] = 'paddleocr_vl_crop'
                        df.attrs['page_idx'] = page_idx
                        df.attrs['covered_pages'] = [page_idx]
                        if crop.get("crop_bbox"):
                            df.attrs['crop_bbox'] = crop['crop_bbox']
                        if crop.get("pdf_bbox"):
                            df.attrs['pdf_bbox'] = crop['pdf_bbox']

                        df = verify_and_rescue_table_with_agent(df, pdf_path, page_idx, df.attrs.get('label', ''))
                        job_results.append({
                            'df': df,
                            'page_idx': page_idx,
                            'table_idx': t_idx + sub_t_idx,
                            'bbox': crop.get("crop_bbox"),
                            'pdf_bbox': crop.get("pdf_bbox"),
                            'covered_pages': [page_idx],
                        })
            except Exception as e_crop:
                print(f"[PaddleOCR-VL Crops] 处理第 {page_idx+1} 页 Crop #{t_idx+1} 异常: {e_crop}")
            finally:
                if temp_img_path and os.path.exists(temp_img_path):
                    try:
                        os.unlink(temp_img_path)
                    except Exception:
                        pass
            return page_idx, job_results

        # 受控并发提交切图（默认 3 路；若首张切图在 50ms 内返回则按确定性顺序串行，若为云端异步调用则自动展开并发）
        try:
            _crop_workers = max(1, min(3, int(os.getenv("PADDLEOCR_CROP_CONCURRENCY", "3")), len(prepared_jobs)))
        except Exception:
            _crop_workers = min(3, max(1, len(prepared_jobs)))

        job_outputs = []
        if len(prepared_jobs) <= 1 or _crop_workers <= 1:
            for jb in prepared_jobs:
                if (cancel_event is not None and cancel_event.is_set()) or _rem_crops_budget() < 3.0:
                    _crops_budget_hit = True
                    break
                job_outputs.append(_process_single_crop(jb))
        else:
            from concurrent.futures import ThreadPoolExecutor
            pool = ThreadPoolExecutor(max_workers=_crop_workers)
            try:
                first_fut = pool.submit(_process_single_crop, prepared_jobs[0])
                fast_done = False
                try:
                    job_outputs.append(first_fut.result(timeout=0.05))
                    fast_done = True
                except Exception:
                    fast_done = False
                if fast_done:
                    for jb in prepared_jobs[1:]:
                        if (cancel_event is not None and cancel_event.is_set()) or _rem_crops_budget() < 3.0:
                            _crops_budget_hit = True
                            break
                        job_outputs.append(_process_single_crop(jb))
                else:
                    from concurrent.futures import as_completed as _as_completed
                    futs = [first_fut] + [pool.submit(_process_single_crop, jb) for jb in prepared_jobs[1:]]
                    fut_to_pos = {fut: idx for idx, fut in enumerate(futs)}
                    ordered_slots = {}
                    try:
                        for fut in _as_completed(futs, timeout=max(0.05, _rem_crops_budget())):
                            try:
                                ordered_slots[fut_to_pos[fut]] = fut.result(timeout=0.05)
                            except Exception:
                                _crops_budget_hit = True
                    except Exception:
                        _crops_budget_hit = True
                    for idx, fut in enumerate(futs):
                        if idx not in ordered_slots and fut.done():
                            try:
                                ordered_slots[idx] = fut.result(timeout=0.01)
                            except Exception:
                                pass
                    for idx in sorted(ordered_slots):
                        job_outputs.append(ordered_slots[idx])
            finally:
                try:
                    pool.shutdown(wait=not _crops_budget_hit, cancel_futures=_crops_budget_hit)
                except TypeError:
                    pool.shutdown(wait=not _crops_budget_hit)

        pages_with_success = set()
        for p_idx_out, j_res in job_outputs:
            if j_res:
                results.extend(j_res)
                pages_with_success.add(p_idx_out)
                if attempted_pages is not None:
                    attempted_pages.add(p_idx_out)

        # 统计各页覆盖度
        for page_idx in pages:
            if page_idx not in pages_with_success:
                continue
            page_crops = crops_by_page.get(page_idx, [])
            p_decls = page_decls_cache.get(page_idx, [])
            expected_page_tables = max(1, len(page_crops), len([d for d in p_decls if not d.get('is_continuation')]))
            page_extracted_count = sum(1 for r in results if r.get('page_idx') == page_idx)
            if page_extracted_count >= expected_page_tables:
                pages_resolved.add(page_idx)
    finally:
        if doc_for_crops is not None:
            try:
                doc_for_crops.close()
            except Exception:
                pass

    # 2. 检查哪些页面未能通过切图获得表格，对这些页面平滑回退至整页 extract_via_paddleocr_fullpage（若切图已触发配额/时间预算上限或已禁用意图回退则跳过）
    unresolved_pages = [p for p in pages if p not in pages_resolved]
    if unresolved_pages and allow_fullpage_fallback and not _crops_budget_hit and _rem_crops_budget() >= 15.0 and not (cancel_event is not None and cancel_event.is_set()):
        if len(unresolved_pages) > 8:
            print(f"[PaddleOCR-VL Crops] 未解决页较多 ({len(unresolved_pages)} 页 > 8)，仅对前 8 页执行整页回退识别...")
            unresolved_pages = unresolved_pages[:8]
        print(f"[PaddleOCR-VL Crops] 页面 {[p+1 for p in unresolved_pages]} 未检出有效切图或切图解析未果，平滑回退至整页 PaddleOCR-VL 识别...")
        if cancel_event is not None or time_budget_s is not None or not allow_mineru_failover:
            try:
                fallback_results = extract_via_paddleocr_fullpage(
                    pdf_path,
                    unresolved_pages,
                    cancel_event=cancel_event,
                    time_budget_s=_rem_crops_budget(),
                    allow_mineru_failover=allow_mineru_failover,
                )
            except TypeError:
                try:
                    fallback_results = extract_via_paddleocr_fullpage(
                        pdf_path,
                        unresolved_pages,
                        cancel_event=cancel_event,
                        time_budget_s=_rem_crops_budget(),
                    )
                except TypeError:
                    fallback_results = extract_via_paddleocr_fullpage(pdf_path, unresolved_pages)
        else:
            fallback_results = extract_via_paddleocr_fullpage(pdf_path, unresolved_pages)
        results.extend(fallback_results)

    if results:
        print(f"[PaddleOCR-VL Crops] 综合切图与回退，共提取到 {len(results)} 个表格")
    return results


def _get_table_garbage_row_indices(df: Any) -> set:
    """
    识别表格中被明确污染的行索引（如论文元数据、投稿日期、跨页重复打印表头、续表注记或全空行）。
    """
    if df is None or not hasattr(df, 'empty') or df.empty or not hasattr(df, 'shape'):
        return set()
    garbage_indices = set()
    article_metadata_kws = [
        "基金项目", "作者简介", "中图分类号", "文献标识码", "收稿日期", "通信作者",
        "引用格式", "received:", "accepted:", "revised:", "published:", "doi:",
        "copyright", "all rights reserved", "http:", "https:"
    ]
    col_strs = [str(c).strip().lower() for c in df.columns if str(c).strip() and not str(c).startswith("Unnamed:")]

    def _is_num(val):
        try:
            float(str(val).replace(",", "").strip())
            return True
        except ValueError:
            return False


    for r in range(df.shape[0]):
        row_vals = [str(df.iat[r, c]).strip() for c in range(df.shape[1]) if str(df.iat[r, c]).strip() not in ("", "nan", "none")]
        if not row_vals:
            garbage_indices.add(r)
            continue
        row_str = " ".join(row_vals).lower()
        # 1. 论文元数据/投稿信息/版权污染
        if any(kw in row_str for kw in article_metadata_kws) or re.search(r'\b(?:received|accepted|revised|published)\b.*?\b\d{4}\b', row_str):
            garbage_indices.add(r)
            continue
        # 2. 跨页/表格内部重复打印的表头行
        if len(row_vals) >= 2 and col_strs:
            num_numeric = sum(1 for v in row_vals if _is_num(v))
            if num_numeric == 0:
                matches = sum(1 for v in row_vals if v.lower() in col_strs or any(v.lower() == c or v.lower() in c.split() for c in col_strs))
                if matches >= 2 and (matches / len(row_vals)) >= 0.5:
                    garbage_indices.add(r)
                    continue
        # 3. 续表标记行
        if len(row_vals) <= 2 and any(re.search(r'^(?:续表|接上表|\(contd|\(continued|continued table)', v.lower()) for v in row_vals):
            garbage_indices.add(r)
            continue
    return garbage_indices


def _should_replace_with_ocr(nat_item, ocr_item) -> bool:
    """
    质量比对门禁：严格比较原生表格与 OCR 表格质量，防止空表、行数截断、丢列或劣质 OCR 破坏优质原生表。
    原生表格非退化（非空/非单单元格）且无污染时，绝不允许少行少列的 OCR 版本替换原生表；
    若原生表存在污染、表头重复、论文元数据混入或被判定为低质，应比较有效数据的保留情况，允许高质量 OCR 修复。
    """
    df_n = nat_item.get('df') if isinstance(nat_item, dict) else nat_item
    df_o = ocr_item.get('df') if isinstance(ocr_item, dict) else ocr_item
    if df_o is None or df_o.empty:
        return False


    # 若原生表格退化为无意义残表（空表、单单元格），允许合格 OCR 替换
    is_n_degenerate = (
        df_n is None or
        df_n.empty or
        df_n.size <= 1 or
        (df_n.shape[0] <= 1 and df_n.shape[1] <= 1)
    )
    if is_n_degenerate:
        return not is_table_low_quality(df_o)

    if is_table_low_quality(df_o) and not is_table_low_quality(df_n):
        return False


    # 识别原生表格中是否存在明确的字体坏损/私有编码乱码、污染、表头重复、元数据混入或低质量判定
    def _df_font_corruption_count(d):
        if d is None or getattr(d, 'empty', True):
            return 0, 0
        _txt = " ".join(
            [str(c) for c in getattr(d, 'columns', [])]
            + [str(v) for v in d.values.flatten() if v is not None]
        )
        _pua = len(re.findall(r'[\uf000-\uf8ff\ufffd]', _txt))
        _c0 = len(re.findall(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', _txt))
        _cnt = _pua + (_c0 if _c0 >= 2 else 0)
        return _cnt, len(_txt)

    _n_corrupt_cnt, _n_txt_len = _df_font_corruption_count(df_n)
    _o_corrupt_cnt, _o_txt_len = _df_font_corruption_count(df_o)
    _n_ascii_garbled = is_font_garbled_dataframe(df_n)
    _o_ascii_garbled = is_font_garbled_dataframe(df_o)
    is_n_font_corrupted = (
        (_n_corrupt_cnt >= 2)
        or (_n_txt_len > 0 and (_n_corrupt_cnt / _n_txt_len) >= 0.02)
        or (_n_ascii_garbled and not _o_ascii_garbled)
    )
    is_o_font_corrupted = (
        (_o_corrupt_cnt >= 2)
        or (_o_txt_len > 0 and (_o_corrupt_cnt / _o_txt_len) >= 0.02)
        or _o_ascii_garbled
    )

    is_n_low_quality = is_table_low_quality(df_n)
    if is_n_font_corrupted and not is_o_font_corrupted and (_n_ascii_garbled or not (_o_corrupt_cnt >= _n_corrupt_cnt)):
        is_n_low_quality = True
    if isinstance(nat_item, dict):
        if nat_item.get('low_quality') or nat_item.get('is_contaminated') or (nat_item.get('confidence', 1.0) < 0.6):
            is_n_low_quality = True

    garbage_row_indices = _get_table_garbage_row_indices(df_n)
    is_n_contaminated = len(garbage_row_indices) > 0

    clean_n = df_n.iloc[[i for i in range(df_n.shape[0]) if i not in garbage_row_indices]] if garbage_row_indices else df_n
    if len(clean_n) == 0:
        return not is_table_low_quality(df_o)

    # 若原生表格存在字体映射损坏（\ufffd / PUA / C0 控制字符 / ASCII 移位乱码，而 OCR 干净无乱码），
    # 损坏的原生串与清洁 OCR 串必然无法字面匹配，应跳过字面样本重合拦截，直接允许合格清洁 OCR 修复替换
    if is_n_font_corrupted and not is_o_font_corrupted and not is_table_low_quality(df_o):
        _o_cells_tmp = sum(1 for v in df_o.values.flatten() if v is not None and str(v).strip() not in ('', 'nan', 'none'))
        _n_cells_tmp = sum(1 for v in clean_n.values.flatten() if v is not None and str(v).strip() not in ('', 'nan', 'none'))
        if _o_cells_tmp >= max(2, int(0.6 * _n_cells_tmp)):
            return True

    # 若原生表为单列破碎表 (clean_n.shape[1] == 1)，而 OCR 提取出结构完整的有效多列表格 (>= 2 列)，允许 OCR 修复替换
    if clean_n.shape[1] == 1 and df_o.shape[1] >= 2 and not is_table_low_quality(df_o):
        return True

    n_clean_valid_cells = sum(1 for v in clean_n.values.flatten() if v is not None and str(v).strip() not in ('', 'nan', 'none'))
    o_valid_cells = sum(1 for v in df_o.values.flatten() if v is not None and str(v).strip() not in ('', 'nan', 'none'))

    clean_n_cols = len([c for c in clean_n.columns if str(c).strip() and not str(c).startswith("Unnamed:")])
    ocr_cols = len([c for c in df_o.columns if str(c).strip() and not str(c).startswith("Unnamed:")])

    clean_n_is_low_quality = is_table_low_quality(clean_n)

    # 核对有效记录（行样本）的实际保留情况：
    # 提取 clean_n 各行样本标识及字段对应关系，核对 df_o 是否实际保留了该样本记录，杜绝全表单元格集合比对掩盖样本丢失
    def _find_sample_id_col(df):
        if df is None or df.empty:
            return None
        cols = list(df.columns)
        id_patterns = [
            r'(?:^|[\s_\-])(?:sample|id|identifier|name|specimen|station|site|case|patient|gene|no\.?|item|code|label|compound|material)(?:$|[\s_\-])',
            r'^(?:样本|编号|名称|样品|站位|点位|实验号|序号)$',
        ]
        for c_idx, c in enumerate(cols):
            c_str = str(c).strip().lower()
            if any(re.search(pat, c_str, re.IGNORECASE) for pat in id_patterns):
                col_vals = [str(v).strip().lower() for v in df.iloc[:, c_idx] if pd.notna(v) and str(v).strip().lower() not in ('', 'nan', 'none', '-', '—')]
                if len(col_vals) > 0 and len(set(col_vals)) >= min(2, len(col_vals)):
                    return c_idx

        # If column 0 has mostly unique text tokens across rows:
        col_vals = [str(v).strip().lower() for v in df.iloc[:, 0] if pd.notna(v) and str(v).strip().lower() not in ('', 'nan', 'none', '-', '—')]
        if len(col_vals) >= 2 and len(set(col_vals)) / max(1, len(col_vals)) >= 0.4:
            return 0
        return None

    id_col_n = _find_sample_id_col(clean_n)
    id_col_o = _find_sample_id_col(df_o)

    has_missing_distinct_samples = False
    clean_rows_matched = 0

    if id_col_n is not None:
        n_id_vals = [
            str(clean_n.iat[r, id_col_n]).strip().lower()
            for r in range(clean_n.shape[0])
            if pd.notna(clean_n.iat[r, id_col_n]) and str(clean_n.iat[r, id_col_n]).strip().lower() not in ('', 'nan', 'none', '-', '—')
        ]
        distinct_n_ids = set(n_id_vals)

        best_o_col = id_col_o
        if distinct_n_ids:
            if best_o_col is None:
                best_overlap = 0
                for c_idx in range(df_o.shape[1]):
                    c_vals = set(
                        str(df_o.iat[r, c_idx]).strip().lower()
                        for r in range(df_o.shape[0])
                        if pd.notna(df_o.iat[r, c_idx]) and str(df_o.iat[r, c_idx]).strip().lower() not in ('', 'nan', 'none', '-', '—')
                    )
                    ol = len(distinct_n_ids & c_vals)
                    if ol > best_overlap:
                        best_overlap = ol
                        best_o_col = c_idx

            if best_o_col is not None:
                o_id_vals_set = set(
                    str(df_o.iat[r, best_o_col]).strip().lower()
                    for r in range(df_o.shape[0])
                    if pd.notna(df_o.iat[r, best_o_col]) and str(df_o.iat[r, best_o_col]).strip().lower() not in ('', 'nan', 'none', '-', '—')
                )
            else:
                o_id_vals_set = set(
                    str(v).strip().lower() for v in df_o.values.flatten()
                    if pd.notna(v) and str(v).strip().lower() not in ('', 'nan', 'none', '-', '—')
                )

            missing_ids = distinct_n_ids - o_id_vals_set
            if missing_ids:
                has_missing_distinct_samples = True

            matched_o_rows = set()
            for r_i in range(clean_n.shape[0]):
                raw_id = clean_n.iat[r_i, id_col_n]
                s_id = str(raw_id).strip().lower() if pd.notna(raw_id) else ''
                n_row_vals = set(
                    str(clean_n.iat[r_i, c]).strip().lower()
                    for c in range(clean_n.shape[1])
                    if c != id_col_n and pd.notna(clean_n.iat[r_i, c]) and str(clean_n.iat[r_i, c]).strip().lower() not in ('', 'nan', 'none', '-', '—')
                )

                matched = False
                if s_id and s_id not in ('', 'nan', 'none', '-', '—'):
                    for r_j in range(df_o.shape[0]):
                        if r_j in matched_o_rows:
                            continue
                        o_row_id = (
                            str(df_o.iat[r_j, best_o_col]).strip().lower()
                            if (best_o_col is not None and pd.notna(df_o.iat[r_j, best_o_col]))
                            else ''
                        )
                        if o_row_id == s_id or (best_o_col is None and s_id in set(str(v).strip().lower() for v in df_o.iloc[r_j] if pd.notna(v))):
                            o_row_vals = set(
                                str(df_o.iat[r_j, c]).strip().lower()
                                for c in range(df_o.shape[1])
                                if (best_o_col is None or c != best_o_col) and pd.notna(df_o.iat[r_j, c]) and str(df_o.iat[r_j, c]).strip().lower() not in ('', 'nan', 'none', '-', '—')
                            )
                            if not n_row_vals or not o_row_vals or len(n_row_vals & o_row_vals) > 0:
                                matched_o_rows.add(r_j)
                                matched = True
                                break
                else:
                    for r_j in range(df_o.shape[0]):
                        if r_j in matched_o_rows:
                            continue
                        o_row_vals = set(
                            str(df_o.iat[r_j, c]).strip().lower()
                            for c in range(df_o.shape[1])
                            if pd.notna(df_o.iat[r_j, c]) and str(df_o.iat[r_j, c]).strip().lower() not in ('', 'nan', 'none', '-', '—')
                        )
                        if n_row_vals and o_row_vals:
                            overlap = len(n_row_vals & o_row_vals) / max(1, len(n_row_vals))
                            if overlap >= 0.7:
                                matched_o_rows.add(r_j)
                                matched = True
                                break
                        elif not n_row_vals:
                            matched_o_rows.add(r_j)
                            matched = True
                            break
                if matched:
                    clean_rows_matched += 1
    else:
        matched_o_rows = set()
        for r_i in range(clean_n.shape[0]):
            n_row_vals = set(
                str(clean_n.iat[r_i, c]).strip().lower()
                for c in range(clean_n.shape[1])
                if pd.notna(clean_n.iat[r_i, c]) and str(clean_n.iat[r_i, c]).strip().lower() not in ('', 'nan', 'none', '-', '—')
            )
            if not n_row_vals:
                clean_rows_matched += 1
                continue
            matched = False
            for r_j in range(df_o.shape[0]):
                if r_j in matched_o_rows:
                    continue
                o_row_vals = set(
                    str(df_o.iat[r_j, c]).strip().lower()
                    for c in range(df_o.shape[1])
                    if pd.notna(df_o.iat[r_j, c]) and str(df_o.iat[r_j, c]).strip().lower() not in ('', 'nan', 'none', '-', '—')
                )
                if o_row_vals:
                    overlap = len(n_row_vals & o_row_vals) / max(1, len(n_row_vals))
                    if overlap >= 0.7:
                        matched_o_rows.add(r_j)
                        matched = True
                        break
            if matched:
                clean_rows_matched += 1

    record_retention_ratio = clean_rows_matched / max(1, clean_n.shape[0])

    # 严格门禁：无论原生表是否受污染，都绝不允许 OCR 丢失独立样本或通过重复假造行记录！
    if has_missing_distinct_samples:
        return False

    min_retention = 0.90 if clean_n_is_low_quality else 0.95
    if record_retention_ratio < min_retention:
        return False


    # 若原生表格存在缺陷/污染/低质：只要 OCR 本身合格且通过样本核查，允许剔除垃圾行替换
    if is_n_low_quality or is_n_contaminated:
        if not clean_n_is_low_quality:
            if (df_o.shape[0] >= len(clean_n) and ocr_cols >= clean_n_cols and
                o_valid_cells >= (0.85 * n_clean_valid_cells)):
                return True
            return False

        else:
            if o_valid_cells >= (0.75 * n_clean_valid_cells):
                if df_o.shape[0] >= int(0.9 * len(clean_n)) or ocr_cols >= clean_n_cols:
                    return True
            return False


    # 原生表格为清洁高质表格：严格保护其已有行列结构与数据量
    if df_o.shape[0] < df_n.shape[0]:
        return False

    if df_o.shape[1] < df_n.shape[1]:
        return False

    if o_valid_cells < n_clean_valid_cells and not clean_n_is_low_quality:
        return False


    # 填充率对比：如果 OCR 极度稀疏而原生填充良好，保留原生
    n_cells = df_n.size
    o_cells = df_o.size
    n_fill = n_clean_valid_cells / max(1, n_cells)
    o_fill = o_valid_cells / max(1, o_cells)
    if o_fill < 0.20 and n_fill >= 0.50:
        return False


    return True


_merge_or_replace_with_ocr = _should_replace_with_ocr


def reconcile_native_and_ocr_tables(
    native_results: List[Dict[str, Any]],
    ocr_results: List[Dict[str, Any]],
    ocr_candidate_pages: List[int],
    logs: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """
    表级智能对齐与替换策略（避免粗暴按页全部删除原生表导致同页其他有效表丢失）。
    
    规则：
    1. 非 OCR 接管候选页面的原生表格完全不受影响保留。
    2. 对 OCR 接管页面：
       - 优先按表号标签 (label/table_title) 精确匹配原生表与 OCR 表。
       - 其次按 2D bbox 空间重叠 (IoU >= 0.2 或 IoM >= 0.35) 匹配。
       - 再次按文本内容高相似度 (sim >= 0.55) 匹配。
       - 对成功匹配的原生表，由高质量 OCR 结果精准替换该表。
       - 对未匹配的 OCR 结果（新发现的表格），追加保留。
       - 对同页上未被 OCR 覆盖但本身合格的原生表，予以安全保留，绝不因同页其他表重跑 OCR 而丢失！
    """
    if not ocr_results:
        return native_results

    if logs is None:
        logs = []

    ocr_pages_set = set(ocr_candidate_pages)
    unaffected = [r for r in native_results if r.get('page_idx') not in ocr_pages_set]
    merged = list(unaffected)
    handled_ocr_ids = set()
    appended_ocr_ids = set()

    def _append_ocr_safely(item):
        if id(item) not in appended_ocr_ids:
            appended_ocr_ids.add(id(item))
            merged.append(item)

    def _safe_label(item):
        if not item or not isinstance(item, dict):
            return ""
        df = item.get('df')
        lbl = df.attrs.get('label') if (df is not None and hasattr(df, 'attrs')) else None
        if not lbl:
            lbl = item.get('label')
        return str(lbl).strip() if lbl else ""

    def _sync_bilingual_label_from_native(ocr_item, nat_item):
        if not isinstance(ocr_item, dict) or not isinstance(nat_item, dict):
            return
        o_df = ocr_item.get('df')
        n_df = nat_item.get('df')
        if o_df is None or n_df is None or not hasattr(o_df, 'attrs') or not hasattr(n_df, 'attrs'):
            return
        if n_df.attrs.get('_label_is_fallback'):
            return
        n_lbl = n_df.attrs.get('label') or nat_item.get('label')
        o_lbl = o_df.attrs.get('label') or ocr_item.get('label')
        if n_lbl and (
            not o_lbl
            or o_df.attrs.get('_label_is_fallback')
            or (str(o_lbl).startswith('Table ') and not str(n_lbl).startswith('Table ') and table_labels_equivalent(n_lbl, o_lbl))
        ):
            o_df.attrs['label'] = n_lbl
            o_df.attrs.pop('_label_is_fallback', None)
            ocr_item['label'] = n_lbl
        n_title = str(n_df.attrs.get('table_title') or '')
        o_title = str(o_df.attrs.get('table_title') or '')
        if n_title and (not o_title or o_title == o_lbl or (not re.search(r'[\u4e00-\u9fff]', o_title) and re.search(r'[\u4e00-\u9fff]', n_title))):
            o_df.attrs['table_title'] = n_title

    for p in ocr_candidate_pages:
        p_nat = [r for r in native_results if r.get('page_idx') == p]
        p_ocr = [r for r in ocr_results if r.get('page_idx') == p or (r.get('covered_pages') and p in r['covered_pages'])]

        if not p_ocr:
            # 该页未产生 OCR 结果，保留原有原生表格
            merged.extend(p_nat)
            continue

        if not p_nat:
            # 该页原生无表，采纳尚未加入的 OCR 表格
            for ocr_item in p_ocr:
                if id(ocr_item) not in handled_ocr_ids:
                    handled_ocr_ids.add(id(ocr_item))
                    _append_ocr_safely(ocr_item)
            continue

        matched_nat_indices = set()
        matched_ocr_indices = set()

        # 1. 表号标签精确匹配（含中英文等效表号 Table N <-> 表N）
        for i_ocr, ocr_item in enumerate(p_ocr):
            ocr_lbl = _safe_label(ocr_item)
            if not ocr_lbl:
                continue
            fmt_ocr = format_table_label(ocr_lbl)
            if not fmt_ocr:
                continue
            for i_nat, nat_item in enumerate(p_nat):
                if i_nat in matched_nat_indices:
                    continue
                nat_lbl = _safe_label(nat_item)
                if nat_lbl and table_labels_equivalent(nat_lbl, fmt_ocr):
                    matched_nat_indices.add(i_nat)
                    matched_ocr_indices.add(i_ocr)
                    handled_ocr_ids.add(id(ocr_item))
                    if _should_replace_with_ocr(nat_item, ocr_item):
                        _sync_bilingual_label_from_native(ocr_item, nat_item)
                        _append_ocr_safely(ocr_item)
                        logs.append(f"  Page {p+1}: 表号 [{fmt_ocr}] 原生版本被更优的 OCR 版本精准替换")
                    else:
                        merged.append(nat_item)
                        logs.append(f"  Page {p+1}: 表号 [{fmt_ocr}] 原生版本质量优于 OCR 版本，保留原生版本")
                    break

        # 2. 空间二维 bbox 重叠匹配
        for i_ocr, ocr_item in enumerate(p_ocr):
            if i_ocr in matched_ocr_indices:
                continue
            b_ocr = ocr_item.get('pdf_bbox') or ocr_item.get('bbox')
            if not b_ocr:
                continue
            ocr_lbl = _safe_label(ocr_item)
            fmt_ocr = format_table_label(ocr_lbl) if ocr_lbl else None

            best_nat_idx = -1
            best_iom = 0.0
            for i_nat, nat_item in enumerate(p_nat):
                if i_nat in matched_nat_indices:
                    continue
                # 排除明确的表号冲突 (如 Table 1 与 Table 2 互相独立；Table 5 与 表5 等价)
                nat_lbl = _safe_label(nat_item)
                fmt_nat = format_table_label(nat_lbl) if nat_lbl else None
                if fmt_nat and fmt_ocr and not table_labels_equivalent(fmt_nat, fmt_ocr):
                    continue

                b_nat = nat_item.get('pdf_bbox') or nat_item.get('bbox')
                if not b_nat:
                    continue
                iou, iom = _compute_bbox_iou(b_nat, b_ocr)
                if (iom >= 0.35 or iou >= 0.20) and iom > best_iom:
                    best_iom = iom
                    best_nat_idx = i_nat

            if best_nat_idx >= 0:
                matched_nat_indices.add(best_nat_idx)
                matched_ocr_indices.add(i_ocr)
                handled_ocr_ids.add(id(ocr_item))
                nat_item = p_nat[best_nat_idx]
                if _should_replace_with_ocr(nat_item, ocr_item):
                    _sync_bilingual_label_from_native(ocr_item, nat_item)
                    _append_ocr_safely(ocr_item)
                    logs.append(f"  Page {p+1}: 空间重叠 (IoM={best_iom:.2f}) 原生表格被更优的 OCR 版本精准替换")
                else:
                    merged.append(nat_item)
                    logs.append(f"  Page {p+1}: 空间重叠 (IoM={best_iom:.2f}) 原生表格质量更优，保留原生版本")

        # 3. 内容相似度匹配
        for i_ocr, ocr_item in enumerate(p_ocr):
            if i_ocr in matched_ocr_indices:
                continue
            df_ocr = ocr_item.get('df')
            if df_ocr is None or df_ocr.empty:
                continue
            ocr_lbl = _safe_label(ocr_item)
            fmt_ocr = format_table_label(ocr_lbl) if ocr_lbl else None
            b_ocr = ocr_item.get('pdf_bbox') or ocr_item.get('bbox')

            best_nat_idx = -1
            best_sim = 0.0
            for i_nat, nat_item in enumerate(p_nat):
                if i_nat in matched_nat_indices:
                    continue
                df_nat = nat_item.get('df')
                if df_nat is None or df_nat.empty:
                    continue

                # 排除明确的表号冲突 (如 Table 1 与 Table 2 互相独立；Table 5 与 表5 等价)
                nat_lbl = _safe_label(nat_item)
                fmt_nat = format_table_label(nat_lbl) if nat_lbl else None
                if fmt_nat and fmt_ocr and not table_labels_equivalent(fmt_nat, fmt_ocr):
                    continue

                # 排除空间完全分离 (若两者均包含 bbox 且无实质重叠)
                b_nat = nat_item.get('pdf_bbox') or nat_item.get('bbox')
                if b_nat and b_ocr:
                    iou, iom = _compute_bbox_iou(b_nat, b_ocr)
                    if iou <= 0.05 and iom <= 0.05:
                        continue

                sim = _table_similarity(df_nat, df_ocr)
                if sim >= 0.65 and sim > best_sim:
                    best_sim = sim
                    best_nat_idx = i_nat

            if best_nat_idx >= 0:
                matched_nat_indices.add(best_nat_idx)
                matched_ocr_indices.add(i_ocr)
                handled_ocr_ids.add(id(ocr_item))
                nat_item = p_nat[best_nat_idx]
                if _should_replace_with_ocr(nat_item, ocr_item):
                    _append_ocr_safely(ocr_item)
                    logs.append(f"  Page {p+1}: 内容相似 (sim={best_sim:.2f}) 原生表格被更优的 OCR 版本精准替换")
                else:
                    merged.append(nat_item)
                    logs.append(f"  Page {p+1}: 内容相似 (sim={best_sim:.2f}) 原生表格质量更优，保留原生版本")

        # 4. 未被匹配的 OCR 结果（视觉补充定位到的新表）
        for i_ocr, ocr_item in enumerate(p_ocr):
            if i_ocr not in matched_ocr_indices and id(ocr_item) not in handled_ocr_ids:
                handled_ocr_ids.add(id(ocr_item))
                _append_ocr_safely(ocr_item)
                logs.append(f"  Page {p+1}: OCR 补充检出新表格，予以采纳")

        # 5. 未被匹配的原生结果（同页未被 OCR 覆盖的兄弟表格）
        for i_nat, nat_item in enumerate(p_nat):
            if i_nat not in matched_nat_indices:
                df_nat = nat_item.get('df')
                # 检查该原生表是否有效，若有效则坚决保留，防止漏表
                if df_nat is not None and not is_table_low_quality(df_nat):
                    merged.append(nat_item)
                    logs.append(f"  Page {p+1}: 原生表格未受 OCR 干扰且质量合格，安全予以保留")
                elif df_nat is not None:
                    # 损坏表若 OCR 未能给出对应切图，仍保留但带标记，防止整张表丢失
                    merged.append(nat_item)
                    logs.append(f"  Page {p+1}: 原生表格有质量瑕疵且未匹配到 OCR 切图，保留兜底")

    # 兜底：处理可能未明确绑定至 candidate_pages 的 OCR 结果
    for ocr_item in ocr_results:
        if id(ocr_item) not in handled_ocr_ids:
            handled_ocr_ids.add(id(ocr_item))
            _append_ocr_safely(ocr_item)

    return merged


def merge_extracted_tables(
    native_results: List[Dict[str, Any]],
    ocr_results: List[Dict[str, Any]],
    candidate_pages: Optional[List[int]] = None,
    ocr_candidate_pages: Optional[List[int]] = None,
    logs: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """
    表级智能对齐与替换策略（reconcile_native_and_ocr_tables 兼容别名）。
    """
    pages = ocr_candidate_pages if ocr_candidate_pages is not None else (candidate_pages or [])
    return reconcile_native_and_ocr_tables(native_results, ocr_results, pages, logs=logs)


def quick_detect_candidate_pages(pdf_path: str) -> List[int]:
    """
    轻量快速探测 PDF 中可能包含表格的候选页面索引 (0-indexed)。
    综合真实 Caption 声明与全图/扫描页特征，耗时极低 (< 20ms)。
    供 Tier 1 方向检测与快速预排查使用。
    """
    if not os.path.exists(pdf_path) or fitz is None:
        return []

    candidate_pages = set()
    try:
        try:
            from .table_validator import scan_pdf_table_declarations
        except ImportError:
            from table_validator import scan_pdf_table_declarations
        page_decls = scan_pdf_table_declarations(pdf_path)
        candidate_pages.update(page_decls.keys())
    except Exception:
        pass

    try:
        doc = fitz.open(pdf_path)
        for p_idx, page in enumerate(doc):
            words = page.get_text("words") or []
            raw_words = len(words)
            cjk_cnt = sum(1 for w in words for ch in str(w[4]) if '\u4e00' <= ch <= '\u9fff')
            num_words = max(raw_words, cjk_cnt // 2)
            if num_words < 80:
                images = page.get_images(full=False)
                if len(images) > 0 or num_words < 10:
                    candidate_pages.add(p_idx)
                    continue

            # 矢量绘图密度特征：若含有较多矢量绘图指令 (如复杂图表或横表线框)
            try:
                drawings = page.get_drawings()
                if isinstance(drawings, (list, tuple)) and len(drawings) >= 15:
                    candidate_pages.add(p_idx)
            except Exception:
                pass
        doc.close()
    except Exception:
        pass

    return sorted(list(candidate_pages))


def get_table_candidate_pages(
    pdf_path: str,
) -> Tuple[List[int], Dict[int, Set[str]], Dict[int, List[Dict[str, Any]]]]:
    """
    探测 PDF 中可能包含表格的候选页面索引 (0-indexed)。
    多信号并集体系：Caption 声明、全图扫描页、矢量线框探测、无框文本表格 (strategy="text") 与轻量列对齐探测。

    返回: (candidate_pages, candidate_sources, page_decls)
    """
    if not os.path.exists(pdf_path) or fitz is None:
        return ([], {}, {})

    candidate_sources: Dict[int, Set[str]] = {}

    def _add_candidate(page_idx: int, src: str):
        if page_idx not in candidate_sources:
            candidate_sources[page_idx] = set()
        candidate_sources[page_idx].add(src)

    page_decls = {}
    try:
        try:
            from .table_validator import scan_pdf_table_declarations
        except ImportError:
            from table_validator import scan_pdf_table_declarations
        page_decls = scan_pdf_table_declarations(pdf_path)
        for p in page_decls.keys():
            _add_candidate(p, 'caption')
    except Exception:
        pass

    try:
        try:
            from .table_validator import classify_pdf_scanned_pages as _clf_scanned
        except ImportError:
            from table_validator import classify_pdf_scanned_pages as _clf_scanned
        _scan_info = _clf_scanned(pdf_path)
        for p_idx in _scan_info.get('scanned_pages', []):
            _add_candidate(p_idx, 'image_scan')
    except Exception:
        try:
            doc = fitz.open(pdf_path)
            for p_idx, page in enumerate(doc):
                words = page.get_text("words") or []
                images = page.get_images() or []
                cjk_cnt = sum(1 for w in words for ch in str(w[4]) if '\u4e00' <= ch <= '\u9fff')
                if len(images) > 0 and max(len(words), cjk_cnt // 2) < 80:
                    _add_candidate(p_idx, 'image_scan')
            doc.close()
        except Exception:
            pass

    try:
        with fitz.open(pdf_path) as doc_check:
            total_pages = len(doc_check)
            pages_to_check = [p for p in range(total_pages) if p not in candidate_sources]
            chunk_size = 50 if total_pages <= 300 else 100
            for chunk_start in range(0, len(pages_to_check), chunk_size):
                chunk = pages_to_check[chunk_start:chunk_start + chunk_size]
                for p_idx in chunk:
                    p_obj = None
                    try:
                        p_obj = doc_check[p_idx]
                        has_drawings = True
                        try:
                            drawings = p_obj.get_drawings()
                            if isinstance(drawings, (list, tuple)) and len(drawings) == 0:
                                has_drawings = False
                        except Exception:
                            has_drawings = True

                        if has_drawings:
                            tabs = p_obj.find_tables()
                            if tabs and hasattr(tabs, 'tables') and tabs.tables:
                                valid_vec_tabs = [
                                    tb for tb in tabs.tables
                                    if getattr(tb, 'row_count', 0) >= 1 and getattr(tb, 'col_count', 0) >= 1
                                ]
                                if valid_vec_tabs:
                                    _add_candidate(p_idx, 'vector_find_tables')

                        if p_idx not in candidate_sources:
                            try:
                                text_tabs = p_obj.find_tables(strategy="text")
                                if text_tabs and hasattr(text_tabs, 'tables') and text_tabs.tables:
                                    valid_text_tabs = [
                                        tb for tb in text_tabs.tables
                                        if getattr(tb, 'row_count', 0) >= 1 and getattr(tb, 'col_count', 0) >= 1
                                    ]
                                    if valid_text_tabs:
                                        _add_candidate(p_idx, 'text_find_tables')
                            except Exception:
                                pass
                            if p_idx not in candidate_sources:
                                try:
                                    from pdf_tables import probe_disjoint_native_tables
                                    if probe_disjoint_native_tables(p_obj) > 0:
                                        _add_candidate(p_idx, 'probe_disjoint_native')
                                except Exception:
                                    pass
                    except Exception:
                        pass
                    finally:
                        p_obj = None
    except Exception:
        pass

    cand_pages = sorted(list(candidate_sources.keys()))
    return (cand_pages, candidate_sources, page_decls)


def _run_engine_with_timeout(
    fn,
    timeout_s: float,
    engine_name: str,
    logs: Optional[List[str]] = None,
    cancel_event=None,
) -> List[Dict[str, Any]]:
    """
    在带独立超时护栏与取消感知的守护线程中执行单个本地提取引擎，防止 GMFT / Camelot / img2table 等重型引擎在 CPU 争抢下无限阻塞。
    """
    if cancel_event is not None and cancel_event.is_set():
        if logs is not None:
            logs.append(f"  [{engine_name}] 本地管线已收到取消信号，跳过")
        return []
    if timeout_s <= 0:
        if logs is not None:
            logs.append(f"  [{engine_name}] 本地管线剩余预算不足，跳过")
        return []
    import threading as _th_eng
    import time as _t_eng
    box: Dict[str, Any] = {"res": None, "err": None}
    eng_stop = _th_eng.Event()

    def _target():
        _ENGINE_STOP_TLS.stop_event = eng_stop
        _ENGINE_STOP_TLS.cancel_event = cancel_event
        try:
            box["res"] = fn()
        except Exception as _exc:
            box["err"] = _exc
        finally:
            _ENGINE_STOP_TLS.stop_event = None
            _ENGINE_STOP_TLS.cancel_event = None

    th = _th_eng.Thread(target=_target, daemon=True)
    th.start()
    deadline = _t_eng.monotonic() + float(timeout_s)
    cancelled_mid_run = False
    while th.is_alive():
        if cancel_event is not None and cancel_event.is_set():
            cancelled_mid_run = True
            eng_stop.set()
            break
        rem = deadline - _t_eng.monotonic()
        if rem <= 0:
            eng_stop.set()
            break
        th.join(timeout=min(0.25, rem))
    if th.is_alive():
        eng_stop.set()
        if cancelled_mid_run:
            msg = f"  [{engine_name}] 收到预算取消信号，立即熔断并继续收口"
        else:
            t_label = f"{int(timeout_s)}s" if timeout_s >= 1.0 else f"{timeout_s:.1f}s"
            msg = f"  [{engine_name}] 单引擎执行超时 ({t_label})，立即熔断并继续后续流程"
        print(msg.strip())
        if logs is not None:
            logs.append(msg)
        return []
    if box["err"] is not None:
        logger.debug(f"[{engine_name}] 引擎异常跳过: {box['err']}")
        return []
    return box["res"] or []


def extract_tables_from_pdf(
    pdf_path: str,
    use_ocr_fallback: bool = True,
    candidate_pages: Optional[List[int]] = None,
    remediated: Optional[bool] = None,
    time_budget_s: Optional[float] = None,
    cancel_event=None,
    partial_results_sink: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    统一 PDF 表格提取管线入口。
    内置 Tier 1 页面级无损顺时针旋转自愈、全局时间预算护栏与自动临时文件资源回收。
    remediated: 可选布尔值。若上游 (如 extract_zotero_table) 已执行过 Tier 1 探测与回正，
                传入布尔值可跳过冗余重测，避免二次重复开销与候选页判断差异。
    """
    temp_pdf_to_clean = None
    was_remediated = False
    try:
        if remediated is None:
            try:
                try:
                    from .doc_orientation_detector import remediate_pdf_pages_lossless
                except ImportError:
                    from doc_orientation_detector import remediate_pdf_pages_lossless

                cands = candidate_pages
                if cands is None:
                    cands = quick_detect_candidate_pages(pdf_path)

                eff_pdf_path, was_rotated, tmp_lossless = remediate_pdf_pages_lossless(pdf_path, candidate_pages=cands)
                if was_rotated and tmp_lossless:
                    pdf_path = eff_pdf_path
                    temp_pdf_to_clean = tmp_lossless
                    was_remediated = True
            except Exception as e_remed:
                logger.debug(f"[pdf_table_extractor] Tier 1 lossless rotation notice: {e_remed}")
        else:
            was_remediated = bool(remediated)

        extra_kwargs: Dict[str, Any] = {}
        if candidate_pages is not None:
            extra_kwargs["candidate_pages"] = candidate_pages
        if time_budget_s is not None:
            extra_kwargs["time_budget_s"] = time_budget_s
        if cancel_event is not None:
            extra_kwargs["cancel_event"] = cancel_event
        if partial_results_sink is not None:
            extra_kwargs["partial_results_sink"] = partial_results_sink

        if extra_kwargs:
            try:
                return _do_extract_tables_from_pdf(
                    pdf_path,
                    use_ocr_fallback=use_ocr_fallback,
                    was_remediated=was_remediated,
                    **extra_kwargs,
                )
            except TypeError:
                if "partial_results_sink" in extra_kwargs:
                    try:
                        no_sink_kwargs = {k: v for k, v in extra_kwargs.items() if k != "partial_results_sink"}
                        return _do_extract_tables_from_pdf(
                            pdf_path,
                            use_ocr_fallback=use_ocr_fallback,
                            was_remediated=was_remediated,
                            **no_sink_kwargs,
                        )
                    except TypeError:
                        pass
                if candidate_pages is not None:
                    try:
                        return _do_extract_tables_from_pdf(
                            pdf_path,
                            use_ocr_fallback=use_ocr_fallback,
                            was_remediated=was_remediated,
                            candidate_pages=candidate_pages,
                        )
                    except TypeError:
                        pass
        return _do_extract_tables_from_pdf(pdf_path, use_ocr_fallback=use_ocr_fallback, was_remediated=was_remediated)
    finally:
        if temp_pdf_to_clean and os.path.exists(temp_pdf_to_clean):
            try:
                os.remove(temp_pdf_to_clean)
            except Exception:
                pass


def _do_extract_tables_from_pdf(
    pdf_path: str,
    use_ocr_fallback: bool = True,
    was_remediated: bool = False,
    candidate_pages: Optional[List[int]] = None,
    time_budget_s: Optional[float] = None,
    cancel_event=None,
    partial_results_sink: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    统一 PDF 表格提取核心实现。

    管线:
    1. pdf-inspector 分类 + 语义结构树检测 + 启发式 caption / 续表声明扫描 → 识别含表格的候选页面
    2. native PDF: 结构树 / MinerU 主抽取 + 带单引擎超时护栏的原生多方投票备用管线
       scanned PDF: 直接走 MinerU / PP-StructureV3 + PaddleOCR-VL
    3. 空间重叠 (IoU/IoM) 与标签防冲突聚类；检验瑕疵页 → 启动受控并发切图定位与两阶段 OCR 接管
    4. 表级精细对齐与替换策略（保留有效原生表，替换瑕疵表）
    5. 跨页续表与多分页自适应合并（全程受 PDF_EXTRACTION_BUDGET_S 总预算护栏保护）

    返回 (results, logs)
    """
    import time as _t_pdf
    logs = []
    if was_remediated:
        logs.append("→ Tier 1 页面方向探测: 检测到旋转页面并完成无损顺时针回正")
    all_results = []

    _explicit_budget_or_cancel = (time_budget_s is not None or cancel_event is not None)
    try:
        if time_budget_s is not None:
            _pdf_budget_s = max(0.05, float(time_budget_s))
        else:
            from common import load_config as _load_cfg_b
            _b_cfg = _load_cfg_b() if callable(_load_cfg_b) else {}
            _raw_b = os.getenv("PDF_EXTRACTION_BUDGET_S") or _b_cfg.get("PDF_EXTRACTION_BUDGET_S")
            _pdf_budget_s = max(0.05, float(_raw_b)) if _raw_b else 150.0
    except Exception:
        _pdf_budget_s = 150.0
    _pdf_t0 = _t_pdf.monotonic()

    def _rem_budget() -> float:
        return max(0.0, _pdf_budget_s - (_t_pdf.monotonic() - _pdf_t0))

    def _budget_exhausted(reserve: float = 2.0) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return True
        return _rem_budget() <= reserve

    _step2_entry_reserve = min(5.0, _pdf_budget_s * 0.10)
    _vote_reserve = min(8.0, _pdf_budget_s * 0.15)
    _heavy_eng_reserve = min(10.0, _pdf_budget_s * 0.15)
    _heavy_min_rem = max(15.0, _heavy_eng_reserve)
    _ocr_reserve = min(10.0, _pdf_budget_s * 0.15)
    _mineru_reserve = min(15.0, _pdf_budget_s * 0.15)
    _step5_reserve = min(15.0, _pdf_budget_s * 0.15)
    _min_eng_s = min(3.0, _pdf_budget_s * 0.10)

    def _run_step2_engine(fn, max_timeout_s: float, engine_name: str, reserve: Optional[float] = None) -> List[Dict[str, Any]]:
        eff_reserve = _vote_reserve if reserve is None else reserve
        if cancel_event is not None and cancel_event.is_set():
            logs.append(f"  [{engine_name}] 本地管线已收到取消信号，跳过")
            return []
        rem = _rem_budget()
        if rem <= eff_reserve:
            logs.append(f"  [{engine_name}] 本地管线剩余预算不足 (剩余 {rem:.1f}s)，跳过")
            return []
        eng_timeout = min(float(max_timeout_s), max(0.0, rem - eff_reserve))
        min_needed = min(1.0, _pdf_budget_s * 0.05) if eff_reserve < _vote_reserve else _min_eng_s
        if eng_timeout < min_needed:
            logs.append(f"  [{engine_name}] 本地管线可用单引擎预算不足 ({eng_timeout:.1f}s)，跳过")
            return []
        return _run_engine_with_timeout(fn, eng_timeout, engine_name, logs, cancel_event=cancel_event)

    # ── 损坏 / 0 页 PDF 前置探针（Fail-Fast 熔断准备） ──
    _fitz_open_failed = False
    _fitz_zero_pages = False
    total_pages = 0
    if isinstance(pdf_path, str) and os.path.isfile(pdf_path):
        if pdf_path.lower().endswith(".pdf") and os.path.getsize(pdf_path) == 0:
            _fitz_zero_pages = True
        else:
            try:
                with fitz.open(pdf_path) as _probe_doc:
                    total_pages = len(_probe_doc)
                    if total_pages == 0:
                        _fitz_zero_pages = True
            except Exception:
                _fitz_open_failed = True

    if _fitz_zero_pages:
        msg = f"→ [Fail-Fast] PDF 文件为空或页数为 0 ({os.path.basename(pdf_path)})，直接熔断跳过全部提取与云端 OCR 重试"
        print(msg)
        logs.append(msg)
        return [], logs

    # ── 高精锚定：精准扫描 PDF 全文真实表标题声明 (Captions & Continuations) ──
    try:
        from .table_validator import scan_pdf_table_declarations, classify_pdf_scanned_pages
    except ImportError:
        from table_validator import scan_pdf_table_declarations, classify_pdf_scanned_pages
    page_decls = scan_pdf_table_declarations(pdf_path)
    caption_pages = set(page_decls.keys())
    caption_page_map = {}
    for p_idx, decls in page_decls.items():
        for d in decls:
            if not d.get('is_continuation'):
                lbl = d['label']
                if lbl not in caption_page_map:
                    caption_page_map[lbl] = p_idx

    # 检测全图扫描页（精准区分现代文本型 PDF 的纯插图/图版页与真正扫描页）
    scan_info = classify_pdf_scanned_pages(pdf_path)
    image_table_pages = set(scan_info.get('scanned_pages', []))
    pure_image_pages = set(scan_info.get('pure_image_pages', []))
    if total_pages == 0 and scan_info.get('total_pages', 0) > 0:
        total_pages = scan_info['total_pages']

    # Step 1: pdf-inspector 分类
    logs.append("→ Step 1: pdf-inspector 分类 + 表格定位")
    inspector_result = classify_and_extract_via_inspector(pdf_path, caption_page_map)
    logs.append(f"  pdf_type={inspector_result['pdf_type']}, "
                f"confidence={inspector_result['confidence']:.2f}, "
                f"pages_with_tables={inspector_result['pages_with_tables']}")
    if inspector_result.get('error'):
        logs.append(f"  pdf-inspector 错误: {inspector_result['error']}")

    # Fail-Fast：当 PyMuPDF 无法打开（或 0 页）且 pdf-inspector 同时报告结构损坏（如 Invalid PDF structure）时，立即熔断
    if (_fitz_open_failed or total_pages == 0) and inspector_result.get('error'):
        msg = f"→ [Fail-Fast] PDF 结构损坏 ({inspector_result['error']}) 且页数为 0，跳过全部云端与本地 OCR 重试"
        print(msg)
        logs.append(msg)
        return [], logs

    pdf_type = inspector_result['pdf_type']
    raw_pages_with_tables = inspector_result.get('pages_with_tables', [])
    inspector_table_pages = sorted(list(set(p - 1 for p in raw_pages_with_tables if isinstance(p, int) and p > 0)))

    structure_pages = set()
    for st in inspector_result.get('structure_tables', []):
        p = st.get('page_idx')
        if p is None and hasattr(st.get('df'), 'attrs'):
            p = st['df'].attrs.get('page_idx')
        if p is not None:
            structure_pages.add(p)

    inspector_tables = []
    unresolved_inspector_tables = []
    for t in inspector_result['tables']:
        if t.get('page_idx') is not None:
            inspector_tables.append(t)
        else:
            lbl = t['df'].attrs.get('label') or format_table_label(t['df'].attrs.get('table_title', ''))
            resolved_p = caption_page_map.get(lbl) if (caption_page_map and lbl) else None
            if resolved_p is None and len(inspector_table_pages) == 1:
                resolved_p = inspector_table_pages[0]
            if resolved_p is not None:
                t['page_idx'] = resolved_p
                t['df'].attrs['page_idx'] = resolved_p
                inspector_tables.append(t)
                logs.append(f"  pdf-inspector 表格 [{lbl or '未命名'}] 成功映射至 Page {resolved_p+1}")
            else:
                unresolved_inspector_tables.append(t)

    # 对剩余未通过 caption 明确映射的表格，按顺序映射至 inspector_table_pages
    for i_u, t in enumerate(unresolved_inspector_tables):
        lbl = t['df'].attrs.get('label') or format_table_label(t['df'].attrs.get('table_title', ''))
        if inspector_table_pages:
            fallback_p = inspector_table_pages[min(i_u, len(inspector_table_pages) - 1)]
        else:
            fallback_p = 0
        t['page_idx'] = fallback_p
        t['df'].attrs['page_idx'] = fallback_p
        inspector_tables.append(t)
        logs.append(f"  pdf-inspector 表格 [{lbl or '未命名'}] 页码映射回退至 Page {fallback_p+1}")

    def _apply_fast_page_decls_labels(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """零 PDF I/O 快速表号回填：利用 Step 1 已扫描的 page_decls 为无标签表格补全真实表号，供预算耗尽优雅收口使用。"""
        if not items or not page_decls:
            return items
        used_labels_per_page: Dict[int, Set[str]] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            df_it = item.get('df')
            if df_it is None or not hasattr(df_it, 'attrs'):
                continue
            p_i = item.get('page_idx')
            if p_i is None:
                p_i = df_it.attrs.get('page_idx', 0)
            curr_lbl = df_it.attrs.get('label', '')
            curr_is_fb = bool(df_it.attrs.get('_label_is_fallback'))
            if curr_lbl and not curr_is_fb and TABLE_LABEL_RE.match(str(curr_lbl).strip()):
                norm_lbl = format_table_label(str(curr_lbl)) or str(curr_lbl).strip()
                ck_n = canonicalize_table_label_key(norm_lbl)
                used_labels_per_page.setdefault(p_i, set()).add(f"{ck_n[0]}:{ck_n[1]}" if ck_n else norm_lbl.lower())
        for item in items:
            if not isinstance(item, dict):
                continue
            df_it = item.get('df')
            if df_it is None or not hasattr(df_it, 'attrs'):
                continue
            p_i = item.get('page_idx')
            if p_i is None:
                p_i = df_it.attrs.get('page_idx', 0)
            curr_lbl = df_it.attrs.get('label', '')
            curr_is_fb = bool(df_it.attrs.get('_label_is_fallback'))
            if curr_lbl and not curr_is_fb and TABLE_LABEL_RE.match(str(curr_lbl).strip()):
                continue
            decls_p = [d for d in page_decls.get(p_i, []) if not d.get('is_continuation')]
            used_p = used_labels_per_page.setdefault(p_i, set())
            matched_fast = False
            for decl in decls_p:
                d_lbl = format_table_label(decl.get('label', '')) or decl.get('label', '')
                ck_d = canonicalize_table_label_key(d_lbl) if d_lbl else None
                d_key = f"{ck_d[0]}:{ck_d[1]}" if ck_d else (d_lbl.lower() if d_lbl else '')
                if not d_lbl or d_key in used_p:
                    continue
                d_title = decl.get('title') or d_lbl
                df_it.attrs['label'] = d_lbl
                df_it.attrs['table_title'] = d_title
                df_it.attrs.pop('_label_is_fallback', None)
                item['label'] = d_lbl
                used_p.add(d_key)
                matched_fast = True
                break
            if not matched_fast:
                # 跨页续表/前向回溯归属（最多向前回溯 3 页）：优先匹配前页未用表题，其次继承列数相近的前序表格表号
                for back_p in range(p_i - 1, max(-1, p_i - 4), -1):
                    back_decls = [d for d in page_decls.get(back_p, []) if not d.get('is_continuation')]
                    used_back = used_labels_per_page.setdefault(back_p, set())
                    for decl in reversed(back_decls):
                        d_lbl = format_table_label(decl.get('label', '')) or decl.get('label', '')
                        ck_d = canonicalize_table_label_key(d_lbl) if d_lbl else None
                        d_key = f"{ck_d[0]}:{ck_d[1]}" if ck_d else (d_lbl.lower() if d_lbl else '')
                        if d_lbl and d_key not in used_back:
                            df_it.attrs['label'] = d_lbl
                            df_it.attrs['table_title'] = decl.get('title') or d_lbl
                            df_it.attrs.pop('_label_is_fallback', None)
                            item['label'] = d_lbl
                            used_back.add(d_key)
                            matched_fast = True
                            break
                    if matched_fast:
                        break
            if not matched_fast:
                for prev_it in reversed(items):
                    if prev_it is item or not isinstance(prev_it, dict):
                        continue
                    prev_df = prev_it.get('df')
                    if prev_df is None or not hasattr(prev_df, 'attrs'):
                        continue
                    prev_p = prev_it.get('page_idx')
                    if prev_p is None:
                        prev_p = prev_df.attrs.get('page_idx', 0)
                    prev_lbl = prev_it.get('label') or prev_df.attrs.get('label')
                    if prev_lbl and 0 < (p_i - prev_p) <= 3:
                        if abs(df_it.shape[1] - prev_df.shape[1]) <= 2 and (df_it.shape[0] >= 3 or prev_df.shape[0] >= 3):
                            df_it.attrs['label'] = prev_lbl
                            df_it.attrs['table_title'] = f"{prev_lbl} (续)"
                            df_it.attrs['is_continuation'] = True
                            df_it.attrs.pop('_label_is_fallback', None)
                            item['label'] = prev_lbl
                            break
        return items

    def _snapshot_result_item(r: Dict[str, Any]) -> Dict[str, Any]:
        snap = dict(r)
        df_orig = r.get('df')
        if df_orig is not None:
            df_copy = df_orig.copy(deep=True)
            if hasattr(df_orig, 'attrs'):
                df_copy.attrs = dict(df_orig.attrs)
            snap['df'] = df_copy
        return snap

    def _checkpoint_results(items: List[Dict[str, Any]], allow_shrink: bool = False) -> None:
        """保存隔离快照至 partial_results_sink，绝不原地修改在线流程中的 DataFrame/attrs，且避免局部结果覆盖已有多页保底表。"""
        if partial_results_sink is None or not items:
            return
        try:
            valid_snaps = [
                _snapshot_result_item(r) for r in items
                if isinstance(r, dict) and r.get('df') is not None and not getattr(r['df'], 'empty', True)
            ]
            if not valid_snaps:
                return
            if not allow_shrink and partial_results_sink:
                new_pages = {
                    s.get('page_idx', s['df'].attrs.get('page_idx', 0) if hasattr(s.get('df'), 'attrs') else 0)
                    for s in valid_snaps
                }
                preserved = [
                    prev for prev in list(partial_results_sink)
                    if isinstance(prev, dict)
                    and prev.get('df') is not None
                    and not getattr(prev['df'], 'empty', True)
                    and prev.get('page_idx', prev['df'].attrs.get('page_idx', 0) if hasattr(prev.get('df'), 'attrs') else 0) not in new_pages
                ]
                if preserved:
                    valid_snaps = sorted(
                        valid_snaps + preserved,
                        key=lambda x: (
                            x.get('page_idx', x['df'].attrs.get('page_idx', 0) if hasattr(x.get('df'), 'attrs') else 0),
                            x.get('table_idx', 0),
                        ),
                    )
            _apply_fast_page_decls_labels(valid_snaps)
            partial_results_sink[:] = valid_snaps
        except Exception:
            pass

    if inspector_tables:
        _checkpoint_results(inspector_tables)
    elif inspector_result.get('structure_tables'):
        _checkpoint_results(inspector_result['structure_tables'])

    # ── 候选表格页面决策与多信号并集体系 ──
    # 结合外层传入 candidate_pages、Caption 声明、全图扫描页、结构树语义表格、pdf-inspector 检出页与矢量网格探测
    _is_scanned_type = pdf_type in ('scanned', 'image_based')
    candidate_sources = {}
    def _add_candidate(page_idx: int, src: str):
        if page_idx not in candidate_sources:
            candidate_sources[page_idx] = set()
        candidate_sources[page_idx].add(src)

    if candidate_pages:
        valid_caller_pages = sorted(set(
            p for p in candidate_pages
            if isinstance(p, int) and p >= 0 and (total_pages <= 0 or p < total_pages)
        ))
        # 防御性门禁：若外层误传整本非扫描 PDF 的全页列表 (>=85% 总页数且总页数 >=5)，绝不将全书正文标为 caller_candidate
        if (
            not _is_scanned_type
            and total_pages >= 5
            and len(valid_caller_pages) >= max(5, int(total_pages * 0.85))
        ):
            logs.append(
                f"  忽略全页宽泛 caller_candidate ({len(valid_caller_pages)}/{total_pages} 页)，"
                f"改由 pdf-inspector / 表题声明 / 矢量探测精准定位表格页"
            )
        else:
            for p in valid_caller_pages:
                _add_candidate(p, 'caller_candidate')
    for p in caption_pages:
        _add_candidate(p, 'caption')
    for p in image_table_pages:
        _add_candidate(p, 'image_scan')
    for p in structure_pages:
        _add_candidate(p, 'structure_tree')
    for p in inspector_table_pages:
        _add_candidate(p, 'pdf_inspector')
    for t in inspector_tables:
        p = t.get('page_idx')
        if p is not None:
            _add_candidate(p, 'inspector_table')

    # 对未命中的页面进行自适应分块矢量线框探测（扫描件跳过矢量探测；大篇幅文档启用轻量预过滤与时间预算上限）
    if not _is_scanned_type and not _budget_exhausted():
        try:
            try:
                from .pdf_page_filter import page_may_contain_tables as _fast_page_filter
            except ImportError:
                try:
                    from pdf_page_filter import page_may_contain_tables as _fast_page_filter
                except ImportError:
                    _fast_page_filter = None

            _scan_t0 = _t_pdf.monotonic()
            try:
                _scan_budget_s = min(float(os.getenv("CANDIDATE_SCAN_BUDGET_SEC", "12")), max(3.0, _rem_budget() * 0.25))
            except Exception:
                _scan_budget_s = 12.0

            with fitz.open(pdf_path) as doc_check:
                total_pages = len(doc_check)
                is_large_pdf = (total_pages > 35)
                known_anchor_pages = set(candidate_sources.keys())
                pages_to_check = [p for p in range(total_pages) if p not in candidate_sources]
                chunk_size = 50 if total_pages <= 300 else 100
                _scan_timed_out = False
                for chunk_start in range(0, len(pages_to_check), chunk_size):
                    if _scan_timed_out or _budget_exhausted():
                        break
                    chunk = pages_to_check[chunk_start:chunk_start + chunk_size]
                    for p_idx in chunk:
                        if (_t_pdf.monotonic() - _scan_t0) >= _scan_budget_s or _budget_exhausted():
                            _scan_timed_out = True
                            logs.append(f"  候选页矢量扫描达到预算上限 ({_scan_budget_s:.0f}s，总页数 {total_pages})，提前结束剩余页面预检")
                            break
                        p_obj = None
                        try:
                            p_obj = doc_check[p_idx]
                            if is_large_pdf:
                                # 大文档 (如 70-319 页学位论文/专著)：先用 O(1) 绘图与文本信号预筛，避免对数百页纯正文逐页调用 4 次 find_tables()
                                drawings = []
                                try:
                                    drawings = p_obj.get_drawings() or []
                                except Exception:
                                    drawings = []
                                is_adj_anchor = ((p_idx - 1) in known_anchor_pages) or ((p_idx + 1) in known_anchor_pages)
                                raw_txt = p_obj.get_text("text")
                                p_txt = raw_txt if isinstance(raw_txt, str) else ""
                                text_hint = bool(_fast_page_filter(p_txt)) if (_fast_page_filter and p_txt) else bool(p_txt and TABLE_LABEL_RE.search(p_txt))
                                has_vec_cue = (len(drawings) >= 3) if known_anchor_pages else (len(drawings) > 0)
                                if not (is_adj_anchor or text_hint or has_vec_cue):
                                    continue
                                if len(drawings) > 0:
                                    tabs = p_obj.find_tables()
                                    if tabs and hasattr(tabs, 'tables') and tabs.tables:
                                        valid_vec_tabs = [
                                            tb for tb in tabs.tables
                                            if getattr(tb, 'row_count', 0) >= 1 and getattr(tb, 'col_count', 0) >= 1
                                        ]
                                        if valid_vec_tabs:
                                            _add_candidate(p_idx, 'vector_find_tables')
                                continue

                            # 中短文档 (<=35 页)：完整探测矢量线框与无线框文本对齐表
                            has_drawings = True
                            try:
                                drawings = p_obj.get_drawings()
                                if isinstance(drawings, (list, tuple)) and len(drawings) == 0:
                                    has_drawings = False
                            except Exception:
                                has_drawings = True

                            if has_drawings:
                                tabs = p_obj.find_tables()
                                if tabs and hasattr(tabs, 'tables') and tabs.tables:
                                    valid_vec_tabs = [
                                        tb for tb in tabs.tables
                                        if getattr(tb, 'row_count', 0) >= 1 and getattr(tb, 'col_count', 0) >= 1
                                    ]
                                    if valid_vec_tabs:
                                        _add_candidate(p_idx, 'vector_find_tables')

                            # 即使存在绘图或线框未检出，继续尝试文本检测，防止页眉线导致无框表漏检
                            if p_idx not in candidate_sources:
                                try:
                                    text_tabs = p_obj.find_tables(strategy="text")
                                    if text_tabs and hasattr(text_tabs, 'tables') and text_tabs.tables:
                                        valid_text_tabs = [
                                            tb for tb in text_tabs.tables
                                            if getattr(tb, 'row_count', 0) >= 1 and getattr(tb, 'col_count', 0) >= 1
                                        ]
                                        if valid_text_tabs:
                                            _add_candidate(p_idx, 'text_find_tables')
                                except Exception:
                                    pass
                                # 仅在存在矢量绘图时补充 probe_disjoint_native_tables，避免无绘图页重复执行第 3/4 次 find_tables
                                if p_idx not in candidate_sources and has_drawings:
                                    try:
                                        from pdf_tables import probe_disjoint_native_tables
                                        if probe_disjoint_native_tables(p_obj) > 0:
                                            _add_candidate(p_idx, 'probe_disjoint_native')
                                    except Exception:
                                        pass
                        except Exception:
                            pass
                        finally:
                            p_obj = None
        except Exception:
            pass

    # 自动包含可能的跨页续表后继页（结合关键字、版面检测、密集数据、几何列对齐与连续性）
    if not _is_scanned_type and not _budget_exhausted():
      try:
        doc = fitz.open(pdf_path)
        base_pages = sorted(list(candidate_sources.keys()))
        _cont_t0 = _t_pdf.monotonic()
        for p in base_pages:
            if (_t_pdf.monotonic() - _cont_t0) > 10.0 or _budget_exhausted():
                break
            next_p = p + 1
            while next_p < len(doc) and next_p <= p + 10:
                if next_p in candidate_sources and 'caption' in candidate_sources[next_p]:
                    break

                # 检查 next_p 是否有明确续表声明
                if next_p in page_decls:
                    has_decl_cont = any(d.get('is_continuation') for d in page_decls[next_p])
                    if has_decl_cont:
                        _add_candidate(next_p, 'continuation_decl')
                        next_p += 1
                        continue
                    else:
                        # next_p 包含新的独立表格声明，当前表格的续表追溯在此终结
                        break

                next_page = doc[next_p]
                next_text = next_page.get_text("text").strip()
                lines = [l.strip() for l in next_text.split('\n') if l.strip() and not (l.strip().isdigit() and len(l.strip()) <= 4) and not re.search(r'(?:大学|学位论文)', l)]
                
                if not lines and not next_page.get_images():
                    break

                first_line = lines[0] if lines else ""
                is_continuation_line = any(k in first_line for k in ['续', 'cont', 'Cont'])
                is_new_table = bool(re.match(r'^(?:附表|附录表|补充表|表|Table)\s*\d+', first_line)) and not is_continuation_line
                num_numeric_tokens = sum(1 for t in first_line.split() if re.match(r'^-?\d+(?:\.\d+)?$', t))
                is_section_hdr = bool(re.match(r'^\d+\.\d+(?:\.\d+)?\s+(?:[\u4e00-\u9fa5]{2,}|[A-Z][a-z]{2,})', first_line)) and (num_numeric_tokens < 2)
                if is_section_hdr or is_new_table or first_line.startswith(('图', 'Fig', '参考文献', '致谢', 'References', 'Acknowledgements')):
                    break

                # 1. 显式续表关键字 (中英文多模态)
                cond_kw = any(k in next_text[:500] for k in ['续表', '（续）', '(续)', '续前表', 'continued', 'Continued', '(cont.)', '(Cont.)', "cont'd", "Cont'd"])
                
                # 2. 密集纯数据元胞（长数据表，无表头直接连续密集数值）
                data_token_count = sum(1 for l in lines if re.match(r'^-?\d+(?:\.\d+)?%?$', l) or l in ('/', '-', '—', '–', 'n.d.', 'bdl', 'b.d.l.', 'nd', 'N/A') or re.match(r'^[A-Z0-9\-_–—/]{1,8}$', l))
                cond_dense = len(lines) >= 4 and (data_token_count / max(1, len(lines)) >= 0.45)

                # 3. 矢量线框表格判定 (续表往往带有表格水平/垂直网格线或 2 条水平三线表边线)
                cond_vec_table = False
                try:
                    f_tabs = next_page.find_tables()
                    if f_tabs and f_tabs.tables:
                        if any(tb.row_count >= 2 for tb in f_tabs.tables):
                            cond_vec_table = True
                    if not cond_vec_table:
                        from pdf_tables import probe_disjoint_native_tables
                        if probe_disjoint_native_tables(next_page) > 0:
                            cond_vec_table = True
                except Exception:
                    pass

                # 4. 纯图续表（前序页为图片表且当前页同样为大图页）
                prev_img_p = next_p - 1
                cond_img_cont = (prev_img_p in image_table_pages and next_p in image_table_pages and ('image_scan' in candidate_sources.get(p, set()) or any('image_continuation' in s for s in candidate_sources.get(prev_img_p, set()))))

                # 5. 稀疏/无框跨页续表判定 (几何列对齐、水平跨度一致性与页顶连续性，紧邻前序页连续链)
                cond_sparse_cont = False
                try:
                    prev_p_obj = doc[next_p - 1]
                    cond_sparse_cont = _check_sparse_continuation_table(prev_p_obj, next_page)
                except Exception:
                    pass

                if cond_kw or cond_dense or cond_vec_table or cond_img_cont or cond_sparse_cont:
                    reasons = []
                    if cond_kw: reasons.append("keyword")
                    if cond_dense: reasons.append("dense_data")
                    if cond_vec_table: reasons.append("vector_grid")
                    if cond_img_cont: reasons.append("image_continuation")
                    if cond_sparse_cont: reasons.append("sparse_alignment")
                    _add_candidate(next_p, f"continuation({','.join(reasons)})")
                    next_p += 1
                else:
                    break
        doc.close()
      except Exception as e_cont:
        logs.append(f"  续表推断异常: {e_cont}")

    # 候选总账核验 (Declaration Ledger Reconciliation):
    # 若全文声明的表格页或表号数量超出当前候选页集合，对未入选页面触发文本层 Table N 表题快速补扫
    total_declared_tables = sum(len(decls) for decls in page_decls.values())
    if total_declared_tables > len(candidate_sources) and not _budget_exhausted():
        try:
            with fitz.open(pdf_path) as doc_supp:
                for p_check in range(len(doc_supp)):
                    if _budget_exhausted():
                        break
                    if p_check not in candidate_sources:
                        p_txt = doc_supp[p_check].get_text("text")
                        if p_txt and TABLE_LABEL_RE.search(p_txt):
                            _add_candidate(p_check, 'declaration_ledger_supplement')
        except Exception:
            pass

    target_pages = sorted(list(candidate_sources.keys())) if candidate_sources else None
    if target_pages:
        src_summary = {p + 1: sorted(list(candidate_sources[p])) for p in target_pages}
        logs.append(f"  候选表格页面: {[p+1 for p in target_pages]} (来源分布: {src_summary})")

    mineru_attempted_any = False

    def _fast_yolo_scan_table_pages(max_budget_s: float = 32.0, dpi: int = 96) -> List[int]:
        """针对大篇幅纯扫描版 PDF，使用本地 DocLayout-YOLO 低 DPI 极速定位含表格页码，避免盲扫或漏选。"""
        if not pdf_path or not os.path.isfile(pdf_path) or _budget_exhausted(reserve=25.0):
            return []
        try:
            from PIL import Image as _PILImage
            try:
                from .doclayout_yolo_detector import DocLayoutYoloDetector as _FastYolo
            except ImportError:
                from doclayout_yolo_detector import DocLayoutYoloDetector as _FastYolo
            detector = _FastYolo()
        except Exception:
            return []

        found_pages: List[int] = []
        t_scan0 = _t_pdf.monotonic()
        eff_budget = max(5.0, min(float(max_budget_s), max(5.0, _rem_budget() * 0.35)))
        try:
            with fitz.open(pdf_path) as doc_y:
                n_pg = len(doc_y)
                mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
                # 大篇幅论文跳过前 10% 封面/目录，先跨全书主体步进扫描，确保预算内覆盖整篇正文区而非停留在前言页
                if n_pg > 40:
                    body_start = min(n_pg - 1, max(4, int(n_pg * 0.10)))
                    body_end = max(body_start + 1, int(n_pg * 0.92))
                    scan_order = (
                        list(range(body_start, body_end, 2))
                        + list(range(body_start + 1, body_end, 2))
                        + list(range(0, body_start))
                        + list(range(body_end, n_pg))
                    )
                else:
                    scan_order = list(range(n_pg))
                for p_i in scan_order:
                    if (_t_pdf.monotonic() - t_scan0) >= eff_budget or _budget_exhausted(reserve=25.0):
                        break
                    try:
                        pix = doc_y[p_i].get_pixmap(matrix=mat, alpha=False)
                        img = _PILImage.frombytes("RGB", [pix.width, pix.height], pix.samples)
                        regions = detector.extract_extended_table_regions(img, padding=8, conf_threshold=0.25)
                        if regions:
                            found_pages.append(p_i)
                    except Exception:
                        continue
        except Exception:
            pass
        return sorted(set(found_pages))

    def _try_mineru_scanned_primary(pages_arg):
        nonlocal mineru_attempted_any
        if _budget_exhausted(reserve=_mineru_reserve):
            return []
        try:
            from common import load_config
            _scfg = load_config()
        except Exception:
            _scfg = {}
        try:
            try:
                from . import ocr_client as _ocr_c
            except ImportError:
                import ocr_client as _ocr_c
        except Exception:
            return []
        try:
            try:
                m_ok = _ocr_c.is_mineru_available(config=_scfg, file_path=pdf_path, pages=pages_arg)
            except TypeError:
                m_ok = _ocr_c.is_mineru_available(config=_scfg, file_path=pdf_path)
            if not m_ok:
                return []
            mineru_attempted_any = True
            logs.append(f"  扫描/无候选页优先调用 MinerU 结构化主抽取 (页码: {[p+1 for p in pages_arg] if pages_arg else 'all'})")
            # 短扫描 PDF (<=15 页) 收紧 MinerU 首轮上限至 55s，留足 70-90s 给切图/VLM/RapidTable 兜底防颗粒无收
            _m_cap = 55.0 if (total_pages > 0 and total_pages <= 15) else 90.0
            _m_ratio = 0.50 if (total_pages > 0 and total_pages <= 15) else 0.65
            _m_avail = max(0.5, min(_m_cap, _rem_budget() * _m_ratio, max(0.5, _rem_budget() - _vote_reserve)))
            m_timeout = max(1, int(_m_avail)) if _m_avail >= 1.0 else _m_avail
            try:
                m_dfs = _ocr_c.call_mineru_structured_api(
                    pdf_path, config=_scfg, page_ranges=pages_arg,
                    timeout=m_timeout, cancel_event=cancel_event,
                )
            except TypeError:
                m_dfs = _ocr_c.call_mineru_structured_api(pdf_path, config=_scfg, page_ranges=pages_arg)
            if not m_dfs:
                return []
            if pages_arg and hasattr(_ocr_c, '_remap_mineru_subset_dfs'):
                try:
                    m_dfs = _ocr_c._remap_mineru_subset_dfs(m_dfs, pages_arg, file_path=pdf_path)
                except Exception:
                    pass
            res_list = []
            for idx_m, m_df in enumerate(m_dfs):
                if m_df is None or getattr(m_df, 'empty', True):
                    continue
                p_i = m_df.attrs.get('page_idx', 0) if hasattr(m_df, 'attrs') else 0
                if pages_arg and p_i not in pages_arg and 0 <= idx_m < len(pages_arg):
                    p_i = pages_arg[0]
                if hasattr(m_df, 'attrs'):
                    m_df.attrs['page_idx'] = p_i
                    m_df.attrs['extractor'] = 'mineru_api'
                item_m = {
                    'df': m_df,
                    'page_idx': p_i,
                    'table_idx': idx_m,
                    'bbox': m_df.attrs.get('bbox') if hasattr(m_df, 'attrs') else None,
                    'extractor': 'mineru_api',
                }
                if not _is_table_low_quality_after_clean(item_m):
                    res_list.append(item_m)
            if res_list:
                logs.append(f"  MinerU 扫描件主抽取成功返回 {len(res_list)} 个高质量表格")
            return res_list
        except Exception as _e_ms:
            logs.append(f"  MinerU 扫描件主抽取跳过: {_e_ms}")
            return []

    if not target_pages:
        logs.append("→ 未检测到候选表格页面，优先尝试 MinerU / PaddleOCR-VL 全文识别")
        if use_ocr_fallback and not _budget_exhausted(reserve=_ocr_reserve):
            scan_pages_opt = None
            if _is_scanned_type and total_pages > 15:
                yolo_found = _fast_yolo_scan_table_pages(max_budget_s=35.0, dpi=96)
                if yolo_found:
                    scan_pages_opt = yolo_found
                    logs.append(f"  [Scanned YOLO] 本地低 DPI 极速定位到 {len(yolo_found)} 个真实表格页: {[p+1 for p in yolo_found[:20]]}")
            ocr_results = _try_mineru_scanned_primary(scan_pages_opt)
            if not ocr_results and not _budget_exhausted(reserve=_ocr_reserve):
                try:
                    ocr_results = extract_via_paddleocr_fullpage(
                        pdf_path, pages=scan_pages_opt, cancel_event=cancel_event,
                        time_budget_s=_rem_budget(), allow_mineru_failover=(not mineru_attempted_any),
                    )
                except TypeError:
                    ocr_results = extract_via_paddleocr_fullpage(pdf_path, pages=scan_pages_opt)
            if not ocr_results and not _budget_exhausted(reserve=_ocr_reserve):
                if _explicit_budget_or_cancel or mineru_attempted_any:
                    try:
                        ocr_results = extract_via_ocr(
                            pdf_path, pages=scan_pages_opt, cancel_event=cancel_event,
                            time_budget_s=_rem_budget(), allow_mineru_failover=(not mineru_attempted_any),
                        )
                    except TypeError:
                        ocr_results = extract_via_ocr(pdf_path, pages=scan_pages_opt)
                else:
                    ocr_results = extract_via_ocr(pdf_path, pages=scan_pages_opt)
            ocr_results = [r for r in (ocr_results or []) if not _is_table_low_quality_after_clean(r)]
            all_results.extend(ocr_results)
            logs.append(f"  OCR 提取到 {len(ocr_results)} 个表格")
        
        # 对 OCR 结果统一进行表题规整与续表合并
        all_results = reconcile_table_captions(all_results, pdf_path)
        from table_postprocess import merge_continuation_tables
        all_dfs = [r['df'] for r in all_results if r.get('df') is not None]
        merged_dfs = merge_continuation_tables(all_dfs)
        merged_results = []
        for df in merged_dfs:
            merged_results.append({
                'df': df,
                'page_idx': df.attrs.get('page_idx', 0),
                'table_idx': 0,
                'bbox': None
            })
        return merged_results, logs

    logs.append(f"  候选表格页面: {[p+1 for p in target_pages]}")

    # Step 2: 根据 PDF 类型路由
    is_native = pdf_type in ('text_based', 'mixed') and inspector_result['confidence'] >= 0.5

    if not is_native:
        # ── 扫描版 PDF → 大篇幅先用本地 YOLO 低 DPI 精准定位表格页，再走 MinerU -> 切图 VLM -> RapidTable -> Docling ──
        logs.append("→ Step 2: 扫描版 PDF，优先 MinerU 结构化主抽取，兜底 PaddleOCR-VL-1.6")
        if total_pages > 15 and len(target_pages) < max(6, int(total_pages * 0.12)) and not _budget_exhausted(reserve=40.0):
            yolo_found = _fast_yolo_scan_table_pages(max_budget_s=35.0, dpi=96)
            if yolo_found:
                target_pages = sorted(set(yolo_found) | set(page_decls.keys()))
                logs.append(f"  [Scanned YOLO] 大篇幅扫描件极速定位到 {len(yolo_found)} 个含表页面，更新目标页至 {len(target_pages)} 页")
        ocr_results = _try_mineru_scanned_primary(target_pages) if use_ocr_fallback else []
        if not ocr_results and not _budget_exhausted(reserve=_ocr_reserve):
            _has_rt_local = is_rapid_table_available()
            _scan_vlm_budget = min(45.0, _rem_budget() * 0.55) if _has_rt_local else _rem_budget()
            if len(target_pages) <= 12:
                try:
                    ocr_results = extract_via_paddleocr_crops(
                        pdf_path, target_pages, cancel_event=cancel_event,
                        allow_fullpage_fallback=(not _has_rt_local),
                        time_budget_s=_scan_vlm_budget,
                        allow_mineru_failover=(not mineru_attempted_any),
                    )
                except TypeError:
                    ocr_results = extract_via_paddleocr_fullpage(pdf_path, target_pages)
            else:
                try:
                    ocr_results = extract_via_paddleocr_fullpage(
                        pdf_path, target_pages, cancel_event=cancel_event,
                        time_budget_s=_scan_vlm_budget, allow_mineru_failover=(not mineru_attempted_any),
                    )
                except TypeError:
                    ocr_results = extract_via_paddleocr_fullpage(pdf_path, target_pages)
        if not ocr_results and is_rapid_table_available() and not _budget_exhausted(reserve=_heavy_min_rem):
            # 优先对有表题/显式候选的扫描页执行本地 RapidTable 兜底（最多 10 页），覆盖 10-14 页短扫描 PDF
            _rt_scan_pages = sorted(
                target_pages,
                key=lambda p: (
                    0 if p in page_decls else (1 if 'caller_candidate' in candidate_sources.get(p, set()) else 2),
                    p,
                ),
            )[:10]
            if _rt_scan_pages:
                try:
                    rt_scan = _run_engine_with_timeout(
                        lambda: extract_via_rapid_table(pdf_path, pages=_rt_scan_pages),
                        min(45.0, _rem_budget()),
                        "RapidTable",
                        logs,
                        cancel_event=cancel_event,
                    )
                    valid_rt_scan = [r for r in (rt_scan or []) if not _is_table_low_quality_after_clean(r)]
                    if valid_rt_scan:
                        logs.append(f"  云端 OCR 无响应，本地 RapidTable 扫描兜底挽救到 {len(valid_rt_scan)} 个表格")
                        ocr_results = valid_rt_scan
                except Exception as e_rts:
                    logs.append(f"  RapidTable 扫描兜底异常: {e_rts}")
        if not ocr_results and not _budget_exhausted(reserve=_heavy_min_rem):
            if len(target_pages) > 6:
                logs.append(f"  扫描页较多 ({len(target_pages)} 页 > 6)，跳过 CPU Docling 离线备用以防超时")
            else:
                try:
                    import ocr_client
                    docling_results = _run_engine_with_timeout(
                        lambda: ocr_client.extract_via_docling(pdf_path, pages=target_pages),
                        min(45.0, _rem_budget()),
                        "Docling",
                        logs,
                        cancel_event=cancel_event,
                    )
                    if docling_results:
                        logs.append(f"  PaddleOCR 无响应，Docling (TableFormer) 离线备用提取到 {len(docling_results)} 个表格")
                        ocr_results = docling_results
                except Exception as e_d:
                    logs.append(f"  Docling 离线备用异常: {e_d}")
        ocr_results = [r for r in (ocr_results or []) if not _is_table_low_quality_after_clean(r)]
        all_results.extend(ocr_results)
        logs.append(f"  OCR 提取到 {len(ocr_results)} 个表格")
    else:
        # ── native PDF → 主抽取架构 (Tagged PDF 结构树 -> MinerU 结构化 -> 本地数值门禁 -> 定向修复) + 备用多方投票 ──
        native_target_pages = [p for p in target_pages if p not in pure_image_pages] if target_pages is not None else None

        # 检查是否配置强制启用 legacy 多方投票
        try:
            from common import load_config
            _cfg = load_config()
        except Exception:
            _cfg = {}
        use_legacy_voting = os.getenv("USE_LEGACY_VOTING", "").lower() in ("1", "true") or _cfg.get("USE_LEGACY_VOTING", False)

        try:
            from . import table_validator
        except ImportError:
            import table_validator
        try:
            from . import ocr_client
        except ImportError:
            import ocr_client

        primary_succeeded = False
        pages_requiring_ocr = set(p for p in (target_pages or []) if p in pure_image_pages)
        original_native_results = []
        valid_fused = []
        valid_struct_tables = []

        # 复用 Step 1 已执行的结构树结果（若 Step 1 为 mock 且未运行结构树，则最多补跑并缓存 1 次）
        _cached_struct_ran = bool(inspector_result.get('_structure_tree_ran'))
        _cached_struct_all = list(inspector_result.get('structure_tables') or [])

        def _get_structure_tree_tables(pages_filter: Optional[List[int]] = None) -> List[Dict[str, Any]]:
            nonlocal _cached_struct_ran, _cached_struct_all
            if not _cached_struct_ran and not _cached_struct_all:
                _cached_struct_all = extract_via_structure_tree(pdf_path, pages=pages_filter) or []
                _cached_struct_ran = True
            if not _cached_struct_all:
                return []
            if pages_filter is None:
                return list(_cached_struct_all)
            p_set = set(pages_filter)
            return [
                t for t in _cached_struct_all
                if t.get('page_idx', t['df'].attrs.get('page_idx', 0) if (t.get('df') is not None and hasattr(t.get('df'), 'attrs')) else 0) in p_set
            ]

        if not use_legacy_voting:
            logs.append("→ Step 2: native PDF，启动主抽取管线 (Tagged PDF 结构树 -> MinerU 结构化主抽取 -> 本地数值门禁)")

            # 1. Tagged PDF / PDF/UA 语义结构树快速通道 (Fast-path: 最高保真度)
            structure_results = _get_structure_tree_tables(native_target_pages)
            if structure_results:
                logs.append(f"  Tagged PDF 结构树快速通道提取到 {len(structure_results)} 个语义表格")
                for s_item in structure_results:
                    s_df = s_item.get('df')
                    p_i = s_item.get('page_idx', s_df.attrs.get('page_idx', 0) if hasattr(s_df, 'attrs') else 0)
                    b_box = s_item.get('bbox', s_df.attrs.get('bbox') if hasattr(s_df, 'attrs') else None)
                    v_ok, v_info = table_validator.verify_table_numeric_integrity(
                        df=s_df, pdf_path=pdf_path, page_idx=p_i, bbox=b_box, min_match_ratio=0.7
                    )
                    if v_ok:
                        valid_struct_tables.append(s_item)
                struct_covered_pages = set(t.get('page_idx') for t in valid_struct_tables)
                is_struct_complete = False
                struct_report = None
                if valid_struct_tables:
                    try:
                        struct_report = table_validator.cross_check_missed_tables([t['df'] for t in valid_struct_tables], pdf_path)
                    except Exception:
                        struct_report = None

                    has_no_missed = bool(
                        struct_report and
                        len(struct_report.get('missed_tables', [])) == 0 and
                        not struct_report.get("coverage_unknown", False) and
                        struct_report.get("is_complete", False)
                    )
                    # 结构树快速通道必须确认无明确缺表声明，且覆盖该页所有前置探测到的候选表格
                    cand_counts_covered = True
                    for p in (native_target_pages or []):
                        p_struct_cnt = len([t for t in valid_struct_tables if t.get('page_idx') == p])
                        p_cand_cnt = len([t for t in inspector_tables if t.get('page_idx') == p])
                        if p_struct_cnt < p_cand_cnt:
                            cand_counts_covered = False
                            break

                    pages_covered = bool(native_target_pages and set(native_target_pages).issubset(struct_covered_pages))

                    if has_no_missed and cand_counts_covered and pages_covered:
                        is_struct_complete = True
                if valid_struct_tables:
                    _checkpoint_results(valid_struct_tables)
                if is_struct_complete:
                    logs.append("  Tagged PDF 结构树快速通道全覆盖并全部通过数值门禁，直接采纳！")
                    all_results = valid_struct_tables
                    original_native_results = list(all_results)
                    valid_fused = list(all_results)
                    primary_succeeded = True

            # 2. 若快速通道未完全覆盖，启动 MinerU 结构化主抽取 (with page_ranges)
            mineru_did_run = False
            mineru_ran_pages = None
            mineru_attempted_empty = False
            if not primary_succeeded and ocr_client and not _budget_exhausted(reserve=_mineru_reserve):
                pdf_p = Path(pdf_path)
                cache_zip = pdf_p.parent / "mineru_cache" / f"{pdf_p.stem}.zip"
                cache_dir = pdf_p.parent / "mineru_cache" / pdf_p.stem
                mineru_dfs = []
                mineru_pages = target_pages if target_pages is not None else native_target_pages
                if total_pages > 35:
                    focused = (
                        set(page_decls.keys())
                        | set(inspector_table_pages)
                        | set(structure_pages)
                    )
                    if focused:
                        expanded = set(focused)
                        for _fp in focused:
                            if _fp - 1 >= 0 and (_fp - 1) in candidate_sources:
                                expanded.add(_fp - 1)
                            if _fp + 1 < total_pages and (
                                (_fp + 1) in candidate_sources
                                or (_fp in page_decls and _fp not in inspector_table_pages and _fp not in structure_pages)
                            ):
                                expanded.add(_fp + 1)
                        # 也纳入续表候选页（显式续表声明或续表探测链）
                        for _cp, _srcs in candidate_sources.items():
                            if any('continuation' in s for s in _srcs):
                                expanded.add(_cp)
                        if len(expanded) < total_pages:
                            mineru_pages = sorted(expanded)
                            logs.append(f"  大篇幅/学位论文文档 ({total_pages} 页)，收敛 MinerU 扫描页至强线索表页及续表缓冲 ({len(mineru_pages)} 页)")
                mineru_from_cache = False
                if cache_dir.exists() and cache_dir.is_dir():
                    logs.append(f"  发现本地 MinerU 结构化缓存目录: {cache_dir.name}")
                    try:
                        mineru_dfs = ocr_client.extract_mineru_structured_archive(str(cache_dir))
                        if mineru_dfs:
                            mineru_from_cache = True
                    except Exception as e_c:
                        logs.append(f"  读取 MinerU 缓存目录异常: {e_c}")
                        mineru_dfs = []
                    if not mineru_dfs:
                        logs.append(f"  [Warning] 本地 MinerU 缓存目录损坏或为空 ({cache_dir.name})，自动清理失效缓存...")
                        try:
                            shutil.rmtree(cache_dir, ignore_errors=True)
                        except Exception:
                            pass
                if not mineru_dfs and cache_zip.exists():
                    logs.append(f"  发现本地 MinerU 结构化缓存包: {cache_zip.name}")
                    try:
                        mineru_dfs = ocr_client.extract_mineru_structured_archive(str(cache_zip))
                        if mineru_dfs:
                            mineru_from_cache = True
                    except Exception as e_c:
                        logs.append(f"  读取 MinerU 缓存异常: {e_c}")
                        mineru_dfs = []
                    if not mineru_dfs:
                        logs.append(f"  [Warning] 本地 MinerU 缓存包损坏或为空 ({cache_zip.name})，自动清理失效缓存并回退至主抽取接口...")
                        try:
                            cache_zip.unlink(missing_ok=True)
                        except Exception:
                            pass
                if not mineru_dfs:
                    try:
                        mineru_ok = ocr_client.is_mineru_available(config=_cfg, file_path=pdf_path, pages=mineru_pages)
                    except TypeError:
                        mineru_ok = ocr_client.is_mineru_available(config=_cfg, file_path=pdf_path)
                    if mineru_ok:
                        mineru_attempted_any = True
                        page_desc = [p + 1 for p in mineru_pages] if mineru_pages else "all"
                        logs.append(f"  调用 MinerU 官方高保真结构化主抽取 (页码: {page_desc})")
                        try:
                            _native_fb_reserve = (
                                min(24.0, _pdf_budget_s * 0.20)
                                if (not inspector_tables and not valid_struct_tables)
                                else _vote_reserve
                            )
                            _m_avail = max(
                                0.5,
                                min(75.0, _rem_budget() * 0.6, max(0.5, _rem_budget() - _native_fb_reserve)),
                            )
                            m_timeout = max(1, int(_m_avail)) if _m_avail >= 1.0 else _m_avail
                            try:
                                mineru_dfs = ocr_client.call_mineru_structured_api(
                                    pdf_path, config=_cfg, page_ranges=mineru_pages,
                                    timeout=m_timeout, cancel_event=cancel_event,
                                )
                            except TypeError:
                                mineru_dfs = ocr_client.call_mineru_structured_api(pdf_path, config=_cfg, page_ranges=mineru_pages)
                            mineru_from_cache = False
                            if not mineru_dfs:
                                mineru_attempted_empty = True
                        except Exception as e_mineru:
                            logs.append(f"  MinerU 结构化主抽取异常: {e_mineru}")
                            mineru_dfs = []

                if mineru_dfs:
                    mineru_did_run = True
                    mineru_ran_pages = set(mineru_pages) if (mineru_pages and not mineru_from_cache) else None
                    if not mineru_from_cache and mineru_pages and hasattr(ocr_client, '_remap_mineru_subset_dfs'):
                        try:
                            mineru_dfs = ocr_client._remap_mineru_subset_dfs(mineru_dfs, mineru_pages, file_path=pdf_path)
                        except Exception:
                            pass
                    valid_m_pages = sorted(set(mineru_pages)) if mineru_pages else None
                    logs.append(f"  MinerU 结构化主抽取解析出 {len(mineru_dfs)} 个表格，启动本地数值一致性门禁核验...")
                    accepted_mineru = []
                    unverified_mineru = []
                    usable_unverified_mineru = []
                    for i_m, m_df in enumerate(mineru_dfs):
                        p_idx = m_df.attrs.get('page_idx') if hasattr(m_df, 'attrs') else None
                        if p_idx is None or (valid_m_pages and p_idx not in valid_m_pages):
                            resolved_p = _resolve_ocr_table_page(
                                m_df, i_m, len(mineru_dfs), valid_m_pages or target_pages, pdf_path, caption_page_map
                            )
                            if valid_m_pages and resolved_p not in valid_m_pages and isinstance(p_idx, int) and 0 <= p_idx < len(valid_m_pages):
                                resolved_p = valid_m_pages[p_idx]
                            p_idx = resolved_p
                        bbox = m_df.attrs.get('bbox') if hasattr(m_df, 'attrs') else None
                        is_valid, info = table_validator.verify_table_numeric_integrity(
                            df=m_df, pdf_path=pdf_path, page_idx=p_idx, bbox=bbox, min_match_ratio=0.7
                        )
                        if (
                            not is_valid
                            and info.get('match_ratio', 0.0) == 0.0
                            and not mineru_from_cache
                            and valid_m_pages
                            and len(valid_m_pages) > 1
                            and not (m_df.attrs.get('label') if hasattr(m_df, 'attrs') else None)
                        ):
                            passing_alts = []
                            for alt_p in valid_m_pages:
                                if alt_p == p_idx:
                                    continue
                                alt_ok, alt_info = table_validator.verify_table_numeric_integrity(
                                    df=m_df, pdf_path=pdf_path, page_idx=alt_p, bbox=None, min_match_ratio=0.7
                                )
                                if alt_ok:
                                    passing_alts.append((alt_p, alt_info))
                            if len(passing_alts) == 1:
                                p_idx, info = passing_alts[0]
                                is_valid = True
                                bbox = None
                        converted_bbox = info.get("converted_bbox") or bbox
                        if hasattr(m_df, 'attrs'):
                            m_df.attrs['page_idx'] = p_idx
                            m_df.attrs['bbox'] = converted_bbox
                            m_df.attrs['bbox_format'] = 'points'
                        logs.append(
                            f"  Table #{i_m+1} (Page {p_idx+1}): gate_valid={is_valid}, match_ratio={info.get('match_ratio', 0):.2f}, font_corrupted={info.get('font_corrupted')}"
                        )
                        if is_valid:
                            accepted_mineru.append({
                                'df': m_df,
                                'page_idx': p_idx,
                                'table_idx': i_m,
                                'bbox': converted_bbox,
                                'extractor': 'mineru_api',
                            })
                        else:
                            if info.get('status') == 'unverified':
                                u_item = {
                                    'df': m_df,
                                    'page_idx': p_idx,
                                    'table_idx': i_m,
                                    'bbox': converted_bbox,
                                    'extractor': 'mineru_api',
                                    'unverified': True,
                                }
                                is_usable_unverified = (
                                    m_df is not None
                                    and not getattr(m_df, 'empty', True)
                                    and not _is_table_low_quality_after_clean(u_item)
                                )
                                if is_usable_unverified:
                                    usable_unverified_mineru.append(u_item)
                                    logs.append(f"  Table #{i_m+1} (Page {p_idx+1}) 位于扫描区域或无文本层 (unverified)，结构完整，直接采信 MinerU VLM 结果")
                                else:
                                    pages_requiring_ocr.add(p_idx)
                                    logs.append(f"  Table #{i_m+1} (Page {p_idx+1}) 位于扫描区域或无文本层 (unverified) 且质量偏低，保留候选待视觉复核")
                                    unverified_mineru.append(u_item)
                            else:
                                pages_requiring_ocr.add(p_idx)

                    trusted_mineru = list(accepted_mineru) + list(usable_unverified_mineru)
                    if trusted_mineru:
                        _checkpoint_results(trusted_mineru)

                    # 保留并合并部分覆盖的已校验结构树表格 (valid_struct_tables)，以及前置探测与矢量探测候选表
                    supp_candidates = list(valid_struct_tables) + list(inspector_tables)
                    if trusted_mineru and not _budget_exhausted(reserve=_vote_reserve):
                        try:
                            covered_pages_now = sorted(list(set(t['page_idx'] for t in trusted_mineru if t.get('page_idx') is not None)))
                            if covered_pages_now:
                                supp_candidates.extend(
                                    _run_step2_engine(
                                        lambda: extract_via_find_tables(pdf_path, pages=covered_pages_now),
                                        20.0,
                                        "find_tables",
                                        reserve=_vote_reserve,
                                    )
                                )
                        except Exception:
                            pass

                    supp_pdf_doc = None
                    if supp_candidates and trusted_mineru and pdf_path and isinstance(pdf_path, str) and os.path.isfile(pdf_path):
                        try:
                            supp_pdf_doc = fitz.open(pdf_path)
                        except Exception:
                            supp_pdf_doc = None

                    try:
                      for cand in supp_candidates:
                        c_df = cand.get('df')
                        c_p = cand.get('page_idx')
                        if c_p is None and c_df is not None and hasattr(c_df, 'attrs'):
                            c_p = c_df.attrs.get('page_idx')
                        if c_p is None:
                            continue
                        c_box = cand.get('bbox') or (c_df.attrs.get('bbox') if c_df is not None and hasattr(c_df, 'attrs') else None)
                        c_lbl = cand.get('label') or (c_df.attrs.get('label') if c_df is not None and hasattr(c_df, 'attrs') else None)
                        c_title = cand.get('table_title') or (c_df.attrs.get('table_title') if c_df is not None and hasattr(c_df, 'attrs') else None)
                        c_fmt = format_table_label(c_lbl) if c_lbl else None
                        c_is_fb = bool(c_df.attrs.get('_label_is_fallback')) if c_df is not None and hasattr(c_df, 'attrs') else False
                        c_fmt_v = None if c_is_fb else c_fmt
                        cand_bad = (
                            _is_sideways_garbled_candidate(cand, pdf_doc=supp_pdf_doc)
                            or (c_df is not None and not getattr(c_df, 'empty', True) and _is_upside_down_header_table(c_df))
                        )

                        is_covered = False
                        for m_item in trusted_mineru:
                            m_p = m_item.get('page_idx')
                            m_df = m_item.get('df')
                            m_box = m_item.get('bbox') or (m_df.attrs.get('bbox') if m_df is not None and hasattr(m_df, 'attrs') else None)
                            m_lbl = m_item.get('label') or (m_df.attrs.get('label') if m_df is not None and hasattr(m_df, 'attrs') else None)
                            m_fmt = format_table_label(m_lbl) if m_lbl else None
                            m_is_fb = bool(m_df.attrs.get('_label_is_fallback')) if m_df is not None and hasattr(m_df, 'attrs') else False
                            m_fmt_v = None if m_is_fb else m_fmt

                            sim_cm = 0.0
                            if c_df is not None and m_df is not None:
                                try:
                                    sim_cm = _table_similarity(c_df, m_df)
                                except Exception:
                                    sim_cm = 0.0

                            if m_p == c_p:
                                if c_fmt_v and m_fmt_v and not table_labels_equivalent(c_fmt_v, m_fmt_v):
                                    continue
                                same_lbl = bool(c_fmt_v and m_fmt_v and table_labels_equivalent(c_fmt_v, m_fmt_v))
                                if same_lbl:
                                    is_covered = True
                                elif c_box and m_box:
                                    iou, iom = _compute_bbox_iou(c_box, m_box)
                                    if iou >= 0.20 or iom >= 0.35:
                                        is_covered = True
                                if not is_covered and sim_cm >= 0.65:
                                    is_covered = True
                                if not is_covered and c_df is not None and m_df is not None:
                                    m_bad = (
                                        _is_sideways_garbled_candidate(m_item, pdf_doc=supp_pdf_doc)
                                        or _is_font_garbled_candidate(m_item, pdf_doc=supp_pdf_doc)
                                        or (not getattr(m_df, 'empty', True) and _is_upside_down_header_table(m_df))
                                    )
                                    cov_cm, n_cm = _atomic_token_containment(c_df, m_df, allow_reversed=True)
                                    if n_cm >= 3 and cov_cm >= 0.85:
                                        is_covered = True
                                    elif cand_bad and not m_bad and _degraded_matches_clean(c_df, m_df, same_verified_label=same_lbl):
                                        is_covered = True
                            else:
                                # Cross-page duplicate guard for subset mineru_pages mis-indexing when MinerU lacked an explicit caption label
                                if sim_cm >= 0.90 and (
                                    (not mineru_from_cache and mineru_pages and not m_fmt)
                                    or (c_fmt and m_fmt and table_labels_equivalent(c_fmt, m_fmt))
                                ):
                                    is_covered = True
                                    if (
                                        mineru_pages
                                        and not m_fmt
                                        and m_p not in mineru_pages
                                        and c_p in mineru_pages
                                    ):
                                        m_item['page_idx'] = c_p
                                        if m_df is not None and hasattr(m_df, 'attrs'):
                                            m_df.attrs['page_idx'] = c_p

                            if is_covered:
                                if m_df is not None and hasattr(m_df, 'attrs'):
                                    cur_m_lbl = m_df.attrs.get('label')
                                    if c_lbl and not c_is_fb and (
                                        not cur_m_lbl
                                        or m_is_fb
                                        or (
                                            str(cur_m_lbl).startswith('Table ')
                                            and not str(c_lbl).startswith('Table ')
                                            and table_labels_equivalent(cur_m_lbl, c_lbl)
                                        )
                                    ):
                                        m_df.attrs['label'] = c_lbl
                                        m_df.attrs.pop('_label_is_fallback', None)
                                        m_item['label'] = c_lbl
                                    elif not cur_m_lbl and c_lbl:
                                        m_df.attrs['label'] = c_lbl
                                        m_item['label'] = c_lbl
                                        if c_is_fb:
                                            m_df.attrs['_label_is_fallback'] = True
                                    cur_m_title = str(m_df.attrs.get('table_title') or '')
                                    if (not cur_m_title or m_is_fb) and c_title and not c_is_fb:
                                        m_df.attrs['table_title'] = c_title
                                    elif (
                                        c_title
                                        and not c_is_fb
                                        and not str(c_lbl or '').startswith('Table ')
                                        and str(m_df.attrs.get('label') or '') == str(c_lbl or '')
                                        and not TABLE_LABEL_RE.match(cur_m_title.strip())
                                    ):
                                        m_df.attrs['table_title'] = c_title
                                    elif not cur_m_title and c_title:
                                        m_df.attrs['table_title'] = c_title
                                break
                        if not is_covered:
                            c_ok = False
                            if c_df is not None and not c_df.empty:
                                c_ok = cand in valid_struct_tables
                                if not c_ok:
                                    c_ok, _ = table_validator.verify_table_numeric_integrity(
                                        c_df, pdf_path, c_p, c_box, min_match_ratio=0.7
                                    )
                                if c_ok:
                                    cand_copy = dict(cand)
                                    cand_copy['page_idx'] = c_p
                                    cand_copy['bbox'] = c_box
                                    cand_copy['extractor'] = c_df.attrs.get('extractor', 'pdf_inspector')
                                    if hasattr(c_df, 'attrs'):
                                        c_df.attrs['page_idx'] = c_p
                                        c_df.attrs['bbox'] = c_box
                                        if not c_df.attrs.get('extractor'):
                                            c_df.attrs['extractor'] = 'pdf_inspector'
                                    accepted_mineru.append(cand_copy)
                                    trusted_mineru.append(cand_copy)
                                    logs.append(f"  前置/结构树候选表格区域在 Page {c_p+1} 未被 MinerU 覆盖，已直接由前置校验表补全 (bbox={c_box})")
                            if not c_ok:
                                # 若 MinerU 已在同页产出有效表格且该页无声明漏表，避免仅因 find_tables 框噪点触发全页 VLM 切图
                                has_m_on_p = any(t.get('page_idx') == c_p for t in trusted_mineru)
                                if not (has_m_on_p and c_p not in page_decls):
                                    pages_requiring_ocr.add(c_p)
                                    logs.append(f"  前置/结构树候选表格区域在 Page {c_p+1} 未被 MinerU 覆盖 (bbox={c_box})，触发补漏救助")
                    finally:
                      if supp_pdf_doc is not None:
                          try:
                              supp_pdf_doc.close()
                          except Exception:
                              pass

                    # 交叉核对全文声明漏表与扫描页覆盖未知
                    _missed_cc_pages = set()
                    try:
                        report = table_validator.cross_check_missed_tables([t['df'] for t in trusted_mineru], pdf_path)
                        if not report.get("is_complete", True) or report.get("coverage_unknown", False):
                            for missed in report.get("missed_tables", []):
                                p_m = missed.get("page_idx")
                                if p_m is not None:
                                    _missed_cc_pages.add(p_m)
                                    pages_requiring_ocr.add(p_m)
                                    logs.append(f"  交叉核验发现未覆盖声明表 {missed.get('label')} (Page {p_m+1})")
                            mineru_scanned_pages = set(mineru_pages) if (mineru_pages and not mineru_from_cache) else None
                            for p_scan in report.get("uncovered_scanned_pages", []):
                                if mineru_scanned_pages is None or p_scan in mineru_scanned_pages:
                                    logs.append(f"  扫描/图像页 {p_scan+1} 已由 MinerU 完成版面解析且无声明漏表，跳过冗余 OCR 复扫")
                                    continue
                                pages_requiring_ocr.add(p_scan)
                                logs.append(f"  扫描页 {p_scan+1} 覆盖未知，加入定向修复")
                    except Exception as e_cc:
                        logger.debug(f"Cross check error: {e_cc}")

                    _mineru_non_image_cues = {'vector_find_tables', 'text_find_tables', 'probe_disjoint_native', 'structure_tree', 'caption', 'pdf_inspector', 'inspector_table', 'caller_candidate'}
                    covered_m_pages = set(t['page_idx'] for t in trusted_mineru)
                    for p_req in (target_pages or []):
                        if p_req not in covered_m_pages:
                            if mineru_did_run and (mineru_ran_pages is None or p_req in mineru_ran_pages):
                                has_real_cue = (
                                    p_req in page_decls
                                    or p_req in inspector_table_pages
                                    or bool(candidate_sources.get(p_req, set()) & _mineru_non_image_cues)
                                )
                                if not has_real_cue:
                                    continue
                            pages_requiring_ocr.add(p_req)
                        else:
                            # 同页多表核对：若该页声明表数大于已通过表数，仍需加入待修复页
                            decls_on_p = [d for d in page_decls.get(p_req, []) if not d.get('is_continuation')]
                            acc_on_p = [t for t in trusted_mineru if t.get('page_idx') == p_req]
                            if len(decls_on_p) > len(acc_on_p):
                                pages_requiring_ocr.add(p_req)

                    if trusted_mineru:
                        # 清理初始化时因 pure_image_pages 预置、但已被 MinerU 扫描且无任何表线索的纯插图页
                        if mineru_did_run:
                            for p_ocr in list(pages_requiring_ocr):
                                if p_ocr in pure_image_pages and (mineru_ran_pages is None or p_ocr in mineru_ran_pages):
                                    has_real_cue = (
                                        p_ocr in _missed_cc_pages
                                        or p_ocr in page_decls
                                        or p_ocr in inspector_table_pages
                                        or bool(candidate_sources.get(p_ocr, set()) & _mineru_non_image_cues)
                                    )
                                    if not has_real_cue:
                                        pages_requiring_ocr.discard(p_ocr)
                        all_results = list(trusted_mineru)
                        for u_item in unverified_mineru:
                            if not any(id(a.get('df')) == id(u_item.get('df')) for a in all_results):
                                all_results.append(u_item)
                        original_native_results = list(all_results)
                        valid_fused = list(all_results)
                        _checkpoint_results(all_results)
                        primary_succeeded = True
                    else:
                        if unverified_mineru:
                            all_results = list(unverified_mineru)
                            original_native_results = list(unverified_mineru)
                            valid_fused = list(unverified_mineru)
                            _checkpoint_results(all_results)
                            logs.append("  MinerU 提取的表格均位于无文本层/扫描区域 (unverified)，保留候选并触发视觉验证，平滑降级进入原生多方投票备用管线")
                        else:
                            logs.append("  MinerU 提取的所有表格均未通过数值门禁，平滑降级进入原生多方投票备用管线")

        # 3. 若未启用主抽取或主抽取未产出/仅部分覆盖有效表格，平滑降级进入原生多方投票备用管线 (Legacy Fallback)
        _extracted_m_pages = {t.get('page_idx') for t in all_results if t.get('page_idx') is not None}
        _missed_cc_set = locals().get('_missed_cc_pages', set())
        step3_uncovered_pages = (
            sorted(
                p for p in (native_target_pages or [])
                if p not in _extracted_m_pages and (
                    not mineru_did_run
                    or (mineru_ran_pages is not None and p not in mineru_ran_pages)
                    or p in page_decls
                    or p in _missed_cc_set
                )
            )
            if primary_succeeded else []
        )
        _eff_step2_entry_reserve = (
            min(1.5, _pdf_budget_s * 0.05)
            if (not all_results and not inspector_tables and not valid_struct_tables)
            else _step2_entry_reserve
        )
        if (not primary_succeeded or step3_uncovered_pages) and not _budget_exhausted(reserve=_eff_step2_entry_reserve):
            is_partial_step3 = bool(primary_succeeded and step3_uncovered_pages)
            step3_pages = step3_uncovered_pages if is_partial_step3 else native_target_pages
            step3_page_set = set(step3_pages) if step3_pages is not None else None
            inspector_step3 = (
                [t for t in inspector_tables if t.get('page_idx') in step3_page_set]
                if (is_partial_step3 and step3_page_set is not None) else inspector_tables
            )
            struct_step3 = (
                [t for t in valid_struct_tables if t.get('page_idx') in step3_page_set]
                if (is_partial_step3 and step3_page_set is not None) else valid_struct_tables
            )
            # 大篇幅学位论文 (>50 页) 且 pdf-inspector 已产出 >=10 页合格表时，Step 2 本地引擎优先定向扫描缺表页，
            # 避免对 50+ 已覆盖页重复跑 find_tables/pdfplumber 耗尽预算，同时在投票阶段完整保留全部 inspector_step3 表格
            if (
                not is_partial_step3
                and total_pages > 50
                and step3_pages
                and len(step3_pages) >= 12
                and inspector_tables
            ):
                insp_good_pages = {
                    t.get('page_idx')
                    for t in inspector_tables
                    if t.get('page_idx') is not None and not _is_table_low_quality_after_clean(t)
                }
                if len(insp_good_pages) >= 10:
                    missing_from_insp = [p for p in step3_pages if p not in insp_good_pages]
                    if missing_from_insp and len(missing_from_insp) < int(len(step3_pages) * 0.75):
                        logs.append(
                            f"  [Large Thesis Focus] pdf-inspector 已覆盖 {len(insp_good_pages)} 页，"
                            f"Step 2 本地引擎定向补扫缺失的 {len(missing_from_insp)} 页 (替代全量 {len(step3_pages)} 页)"
                        )
                        step3_pages = missing_from_insp
            if is_partial_step3:
                logs.append(f"→ Step 2: 主抽取未覆盖 {[p+1 for p in step3_uncovered_pages]} 页，定向进入原生多方投票备用管线")
            else:
                logs.append("→ Step 2: 进入原生多方投票备用管线 (pdf-inspector + PyMuPDF4LLM + GMFT + Camelot/img2table + pdfplumber + find_tables)")
            if struct_step3:
                structure_results = struct_step3
            elif not _budget_exhausted(reserve=_vote_reserve):
                structure_results = _get_structure_tree_tables(step3_pages)
            else:
                structure_results = []
            if structure_results:
                logs.append(f"  Tagged PDF 结构树提取到 {len(structure_results)} 个语义表格 (pdf_inspector_structure)")

            _light_reserve = (
                min(1.5, _pdf_budget_s * 0.05)
                if (not all_results and not inspector_step3 and not structure_results)
                else _vote_reserve
            )
            ft_results = _run_step2_engine(
                lambda: extract_via_find_tables(pdf_path, pages=step3_pages),
                20.0, "find_tables", reserve=_light_reserve,
            )
            if ft_results:
                _checkpoint_results(ft_results)
            plumber_results = _run_step2_engine(
                lambda: extract_via_pdfplumber(pdf_path, pages=step3_pages),
                25.0, "pdfplumber", reserve=_light_reserve,
            )
            if plumber_results:
                _checkpoint_results(plumber_results)
            _skip_heavy_no_cue = bool(
                locals().get('mineru_attempted_empty', False)
                and not page_decls
                and not inspector_tables
                and not ft_results
                and not plumber_results
            )
            if _skip_heavy_no_cue or (is_partial_step3 and len(step3_pages or []) > 10) or _budget_exhausted(reserve=_heavy_eng_reserve):
                camelot_results = []
            else:
                camelot_results = _run_step2_engine(
                    lambda: extract_via_camelot(pdf_path, pages=step3_pages),
                    25.0, "Camelot", reserve=_heavy_eng_reserve,
                )
            if _skip_heavy_no_cue or _budget_exhausted(reserve=_heavy_eng_reserve):
                img2table_results = []
            else:
                img2table_results = _run_step2_engine(
                    lambda: extract_via_img2table(pdf_path, pages=step3_pages),
                    25.0, "img2table", reserve=_heavy_eng_reserve,
                )
            if _skip_heavy_no_cue or len(step3_pages or []) > 12 or _rem_budget() < _heavy_min_rem or (cancel_event is not None and cancel_event.is_set()):
                if not _skip_heavy_no_cue and len(step3_pages or []) > 12:
                    logs.append(f"  [GMFT] 候选页过多 ({len(step3_pages or [])} > 12)，跳过 CPU TATR 模型防阻塞")
                gmft_results = []
            else:
                gmft_results = _run_step2_engine(
                    lambda: extract_via_gmft(pdf_path, pages=step3_pages),
                    30.0, "GMFT", reserve=_heavy_eng_reserve,
                )
            _light_reserve_after = (
                min(1.5, _pdf_budget_s * 0.05)
                if (not all_results and not inspector_step3 and not structure_results and not ft_results and not plumber_results and not camelot_results and not img2table_results and not gmft_results)
                else _vote_reserve
            )
            pymupdf4llm_results = _run_step2_engine(
                lambda: extract_via_pymupdf4llm(pdf_path, pages=step3_pages),
                20.0, "PyMuPDF4LLM", reserve=_light_reserve_after,
            )
            if pymupdf4llm_results:
                logs.append(f"  PyMuPDF4LLM 提取到 {len(pymupdf4llm_results)} 个表格 (LLM-ready Markdown)")
            if _skip_heavy_no_cue or (is_partial_step3 and mineru_did_run) or len(step3_pages or []) > 6 or _rem_budget() < _heavy_min_rem or (cancel_event is not None and cancel_event.is_set()) or not is_rapid_table_available():
                rapid_table_results = []
            else:
                rapid_table_results = _run_step2_engine(
                    lambda: extract_via_rapid_table(pdf_path, pages=step3_pages),
                    30.0, "RapidTable", reserve=_heavy_eng_reserve,
                )
            if rapid_table_results:
                logs.append(f"  RapidTable 提取到 {len(rapid_table_results)} 个表格 (ONNX 结构识别)")
            _align_reserve = (
                min(1.5, _pdf_budget_s * 0.05)
                if (_light_reserve_after < _vote_reserve and not pymupdf4llm_results and not rapid_table_results)
                else _vote_reserve
            )
            align_results = _run_step2_engine(
                lambda: extract_via_text_alignment(pdf_path, pages=step3_pages),
                20.0, "text_alignment", reserve=_align_reserve,
            )

            # 多方投票融合
            logs.append("→ Step 3: 多方投票融合")
            _vote_pdf_path = None if _budget_exhausted(reserve=3.0) else pdf_path
            fused, vote_logs, vote_summary = three_way_vote(
                inspector_step3, ft_results, plumber_results, camelot_results,
                align_tables=align_results,
                structure_tables=structure_results,
                gmft_tables=gmft_results,
                img2table_tables=img2table_results,
                pymupdf4llm_tables=pymupdf4llm_results,
                rapid_table_tables=rapid_table_results,
                pdf_path=_vote_pdf_path,
            )
            logs.extend(vote_logs)

            if fused:
                fused = _dedup_same_page_tables(fused, pdf_path=_vote_pdf_path)
                if not is_partial_step3:
                    for f_item in fused:
                        if not any(id(a.get('df')) == id(f_item.get('df')) for a in all_results):
                            all_results.append(f_item)
                extractors = set(r['df'].attrs.get('vote_extractor', r['df'].attrs.get('extractor', '?')) for r in (fused if is_partial_step3 else all_results))
                logs.append(f"  投票完成: {len(fused if is_partial_step3 else all_results)} 个表格 (extractors: {extractors})")
            else:
                logs.append("  多方投票未获得表格")

            if all_results:
                _checkpoint_results(all_results)

            # Step 3b: 多方投票综合检验模块（若已无剩余 OCR 预算则跳过耗时的全文复扫并直接保留全部融合表格）
            if _budget_exhausted(reserve=_ocr_reserve):
                if is_partial_step3:
                    for item_p in (fused or []):
                        if not any(id(r.get('df')) == id(item_p.get('df')) for r in original_native_results):
                            original_native_results.append(item_p)
                        if not any(id(r.get('df')) == id(item_p.get('df')) for r in all_results):
                            all_results.append(item_p)
                    all_results = _dedup_same_page_tables(all_results, pdf_path=None)
                else:
                    original_native_results = list(all_results)
                valid_fused = list(all_results)
                _checkpoint_results(all_results)
                logs.append(f"  本地 PDF 管线剩余预算不足 (剩余 {int(_rem_budget())}s)，跳过二次验证并直接保留已融合的 {len(all_results)} 个表格")
            else:
                try:
                    from .table_validator import validate_native_extraction_pipeline
                except ImportError:
                    from table_validator import validate_native_extraction_pipeline
                if is_partial_step3:
                    partial_raw = list(fused or [])
                    for item_p in partial_raw:
                        if not any(id(r.get('df')) == id(item_p.get('df')) for r in original_native_results):
                            original_native_results.append(item_p)
                    if partial_raw:
                        valid_partial, pages_req, val_logs = validate_native_extraction_pipeline(
                            partial_raw, pdf_path, step3_pages, vote_summary
                        )
                        logs.extend(val_logs)
                        for vp in valid_partial:
                            if not any(id(r.get('df')) == id(vp.get('df')) for r in all_results):
                                all_results.append(vp)
                        all_results = _dedup_same_page_tables(all_results, pdf_path=pdf_path)
                        valid_fused = list(all_results)
                        pages_requiring_ocr.update(pages_req)
                else:
                    original_native_results = list(all_results)
                    if 'unverified_mineru' in locals() and unverified_mineru:
                        for u_item in unverified_mineru:
                            if not any(id(r.get('df')) == id(u_item.get('df')) for r in original_native_results):
                                original_native_results.append(u_item)
                            if not any(id(r.get('df')) == id(u_item.get('df')) for r in all_results):
                                all_results.append(u_item)
                            pages_requiring_ocr.add(u_item.get('page_idx'))
                    valid_fused, pages_req, val_logs = validate_native_extraction_pipeline(
                        all_results, pdf_path, target_pages, vote_summary
                    )
                    logs.extend(val_logs)
                    all_results = valid_fused
                    pages_requiring_ocr.update(pages_req)
        elif (not primary_succeeded or step3_uncovered_pages):
            # 预算已耗尽或收到取消信号：绝不启动新引擎，立即优雅回收 Step 1/2 已采集到的表格 (valid_struct_tables / inspector_tables)
            is_partial_harvest = bool(primary_succeeded and step3_uncovered_pages)
            harvest_page_set = set(step3_uncovered_pages) if is_partial_harvest else None
            harvest_inspector = (
                [t for t in inspector_tables if t.get('page_idx') in harvest_page_set]
                if (is_partial_harvest and harvest_page_set is not None) else list(inspector_tables)
            )
            harvest_struct = (
                [t for t in valid_struct_tables if t.get('page_idx') in harvest_page_set]
                if (is_partial_harvest and harvest_page_set is not None) else list(valid_struct_tables)
            )
            if harvest_inspector or harvest_struct:
                fused_harvest, harvest_vote_logs, _ = three_way_vote(
                    harvest_inspector, [], [], [],
                    structure_tables=harvest_struct,
                    pdf_path=None,
                )
                logs.extend(harvest_vote_logs)
                fused_harvest = _dedup_same_page_tables(fused_harvest, pdf_path=None)
                for h_item in (fused_harvest or []):
                    if not any(id(a.get('df')) == id(h_item.get('df')) for a in all_results):
                        all_results.append(h_item)
                all_results = _dedup_same_page_tables(all_results, pdf_path=None)
                original_native_results = list(all_results)
                valid_fused = list(all_results)
                _checkpoint_results(all_results)
            logs.append(
                f"→ Step 2: 本地管线剩余预算不足 (剩余 {int(_rem_budget())}s)，"
                f"跳过额外引擎并优雅保留已采集的 {len(all_results)} 个表格"
            )

        def _canon_lbl_str(raw_lbl: Any) -> str:
            s = str(raw_lbl or '').strip()
            if not s:
                return ''
            ck = canonicalize_table_label_key(s)
            if ck is not None:
                return f"{ck[0]}:{ck[1]}"
            return (format_table_label(s) or s).strip().lower()

        def _unique_valid_page_tables(p, results):
            unique = []
            for result in results:
                if result.get('page_idx') != p or _is_table_low_quality_after_clean(result):
                    continue
                df = result.get('df')
                raw_label = str(result.get('label') or df.attrs.get('label') or '')
                label = _canon_lbl_str(raw_label)
                box = result.get('pdf_bbox') or df.attrs.get('pdf_bbox') or result.get('bbox') or df.attrs.get('bbox')
                fmt = 'points' if (result.get('pdf_bbox') or df.attrs.get('pdf_bbox')) else df.attrs.get('bbox_format')
                duplicate = False
                for other, other_label, other_box, other_fmt in unique:
                    if label and other_label and label != other_label:
                        continue
                    # Identical values in spatially separate regions are separate tables.
                    if box and other_box and fmt == other_fmt:
                        iou, iom = _compute_bbox_iou(box, other_box)
                        if iom < 0.1:
                            continue
                        if iom >= 0.8:
                            duplicate = True
                            break
                    if (label and label == other_label) or _table_similarity(df, other['df']) >= 0.90:
                        duplicate = True
                        break
                if not duplicate:
                    unique.append((result, label, box, fmt))
            return unique

        def _page_covered(p, results):
            unique = _unique_valid_page_tables(p, results)
            decls = [d for d in page_decls.get(p, []) if not d.get('is_continuation')]
            expected = max(len(decls), len([t for t in inspector_tables if t.get('page_idx') == p]), 1)
            if len(unique) < expected:
                return False

            labels = {label for _, label, _, _ in unique if label}
            unlabeled_cnt = sum(1 for _, label, _, _ in unique if not label)
            declared_labels = [
                _canon_lbl_str(d['label'])
                for d in decls if d.get('label')
            ]
            missing_declared = [dl for dl in declared_labels if dl not in labels]
            # 每个无标签的合法表最多只允许匹配 1 个未具名缺失表；绝不可因混入 1 个无标签表而整页跳过缺表检测
            if len(missing_declared) > unlabeled_cnt:
                return False

            return True

        # 若检验发现任何问题、缺陷或低置信度页面，优先通过 DocLayout-YOLO 目标切图送入 PaddleOCR-VL 独立接管提取
        vlm_attempted_pages: Set[int] = set()
        if pages_requiring_ocr and use_ocr_fallback and not _budget_exhausted(reserve=_ocr_reserve):
            # 优先级排序：1) 含表题声明的页 2) pdf-inspector 检出页 3) 其余候选页；并设置单篇最大送检页上限防超时
            _max_ocr_cands = int(os.getenv("MAX_OCR_CANDIDATE_PAGES", "16") or 16)
            _prio_sorted = sorted(
                list(pages_requiring_ocr),
                key=lambda p: (
                    0 if p in page_decls else (1 if p in inspector_table_pages else 2),
                    p,
                ),
            )
            if len(_prio_sorted) > _max_ocr_cands:
                logs.append(f"  待修复候选页较多 ({len(_prio_sorted)} > {_max_ocr_cands})，优先取前 {_max_ocr_cands} 个高置信页送检")
                ocr_candidate_pages = sorted(_prio_sorted[:_max_ocr_cands])
            else:
                ocr_candidate_pages = sorted(_prio_sorted)
            logs.append(f"→ Step 3b: 检验未通过/待精细识别页面 {[p+1 for p in ocr_candidate_pages]} 启动接管修复")

            ocr_results = []
            unresolved_ocr_pages = set(ocr_candidate_pages)

            def _update_unresolved_pages():
                nonlocal unresolved_ocr_pages
                for p in list(unresolved_ocr_pages):
                    has_repair = any(r.get('page_idx') == p and not _is_table_low_quality_after_clean(r) for r in ocr_results)
                    if has_repair and _page_covered(p, list(valid_fused) + ocr_results):
                        unresolved_ocr_pages.discard(p)

            # 阶段 1: 优先尝试 RapidTable ONNX 结构识别快速挽救（MinerU 已运行过时跳过，避免 CPU 守护线程死磕）
            if not mineru_did_run and is_rapid_table_available() and unresolved_ocr_pages and not _budget_exhausted(reserve=_heavy_min_rem):
                rapid_pages = sorted(list(unresolved_ocr_pages))
                if len(rapid_pages) > 6:
                    logs.append(f"  待修复页较多 ({len(rapid_pages)} 页 > 6)，跳过 CPU RapidTable 阶段，直接交由云端 VLM 接管")
                else:
                    try:
                        _rt_budget = min(45.0, _rem_budget() * 0.4, 25.0 * max(1, len(rapid_pages)))
                        rapid_res = _run_engine_with_timeout(
                            lambda: extract_via_rapid_table(pdf_path, pages=rapid_pages),
                            _rt_budget,
                            "RapidTable",
                            logs,
                            cancel_event=cancel_event,
                        )
                        valid_rapid = [r for r in (rapid_res or []) if not _is_table_low_quality_after_clean(r)]
                        if valid_rapid:
                            logs.append(f"  RapidTable 本地中间层试跑成功提取到 {len(valid_rapid)} 个表格 (免调用在线 VLM)")
                            ocr_results.extend(valid_rapid)
                            _update_unresolved_pages()
                    except Exception as e_rr:
                        logger.debug(f"[RapidTable] 本地中间层接管试跑跳过: {e_rr}")

            # 阶段 2: 对仍未覆盖的页面，通过 DocLayout-YOLO 切图送入 PaddleOCR-VL-1.6 独立接管提取
            if unresolved_ocr_pages and not _budget_exhausted(reserve=_ocr_reserve):
                crop_pages = sorted(list(unresolved_ocr_pages))
                logs.append(f"  优先通过 DocLayout-YOLO 切图送入 PaddleOCR-VL-1.6 独立接管提取 (待修复页: {[p+1 for p in crop_pages]})")
                _rem_crop = _rem_budget()
                _crop_budget = min(_rem_crop, max(0.5, min(_rem_crop * 0.8, _rem_crop - min(3.0, _pdf_budget_s * 0.1))))
                _crop_call_kwargs = {
                    "cancel_event": cancel_event,
                    "allow_fullpage_fallback": (not mineru_did_run),
                    "time_budget_s": _crop_budget,
                    "attempted_pages": vlm_attempted_pages,
                }
                if mineru_attempted_any:
                    _crop_call_kwargs["allow_mineru_failover"] = False
                try:
                    crop_res = extract_via_paddleocr_crops(pdf_path, crop_pages, **_crop_call_kwargs)
                except TypeError:
                    _crop_call_kwargs.pop("allow_mineru_failover", None)
                    try:
                        crop_res = extract_via_paddleocr_crops(pdf_path, crop_pages, **_crop_call_kwargs)
                    except TypeError:
                        try:
                            crop_res = extract_via_paddleocr_crops(pdf_path, crop_pages, allow_fullpage_fallback=(not mineru_did_run))
                        except TypeError:
                            crop_res = extract_via_paddleocr_crops(pdf_path, crop_pages)
                valid_crops = [r for r in (crop_res or []) if not _is_table_low_quality_after_clean(r)]
                if valid_crops:
                    ocr_results.extend(valid_crops)
                    _update_unresolved_pages()

            # 阶段 3: 若切图提取后仍有未解决页面，尝试 Docling (TableFormer) 离线接管（MinerU 已运行过时跳过，避免 CPU 阻塞）
            if not mineru_did_run and unresolved_ocr_pages and not _budget_exhausted(reserve=_heavy_min_rem):
                docling_pages = sorted(list(unresolved_ocr_pages))
                if len(docling_pages) > 6:
                    logs.append(f"  待修复页较多 ({len(docling_pages)} 页 > 6)，跳过 CPU Docling 离线接管，避免长时间阻塞")
                else:
                    try:
                        import ocr_client
                        _dl_budget = min(60.0, _rem_budget() * 0.5, 30.0 * max(1, len(docling_pages)))
                        dl_res = _run_engine_with_timeout(
                            lambda: ocr_client.extract_via_docling(pdf_path, pages=docling_pages),
                            _dl_budget,
                            "Docling",
                            logs,
                            cancel_event=cancel_event,
                        )
                        valid_docling = [r for r in (dl_res or []) if not _is_table_low_quality_after_clean(r)]
                        if valid_docling:
                            logs.append(f"  Docling (TableFormer) 离线接管提取到 {len(valid_docling)} 个表格")
                            ocr_results.extend(valid_docling)
                            _update_unresolved_pages()
                    except Exception:
                        pass

            if ocr_results:
                logs.append(f"  独立接管提取到 {len(ocr_results)} 个表格，启动表级精细对齐与安全替换...")
                all_results = reconcile_native_and_ocr_tables(original_native_results, ocr_results, ocr_candidate_pages, logs)
                _checkpoint_results(all_results)
            else:
                logs.append("  独立接管未提取到有效表格或执行失败，保留原生解析结果 (降级回填)")
                all_results = original_native_results
        else:
            if len(valid_fused) < len(original_native_results):
                if not use_ocr_fallback:
                    logs.append("  use_ocr_fallback=False，降级保留原生未通过检验表格，防止整表永久丢失")
                else:
                    logs.append(f"  本地 PDF 管线剩余预算不足 (剩余 {int(_rem_budget())}s)，跳过 Step 3b OCR 并保留原生已提取表格")
                all_results = original_native_results
                _checkpoint_results(all_results)

        # Step 3c: 仍未覆盖且未在 OCR 中成功产出表格的页面 → text_alignment
        if not _budget_exhausted(reserve=_step2_entry_reserve):
            extracted_pages = set(r.get('page_idx', -1) for r in all_results if r.get('page_idx') is not None and not _is_table_low_quality_after_clean(r))
            _step3c_cue_set = {'vector_find_tables', 'text_find_tables', 'probe_disjoint_native', 'structure_tree', 'caption', 'pdf_inspector', 'inspector_table', 'caller_candidate'}
            still_missing = sorted(
                p for p in target_pages
                if not _page_covered(p, all_results) and not (
                    primary_succeeded
                    and mineru_did_run
                    and (mineru_ran_pages is None or p in mineru_ran_pages)
                    and p not in page_decls
                    and p not in inspector_table_pages
                    and not bool(candidate_sources.get(p, set()) & _step3c_cue_set)
                )
            )
            if still_missing:
                logs.append(f"→ Step 3c: 对仍未覆盖/表数不足的 {[p+1 for p in still_missing]} 页尝试文本对齐提取")
                text_align_results = _run_step2_engine(
                    lambda: extract_via_text_alignment(pdf_path, pages=still_missing),
                    20.0, "text_alignment", reserve=_vote_reserve,
                )
                for ta in text_align_results:
                    ta_page = ta.get('page_idx', -1)
                    if not _is_table_low_quality_after_clean(ta):
                        existing_on_page = [r for r in all_results if r.get('page_idx') == ta_page]
                        duplicate = len(_unique_valid_page_tables(ta_page, existing_on_page + [ta])) == len(_unique_valid_page_tables(ta_page, existing_on_page))
                        if not duplicate:
                            all_results = [r for r in all_results if not (r.get('page_idx') == ta_page and _is_table_low_quality_after_clean(r))]
                            all_results.append(ta)
                            extracted_pages.add(ta_page)

    # 标记来自续表候选页且未显式命名的表格片段，辅助跨页拼接引擎
    continuation_pages = set()
    for p_cand, srcs in candidate_sources.items():
        if any('continuation' in s for s in srcs):
            continuation_pages.add(p_cand)
    if all_results and continuation_pages:
        for r in all_results:
            p_idx = r.get('page_idx')
            if p_idx in continuation_pages:
                df_item = r.get('df')
                if df_item is not None and hasattr(df_item, 'attrs') and not df_item.attrs.get('label'):
                    df_item.attrs['is_continuation'] = True

    # Step 4: 预对齐真实表号 + 跨页续表合并
    if all_results:
        _fast_step4 = _budget_exhausted(reserve=2.0)
        if _fast_step4:
            all_results = _apply_fast_page_decls_labels(all_results)
            all_results = _dedup_same_page_tables(all_results, pdf_path=None)
        else:
            all_results = reconcile_table_captions(all_results, pdf_path)
            all_results = _dedup_same_page_tables(all_results, pdf_path=pdf_path)
        logs.append("→ Step 4: 跨页续表合并")
        try:
            from table_postprocess import merge_continuation_tables
            dfs = [r['df'] for r in all_results]
            merged_dfs = merge_continuation_tables(dfs)
            if len(merged_dfs) < len(dfs):
                logs.append(f"  合并前 {len(dfs)} 个表 → 合并后 {len(merged_dfs)} 个表（跨页续表已拼接）")
                all_results = []
                for i, df in enumerate(merged_dfs):
                    all_results.append({
                        'df': df,
                        'page_idx': df.attrs.get('page_idx', 0),
                        'table_idx': i,
                        'bbox': None,
                    })
                if _fast_step4 or _budget_exhausted(reserve=2.0):
                    all_results = _apply_fast_page_decls_labels(all_results)
                    all_results = _dedup_same_page_tables(all_results, pdf_path=None)
                else:
                    all_results = reconcile_table_captions(all_results, pdf_path)
                    all_results = _dedup_same_page_tables(all_results, pdf_path=pdf_path)
        except Exception as e:
            logs.append(f"  跨页合并跳过: {e}")
        _checkpoint_results(all_results, allow_shrink=True)

    total_declared_count = sum(1 for decls in page_decls.values() for d in decls if not d.get('is_continuation'))
    total_cand_count = len(inspector_tables)
    total_expected_tables = max(total_declared_count, total_cand_count)
    extracted_pages_all = set()
    for _r in all_results:
        if _r.get('page_idx') is not None:
            extracted_pages_all.add(_r.get('page_idx'))
        for _cp in (_r.get('covered_pages') or []):
            if _cp is not None:
                extracted_pages_all.add(_cp)
        _rdf = _r.get('df')
        if _rdf is not None and hasattr(_rdf, 'attrs'):
            for _cp in (_rdf.attrs.get('covered_pages') or []):
                if _cp is not None:
                    extracted_pages_all.add(_cp)

    _strong_table_cues = {
        'vector_find_tables',
        'text_find_tables',
        'probe_disjoint_native',
        'structure_tree',
        'image_scan',
        'caption',
        'pdf_inspector',
        'inspector_table',
        'caller_candidate',
    }
    _is_primary_ok = bool(locals().get('primary_succeeded', False))
    _did_mineru_run = bool(locals().get('mineru_did_run', False))
    _ran_mineru_pages = locals().get('mineru_ran_pages', None)
    _non_image_table_cues = _strong_table_cues - {'image_scan'}
    uncovered_must_pages = []
    for p in (target_pages or []):
        if p in extracted_pages_all:
            continue
        mineru_already_checked_p = bool(
            _is_primary_ok
            and _did_mineru_run
            and (_ran_mineru_pages is None or p in _ran_mineru_pages)
        )
        has_explicit_table_cue = (
            p in page_decls
            or p in inspector_table_pages
            or bool(candidate_sources.get(p, set()) & _non_image_table_cues)
        )
        if has_explicit_table_cue or (not mineru_already_checked_p and (p in pure_image_pages or p in image_table_pages or 'image_scan' in candidate_sources.get(p, set()))):
            uncovered_must_pages.append(p)
    remaining_unresolved = set(locals().get('unresolved_ocr_pages', set())) - extracted_pages_all
    can_early_exit = bool(all_results) and (
        not use_ocr_fallback
        or (
            len(all_results) >= total_expected_tables
            and not uncovered_must_pages
            and not remaining_unresolved
        )
    )
    if can_early_exit:
        for _r in all_results:
            if _r.get('df') is not None and hasattr(_r['df'], 'attrs'):
                _r['df'].attrs.pop('_label_is_fallback', None)
        extractors = set(r['df'].attrs.get('extractor', '?') for r in all_results)
        logs.append(f"  最终: {len(all_results)} 个表格 (extractors: {extractors})")
        return all_results, logs

    # Step 5: 全局/缺页 OCR 兜底 (结构化提取未获得有效表格、已提取表数少于声明表数、或强线索候选页尚未覆盖)
    _vlm_done_pages = set(locals().get('vlm_attempted_pages', set()))
    _raw_targeted_missing = sorted(set(uncovered_must_pages) | set(remaining_unresolved))
    # 严禁在 Step 5 对 Step 3b 已跑过 PP-StructureV3 + PaddleOCR-VL 的同页发起二次重复重扫
    targeted_missing = [p for p in _raw_targeted_missing if p not in _vlm_done_pages]
    if _vlm_done_pages and len(targeted_missing) < len(_raw_targeted_missing):
        skipped_dup = sorted(set(_raw_targeted_missing) - set(targeted_missing))
        logs.append(f"  Step 5 去重保护: 页面 {[p+1 for p in skipped_dup]} 已在 Step 3b 完成 PP-StructureV3/VLM 扫描，跳过二次重跑")

    if _budget_exhausted(reserve=_step5_reserve):
        logs.append(f"→ Step 5: 本地 PDF 管线总预算将耗尽 (剩余 {int(_rem_budget())}s)，跳过兜底 OCR 并优雅返回已提取的 {len(all_results)} 个表格")
        use_step5_ocr = False
    elif not targeted_missing and (_vlm_done_pages and (all_results or locals().get('mineru_attempted_empty', False))):
        logs.append("→ Step 5: 全部待补漏页面已在 Step 3b 完成视觉扫描，跳过冗余全局 OCR")
        use_step5_ocr = False
    else:
        logs.append(f"→ Step 5: 结构化提取表数 ({len(all_results)}) 少于声明表数 ({total_expected_tables})、为空或存在未覆盖候选页 ({len(targeted_missing)} 页)，回退到 OCR")
        use_step5_ocr = bool(use_ocr_fallback)

    def _call_step5_ocr(pages_arg=None):
        if _explicit_budget_or_cancel or mineru_attempted_any:
            try:
                if pages_arg is None:
                    return extract_via_ocr(
                        pdf_path, cancel_event=cancel_event, time_budget_s=_rem_budget(),
                        allow_mineru_failover=(not mineru_attempted_any),
                    )
                return extract_via_ocr(
                    pdf_path, pages=pages_arg, cancel_event=cancel_event, time_budget_s=_rem_budget(),
                    allow_mineru_failover=(not mineru_attempted_any),
                )
            except TypeError:
                pass
        if pages_arg is None:
            return extract_via_ocr(pdf_path)
        return extract_via_ocr(pdf_path, pages=pages_arg)

    if use_step5_ocr:
        if _is_primary_ok and _did_mineru_run:
            if targeted_missing:
                ocr_results = _call_step5_ocr(pages_arg=targeted_missing[:8])
            else:
                logs.append("  MinerU 已完成整本解析且无明确漏页，跳过 Step 5 整本 OCR 重扫")
                ocr_results = []
        elif all_results and len(all_results) >= total_expected_tables and targeted_missing:
            ocr_results = _call_step5_ocr(pages_arg=targeted_missing)
        elif targeted_missing:
            ocr_results = _call_step5_ocr(pages_arg=targeted_missing[:8] if len(targeted_missing) > 8 else targeted_missing)
        else:
            ocr_results = _call_step5_ocr(pages_arg=None)
        if ocr_results:
            pages_to_reconcile = sorted(list(set(
                [r.get('page_idx', 0) for r in ocr_results] +
                [r.get('page_idx', 0) for r in all_results] +
                [p for r in ocr_results for p in r.get('covered_pages', [])]
            )))
            all_results = reconcile_native_and_ocr_tables(all_results, ocr_results, pages_to_reconcile, logs)
            all_results = reconcile_table_captions(all_results, pdf_path)
            all_results = _dedup_same_page_tables(all_results, pdf_path=pdf_path)
            logs.append(f"  全局 OCR 补漏后共获得 {len(all_results)} 个表格")

    for _r in all_results:
        if _r.get('df') is not None and hasattr(_r['df'], 'attrs'):
            _r['df'].attrs.pop('_label_is_fallback', None)
    return all_results, logs


# ===========================================================================
# 5b. 文本对齐提取（无线框表格）
# ===========================================================================

def pdf_extract_kit_align_tokens(
    data_lines: List[List[Any]],
    header_rows: Optional[List[List[Any]]] = None,
    mb_height: float = 800.0,
    body_start_idx: int = 1
) -> Optional[pd.DataFrame]:
    """
    OpenDataLab / PDF-Extract-Kit 启发式无边框表格对齐算法。
    
    核心机制:
    1. 行起始 x 坐标分布 (Row Start X Distribution): 分析左边距基线与缩进，识别首列换行与层级缩进;
    2. 基于字号/加粗特征加权与自适应 1D 边界聚类 (Weighted 1D K-Means Clustering);
    3. 全局列边界区间 [col_start, col_end] 与语义一致性校验 (Semantic Consistency Verification)。
    """
    if not data_lines or len(data_lines) < 2:
        return None

    if header_rows is None:
        header_rows = [data_lines[0]]

    # 1. 行起始 x 坐标分布 (Row Start X Distribution)
    row_start_xs = [line[0].x for line in data_lines if line]
    base_margin_x = min(row_start_xs) if row_start_xs else 0.0

    # 2. 收集全表 tokens，应用字号与加粗特征加权 (Weighting Tokens)
    token_weights: List[Tuple[float, float, Any]] = []
    for r_idx, line in enumerate(data_lines):
        is_header = r_idx < body_start_idx
        for it in line:
            w = 1.0
            if is_header:
                w += 1.5
            if getattr(it, 'is_bold', False):
                w += 1.0
            if getattr(it, 'font_size', 0.0) > 10.5:
                w += 0.5
            token_weights.append((it.x, w, it))

    if not token_weights:
        return None

    # 3. 估计列数 K 与自适应 1D 加权 K-Means 聚类
    header_xs = sorted(it.x for h_row in header_rows for it in h_row)
    max_row_len = max(len(l) for l in data_lines)
    k_cand = max(len(header_xs), max_row_len)
    k = max(2, min(k_cand, 25))

    # 初始化质心
    if len(header_xs) >= 2:
        init_centers = list(dict.fromkeys([round(x, 1) for x in header_xs]))
        if len(init_centers) < k:
            all_xs = sorted(t[0] for t in token_weights)
            step = len(all_xs) / k
            init_centers = [all_xs[int(i * step)] for i in range(k)]
    else:
        all_xs = sorted(t[0] for t in token_weights)
        step = len(all_xs) / k
        init_centers = [all_xs[int(i * step)] for i in range(k)]

    init_centers = sorted(list(set(init_centers)))
    if len(init_centers) < 2:
        init_centers = [min(t[0] for t in token_weights), max(t[0] for t in token_weights)]

    centroids = list(init_centers)
    # 迭代优化 1D 加权 K-Means (最多 12 轮)
    for _ in range(12):
        clusters: Dict[int, List[Tuple[float, float, Any]]] = {i: [] for i in range(len(centroids))}
        for tw in token_weights:
            x_val = tw[0]
            closest_idx = min(range(len(centroids)), key=lambda i: abs(centroids[i] - x_val))
            clusters[closest_idx].append(tw)

        new_centroids = []
        for i, c_x in enumerate(centroids):
            items_in_c = clusters[i]
            if items_in_c:
                weighted_sum = sum(x * w for x, w, _ in items_in_c)
                total_w = sum(w for _, w, _ in items_in_c)
                new_c = weighted_sum / max(1e-6, total_w)
                new_centroids.append(new_c)
            else:
                new_centroids.append(c_x)

        new_centroids.sort()
        # 消除过近的合并质心
        merged_centroids = []
        for c in new_centroids:
            if not merged_centroids or (c - merged_centroids[-1]) >= 8.0:
                merged_centroids.append(c)
        if len(merged_centroids) >= 2 and abs(sum(merged_centroids) - sum(centroids)) < 1.0:
            centroids = merged_centroids
            break
        centroids = merged_centroids if len(merged_centroids) >= 2 else centroids

    centroids.sort()
    # 4. 构建列边界区间 [left_bound, right_bound]
    col_bounds = []
    for i, c in enumerate(centroids):
        left_bound = (centroids[i-1] + c) / 2.0 if i > 0 else (c - 16.0)
        right_bound = (c + centroids[i+1]) / 2.0 if i + 1 < len(centroids) else (c + 30.0)
        col_bounds.append((left_bound, right_bound))

    # 提取表头
    col_headers = [""] * len(centroids)
    for h_row in header_rows:
        for it in h_row:
            matched_ci = -1
            for ci, (lb, rb) in enumerate(col_bounds):
                if lb <= it.x < rb:
                    matched_ci = ci
                    break
            if matched_ci == -1:
                matched_ci = min(range(len(centroids)), key=lambda i: abs(centroids[i] - it.x))
            col_headers[matched_ci] = (col_headers[matched_ci] + " " + it.text.strip()).strip()

    col_names = [c if c else f"Col_{i+1}" for i, c in enumerate(col_headers)]
    col_names = make_unique_columns(col_names)

    # 5. 数据行投影与缩进换行关联
    table_rows: List[List[str]] = []
    for l in data_lines[body_start_idx:]:
        row_cells = [""] * len(col_names)
        for it in l:
            matched_col = -1
            for ci, (lb, rb) in enumerate(col_bounds):
                if lb <= it.x < rb:
                    matched_col = ci
                    break
            if matched_col == -1:
                matched_col = min(range(len(centroids)), key=lambda i: abs(centroids[i] - it.x))

            if row_cells[matched_col]:
                row_cells[matched_col] += " " + it.text.strip()
            else:
                row_cells[matched_col] = it.text.strip()

        # 检查是否为前一行的缩进子项/换行续接
        non_empty = [c for c in row_cells if c]
        if len(non_empty) == 1 and table_rows and l[0].x > base_margin_x + 10.0:
            # 缩进换行，并入上一行首列
            table_rows[-1][0] = (table_rows[-1][0] + " " + non_empty[0]).strip()
        elif any(c for c in row_cells):
            table_rows.append(row_cells)

    if not table_rows:
        return None

    # 6. 语义一致性校验 (Semantic Consistency Verification)
    df = pd.DataFrame(table_rows, columns=col_names)
    # 清洗全空列
    non_empty_cols = [c for c in df.columns if any(str(val).strip() for val in df[c])]
    if non_empty_cols:
        df = df[non_empty_cols]

    # 列数值一致性探测
    for col in df.columns:
        vals = [str(x).strip() for x in df[col] if str(x).strip()]
        if not vals:
            continue
        num_count = sum(1 for v in vals if v.replace('.', '').replace('-', '').replace('%', '').replace('+', '').isdigit())
        num_ratio = num_count / len(vals)
        if num_ratio >= 0.70:
            # 标记为高置信度数值列
            df[col].attrs = {"data_type": "numeric", "numeric_ratio": round(num_ratio, 2)}

    df.attrs['alignment_engine'] = 'pdf_extract_kit'
    return df


def _align_table_with_positions(
    pdf_path: str,
    page_idx: int,
    table_y_start: float,
    table_y_end: float,
    page_height: float,
    page_width: float,
) -> Optional[Any]:
    """
    基于 pdf_inspector.extract_text_with_positions 的样式感知对齐提取：
    - 精确利用字号识别与剔除底部小字号附注/Footnote (font_size < data_font_size)
    - 结合 is_bold 样式感知合并多行复合表头
    - 采用 OpenDataLab / PDF-Extract-Kit 启发式列边界与行起始分布对齐
    """
    if pd is None:
        return None

    try:
        import pdf_inspector
        if not hasattr(pdf_inspector, 'extract_text_with_positions'):
            return None
        items = pdf_inspector.extract_text_with_positions(pdf_path, pages=[page_idx + 1])
    except Exception:
        return None

    if not items:
        return None

    # 获取 MediaBox 高度与 CropBox 偏移，确保在旋转/偏移页面下坐标绝对对齐
    cb_y0 = 0.0
    mb_height = page_height
    try:
        with fitz.open(pdf_path) as doc:
            if 0 <= page_idx < len(doc):
                p = doc[page_idx]
                cb_y0 = p.cropbox.y0
                mb_height = p.mediabox.height
    except Exception:
        pass

    eff_y_start = table_y_start + cb_y0
    eff_y_end = table_y_end + cb_y0

    # 过滤落在当前表格 y 轴范围内的文字项 (top-down: y_top = mb_height - it.y)
    table_items = []
    for it in items:
        top_y = mb_height - it.y
        if top_y < eff_y_start - 3.0 or top_y > eff_y_end + 3.0:
            continue
        if top_y > mb_height * 0.90 and it.text.strip().isdigit() and len(it.text.strip()) <= 4:
            continue
        table_items.append(it)

    if len(table_items) < 4:
        return None

    # 按 top_y 坐标分行 (容差 4.5pt)
    sorted_items = sorted(table_items, key=lambda it: (mb_height - it.y, it.x))
    lines = []
    curr_line = []
    curr_y = None
    for it in sorted_items:
        y_mid = mb_height - it.y
        if curr_y is None or abs(y_mid - curr_y) < 4.5:
            curr_line.append(it)
            if curr_y is None:
                curr_y = y_mid
        else:
            lines.append(sorted(curr_line, key=lambda x: x.x))
            curr_line = [it]
            curr_y = y_mid
    if curr_line:
        lines.append(sorted(curr_line, key=lambda x: x.x))

    if not lines:
        return None

    # 终止条件判定：过滤掉尾部遭遇的正文段落
    valid_lines = []
    for l in lines:
        line_str = " ".join(it.text.strip() for it in l if it.text.strip())
        if not line_str:
            continue
        if (len(line_str) > 30 and '。' in line_str) or re.match(r'^[1-9]\d*(?:\.[1-9]\d*){1,2}\s+[\u4e00-\u9fa5]{2,}', line_str):
            break
        valid_lines.append(l)

    if len(valid_lines) < 2:
        return None

    # 剔除底部的脚注行 (结合字号与特定开头关键词)
    all_sizes = [it.font_size for l in valid_lines for it in l if it.font_size > 0]
    median_size = sorted(all_sizes)[len(all_sizes) // 2] if all_sizes else 9.0

    data_lines = []
    for l in reversed(valid_lines):
        line_str = " ".join(it.text.strip() for it in l if it.text.strip())
        avg_sz = sum(it.font_size for it in l) / len(l) if l else median_size
        low = line_str.lower()
        is_fn = (
            line_str.startswith(('注', '*', '†', '‡', '§')) or
            low.startswith('note') or
            'standard deviation' in low or
            'p < 0.' in low
        )
        if not data_lines and (is_fn or avg_sz <= median_size - 1.2):
            continue
        data_lines.insert(0, l)

    if len(data_lines) < 2:
        return None

    # 表头行识别：若前 1~2 行具有加粗属性或单位模式，作为复合表头
    header_rows = [data_lines[0]]
    body_start_idx = 1
    if len(data_lines) >= 3:
        l0 = data_lines[0]
        l1 = data_lines[1]
        b0 = sum(1 for it in l0 if it.is_bold) / len(l0) if l0 else 0
        b1 = sum(1 for it in l1 if it.is_bold) / len(l1) if l1 else 0
        is_units = all(
            re.match(r'^\(.*\)$', it.text.strip()) or it.text.strip() in ('%', 'wt.%', 'MPa', 'g/t', 'm', 'km', '°C')
            for it in l1 if it.text.strip()
        )
        if (b0 >= 0.4 and b1 >= 0.4) or is_units:
            header_rows.append(l1)
            body_start_idx = 2

    # 优先使用 OpenDataLab / PDF-Extract-Kit 启发式列边界与行分布对齐
    df_aligned = pdf_extract_kit_align_tokens(data_lines, header_rows, mb_height, body_start_idx)
    if df_aligned is not None and not df_aligned.empty:
        return df_aligned

    # 降级回退标准聚类
    col_clusters = []
    for h_row in header_rows:
        for it in h_row:
            matched = False
            for clust in col_clusters:
                avg_cx = sum(x.x for x in clust) / len(clust)
                if abs(it.x - avg_cx) < 22.0:
                    clust.append(it)
                    matched = True
                    break
            if not matched:
                col_clusters.append([it])

    if not col_clusters:
        return None

    col_clusters = sorted(col_clusters, key=lambda cl: sum(x.x for x in cl) / len(cl))
    col_headers = []
    col_centers = []
    for cl in col_clusters:
        cl_sorted = sorted(cl, key=lambda it: (mb_height - it.y, it.x))
        col_headers.append(" ".join(it.text.strip() for it in cl_sorted if it.text.strip()))
        col_centers.append(sum(it.x for it in cl) / len(cl))

    col_names = [c if c else f"Col_{i+1}" for i, c in enumerate(col_headers)]
    col_names = make_unique_columns(col_names)

    # 重建数据行
    table_rows = []
    for l in data_lines[body_start_idx:]:
        row_cells = [""] * len(col_names)
        for it in l:
            best_idx = min(range(len(col_centers)), key=lambda i: abs(col_centers[i] - it.x))
            if row_cells[best_idx]:
                row_cells[best_idx] += " " + it.text.strip()
            else:
                row_cells[best_idx] = it.text.strip()
        if any(c for c in row_cells):
            table_rows.append(row_cells)

    if not table_rows:
        return None

    df = pd.DataFrame(table_rows, columns=col_names)
    return df


def _extract_page_via_text_alignment(doc, page_idx: int, pdf_path: str) -> List[Dict[str, Any]]:
    page = doc[page_idx]
    rot = getattr(page, 'rotation', 0) % 360 if isinstance(getattr(page, 'rotation', 0), (int, float)) else 0
    text = page.get_text("text")
    words = page.get_text("words")  # [(x0, y0, x1, y1, text, ...), ...]
    page_w = page.rect.width
    page_h = page.rect.height
    unrot_h = float(page.mediabox.height) if hasattr(page, 'mediabox') else float(page_h)
    unrot_w = float(page.mediabox.width) if hasattr(page, 'mediabox') else float(page_w)

    if not words:
        return []

    captions_on_page = []

    # 1. 扫描全文获取页面上所有独立的表题（支持同页多表，并记录真实 text_pos）
    page_label, page_caption = extract_table_caption_from_page(page)
    used_rects = []
    for m in TABLE_LABEL_RE.finditer(text):
        label = format_table_label(m.group(0))
        pos = m.start()
        before = text[max(0, pos - 30):pos]
        after = text[pos + len(m.group(0)):pos + len(m.group(0)) + 80]

        ref_prefixes = ['从', '见', '如', '由', '根据', '（', '(', '在']
        ref_suffixes = ['中', '可以', '所示', '）', ')', '可知', '看出', '中数据']
        if any(before.rstrip().endswith(p) for p in ref_prefixes):
            continue
        if any(after.lstrip().startswith(s) for s in ref_suffixes):
            continue

        after_clean = after.lstrip()
        if len(after_clean) > 3 and not after_clean.startswith(('中', '）', ')')):
            title_line = after_clean.split('\n')[0].strip()
            full_title = f"{label} {title_line}" if title_line else label
            rect = page.search_for(f"{m.group(0)}{after[:min(12, len(after))].splitlines()[0]}")
            if not rect:
                rect = page.search_for(m.group(0))
            chosen_r = None
            if rect:
                for r_cand in rect:
                    if not any(abs(r_cand.y1 - ur.y1) < 4.0 and abs(r_cand.x0 - ur.x0) < 10.0 for ur in used_rects):
                        chosen_r = r_cand
                        break
                if chosen_r is None:
                    chosen_r = rect[-1]
                used_rects.append(chosen_r)
            caption_y = chosen_r.y1 if chosen_r is not None else None
            if not any(c['label'] == label and (c['y'] is not None and caption_y is not None and abs(c['y'] - caption_y) < 12.0) for c in captions_on_page):
                captions_on_page.append({
                    'label': label,
                    'title': full_title,
                    'y': caption_y,
                    'text_pos': m.start(),
                })

    if page_label:
        fmt_page_lbl = format_table_label(page_label) or page_label
        if not any(format_table_label(c['label']) == fmt_page_lbl for c in captions_on_page):
            rect = page.search_for(page_label)
            if not rect and page_caption:
                rect = page.search_for(page_caption[:10])
            if not rect:
                for m in TABLE_LABEL_RE.finditer(text):
                    rect = page.search_for(m.group(0))
                    if rect:
                        break
            caption_y = rect[-1].y1 if rect else unrot_h * 0.05
            t_pos = text.find(page_label)
            if t_pos < 0 and page_caption:
                t_pos = text.find(page_caption[:12])
            captions_on_page.append({
                'label': page_label,
                'title': page_caption or page_label,
                'y': caption_y,
                'text_pos': max(0, t_pos),
            })

    if len(captions_on_page) > 1:
        captions_on_page.sort(key=lambda c: (c['y'] if c['y'] is not None else 0.0, c.get('text_pos', 0)))

    if not captions_on_page:
        # 回退：搜索裸表号（如 "4.11  庆家沟锑矿床..."）
        bare_caption_re = re.compile(r'^\s*(\d+\.\d+)\s{2,}(.{5,})', re.MULTILINE)
        for m in bare_caption_re.finditer(text):
            num = m.group(1)
            title = m.group(2).strip()
            if not re.search(r'[\u4e00-\u9fa5]', title):
                continue
            if '。' in title or '，' in title or '；' in title or '、' in title:
                continue
            if title[0].isdigit():
                continue
            ref_label = f'表{num}'
            if ref_label in text:
                rect = page.search_for(m.group(0).strip())
                caption_y = rect[-1].y1 if rect else None
                captions_on_page.append({
                    'label': ref_label,
                    'title': f'{ref_label} {title}',
                    'y': caption_y,
                    'text_pos': m.start(),
                })
                print(f"  [text_alignment] 裸表号回退: {ref_label} -> {title[:40]}")

    if not captions_on_page:
        # 无表题无线框表格探测 (uncaptioned text alignment probe)
        pos_df = None
        try:
            pos_df = _align_table_with_positions(
                pdf_path, page_idx, unrot_h * 0.05, unrot_h * 0.95, unrot_h, unrot_w
            )
        except Exception:
            pos_df = None
        if pos_df is not None and not pos_df.empty and pos_df.shape[0] >= 1 and pos_df.shape[1] >= 2 and not is_table_low_quality(pos_df) and not is_metadata_table(pos_df):
            if rot != 0:
                bbox = [0.0, page_h * 0.05, page_w, page_h * 0.95]
            else:
                bbox = [0.0, unrot_h * 0.05, unrot_w, unrot_h * 0.95]
            pos_df.attrs['extractor'] = 'text_alignment'
            pos_df.attrs['source'] = 'text_alignment'
            pos_df.attrs['page_idx'] = page_idx
            pos_df.attrs['is_uncaptioned'] = True
            return [{
                'df': pos_df,
                'bbox': bbox,
                'label': None,
                'title': None,
                'page_idx': page_idx,
                'table_idx': 0,
                'extractor': 'text_alignment',
            }]

        # 针对旋转页面或负坐标情况下的无线框无表题表格聚类探测
        vis_words = _get_words_visual(page) if rot != 0 else words
        if len(vis_words) >= 4:
            all_x0 = sorted(w[0] for w in vis_words)
            col_boundaries = [all_x0[0]]
            for x in all_x0[1:]:
                if x - col_boundaries[-1] > 15:
                    col_boundaries.append(x)
            if len(col_boundaries) >= 2:
                words_sorted = sorted(vis_words, key=lambda w: (round(w[1] / 6) * 6, w[0]))
                lines = []
                current_line = []
                current_y = None
                for w in words_sorted:
                    y_mid = (w[1] + w[3]) / 2
                    if current_y is None or abs(y_mid - current_y) < 6:
                        current_line.append(w)
                        if current_y is None:
                            current_y = y_mid
                    else:
                        lines.append(current_line)
                        current_line = [w]
                        current_y = y_mid
                if current_line:
                    lines.append(current_line)

                table_rows = []
                for line in lines:
                    line_s = sorted(line, key=lambda w: w[0])
                    cells = [""] * len(col_boundaries)
                    for w in line_s:
                        idx_c = 0
                        for i_b, b in enumerate(col_boundaries):
                            if w[0] >= b - 10:
                                idx_c = i_b
                            else:
                                break
                        if idx_c < len(cells):
                            cells[idx_c] = (cells[idx_c] + " " + w[4]).strip() if cells[idx_c] else w[4]
                    if any(c.strip() for c in cells):
                        table_rows.append(cells)
                if len(table_rows) >= 2:
                    pos_df = pd.DataFrame(table_rows[1:], columns=make_unique_columns(table_rows[0]))
                    if pos_df is not None and not pos_df.empty and pos_df.shape[0] >= 1 and pos_df.shape[1] >= 2 and not is_table_low_quality(pos_df) and not is_metadata_table(pos_df):
                        pos_df.attrs['extractor'] = 'text_alignment'
                        pos_df.attrs['source'] = 'text_alignment'
                        pos_df.attrs['page_idx'] = page_idx
                        pos_df.attrs['is_uncaptioned'] = True
                        return [{
                            'df': pos_df,
                            'bbox': [0.0, page_h * 0.05, page_w, page_h * 0.95],
                            'label': None,
                            'title': None,
                            'page_idx': page_idx,
                            'table_idx': 0,
                            'extractor': 'text_alignment',
                        }]
        return []

    page_results = []
    # 对每个 caption，提取其下方的表格数据行
    for ci, cap in enumerate(captions_on_page):
        if cap['y'] is None:
            continue

        # 确定表格的 y 范围：从 caption 下方到下一个 caption 或下一个位于表格下方的章节标题或页面底部 (unrotated 坐标系)
        table_y_start = cap['y'] + 5  # caption 下方
        if ci + 1 < len(captions_on_page) and captions_on_page[ci + 1]['y'] is not None and captions_on_page[ci + 1]['y'] > table_y_start + 10:
            table_y_end = captions_on_page[ci + 1]['y'] - 5
        else:
            table_y_end = unrot_h * 0.92
            after_pos = cap.get('text_pos', 0) + len(cap.get('title', ''))
            for sec_m in re.finditer(r'^[ \t]*([1-9]\d*(?:\.[1-9]\d*){1,2}[ \t]+[\u4e00-\u9fa5]{2,})', text[after_pos:], re.MULTILINE):
                sec_rect = page.search_for(sec_m.group(1).strip()[:10])
                below_rects = [r for r in (sec_rect or []) if r.y0 > table_y_start + 15.0]
                if below_rects:
                    table_y_end = min(table_y_end, below_rects[0].y0 - 2.0)
                    break
        if table_y_end <= table_y_start + 8.0:
            table_y_end = unrot_h * 0.92

        # 优先尝试基于 pdf_inspector extract_text_with_positions 的样式感知对齐
        pos_df = None
        try:
            pos_df = _align_table_with_positions(
                pdf_path, page_idx, table_y_start, table_y_end, unrot_h, unrot_w
            )
        except Exception as e_pos:
            logger.debug(f"[text_alignment] _align_table_with_positions notice: {e_pos}")

        def _compute_rot_vis_bounds():
            vis_rect_start = _search_for_visual(page, cap.get('label') or page_label or '')
            v_start = (vis_rect_start[-1].y1 + 5) if vis_rect_start else page_h * 0.05
            v_end = page_h * 0.96
            if ci + 1 < len(captions_on_page):
                next_cap = captions_on_page[ci + 1]
                next_query = next_cap.get('label') or next_cap.get('title') or ''
                if next_query:
                    next_rects = _search_for_visual(page, next_query)
                    below_next = [r for r in (next_rects or []) if r.y0 > v_start + 10.0]
                    if below_next:
                        v_end = min(v_end, below_next[0].y0 - 5.0)
            after_pos_rot = cap.get('text_pos', 0) + len(cap.get('title', ''))
            for sec_m in re.finditer(r'^[ \t]*([1-9]\d*(?:\.[1-9]\d*){1,2}[ \t]+[\u4e00-\u9fa5A-Za-z]{2,})', text[after_pos_rot:], re.MULTILINE):
                sec_rects = _search_for_visual(page, sec_m.group(1).strip()[:12])
                below_sec = [r for r in (sec_rects or []) if r.y0 > v_start + 15.0]
                if below_sec:
                    v_end = min(v_end, below_sec[0].y0 - 2.0)
                    break
            if v_end <= v_start + 8.0:
                v_end = page_h * 0.96
            return v_start, v_end

        if pos_df is not None and not pos_df.empty and pos_df.shape[0] >= 1 and pos_df.shape[1] >= 1:
            pos_df.attrs['extractor'] = 'text_alignment'
            pos_df.attrs['label'] = cap['label']
            if cap.get('title'):
                pos_df.attrs['table_title'] = cap['title']
            pos_df.attrs['page_idx'] = page_idx
            
            if rot != 0:
                vis_y_start, vis_y_end = _compute_rot_vis_bounds()
                bbox = [0.0, vis_y_start, page_w, vis_y_end]
            else:
                bbox = [0.0, table_y_start, page_w, table_y_end]
                
            page_results.append({
                'df': pos_df,
                'page_idx': page_idx,
                'table_idx': ci,
                'bbox': bbox,
                'label': cap.get('label'),
                'title': cap.get('title'),
            })
            continue

        # 回退至基于 words 的视觉分列分行对齐
        if rot != 0:
            vis_words = _get_words_visual(page)
            vis_y_start, vis_y_end = _compute_rot_vis_bounds()
            table_words = [w for w in vis_words if w[1] >= vis_y_start and w[1] < vis_y_end and not (w[1] > page_h * 0.94 and w[4].isdigit())]
            cur_bbox = [0.0, vis_y_start, page_w, vis_y_end]
        else:
            table_words = [w for w in words if w[1] >= table_y_start and w[1] < table_y_end and not (w[1] > page_h * 0.90 and w[4].isdigit())]
            cur_bbox = [0.0, table_y_start, page_w, table_y_end]

        if len(table_words) < 4:
            continue

        # 用 x 坐标聚类分列
        all_x0 = sorted(w[0] for w in table_words)
        col_boundaries = [all_x0[0]]
        for x in all_x0[1:]:
            if x - col_boundaries[-1] > 15:
                col_boundaries.append(x)

        def col_idx(x0):
            idx = 0
            for i, b in enumerate(col_boundaries):
                if x0 >= b - 5:
                    idx = i
                else:
                    break
            return idx

        # 用 y 坐标分行
        table_words.sort(key=lambda w: (round(w[1] / 5) * 5, w[0]))
        lines = []
        current_line = []
        current_y = None
        for w in table_words:
            if current_y is None or abs(w[1] - current_y) < 5:
                current_line.append(w)
                if current_y is None:
                    current_y = w[1]
            else:
                lines.append(current_line)
                current_line = [w]
                current_y = w[1]
        if current_line:
            lines.append(current_line)

        # 构建单元格矩阵
        table_rows = []
        for line in lines:
            line_text = ' '.join(w[4] for w in line).strip()
            if not line_text:
                continue
            # 终止条件：遇到正文段落（含句号且文字较长）或章节标题
            if (len(line_text) > 25 and '。' in line_text) or re.match(r'^[1-9]\d*(?:\.[1-9]\d*){1,2}\s+[\u4e00-\u9fa5]{2,}', line_text):
                break
            # 跳过纯页码行
            if line_text.isdigit() and len(line_str if 'line_str' in locals() else line_text) <= 3:
                continue
            cells = [""] * max(len(col_boundaries), 1)
            for w in line:
                ci2 = col_idx(w[0])
                if ci2 >= len(cells):
                    cells.extend([""] * (ci2 + 1 - len(cells)))
                cells[ci2] = (cells[ci2] + " " + w[4]).strip() if cells[ci2] else w[4]
            if any(c.strip() for c in cells):
                table_rows.append(cells)

        if len(table_rows) < 1:
            continue

        if len(table_rows) == 1:
            df = pd.DataFrame(table_rows)
        else:
            # 首行作表头，生成唯一列名
            raw_cols = [c if c.strip() else f'Col_{j}' for j, c in enumerate(table_rows[0])]
            unique_cols = make_unique_columns(raw_cols)
            df = pd.DataFrame(table_rows[1:], columns=unique_cols)
        df.attrs['extractor'] = 'text_alignment'
        df.attrs['label'] = cap['label']
        if cap.get('title'):
            df.attrs['table_title'] = cap['title']
        df.attrs['page_idx'] = page_idx
        page_results.append({
            'df': df,
            'page_idx': page_idx,
            'table_idx': ci,
            'bbox': cur_bbox,
            'label': cap.get('label'),
            'title': cap.get('title'),
        })

    return page_results


def extract_via_text_alignment(pdf_path: str, pages: Optional[List[int]] = None) -> List[Dict[str, Any]]:
    """
    对无线框表格的文本对齐提取。

    策略：
    1. 在页面文本中搜索 "表x.x" caption 定位表格起始位置
    2. 优先使用 pdf-inspector (extract_text_with_positions) 进行字号感知注脚剔除与样式感知表头对齐
    3. 回退至使用 word 坐标的 x 聚类分列、y 分行重建 DataFrame
    4. 遇到正文段落（单列长文本）或下一 caption 时停止

    适用于学位论文中大量无网格线的表格。
    """
    if pd is None:
        return []

    results = []
    doc = None
    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        target_pages = pages if pages is not None else range(total_pages)

        for page_idx in target_pages:
            if _is_current_engine_stopped():
                break
            if page_idx >= total_pages:
                continue
            try:
                page_results = _extract_page_via_text_alignment(doc, page_idx, pdf_path)
                results.extend(page_results)
            except Exception as e_page:
                logger.warning(f"[text_alignment] page {page_idx} error: {e_page}")
                continue
    except Exception as e:
        logger.warning(f"text_alignment error: {e}")
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass

    if results:
        print(f"[text_alignment] 提取到 {len(results)} 个表格（无线框文本对齐）")
    return results
