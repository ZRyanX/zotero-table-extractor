#!/usr/bin/env python3
"""
pdf_tables.py — PDF 页面旋转坐标处理与 DocLayout-YOLO 本地 AI 表格提取集成。

功能：
1. 页面级旋转检测与烘焙 (get_page_effective_rotation)。
2. 结合启发式预过滤 (pdf_page_filter) 与 DocLayout-YOLO 目标检测 (doclayout_yolo_detector)，
   直接从本地 PDF 页面中精确定位表格、标题与脚注切图。
3. 提供原生离线 DataFrame 重建与 Excel 导出回退支持 (export_crops_to_excel)。
"""

import io
import os
import re
import sys
import time
import logging
import tempfile
from typing import List, Dict, Any, Optional, Tuple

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
    import pandas as pd
except ImportError:
    pd = None

# 引入本包内的预过滤与视觉检测逻辑
try:
    from .common import load_config, make_unique_columns
    from .ocr_client import extract_pp_structure_table_crops
    from .pdf_page_filter import page_may_contain_tables
    from .doclayout_yolo_detector import DocLayoutYoloDetector
    from .excel_export import save_tables_to_excel
    from .table_postprocess import smart_flatten_headers, parse_structured_vlm_content
except ImportError:
    try:
        from common import load_config, make_unique_columns
        from ocr_client import extract_pp_structure_table_crops
        from pdf_page_filter import page_may_contain_tables
        from doclayout_yolo_detector import DocLayoutYoloDetector
        from excel_export import save_tables_to_excel
        from table_postprocess import smart_flatten_headers, parse_structured_vlm_content
    except ImportError:
        load_config = lambda: {}
        make_unique_columns = lambda cols: [str(c) for c in cols]
        extract_pp_structure_table_crops = None
        page_may_contain_tables = None
        DocLayoutYoloDetector = None
        save_tables_to_excel = None
        smart_flatten_headers = None
        parse_structured_vlm_content = None


def get_page_effective_rotation(page):
    """
    Returns the required counter-rotation angle (0, 90, 180, 270) to make text read horizontally.
    Checks page.rotation metadata.
    """
    try:
        if hasattr(page, 'rotation') and page.rotation != 0:
            return (-page.rotation) % 360
    except Exception:
        pass
    return 0


def bake_pdf_rotations(pdf_path: str, dpi: int = 150) -> Tuple[str, bool, Optional[str]]:
    """
    对包含旋转声明的扫描版 PDF 进行全页栅格化烘焙 (Baking page rotations)。
    将每个页面的可视视口按正向角度渲染为图像并重新创建为 0 旋转的标准正向页面。
    直接采用视口点尺寸 (src_page.rect.width, src_page.rect.height)，严禁 swap 宽高。

    返回:
      (effective_pdf_path, was_baked, temp_pdf_path)
      - 若无旋转页面或烘焙失败，返回 (pdf_path, False, None)；
      - 若完成烘焙，返回 (temp_baked_pdf, True, temp_baked_pdf)。
    """
    if not os.path.exists(pdf_path) or fitz is None:
        return pdf_path, False, None
    try:
        doc = fitz.open(pdf_path)
        page_rotations = [get_page_effective_rotation(p) for p in doc]
        has_rotation = any(r != 0 for r in page_rotations)
        if not has_rotation:
            doc.close()
            return pdf_path, False, None

        fd, temp_baked_pdf = tempfile.mkstemp(prefix="baked_rotated_pdf_", suffix=".pdf")
        os.close(fd)

        dst = fitz.open()
        for src_page in doc:
            new_w = src_page.rect.width
            new_h = src_page.rect.height
            pix = src_page.get_pixmap(dpi=dpi)
            new_page = dst.new_page(width=new_w, height=new_h)
            new_page.insert_image(new_page.rect, pixmap=pix)

        dst.save(temp_baked_pdf)
        dst.close()
        doc.close()
        return temp_baked_pdf, True, temp_baked_pdf
    except Exception as e:
        logger.warning(f"Bake rotations failed: {e}")
        return pdf_path, False, None


def probe_disjoint_native_tables(page) -> int:
    """
    轻量探测单页中存在的原生独立表格结构数 (基于 PyMuPDF find_tables、矢量线框聚类及文本块分布)。
    全面适配 page.rotation (0, 90, 180, 270) 与三线表/网格线群。
    用于在页面缺失 Caption 声明时，校验 YOLO 是否漏检了同页并存的无标题多表。
    """
    candidate_bboxes = []

    rot = getattr(page, 'rotation', 0)
    rot = rot if isinstance(rot, int) else 0
    rot = rot % 360
    rot_mat = getattr(page, 'rotation_matrix', None) if rot != 0 else None

    # 1. PyMuPDF find_tables 探测 (有线框表格，返回坐标已为视觉方向坐标)
    try:
        tabs = page.find_tables()
        if tabs and hasattr(tabs, 'tables') and isinstance(tabs.tables, (list, tuple)):
            for tb in tabs.tables:
                r_cnt = getattr(tb, "row_count", 0)
                c_cnt = getattr(tb, "col_count", 0)
                if r_cnt >= 2 and c_cnt >= 2:
                    bbox = getattr(tb, "bbox", None)
                    if bbox and len(bbox) == 4:
                        w = bbox[2] - bbox[0]
                        h = bbox[3] - bbox[1]
                        if w > 40 and h > 20:
                            candidate_bboxes.append(list(bbox))
    except Exception:
        pass

    # 2. 矢量线框群探测 (精准支持学术三线表与网格线群，支持页面旋转归一化)
    try:
        drawings = page.get_drawings()
        if isinstance(drawings, (list, tuple)) and drawings:
            h_lines = []
            for d in drawings:
                for item in d.get("items", []):
                    if item[0] == "l":  # line: ("l", p1, p2)
                        p1, p2 = item[1], item[2]
                        p1_x = getattr(p1, 'x', 0) if hasattr(p1, 'x') else (p1[0] if isinstance(p1, (list, tuple)) else 0)
                        p1_y = getattr(p1, 'y', 0) if hasattr(p1, 'y') else (p1[1] if isinstance(p1, (list, tuple)) else 0)
                        p2_x = getattr(p2, 'x', 0) if hasattr(p2, 'x') else (p2[0] if isinstance(p2, (list, tuple)) else 0)
                        p2_y = getattr(p2, 'y', 0) if hasattr(p2, 'y') else (p2[1] if isinstance(p2, (list, tuple)) else 0)
                        if rot_mat is not None:
                            try:
                                pt1 = fitz.Point(p1_x, p1_y) * rot_mat
                                pt2 = fitz.Point(p2_x, p2_y) * rot_mat
                                p1_x, p1_y = pt1.x, pt1.y
                                p2_x, p2_y = pt2.x, pt2.y
                            except Exception:
                                pass
                        y_diff = abs(p1_y - p2_y)
                        x_diff = abs(p1_x - p2_x)
                        if y_diff <= 2.0 and x_diff >= 50.0:
                            h_lines.append((
                                min(p1_x, p2_x), min(p1_y, p2_y),
                                max(p1_x, p2_x), max(p1_y, p2_y)
                            ))
                    elif item[0] == "re":  # rect: ("re", Rect)
                        r = item[1]
                        if rot_mat:
                            try:
                                r = fitz.Rect(r) * rot_mat
                            except Exception:
                                pass
                        r_h = getattr(r, 'height', 0)
                        r_w = getattr(r, 'width', 0)
                        if r_h <= 3.5 and r_w >= 50.0:
                            h_lines.append((r.x0, r.y0, r.x1, r.y1))

                # 兼容未包含 items 的直接矩形绘制
                if not d.get("items"):
                    dr = d.get("rect")
                    if dr:
                        if rot_mat:
                            try:
                                dr = fitz.Rect(dr) * rot_mat
                            except Exception:
                                pass
                        dr_h = getattr(dr, 'height', 0)
                        dr_w = getattr(dr, 'width', 0)
                        if dr_h <= 3.5 and dr_w >= 50.0:
                            h_lines.append((dr.x0, dr.y0, dr.x1, dr.y1))

            if len(h_lines) >= 2:
                # 按水平跨度聚类，支持同页并列多栏表格
                span_groups = []
                for l in sorted(h_lines, key=lambda b: (b[1] + b[3]) / 2.0):
                    matched = False
                    l_w = max(1.0, l[2] - l[0])
                    for grp in span_groups:
                        g_l = grp[0]
                        g_w = max(1.0, g_l[2] - g_l[0])
                        x_inter = max(0.0, min(l[2], g_l[2]) - max(l[0], g_l[0]))
                        min_w = min(l_w, g_w)
                        if min_w > 0 and (x_inter / min_w >= 0.65 or (abs(l[0] - g_l[0]) <= 30 and abs(l[2] - g_l[2]) <= 30)):
                            grp.append(l)
                            matched = True
                            break
                    if not matched:
                        span_groups.append([l])

                raw_h = getattr(getattr(page, 'rect', None), 'height', 842.0)
                page_h = float(raw_h) if isinstance(raw_h, (int, float)) and raw_h > 0 else 842.0

                for grp in span_groups:
                    if len(grp) < 2:
                        continue
                    grp.sort(key=lambda b: (b[1] + b[3]) / 2.0)
                    curr_tbl = [grp[0]]
                    has_large_gap = False
                    max_body_gap = max(700.0, page_h * 0.88) if len(grp) <= 3 else 350.0

                    for i in range(1, len(grp)):
                        prev_y = (curr_tbl[-1][1] + curr_tbl[-1][3]) / 2.0
                        curr_y = (grp[i][1] + grp[i][3]) / 2.0
                        gap = curr_y - prev_y

                        if gap <= 45.0:
                            if has_large_gap:
                                # 已出现过表体大跨度，紧接着小间距线说明进入新表格表头
                                if len(curr_tbl) >= 2:
                                    bx0 = min(line[0] for line in curr_tbl)
                                    by0 = min(line[1] for line in curr_tbl)
                                    bx1 = max(line[2] for line in curr_tbl)
                                    by1 = max(line[3] for line in curr_tbl)
                                    if (bx1 - bx0) >= 50 and (by1 - by0) >= 15:
                                        candidate_bboxes.append([bx0, by0, bx1, by1])
                                curr_tbl = [grp[i]]
                                has_large_gap = False
                            else:
                                curr_tbl.append(grp[i])
                        elif gap <= max_body_gap and not has_large_gap and len(curr_tbl) <= 2:
                            # 三线表或双线续表表体跨度：允许在表头 1~2 条线后出现一次大跨度（兼容整页无表题续表的顶线与底线）
                            curr_tbl.append(grp[i])
                            has_large_gap = True
                        else:
                            # 间距过大或已包含表体，当前表格结束
                            if len(curr_tbl) >= 2:
                                bx0 = min(line[0] for line in curr_tbl)
                                by0 = min(line[1] for line in curr_tbl)
                                bx1 = max(line[2] for line in curr_tbl)
                                by1 = max(line[3] for line in curr_tbl)
                                if (bx1 - bx0) >= 50 and (by1 - by0) >= 15:
                                    candidate_bboxes.append([bx0, by0, bx1, by1])
                            curr_tbl = [grp[i]]
                            has_large_gap = False

                    if len(curr_tbl) >= 2:
                        bx0 = min(line[0] for line in curr_tbl)
                        by0 = min(line[1] for line in curr_tbl)
                        bx1 = max(line[2] for line in curr_tbl)
                        by1 = max(line[3] for line in curr_tbl)
                        if (bx1 - bx0) >= 50 and (by1 - by0) >= 15:
                            candidate_bboxes.append([bx0, by0, bx1, by1])
    except Exception:
        pass

    # 3. 针对无框文本对齐表格的探测 (当表格数较少时始终探测，避免漏检与线框表并存的无线框表)
    if len(candidate_bboxes) < 4:
        try:
            tabs_text = page.find_tables(vertical_strategy="text")
            if tabs_text and hasattr(tabs_text, 'tables') and isinstance(tabs_text.tables, (list, tuple)):
                for tb in tabs_text.tables:
                    if getattr(tb, "row_count", 0) >= 3 and getattr(tb, "col_count", 0) >= 2:
                        bbox = getattr(tb, "bbox", None)
                        if bbox and len(bbox) == 4:
                            w = bbox[2] - bbox[0]
                            h = bbox[3] - bbox[1]
                            if w > 80 and h > 30:
                                candidate_bboxes.append(list(bbox))
        except Exception:
            pass

    if not candidate_bboxes:
        return 0

    # 4. 空间聚类：合并重叠候选框，计算相互独立不相交的表格结构数
    disjoint_clusters = []
    for b in candidate_bboxes:
        matched = False
        for cl in disjoint_clusters:
            x_inter = max(0.0, min(b[2], cl[2]) - max(b[0], cl[0]))
            y_inter = max(0.0, min(b[3], cl[3]) - max(b[1], cl[1]))
            inter = x_inter * y_inter
            min_a = min((b[2] - b[0]) * (b[3] - b[1]), (cl[2] - cl[0]) * (cl[3] - cl[1]))
            if min_a > 0 and (inter / min_a) > 0.20:
                cl[0] = min(cl[0], b[0])
                cl[1] = min(cl[1], b[1])
                cl[2] = max(cl[2], b[2])
                cl[3] = max(cl[3], b[3])
                matched = True
                break
        if not matched:
            disjoint_clusters.append(list(b))

    return len(disjoint_clusters)


def extract_table_crops_from_pdf(
    pdf_path: str,
    dpi: int = 200,
    conf_threshold: float = 0.25,
    enable_filter: bool = True,
    cancel_event = None,
    pages: Optional[List[int]] = None,
    config: Optional[Dict[str, Any]] = None,
    time_budget_s: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    从本地 PDF 文件中提取所有表格及相关上下文（Caption/Footnote）的图像区域 Crop。
    优先使用本地超快 DocLayout-YOLO 视觉目标检测（~15ms 本地离线推理，零 Token 消耗与零网络时延）；
    仅在本地模型被禁用、未检出有效表格或推理异常时，平滑回退至云端 PP-StructureV3。
    
    返回列表，各项结构：
    {
        "page_index": 0,           # 0-indexed 页码
        "table_index": 0,          # 页面内表格序号
        "crop_bbox": [x1,y1,x2,y2],# 图像像素坐标（可选）
        "score": 0.95,             # 目标检测置信度
        "has_caption": True,
        "has_footnote": False,
        "image": PIL.Image,        # 表格+上下文裁剪图像
        "page_text": "..."         # 该页原始文本/Markdown
    }
    """
    if not os.path.exists(pdf_path):
        print(f"[PDF-Tables] 文件不存在: {pdf_path}")
        return []

    if cancel_event is not None and cancel_event.is_set():
        return []

    if config is None:
        config = load_config() if load_config else {}

    t0 = time.monotonic()
    pp_structure_attempted = False

    def _rem_budget() -> Optional[float]:
        if time_budget_s is None:
            return None
        return max(0.0, float(time_budget_s) - (time.monotonic() - t0))

    def _call_pp_structure(target_pages_arg):
        nonlocal pp_structure_attempted
        if cancel_event is not None and cancel_event.is_set():
            return []
        rem = _rem_budget()
        if rem is not None and rem < 10.0:
            print(f"[PDF-Tables] 剩余预算不足 ({rem:.1f}s)，跳过 PP-StructureV3 云端补扫")
            return []
        pp_structure_attempted = True
        if rem is not None:
            try:
                return extract_pp_structure_table_crops(
                    pdf_path,
                    config=config,
                    cancel_event=cancel_event,
                    pages=target_pages_arg,
                    timeout=int(max(15, min(120, rem))),
                )
            except TypeError:
                pass
        return extract_pp_structure_table_crops(
            pdf_path,
            config=config,
            cancel_event=cancel_event,
            pages=target_pages_arg,
        )

    # 1. 优先使用本地超快 DocLayout-YOLO 目标检测
    yolo_enabled = config.get("DOCLAYOUT_YOLO_ENABLED", True)
    if yolo_enabled and DocLayoutYoloDetector is not None:
        try:
            print("[PDF-Tables] 正在使用本地 DocLayout-YOLO 进行超快版面定位与表格切图...")
            model_dir = config.get("DOCLAYOUT_MODEL_DIR")
            conf_thresh = conf_threshold if conf_threshold != 0.25 else config.get("DOCLAYOUT_CONF_THRESHOLD", conf_threshold)

            detector = None
            is_mocked = hasattr(DocLayoutYoloDetector, "_mock_return_value") or hasattr(DocLayoutYoloDetector, "return_value")
            engine_pref = config.get("DOCLAYOUT_ENGINE")
            if not is_mocked:
                try:
                    try:
                        from .doclayout_yolo_detector import get_layout_detector
                    except ImportError:
                        from doclayout_yolo_detector import get_layout_detector
                    detector = get_layout_detector(engine=engine_pref, model_dir=model_dir)
                except Exception as e_m:
                    print(f"[PDF-Tables] 版面检测融合工厂加载提示: {e_m}")

            if detector is None:
                try:
                    if model_dir:
                        try:
                            from .doclayout_yolo_detector import ensure_model_file
                        except ImportError:
                            from doclayout_yolo_detector import ensure_model_file
                        model_path = ensure_model_file(model_dir)
                        detector = DocLayoutYoloDetector(model_path=model_path)
                except Exception as e_m:
                    print(f"[PDF-Tables] 尝试指定模型目录加载 DocLayout-YOLO 提示: {e_m}")

            if detector is None:
                detector = DocLayoutYoloDetector()

            doc = fitz.open(pdf_path)
            extracted_crops = []
            total_pages = len(doc)
            if total_pages == 0:
                doc.close()
                print("[PDF-Tables] PDF 页数为 0，跳过版面定位与云端回退。")
                return []

            zoom = dpi / 72.0
            mat = fitz.Matrix(zoom, zoom)

            target_pages = [p for p in pages if 0 <= p < total_pages] if pages is not None else list(range(total_pages))
            max_yolo_pages = int(os.getenv("DOCLAYOUT_MAX_PAGES", "20") or 20)
            if len(target_pages) > max_yolo_pages:
                print(f"[PDF-Tables] DocLayout-YOLO 候选页过多 ({len(target_pages)} > {max_yolo_pages})，收敛至前 {max_yolo_pages} 页防超时")
                target_pages = target_pages[:max_yolo_pages]
            yolo_stage_budget = min(45.0, float(time_budget_s) * 0.5) if time_budget_s is not None else float(os.getenv("DOCLAYOUT_YOLO_BUDGET_SEC", "60") or 60)
            yolo_t0 = time.monotonic()
            native_signal_counts = {}

            for page_idx in target_pages:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if (time.monotonic() - yolo_t0) >= yolo_stage_budget:
                    print(f"[PDF-Tables] DocLayout-YOLO 达到单阶段预算上限 ({int(yolo_stage_budget)}s)，提前结束剩余页面检测")
                    break
                page = doc[page_idx]
                page_text = page.get_text("text")

                # 启发式预检：若未显式指定目标页 (pages is None)，针对纯正文页进行极速轻量跳过
                skip_candidate = False
                if enable_filter and pages is None and page_may_contain_tables and not page_may_contain_tables(page_text):
                    # 极速轻量绘图预检：若页面文本无图表特征且完全不含矢量线条/矩形，直接跳过
                    has_drawings = False
                    try:
                        drawings = page.get_drawings()
                        if isinstance(drawings, (list, tuple)) and len(drawings) > 0:
                            has_drawings = True
                    except Exception:
                        pass
                    if not has_drawings:
                        native_signal_counts[page_idx] = 0
                        continue
                    skip_candidate = True

                # 轻量探测当前页原生独立表格结构数（用于无标题多表缺切图时触发二次补扫）
                try:
                    native_signal_counts[page_idx] = probe_disjoint_native_tables(page)
                except Exception:
                    native_signal_counts[page_idx] = 0

                # 若启发式未命中且原生探测亦为 0，则安全跳过视觉目标检测
                if skip_candidate and native_signal_counts[page_idx] == 0:
                    continue

                pix = page.get_pixmap(matrix=mat, alpha=False)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

                # 运行 DocLayout-YOLO 表格+上下文检测
                regions = detector.extract_extended_table_regions(img, conf_threshold=conf_thresh)
                for r in regions:
                    r["page_index"] = page_idx
                    r["page_text"] = page_text
                    # 极速探测矢量文本质量与 OCR 需求感知 (Rust ~1ms)
                    if r.get("crop_bbox"):
                        reg_info = inspect_crop_region(pdf_path, page_idx, r["crop_bbox"], dpi=dpi)
                        r["needs_ocr"] = reg_info["needs_ocr"]
                        r["ocr_reason"] = reg_info["ocr_reason"]
                        r["region_vector_text"] = reg_info["text"]
                        r["pdf_bbox"] = reg_info["pdf_bbox"]
                    extracted_crops.append(r)

            doc.close()
            yolo_covered_pages = set(r.get("page_index") for r in extracted_crops if r.get("page_index") is not None)
            # 若调用方显式指定候选页面集合 (pages is not None)，未覆盖的候选页视作缺失页；
            # 若未显式指定 (pages is None，即整篇 PDF)，不可将全文所有无表正文页盲目当作漏检页。
            missing_pages = [p for p in target_pages if p not in yolo_covered_pages] if pages is not None else []

            # 检查是否有页面检测到的切图数少于预期 Caption 声明数或原生表格候选数
            page_decls = {}
            try:
                try:
                    from .table_validator import scan_pdf_table_declarations
                except ImportError:
                    from table_validator import scan_pdf_table_declarations
                page_decls = scan_pdf_table_declarations(pdf_path)
            except Exception:
                page_decls = {}

            for p in target_pages:
                decls_on_p = [d for d in page_decls.get(p, []) if not d.get('is_continuation')]
                crops_on_p = sum(1 for r in extracted_crops if r.get('page_index') == p)
                native_cnt_on_p = native_signal_counts.get(p, 0)

                # 条件 1：Caption 声明数多于 YOLO 切图数
                has_caption_deficit = len(decls_on_p) > crops_on_p
                # 条件 2：页面缺少 Caption 声明（或声明数不足），但原生信号表明存在独立表格结构，而 YOLO 检出切图不足
                has_native_multitable_deficit = (crops_on_p < native_cnt_on_p) and (native_cnt_on_p >= 1)

                if (has_caption_deficit or has_native_multitable_deficit) and p not in missing_pages:
                    missing_pages.append(p)

            print(f"[PDF-Tables] 本地 DocLayout-YOLO 从 {total_pages} 页 PDF 中定位并提取出 {len(extracted_crops)} 个表格区域 Crop (已覆盖页面: {[p+1 for p in sorted(yolo_covered_pages)]})。")

            # 若目标页面全部已被 YOLO 充分覆盖，直接返回
            if extracted_crops and not missing_pages:
                return extracted_crops

            # 若部分页面遗漏，或者 YOLO 未检出切图，触发 PP-Structure 补扫缺失区域（最多 1 次）
            if (
                config.get("USE_PP_STRUCTURE", True)
                and extract_pp_structure_table_crops is not None
                and not (cancel_event is not None and cancel_event.is_set())
                and (_rem_budget() is None or _rem_budget() >= 10.0)
            ):
                pages_to_supplement = missing_pages if extracted_crops else target_pages
                if pages_to_supplement:
                    try:
                        print(f"[PDF-Tables] YOLO 覆盖不足 (待补扫页面: {[p+1 for p in sorted(pages_to_supplement)]})，正在调用 PP-StructureV3 补扫缺失区域...")
                        pp_crops = _call_pp_structure(sorted(pages_to_supplement))
                        if pp_crops:
                            for p_sup in pages_to_supplement:
                                pp_on_p = [c for c in pp_crops if c.get("page_index") == p_sup]
                                if not pp_on_p:
                                    continue
                                decls_cnt = len([d for d in page_decls.get(p_sup, []) if not d.get('is_continuation')])
                                native_cnt = native_signal_counts.get(p_sup, 0)
                                expected_cnt = max(decls_cnt, native_cnt)
                                y_on_p = [c for c in extracted_crops if c.get("page_index") == p_sup]

                                # 若 PP-Structure 在该页检测到的表格数达到或超过预期声明数/原生候选数，且 YOLO 仅检出不完整的部分表格
                                # 优先采纳 PP-Structure 的整页完整切图，避免无 bbox 时重复添加
                                if expected_cnt > 0 and len(pp_on_p) >= expected_cnt and len(y_on_p) < expected_cnt:
                                    extracted_crops = [c for c in extracted_crops if c.get("page_index") != p_sup]
                                    extracted_crops.extend(pp_on_p)
                                    continue

                                for pp_c in pp_on_p:
                                    pp_box = pp_c.get("crop_bbox")
                                    pp_img = pp_c.get("image")
                                    is_dup = False
                                    for y_c in extracted_crops:
                                        if y_c.get("page_index") != p_sup:
                                            continue
                                        y_box = y_c.get("crop_bbox")
                                        if pp_box and y_box:
                                            b1, b2 = pp_box, y_box
                                            x_inter = max(0.0, min(float(b1[2]), float(b2[2])) - max(float(b1[0]), float(b2[0])))
                                            y_inter = max(0.0, min(float(b1[3]), float(b2[3])) - max(float(b1[1]), float(b2[1])))
                                            inter = x_inter * y_inter
                                            min_a = min((float(b1[2])-float(b1[0]))*(float(b1[3])-float(b1[1])), (float(b2[2])-float(b2[0]))*(float(b2[3])-float(b2[1])))
                                            if min_a > 0 and inter / min_a >= 0.4:
                                                is_dup = True
                                                break
                                        elif pp_img is not None and y_c.get("image") is not None:
                                            try:
                                                w1, h1 = pp_img.size
                                                w2, h2 = y_c["image"].size
                                                ar1, ar2 = w1 / max(1, h1), w2 / max(1, h2)
                                                if abs(ar1 - ar2) / max(ar1, ar2) < 0.20:
                                                    import numpy as np
                                                    t1 = np.asarray(pp_img.resize((32, 32)).convert('L'), dtype=np.float32)
                                                    t2 = np.asarray(y_c["image"].resize((32, 32)).convert('L'), dtype=np.float32)
                                                    if np.mean(np.abs(t1 - t2)) < 35.0:
                                                        is_dup = True
                                                        break
                                            except Exception:
                                                pass
                                    if not is_dup:
                                        extracted_crops.append(pp_c)
                            print(f"[PDF-Tables] 结合 DocLayout-YOLO 与 PP-StructureV3 补扫，最终共获得 {len(extracted_crops)} 个表格区域 Crop。")
                    except Exception as e_pp:
                        print(f"[PDF-Tables] PP-StructureV3 补扫提示: {e_pp}")

            if extracted_crops:
                return extracted_crops
            elif not pp_structure_attempted:
                print("[PDF-Tables] 本地 DocLayout-YOLO 未在目标页检出表格，尝试云端版面分析回退...")
        except Exception as e:
            print(f"[PDF-Tables] 本地 DocLayout-YOLO 视觉检测异常: {e}，尝试云端版面分析回退...")

    # 2. 回退：云端 PP-StructureV3 在线版面定位与表格切图（若第 1 步已执行过补扫则严禁二次重复提交）
    if not pp_structure_attempted and config.get("USE_PP_STRUCTURE", True) and extract_pp_structure_table_crops is not None:
        try:
            print("[PDF-Tables] 正在使用 PP-StructureV3 进行在线版面定位与表格切图回退...")
            pp_crops = _call_pp_structure(pages)
            if pp_crops:
                return pp_crops
        except Exception as e:
            print(f"[PDF-Tables] PP-StructureV3 切图回退提示: {e}")

    return []


def convert_crop_to_mediabox(
    pdf_path: str,
    page_index: int,
    crop_bbox: List[float],
    dpi: int = 200
) -> Tuple[float, float, float, float, float]:
    """
    将 DocLayout-YOLO 在 rendered pixmap (dpi 分辨率) 上的检测框 [px0, py0, px1, py1]
    精确换算为 PDF MediaBox 72-DPI 点坐标（top-left 原点: x_min, y_min, x_max, y_max），
    全面适配 page.rotation (0, 90, 180, 270) 与 page.cropbox 偏移。
    返回 (x_min, y_min, x_max, y_max, mediabox_height)。
    """
    eff_dpi = max(1.0, float(dpi)) if dpi else 200.0
    scale = 72.0 / eff_dpi
    try:
        with fitz.open(pdf_path) as doc:
            if 0 <= page_index < len(doc):
                page = doc[page_index]
                vis_rect = fitz.Rect(
                    crop_bbox[0] * scale,
                    crop_bbox[1] * scale,
                    crop_bbox[2] * scale,
                    crop_bbox[3] * scale
                )
                unrot_rect = vis_rect * page.derotation_matrix
                cb_x0 = page.cropbox.x0
                cb_y0 = page.cropbox.y0
                x0 = unrot_rect.x0 + cb_x0
                y0 = unrot_rect.y0 + cb_y0
                x1 = unrot_rect.x1 + cb_x0
                y1 = unrot_rect.y1 + cb_y0
                return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), page.mediabox.height
    except Exception as e:
        logger.debug(f"[PDF-Tables] convert_crop_to_mediabox error: {e}")

    x0, y0, x1, y1 = crop_bbox[0] * scale, crop_bbox[1] * scale, crop_bbox[2] * scale, crop_bbox[3] * scale
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), 842.0


def inspect_crop_region(pdf_path: str, page_index: int, crop_bbox: List[float], dpi: int = 200) -> Dict[str, Any]:
    """
    使用 pdf-inspector (Rust 极速 ~1ms) 判定给定目标检测区域内是否具有高质量矢量文本，
    或是否由于纯图像/损坏字体导致必须触发 OCR (needs_ocr)。

    参数:
    - pdf_path: PDF 路径
    - page_index: 0-indexed 页码
    - crop_bbox: [px1, py1, px2, py2] 像素坐标
    - dpi: 渲染分辨率

    返回:
    {
        'needs_ocr': bool,
        'ocr_reason': Optional[str],
        'text': str,
        'pdf_bbox': [x1, y1, x2, y2], # 72 DPI PDF 点坐标（top-left 原点）
    }
    """
    x1, y1, x2, y2, mb_height = convert_crop_to_mediabox(pdf_path, page_index, crop_bbox, dpi)
    pdf_bbox = [x1, y1, x2, y2]

    res = {
        'needs_ocr': False,
        'ocr_reason': None,
        'text': '',
        'pdf_bbox': pdf_bbox,
    }

    try:
        import pdf_inspector
        if hasattr(pdf_inspector, 'extract_text_in_regions'):
            region_texts = pdf_inspector.extract_text_in_regions(pdf_path, [(page_index, [[x1, y1, x2, y2]])])
            reg = region_texts[0].regions[0] if (region_texts and region_texts[0].regions) else None
            text = (reg.text or "").strip() if reg else ""
            if not text:
                try:
                    with fitz.open(pdf_path) as doc:
                        if 0 <= page_index < len(doc):
                            p = doc[page_index]
                            cb_x0, cb_y0 = p.cropbox.x0, p.cropbox.y0
                            if cb_x0 != 0 or cb_y0 != 0:
                                rx1, ry1, rx2, ry2 = x1 - cb_x0, y1 - cb_y0, x2 - cb_x0, y2 - cb_y0
                                region_texts_cb = pdf_inspector.extract_text_in_regions(pdf_path, [(page_index, [[rx1, ry1, rx2, ry2]])])
                                if region_texts_cb and region_texts_cb[0].regions:
                                    reg_cb = region_texts_cb[0].regions[0]
                                    text_cb = (reg_cb.text or "").strip()
                                    if text_cb:
                                        reg = reg_cb
                                        text = text_cb
                except Exception:
                    pass
            if reg is not None and text:
                res['text'] = text
                # 判定条件：显式 needs_ocr 标记，或仅包含图片标记 [Image: ...]，或文本极度匮乏
                is_image_only = text.startswith('[Image:') or (len(text) < 5 and not any(c.isalnum() for c in text))
                res['needs_ocr'] = bool(reg.needs_ocr or is_image_only)
                res['ocr_reason'] = reg.ocr_reason if reg.needs_ocr else ('image_only' if is_image_only else None)
                return res
    except Exception as e:
        logger.debug(f"[PDF-Tables] inspect_crop_region 提示: {e}")

    # 回退方案: PyMuPDF 启发式检测
    try:
        with fitz.open(pdf_path) as doc:
            if 0 <= page_index < len(doc):
                page = doc[page_index]
                clip_rect = fitz.Rect(
                    x1 - page.cropbox.x0,
                    y1 - page.cropbox.y0,
                    x2 - page.cropbox.x0,
                    y2 - page.cropbox.y0
                )
                txt = page.get_text("text", clip=clip_rect).strip()
                res['text'] = txt
                imgs = page.get_images()
                res['needs_ocr'] = len(txt) < 8 and len(imgs) > 0
                res['ocr_reason'] = 'heuristic_low_text_image' if res['needs_ocr'] else None
    except Exception:
        pass

    return res


def rebuild_df_with_style_hierarchy(
    pdf_path: str,
    page_index: int,
    crop_rect: fitz.Rect,
    page_height: float,
    crop_bbox: Optional[List[float]] = None,
    dpi: int = 200,
) -> Tuple[Optional[Any], str, str]:
    """
    利用 pdf_inspector.extract_text_with_positions 的丰富样式属性 (is_bold, font_size, font, mcid)
    从裁剪区域精准重建带有复合表头分层与附注隔离的 Pandas DataFrame。

    特点:
    - 样式感知表头：首行与次行连续加粗或次行为括号单位时，自动合成多行复合表头
    - 字号感知注脚：利用字号差异 (font_size < data_font_size) 完美分离底部小字号注释，杜绝污染数据行
    - 坐标区间投影：基于真实 x 轴物理区间对齐列边界，杜绝单元格内空格切词破坏
    - 全面适配页面旋转 (90/180/270 度) 与 CropBox/MediaBox 物理偏移
    """
    if pd is None or not os.path.exists(pdf_path):
        return None, "", ""

    try:
        import pdf_inspector
        if not hasattr(pdf_inspector, 'extract_text_with_positions'):
            return None, "", ""
        # extract_text_with_positions 内部使用 1-indexed pages
        items = pdf_inspector.extract_text_with_positions(pdf_path, pages=[page_index + 1])
    except Exception:
        return None, "", ""

    if not items:
        return None, "", ""

    cb_x0, cb_y0 = 0.0, 0.0
    cb_height = page_height

    # 精确计算 MediaBox 坐标区间 (top-left 原点)
    if crop_bbox is not None:
        x_min, y_min, x_max, y_max, mb_height = convert_crop_to_mediabox(pdf_path, page_index, crop_bbox, dpi)
        try:
            with fitz.open(pdf_path) as doc:
                if 0 <= page_index < len(doc):
                    page = doc[page_index]
                    cb_x0, cb_y0 = page.cropbox.x0, page.cropbox.y0
                    cb_height = page.cropbox.height
        except Exception:
            pass
    else:
        try:
            with fitz.open(pdf_path) as doc:
                page = doc[page_index]
                unrot_rect = crop_rect * page.derotation_matrix
                cb_x0, cb_y0 = page.cropbox.x0, page.cropbox.y0
                cb_height = page.cropbox.height
                x0 = unrot_rect.x0 + cb_x0
                y0 = unrot_rect.y0 + cb_y0
                x1 = unrot_rect.x1 + cb_x0
                y1 = unrot_rect.y1 + cb_y0
                x_min, y_min, x_max, y_max = min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)
                mb_height = page.mediabox.height
        except Exception:
            x_min, y_min, x_max, y_max = crop_rect.x0, crop_rect.y0, crop_rect.x1, crop_rect.y1
            mb_height = page_height

    # 过滤落在 crop 范围内的 items (top-left 坐标空间: top_y = mb_height - it.y)
    filtered = []
    for it in items:
        top_y = mb_height - it.y
        in_direct = (x_min - 4.0 <= it.x <= x_max + 4.0 and
                     y_min - 4.0 <= top_y <= y_max + 4.0)
        in_cb = False
        if not in_direct and (cb_x0 != 0.0 or cb_y0 != 0.0):
            top_y_cb = cb_height - it.y + cb_y0
            in_cb = (x_min - 4.0 <= it.x + cb_x0 <= x_max + 4.0 and
                     y_min - 4.0 <= top_y_cb <= y_max + 4.0)
        if in_direct or in_cb:
            filtered.append(it)

    if len(filtered) < 4:
        return None, "", ""

    # 按 top_y 坐标分行（4.5pt 容差），同行内按 x 排序
    sorted_items = sorted(filtered, key=lambda it: (mb_height - it.y, it.x))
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
        return None, "", ""

    caption = ""
    footnote_parts = []
    table_lines = []

    # 识别顶部 1~2 行的 Caption
    for l in lines:
        line_str = " ".join(it.text.strip() for it in l if it.text.strip())
        if not line_str:
            continue
        if re.match(r'^(?:Table|Tab\.|表)\s*\d+(?:\.\d+)?', line_str, re.IGNORECASE) and len(line_str) < 200:
            if not caption:
                caption = line_str
            continue
        table_lines.append(l)

    if not table_lines:
        return None, caption, ""

    # 识别并剔除底部附注/Footnote（利用字号差异与特定关键字）
    all_sizes = [it.font_size for l in table_lines for it in l if it.font_size > 0]
    median_size = sorted(all_sizes)[len(all_sizes) // 2] if all_sizes else 9.0

    filtered_table_lines = []
    for l in reversed(table_lines):
        line_str = " ".join(it.text.strip() for it in l if it.text.strip())
        avg_sz = sum(it.font_size for it in l) / len(l) if l else median_size
        low = line_str.lower()
        is_fn = (
            line_str.startswith(("注", "*", "†", "‡", "§")) or
            low.startswith("note") or
            "minimum" in low or "standard deviation" in low or
            "p < 0." in low or
            re.search(r'\b(?:n\s*=\s*\d|df\s*=)', line_str)
        )
        if not filtered_table_lines and (is_fn or avg_sz <= median_size - 1.2):
            footnote_parts.insert(0, line_str)
        else:
            filtered_table_lines.insert(0, l)

    table_lines = filtered_table_lines
    if not table_lines:
        return None, caption, " ".join(footnote_parts)

    # 复合多行表头识别：若前 1~3 行具有加粗、单位或纯分类文本属性，合并为复合多级表头
    header_rows = [table_lines[0]]
    data_start_idx = 1
    for row_idx in range(1, min(4, len(table_lines) - 1)):
        curr_l = table_lines[row_idx]
        b_curr = sum(1 for it in curr_l if getattr(it, 'is_bold', False)) / len(curr_l) if curr_l else 0
        is_units = all(
            re.match(r'^\(.*\)$', it.text.strip()) or it.text.strip() in ('%', 'wt.%', 'wt%', 'MPa', 'g/t', 'm', 'km', '°C', 'ppm', 'ppb', '‰')
            for it in curr_l if it.text.strip()
        )
        non_num = sum(1 for it in curr_l if len(it.text.strip()) > 0 and not it.text.strip().replace('.', '').replace('-', '').replace(',', '').replace('%', '').replace('+', '').isdigit())
        if (b_curr >= 0.4) or is_units or (non_num >= len(curr_l) * 0.7 and len(curr_l) <= max(3, len(table_lines[0]) * 1.5)):
            header_rows.append(curr_l)
            data_start_idx = row_idx + 1
        else:
            break

    # 动态自适应列聚类容差：根据表头内部最小非零水平间距确定，杜绝密集多列表格将相邻两列误合并
    all_header_xs = sorted(it.x for h_row in header_rows for it in h_row)
    gaps = [all_header_xs[i+1] - all_header_xs[i] for i in range(len(all_header_xs)-1) if all_header_xs[i+1] - all_header_xs[i] > 6.0]
    if gaps:
        min_gap = min(gaps)
        cluster_tol = max(6.0, min(18.0, min_gap * 0.45))
    else:
        cluster_tol = 16.0

    # 基于表头项的 x 坐标聚类列边界（若存在多层表头，采用 Docling TableFormer 层次恢复与跨列传播）
    if len(header_rows) >= 2:
        # 以底层表头作为叶子列边界基准
        leaf_row = header_rows[-1]
        col_clusters = []
        for it in leaf_row:
            matched = False
            for clust in col_clusters:
                avg_cx = sum(x.x for x in clust) / len(clust)
                if abs(it.x - avg_cx) < cluster_tol:
                    clust.append(it)
                    matched = True
                    break
            if not matched:
                col_clusters.append([it])
        
        col_clusters = sorted(col_clusters, key=lambda cl: sum(x.x for x in cl) / len(cl))
        col_centers = [sum(it.x for it in cl) / len(cl) for cl in col_clusters]
        leaf_headers = [" ".join(it.text.strip() for it in sorted(cl, key=lambda it: it.x) if it.text.strip()) for cl in col_clusters]
        
        # 针对上层所有父表头，依据水平跨度 (colspan) 分别投影至受辖子列
        all_flatten_layers = []
        for p_row_idx in range(len(header_rows) - 1):
            parent_row = header_rows[p_row_idx]
            parent_headers = [""] * len(col_clusters)
            for p_it in parent_row:
                p_text = p_it.text.strip()
                if not p_text:
                    continue
                p_x = p_it.x
                p_w = getattr(p_it, 'width', 0)
                p_x_end = p_x + max(p_w, 20.0)
                assigned = False
                for c_i, c_center in enumerate(col_centers):
                    if p_x - cluster_tol <= c_center <= p_x_end + cluster_tol:
                        parent_headers[c_i] = (parent_headers[c_i] + " " + p_text).strip() if parent_headers[c_i] else p_text
                        assigned = True
                if not assigned:
                    best_c = min(range(len(col_centers)), key=lambda i: abs(col_centers[i] - p_x))
                    parent_headers[best_c] = (parent_headers[best_c] + " " + p_text).strip() if parent_headers[best_c] else p_text
            all_flatten_layers.append(parent_headers)

        all_flatten_layers.append(leaf_headers)
        if smart_flatten_headers is not None:
            col_headers = smart_flatten_headers(all_flatten_layers)
        else:
            col_headers = [f"{p}_{l}".strip('_') if p and l else (p or l or f"Col_{i+1}") for i, (p, l) in enumerate(zip(all_flatten_layers[0], leaf_headers))]
    else:
        # 单行表头标准聚类
        col_clusters = []
        for h_row in header_rows:
            for it in h_row:
                matched = False
                for clust in col_clusters:
                    same_row_items = [x for x in clust if any(x is item for item in h_row)]
                    if same_row_items:
                        if any(abs(it.x - (x.x + getattr(x, 'width', 0))) > 8.0 and abs(it.x - x.x) > 10.0 for x in same_row_items):
                            continue
                    avg_cx = sum(x.x for x in clust) / len(clust)
                    if abs(it.x - avg_cx) < cluster_tol:
                        clust.append(it)
                        matched = True
                        break
                if not matched:
                    col_clusters.append([it])

        if not col_clusters:
            return None, caption, " ".join(footnote_parts)

        col_clusters = sorted(col_clusters, key=lambda cl: sum(x.x for x in cl) / len(cl))
        col_headers = []
        col_centers = []
        for cl in col_clusters:
            cl_sorted = sorted(cl, key=lambda it: (mb_height - it.y, it.x))
            col_headers.append(" ".join(it.text.strip() for it in cl_sorted if it.text.strip()))
            col_centers.append(sum(it.x for it in cl) / len(cl))

    col_headers = [c if c else f"Col_{i+1}" for i, c in enumerate(col_headers)]
    col_headers = make_unique_columns(col_headers)

    # 重建数据行
    table_rows = []
    for l in table_lines[data_start_idx:]:
        row_cells = [""] * len(col_headers)
        for it in l:
            best_idx = min(range(len(col_centers)), key=lambda i: abs(col_centers[i] - it.x))
            if row_cells[best_idx]:
                row_cells[best_idx] += " " + it.text.strip()
            else:
                row_cells[best_idx] = it.text.strip()
        if any(c for c in row_cells):
            table_rows.append(row_cells)

    if not table_rows:
        return None, caption, " ".join(footnote_parts)

    df = pd.DataFrame(table_rows, columns=col_headers)
    return df, caption, " ".join(footnote_parts)


def _rebuild_df_from_words(words, clip_rect=None):
    """
    从 word 列表按 y 坐标分行、x 坐标聚类分列重建 DataFrame。
    替代旧的 str.split() 方案——保留多词单元格内容（如 "Sample BX4-5" 不再被拆成两列）。
    同时识别并分离 caption 与 footnote 行。
    """
    if not words:
        return None, "", ""

    # 按 y 坐标分行（5pt 容差），同行内按 x 排序
    words_sorted = sorted(words, key=lambda w: (round(w[1] / 5) * 5, w[0]))
    lines = []
    current_line = []
    current_y = None
    for w in words_sorted:
        y_mid = (w[1] + w[3]) / 2
        if current_y is None or abs(y_mid - current_y) < 5:
            current_line.append(w)
            if current_y is None:
                current_y = y_mid
        else:
            lines.append(current_line)
            current_line = [w]
            current_y = y_mid
    if current_line:
        lines.append(current_line)

    # 从所有 word 的 x0 聚类出列边界（间隔 > 15pt 视为新列）
    all_x0 = sorted(w[0] for line in lines for w in line)
    col_boundaries = []
    if all_x0:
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

    table_rows = []
    caption = ""
    footnote = ""
    for line in lines:
        line_str = " ".join(w[4] for w in line).strip()
        if not line_str:
            continue
        # Caption: "Table N ..." / "表N ..." (不再硬编码 Table 1/2)
        if re.match(r'^(?:Table|Tab\.|表)\s*\d+(?:\.\d+)?', line_str, re.IGNORECASE) and len(line_str) < 200:
            caption = line_str
            continue
        # Footnote
        low = line_str.lower()
        if (line_str.startswith("注") or low.startswith("note") or
                "minimum" in low or "standard deviation" in low or
                "MIN =" in line_str or low.startswith("n =") or
                re.search(r'\b(?:n\s*=\s*\d|df\s*=)', line_str)):
            footnote = line_str
            continue
        cells = [""] * max(len(col_boundaries), 1)
        for w in line:
            ci = col_idx(w[0])
            if ci >= len(cells):
                cells.extend([""] * (ci + 1 - len(cells)))
            cells[ci] = (cells[ci] + " " + w[4]).strip() if cells[ci] else w[4]
        if any(c.strip() for c in cells):
            table_rows.append(cells)

    if not table_rows:
        return None, caption, footnote

    # 首行作 header，其余作 data
    if len(table_rows) >= 2:
        df = pd.DataFrame(table_rows[1:], columns=table_rows[0])
    else:
        df = pd.DataFrame([table_rows[0]])
    return df, caption, footnote


def crop_to_dataframe(pdf_path: str, crop_info: Dict[str, Any], dpi: int = 200) -> Tuple[Optional[Any], str, str]:
    """
    从 DocLayout-YOLO 裁剪出的物理坐标范围重建 Pandas DataFrame，
    同时提取其对应关联的 Caption 与 Footnote。

    优先使用 PyMuPDF 内置 page.find_tables() 获得结构化单元格
    （自动识别列边界、合并单元格），回退到按 x 坐标聚类的 word-level 重建。
    """
    if pd is None:
        return None, "", ""

    crop_bbox = crop_info.get("crop_bbox")
    if not crop_bbox:
        # PP-Structure 或 VLM 产出的结构化 markdown / html 兜底解析
        if crop_info.get("markdown"):
            try:
                dfs = parse_structured_vlm_content(crop_info["markdown"]) if parse_structured_vlm_content is not None else []
                if dfs:
                    df = dfs[0]
                    if crop_info.get('label') and not df.attrs.get('label'):
                        df.attrs['label'] = crop_info['label']
                    return df, df.attrs.get('table_title', crop_info.get('caption', '')), ""
            except Exception as e:
                print(f"[PDF-Tables] 解析 crop markdown 异常: {e}")
        if crop_info.get("html"):
            try:
                from io import StringIO
                tables = pd.read_html(StringIO(crop_info["html"]))
                if tables:
                    df = tables[0]
                    df.attrs['label'] = crop_info.get('label', '')
                    df.attrs['table_title'] = crop_info.get('caption', '')
                    return df, crop_info.get('caption', ''), ""
            except Exception as e:
                print(f"[PDF-Tables] 解析 crop html 异常: {e}")
        return None, "", ""

    doc = fitz.open(pdf_path)
    page = doc[crop_info["page_index"]]

    # 像素坐标 -> PDF 坐标 (72 dpi 基准)；dpi 从 crop_info 取，兼容非 200 dpi
    crop_dpi = crop_info.get("dpi", dpi)
    scale = 72.0 / float(crop_dpi)
    x1, y1, x2, y2 = [v * scale for v in crop_bbox]
    crop_rect = fitz.Rect(x1, y1, x2, y2)

    df = None
    caption = ""
    footnote = ""

    # 极速探测矢量文本质量与 OCR 需求感知
    if "needs_ocr" not in crop_info:
        reg_info = inspect_crop_region(pdf_path, crop_info["page_index"], crop_bbox, dpi=crop_dpi)
        crop_info["needs_ocr"] = reg_info["needs_ocr"]
        crop_info["ocr_reason"] = reg_info["ocr_reason"]
        crop_info["region_vector_text"] = reg_info["text"]

    force_visual_ocr = bool(crop_info.get("needs_ocr"))

    if not force_visual_ocr:
        # 仅当裁剪区内确实存在水平/垂直矢量线条或矩形框时，才优先使用 find_tables()；
        # 无矢量线框页面跳过默认 find_tables()，交给样式感知与挤压质量门禁接管（无框兜底留在 Step 2b strategy="text"）。
        has_vector_rulings = False
        try:
            _drawings = page.get_drawings()
            if not isinstance(_drawings, (list, tuple)):
                has_vector_rulings = True
            else:
                _pad_r = fitz.Rect(crop_rect.x0 - 2.0, crop_rect.y0 - 2.0, crop_rect.x1 + 2.0, crop_rect.y1 + 2.0)
                for _drw in _drawings:
                    _d_rect = _drw.get("rect") if isinstance(_drw, dict) else None
                    if _d_rect is not None:
                        _fr = fitz.Rect(_d_rect)
                        if not (_fr & _pad_r).is_empty and (_fr.width >= 8.0 or _fr.height >= 8.0):
                            has_vector_rulings = True
                            break
        except Exception:
            has_vector_rulings = True

        if has_vector_rulings:
            # --- 优先: PyMuPDF find_tables() 矢量线框结构化提取 ---
            try:
                try:
                    finder = page.find_tables(clip=crop_rect)
                except TypeError:
                    finder = page.find_tables()
                best_table = None
                best_overlap = 0.0
                crop_area = crop_rect.width * crop_rect.height
                for t in (finder.tables if finder else []):
                    t_rect = fitz.Rect(t.bbox)
                    inter = crop_rect & t_rect
                    if inter.is_empty or inter.width <= 0 or inter.height <= 0:
                        continue
                    overlap = (inter.width * inter.height) / crop_area if crop_area > 0 else 0
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_table = t
                if best_table is not None and best_overlap > 0.3:
                    rows = best_table.extract()
                    clean_rows = []
                    for row in rows:
                        clean_row = [("" if cell is None else str(cell).strip()) for cell in row]
                        if any(c for c in clean_row):
                            clean_rows.append(clean_row)
                    if len(clean_rows) >= 2:
                        df = pd.DataFrame(clean_rows[1:], columns=clean_rows[0])
                        df.attrs['label'] = crop_info.get('label', '')
                        df.attrs['table_title'] = crop_info.get('caption', '')
            except Exception as e:
                print(f"[PDF-Tables] find_tables() 不可用，回退样式感知/word-level: {e}")

        # --- 增强回退 1: 基于 pdf_inspector 的样式感知多行表头与注脚分离重建 ---
        if df is None or df.empty:
            try:
                df, cap_style, fn_style = rebuild_df_with_style_hierarchy(
                    pdf_path, crop_info["page_index"], crop_rect, page.rect.height,
                    crop_bbox=crop_bbox, dpi=crop_dpi
                )
                if df is not None and not df.empty:
                    # 质量门禁：检查是否发生列挤压、列数过少或低质量
                    try:
                        from common import is_table_squeezed, is_table_low_quality
                        if is_table_squeezed(df) or is_table_low_quality(df) or df.shape[1] < 2:
                            logger.debug("[PDF-Tables] rebuild_df_with_style_hierarchy 存在列挤压或低质量，回退到后续策略")
                            df = None
                    except Exception:
                        pass
                if df is not None and not df.empty:
                    df.attrs['label'] = crop_info.get('label', '')
                    df.attrs['table_title'] = cap_style or crop_info.get('caption', '')
                    caption = cap_style
                    footnote = fn_style
            except Exception as e_style:
                logger.debug(f"[PDF-Tables] rebuild_df_with_style_hierarchy 提示: {e_style}")

        # --- 传统兜底 2: word-level 按列聚类重建 ---
        if df is None or df.empty:
            words = page.get_text("words", clip=crop_rect)
            if words:
                df, caption, footnote = _rebuild_df_from_words(words, crop_rect)

        # --- 无线框文本策略兜底 2b: 仅在样式感知与 word-level 均未产出有效表格时启用 ---
        if df is None or df.empty:
            try:
                try:
                    finder_txt = page.find_tables(clip=crop_rect, strategy="text")
                except TypeError:
                    finder_txt = page.find_tables(strategy="text")
                best_txt_table = None
                best_txt_overlap = 0.0
                crop_area = crop_rect.width * crop_rect.height
                for t in (finder_txt.tables if finder_txt else []):
                    t_rect = fitz.Rect(t.bbox)
                    inter = crop_rect & t_rect
                    if inter.is_empty or inter.width <= 0 or inter.height <= 0:
                        continue
                    overlap = (inter.width * inter.height) / crop_area if crop_area > 0 else 0
                    if overlap > best_txt_overlap:
                        best_txt_overlap = overlap
                        best_txt_table = t
                if best_txt_table is not None and best_txt_overlap > 0.3:
                    rows = best_txt_table.extract()
                    clean_rows = []
                    for row in rows:
                        clean_row = [("" if cell is None else str(cell).strip()) for cell in row]
                        if any(c for c in clean_row):
                            clean_rows.append(clean_row)
                    if len(clean_rows) >= 2:
                        cand_df = pd.DataFrame(clean_rows[1:], columns=clean_rows[0])
                        try:
                            from common import is_table_squeezed, is_table_low_quality
                            if is_table_squeezed(cand_df) or is_table_low_quality(cand_df) or cand_df.shape[1] < 2:
                                cand_df = None
                        except Exception:
                            pass
                        if cand_df is not None and not cand_df.empty:
                            df = cand_df
                            df.attrs['label'] = crop_info.get('label', '')
                            df.attrs['table_title'] = crop_info.get('caption', '')
            except Exception as e_txt:
                logger.debug(f"[PDF-Tables] find_tables(strategy='text') 回退跳过: {e_txt}")

    # --- 视觉/OCR 兜底 3: 当 needs_ocr 为真或矢量/word 重建均为空时，调用 RapidTable / Docling / VLM ---
    if df is None or df.empty:
        crop_img = crop_info.get("image")
        if crop_img is None and Image is not None:
            try:
                pix = page.get_pixmap(clip=crop_rect, dpi=max(200, int(crop_dpi)))
                crop_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            except Exception:
                crop_img = None

        # 3a. RapidTable 局部切图结构识别
        if crop_img is not None:
            try:
                try:
                    from .rapid_table_extractor import get_rapid_table_extractor
                except ImportError:
                    from rapid_table_extractor import get_rapid_table_extractor
                rt_ext = get_rapid_table_extractor()
                if rt_ext is not None and rt_ext.is_available():
                    rt_df = rt_ext.extract_table_from_image(crop_img)
                    if rt_df is not None and not rt_df.empty:
                        df = rt_df
                        df.attrs["extractor"] = "rapid_table_crop"
            except Exception as e_rt:
                logger.debug(f"[PDF-Tables] RapidTable 切图兜底提示: {e_rt}")

        p_idx = int(crop_info.get("page_index", 0))
        t_idx = int(crop_info.get("table_index", 0))

        # 3b. IBM Docling (TableFormer) 离线高精度提取兜底（原生与 RapidTable 失败时无条件放行）
        if df is None or df.empty:
            try:
                try:
                    from . import ocr_client as _ocr_mod
                except ImportError:
                    import ocr_client as _ocr_mod
                if hasattr(_ocr_mod, "extract_via_docling"):
                    docling_items = _ocr_mod.extract_via_docling(pdf_path, pages=[p_idx])
                    if docling_items:
                        chosen_docling = None
                        best_ov = 0.0
                        c_area = max(1.0, crop_rect.width * crop_rect.height)
                        for d_item in docling_items:
                            d_box = d_item.get("bbox")
                            d_df = d_item.get("df")
                            if d_df is None or d_df.empty:
                                continue
                            if d_box and len(d_box) >= 4:
                                inter = crop_rect & fitz.Rect(d_box)
                                if not inter.is_empty and inter.width > 0 and inter.height > 0:
                                    ov = (inter.width * inter.height) / c_area
                                    if ov > best_ov:
                                        best_ov = ov
                                        chosen_docling = d_df
                        if chosen_docling is None:
                            valid_d_dfs = [it["df"] for it in docling_items if it.get("df") is not None and not it["df"].empty]
                            if valid_d_dfs:
                                chosen_docling = valid_d_dfs[t_idx] if 0 <= t_idx < len(valid_d_dfs) else valid_d_dfs[0]
                        if chosen_docling is not None and not chosen_docling.empty:
                            df = chosen_docling
                            df.attrs["extractor"] = "docling_crop_fallback"
            except Exception as e_doc:
                logger.debug(f"[PDF-Tables] Docling 切图兜底提示: {e_doc}")

        # 3c. OCR / VLM 云端与多引擎回退（前置结构化引擎均失败时放行兜底）
        if df is None or df.empty:
            try:
                try:
                    from . import ocr_client as _ocr_mod
                except ImportError:
                    import ocr_client as _ocr_mod
                md_text = _ocr_mod.extract_tables_with_fallback(pdf_path, pages=[p_idx])
                if md_text:
                    _parse_fn = globals().get("parse_structured_vlm_content")
                    if _parse_fn is None:
                        try:
                            import table_postprocess
                            _parse_fn = getattr(table_postprocess, "parse_structured_vlm_content", None)
                        except Exception:
                            _parse_fn = None
                    if _parse_fn is not None:
                        ocr_dfs = _parse_fn(md_text)
                        if ocr_dfs:
                            df = ocr_dfs[t_idx] if 0 <= t_idx < len(ocr_dfs) else ocr_dfs[0]
                            df.attrs["extractor"] = "ocr_crop_fallback"
            except Exception as e_ocr:
                logger.debug(f"[PDF-Tables] OCR 切图兜底提示: {e_ocr}")

        if df is not None and not df.empty:
            if not df.attrs.get("label") and crop_info.get("label"):
                df.attrs["label"] = crop_info.get("label", "")
            if not df.attrs.get("table_title") and (caption or crop_info.get("caption")):
                df.attrs["table_title"] = caption or crop_info.get("caption", "")
            df.attrs["page_idx"] = crop_info.get("page_index", 0)

    doc.close()
    return df, caption, footnote


def export_crops_to_excel(
    pdf_path: str,
    output_excel_path: str,
    crops: Optional[List[Dict[str, Any]]] = None,
    pages: Optional[List[int]] = None,
    existing_dfs: Optional[List[pd.DataFrame]] = None,
    skip_labels: Optional[Any] = None,
) -> bool:
    """
    将 DocLayout-YOLO 检测到的所有表格 Crop 重建并保存至 Excel 文件中。

    修复：先收集所有有效 DataFrame，仅当至少有一个非空 df 时才创建 ExcelWriter，
    避免零 sheet 时 writer.close() 抛 IndexError 并在磁盘残留损坏 xlsx。
    支持合并既有表格 (existing_dfs，如在线高保真表格)，防止覆盖丢失。
    """
    if pd is None:
        print("[PDF-Tables] pandas 未安装，跳过原生 Excel 导出。")
        return False

    if crops is None:
        crops = extract_table_crops_from_pdf(pdf_path, pages=pages)

    if not crops and not existing_dfs:
        print("[PDF-Tables] 未提取到有效的表格 Crop 且无既有表格。")
        return False

    try:
        from .common import format_table_label as _fmt_lbl, TABLE_LABEL_RE as _lbl_re
        from .excel_export import make_safe_filename as _safe_fn
    except ImportError:
        from common import format_table_label as _fmt_lbl, TABLE_LABEL_RE as _lbl_re
        from excel_export import make_safe_filename as _safe_fn

    skip_norm = set()
    for s_lbl in (skip_labels or []):
        if not s_lbl:
            continue
        s_str = str(s_lbl).strip()
        skip_norm.add(s_str)
        skip_norm.add(s_str.replace("_", " "))
        skip_norm.add(s_str.replace(" ", "_"))
        for variant in (s_str, s_str.replace("_", " ")):
            fmt_s = _fmt_lbl(variant)
            if fmt_s:
                skip_norm.add(fmt_s)
                skip_norm.add(fmt_s.replace(" ", "_"))
                skip_norm.add(_safe_fn(fmt_s))

    def _matches_skip_label(*candidates: Any) -> bool:
        if not skip_norm:
            return False
        for cand in candidates:
            if not cand:
                continue
            c_str = str(cand).strip()
            if not c_str:
                continue
            if c_str in skip_norm:
                return True
            m = _lbl_re.search(c_str)
            raw_lbl = m.group(0) if m else c_str
            fmt_c = _fmt_lbl(raw_lbl)
            if fmt_c and (fmt_c in skip_norm or _safe_fn(fmt_c) in skip_norm):
                return True
        return False

    # 先收集有效 df，不触碰磁盘
    valid_tables = []  # list of (df, page_index, table_index)
    for i, crop in enumerate(crops or []):
        if _matches_skip_label(crop.get("label"), crop.get("caption")):
            continue
        df, caption, footnote = crop_to_dataframe(pdf_path, crop)
        if df is not None and not df.empty:
            # 附加 caption/footnote 到 attrs
            if not df.attrs.get('table_title') and caption:
                df.attrs['table_title'] = caption
            if not df.attrs.get('label') and crop.get('label'):
                df.attrs['label'] = crop['label']
            if _matches_skip_label(df.attrs.get('label'), df.attrs.get('table_title'), caption):
                print(f"[PDF-Tables] Page {crop['page_index']+1} crop#{i+1} 命中 skip_labels，跳过重复导出")
                continue
            valid_tables.append((df, crop['page_index'], i))
            print(f"[PDF-Tables] Page {crop['page_index']+1} crop#{i+1} -> DataFrame {df.shape}")
        else:
            print(f"[PDF-Tables] Page {crop['page_index']+1} crop#{i+1} -> 空 DataFrame，跳过")

    dfs = list(existing_dfs) if existing_dfs else []
    dfs.extend([item[0] for item in valid_tables])

    if not dfs:
        print("[PDF-Tables] 所有 Crop 重建均为空且无既有表格，不生成 Excel 文件。")
        return False

    if save_tables_to_excel is not None:
        single_file = output_excel_path.lower().endswith('.xlsx')
        return save_tables_to_excel(dfs, output_excel_path, single_file=single_file)

    # 兜底：若无 save_tables_to_excel，则按原生 writer 导出（若路径为目录则追加 tables.xlsx）
    actual_output = output_excel_path
    if not actual_output.lower().endswith('.xlsx'):
        os.makedirs(actual_output, exist_ok=True)
        actual_output = os.path.join(actual_output, "tables.xlsx")

    try:
        writer = pd.ExcelWriter(actual_output, engine="openpyxl")
        for df, page_idx, crop_idx in valid_tables:
            sheet_name = f"Table_{crop_idx+1}_Page_{page_idx+1}"
            df.to_excel(writer, sheet_name=sheet_name, index=False, header=True)
            print(f"[PDF-Tables] 已将 Page {page_idx+1} 表格导出至 Sheet: {sheet_name}")
        writer.close()
        print(f"[PDF-Tables] 成功保存 {len(valid_tables)} 个表格至: {actual_output}")
        return True
    except Exception as e:
        print(f"[PDF-Tables] Excel 写出失败: {e}")
        if os.path.exists(actual_output) and os.path.isfile(actual_output):
            try:
                os.remove(actual_output)
            except Exception:
                pass
        return False
