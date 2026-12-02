"""
table_validator.py - 原生提取/三方投票表格质量与完整性深度检验模块

该模块专门用于在原生三方投票提取完成后，对提取结果进行全面的完整性与质量校验。
涵盖历史上发现的所有异常与潜在边界场景。一旦检验出任何问题或缺陷，直接判定该页/该表不合格，
强制回退由高精 PaddleOCR-VL-1.6 全页结构化识别引擎独立接管提取。
"""

import os
import re
try:
    import pymupdf as fitz
except ImportError:
    import fitz
import pandas as pd
from typing import List, Dict, Any, Tuple, Set, Optional, Union

try:
    from .common import (
        TABLE_LABEL_PATTERN,
        TABLE_LABEL_RE,
        format_table_label,
        canonicalize_table_label_key,
        table_labels_equivalent,
        clean_text,
        clean_latex_and_ocr,
        is_table_low_quality,
        is_font_garbled_dataframe,
        is_metadata_table,
        is_supplementary,
    )
except ImportError:
    from common import (
        TABLE_LABEL_PATTERN,
        TABLE_LABEL_RE,
        format_table_label,
        canonicalize_table_label_key,
        table_labels_equivalent,
        clean_text,
        clean_latex_and_ocr,
        is_table_low_quality,
        is_font_garbled_dataframe,
        is_metadata_table,
        is_supplementary,
    )

AXIS_KEYWORDS = ['watson et al', 'tomkins et al', 'δ34s (‰) vs']
axis_keywords = AXIS_KEYWORDS


def scan_pdf_table_declarations(pdf_path: str) -> Dict[int, List[Dict[str, Any]]]:
    """
    扫描 PDF 每一页中的独立表格标题声明（Caption）与续表声明。
    
    返回: page_idx -> [ {'label': '表1', 'title': '...', 'raw_line': '...', 'is_continuation': bool}, ... ]
    """
    page_declarations = {}
    if not os.path.exists(pdf_path):
        return page_declarations

    trans_fw = str.maketrans('０１２３４５６７８９', '0123456789')

    doc = None
    try:
        doc = fitz.open(pdf_path)
        num_pages = len(doc)
        in_references_section = False
        _ref_heading_re = re.compile(
            r'^\s*(?:\d+(?:\.\d+)*[\.\s]*)?(?:references|bibliography|literature\s+cited|参\s*考\s*文\s*献)\s*[:：]?\s*$',
            re.IGNORECASE,
        )
        _post_ref_heading_re = re.compile(
            r'^\s*(?:(?:appendix(?:\s+[a-z0-9]+)?|supplementary(?:\s+(?:information|material|materials|data|tables?))?|supporting\s+information|附\s*录|附\s*表|补充材料|补充表格)\b|(?:list\s+of\s+)?tables?\s*[:：]?\s*$)',
            re.IGNORECASE,
        )
        _citation_marker_re = re.compile(
            r'(?:\bdoi\s*:|https?://|\bpp\.\s*\d+|\bvol\.\s*\d+|\bet\s+al\.|\(\s*(?:19|20)\d{2}[a-z]?\s*\)|^\s*\[\d+\])',
            re.IGNORECASE,
        )
        for p_idx in range(num_pages):
            page = doc[p_idx]
            text = page.get_text("text")
            if not text or not text.strip():
                continue

            # 目录页前置过滤：仅匹配独立成行的目录标题，严禁用无词边界子串 'contents' 误杀含 "element contents" 的正文页
            # 覆盖硕博论文前部多页目录/插表清单（如 p5-p15），上限按 min(15, max(5, int(num_pages * 0.2))) 自适应放宽
            first_lines = text[:250]
            toc_page_limit = min(15, max(5, int(num_pages * 0.2)))
            if p_idx < toc_page_limit and re.search(
                r'^\s*(?:table\s+of\s+contents|contents|目\s*录|插表目录|插表清单|表格目录|表格清单|附表清单|list\s+of\s+tables)\s*$',
                first_lines,
                re.IGNORECASE | re.MULTILINE,
            ):
                continue

            lines = text.split('\n')
            page_caps = []

            for idx_l, line in enumerate(lines):
                line_clean = line.strip().replace('\xa0', ' ').replace('\u3000', ' ').translate(trans_fw)
                if not line_clean:
                    continue

                # 排除目录行（末尾带省略号与页码，如 "Table 1 ...... 12"）
                if re.search(r'(?:\.{3,}|…{2,})\s*\d+\s*$', line_clean):
                    continue

                # 检测独立成行的参考文献标题（跨页维持状态，遇到附录/补充表标题时恢复）
                if p_idx >= int(num_pages * 0.6) and _ref_heading_re.match(line_clean):
                    in_references_section = True
                    continue

                if in_references_section:
                    # 显式附录/补充材料小节标题，离开参考文献区
                    if _post_ref_heading_re.match(line_clean) and not _citation_marker_re.search(line_clean):
                        in_references_section = False
                    else:
                        # 若同页或后续直接出现非文献引用格式的附录/补充表格声明（如 Table S1 / Table A1 / 附表1），退出参考文献区
                        m_app_tbl = re.match(
                            r'^[ \t]*(?:(?:Supplementary|Supporting|Extended\s+Data|Appendix)\s+Table|Table\s+[SA]\d+|附\s*表|附录表|补充表)\b',
                            line_clean,
                            re.IGNORECASE,
                        )
                        if m_app_tbl and not _citation_marker_re.search(line_clean):
                            in_references_section = False
                        else:
                            continue

                # 1. 检查续表声明（续表、续表1、表1（续）、表1（续一）、Table 1 (continued)、Table 1 (cont.)、Table 2 Continued、cont'd、续上表等）
                cont_pattern = (
                    r'(?:续表|续附表|续前表|续上表|接上表|接上页|'
                    r'（续[一二三四五六七八九十0-9]*）|\(续[一二三四五六七八九十0-9]*\)|'
                    r'（续表）|\(续表\)|（续上表）|\(续上表\)|（续前表）|\(续前表\)|（接上表）|\(接上表\)|'
                    r'（cont(?:inued|\.|\'d)?(?:\s*\d+)?\)|\(cont(?:inued|\.|\'d)?(?:\s*\d+)?\)|'
                    r'\bContinued\b|\bcontinued\b|\bcont\'?d\b|\bcont\.?\b(?:\s*\d+)?|'
                    r'\b续\b(?:\s*[0-9一二三四五六七八九十]+)?)'
                )
                is_cont = bool(re.search(r'^(?:' + cont_pattern + r'|Continued\s+Table)', line_clean, re.IGNORECASE))
                if not is_cont:
                    m_prefix = re.match(r'^[ \t]*(' + TABLE_LABEL_PATTERN + r')[ \t\.\:：,\-—–]*(.*)', line_clean, re.IGNORECASE)
                    if m_prefix:
                        after_lbl = m_prefix.group(2).strip()
                        if re.search(cont_pattern, after_lbl, re.IGNORECASE):
                            is_cont = True

                if is_cont:
                    m_lbl = TABLE_LABEL_RE.search(line_clean)
                    lbl = format_table_label(m_lbl.group(0)) if m_lbl else "续表"
                    page_caps.append({
                        'label': lbl,
                        'title': line_clean,
                        'raw_line': line_clean,
                        'is_continuation': True,
                    })
                    continue

                # 2. 检查正规表标题
                m = re.match(r'^[ \t]*(' + TABLE_LABEL_PATTERN + r')([ \t\.\:：,\-—–]*)(.*)', line_clean, re.IGNORECASE)
                if m:
                    raw_lbl = m.group(1).strip()
                    sep_part = m.group(2)
                    title_part = m.group(3).strip()

                    # 排除目录和特殊谓语引导 (Table of contents, Table of figures, Table shows, etc.)
                    if re.match(r'^(?:of\s+contents|of\s+figures|of\s+tables|shows|lists|contains|presents)\b', title_part, re.IGNORECASE):
                        continue
                    # 排除上一行明确以 "reported in / shown in / listed in / see" 结尾而折行的空标题表号引用，
                    # 同时避免误杀双栏左栏末尾单词 "in" 紧邻右栏正规 "TABLE 8." 的情况
                    if idx_l > 0 and not title_part and not raw_lbl.isupper():
                        _prev_clean = re.sub(r'\s+', ' ', lines[idx_l - 1]).strip()
                        if re.search(r'\b(?:see|(?:listed|shown|given|reported|summarized|presented)\s+in)$', _prev_clean, re.IGNORECASE):
                            continue
                    # 排除句首即完整叙事句的英文正文引用 (如 "These samples were collected from outcrops...")
                    if re.match(r'^(?:These|This|Those|They|We|Our|It|However|Furthermore|Moreover)\b.*\b(?:were|was|are|is|have|had|can|could|may|showed|indicated|collected|analyzed)\b', title_part, re.IGNORECASE):
                        continue

                    # 排除正文引用（如 "如表1所示"、"在表1中"、"由表1可知"），但保留仅以句号结尾或后接表注/单位的中文规范表标题
                    title_no_brackets = re.sub(r'（.*?）|\(.*?\)', '', title_part)
                    if any(p in title_no_brackets for p in ['！', '？', '!', '?']):
                        continue
                    if '。' in title_no_brackets:
                        before_dot, after_dot = title_no_brackets.split('。', 1)
                        after_clean = re.sub(r'[；;,\s]+', '', after_dot)
                        if after_clean and not re.match(
                            r'^(?:注|备注|说明|其中|单位|数据来源|资料来源|Note|Notes|\*)\s*[:：]?',
                            after_dot.strip(),
                            re.IGNORECASE,
                        ):
                            continue
                        if re.search(r'(?:所示|可知|可见|看出|表明|显示|如下|为此|因此|列出了|给出了|汇总了)$', before_dot.strip()):
                            continue
                    # 注意：单字助词/介词 ('中','为','是','由') 仅在紧贴表号无分隔符（如 "表1中列出"、"表1为..."）
                    # 或明确构成正文引用短语（如 "表1 中的数据"）时排除，严禁误杀 "表3 中国..."、"表1 中生代..." 等正规中文表题
                    if any(title_part.startswith(p) for p in [')', '）', ';', '；', ',', '，', '可以', '所示', '可知', '看出', '见', '综合表达', '显示', '表明', '在中', '对于', '根据', '列出了', '给出了', '汇总了', '统计了', '总结了', '展示了', '反映了', '提供了', '对比了', '分析了', 'shown', 'listed', 'summarized']):
                        continue
                    if not sep_part and any(title_part.startswith(p) for p in ['中', '为', '是', '由']):
                        continue
                    if re.match(r'^中(?:的|所|列|给|可|显|表|汇|统|展|反|提|包|含|各|[，。；,\s]|$)', title_part):
                        continue
                    # 排除跨行括号引用残片（如 "(see ... \n Table 2–3; Fig. 5), precluding..."）
                    _tp_head = title_part[:45]
                    if ')' in _tp_head and ('(' not in _tp_head or _tp_head.find(')') < _tp_head.find('(')):
                        continue
                    if '）' in _tp_head and ('（' not in _tp_head or _tp_head.find('）') < _tp_head.find('（')):
                        continue
                    if any(title_part.endswith(p) for p in ['所示', '可以看出', '表明', '可知', '见表', '来自表', '列入表', 'shown in', 'listed in']):
                        continue
                    # 排除英文多句叙事正文误匹配与行尾介词连字符残片（如 "All samples were... . The data in-"）
                    if re.search(r'\b(?:in|of|on|from|to|with|for|by|as)-$', title_part.strip(), re.IGNORECASE):
                        continue
                    if re.search(r'\.\s+[A-Z]', title_no_brackets):
                        _en_before, _en_after = title_no_brackets.split('.', 1)
                        _en_after_s = _en_after.strip()
                        _is_note_tail = bool(re.match(r'^(?:Note|Notes|Source|Continued|Abbreviations|All\s+values|Data|Values|Units?|BDL|n\.d\.|\*)', _en_after_s, re.IGNORECASE))
                        _has_prose_verb = bool(re.search(r'\b(?:were|was|are|is|has|have|had|can|could|may|might|will|shall|showed|indicated|discussed|described|illustrated|summarized|presented)\b', _en_before, re.IGNORECASE))
                        _starts_prose = bool(re.match(r'^(?:These|This|We|Our|They|It|However|Furthermore|Moreover|In\s+(?:this|addition)|As\s+(?:shown|seen|noted))\b', _en_after_s))
                        if (not _is_note_tail) and (_has_prose_verb or _starts_prose):
                            continue
                    if re.match(r'^(?:are|is|was|were|can|may|show|shows|shown|listed|summarized|presented|described|reported|discussed)\b', title_part.strip(), re.IGNORECASE):
                        continue

                    if title_part.endswith('。'):
                        title_part = title_part.rstrip('。 ')

                    # 支持跨行标题前瞻
                    if not title_part and idx_l + 1 < len(lines):
                        next_l = lines[idx_l + 1].strip().replace('\xa0', ' ').replace('\u3000', ' ').translate(trans_fw)
                        if not re.search(r'^(?:表|Table|图|Fig|\d+\.)', next_l) and len(next_l) < 160 and not any(p in next_l for p in ['。', '；', '！', '？', '!']):
                            title_part = next_l

                    lbl = format_table_label(raw_lbl)
                    full_title = f"{lbl} {title_part}".strip() if title_part else lbl
                    full_title = clean_latex_and_ocr(full_title)

                    # 双语同页表题去重（如中文期刊同页同时印有 "表3 ..." 与 "Table 3 ..."，或 "表3.13" 与 "Table 3.13"）
                    new_canon = canonicalize_table_label_key(lbl)
                    merged_bilingual = False
                    if new_canon is not None:
                        for prev_cap in page_caps:
                            if prev_cap.get('is_continuation'):
                                continue
                            prev_lbl = prev_cap.get('label', '')
                            if canonicalize_table_label_key(prev_lbl) == new_canon:
                                aliases = prev_cap.setdefault('aliases', [])
                                if lbl and lbl != prev_lbl and lbl not in aliases:
                                    aliases.append(lbl)
                                # 若前序为英文而当前为中文，以中文表号为主标签并保留英文别名
                                if not re.search(r'[\u4e00-\u9fa5]', prev_lbl) and re.search(r'[\u4e00-\u9fa5]', lbl):
                                    if prev_lbl and prev_lbl not in aliases:
                                        aliases.append(prev_lbl)
                                    prev_cap['label'] = lbl
                                    prev_cap['title'] = full_title
                                merged_bilingual = True
                                break

                    if not merged_bilingual:
                        page_caps.append({
                            'label': lbl,
                            'title': full_title,
                            'raw_line': line_clean,
                            'is_continuation': False,
                        })

            if page_caps:
                page_declarations[p_idx] = page_caps
    except Exception:
        pass
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass

    return page_declarations


def _validate_native_table_dataframe_raw(df: pd.DataFrame, page_idx: int) -> Tuple[bool, str]:
    """对当前 DataFrame 状态执行 6 项原生质量检验。"""
    if df is None or df.empty:
        return False, "表格为空或 DataFrame 为 None"

    # 1. 基础尺寸检验（支持 1 行表/单行汇总表/键值表）
    if df.shape[0] < 1 or df.shape[1] < 1:
        return False, f"表格尺寸异常 ({df.shape[0]}行 × {df.shape[1]}列)，无法构成有效数据矩阵"

    # 2. 检查是否为字体编码损坏/ASCII 偏移乱码或低质量损坏表
    if is_font_garbled_dataframe(df):
        return False, "检测到原生字体编码损坏或 ASCII 偏移乱码"

    if is_table_low_quality(df):
        return False, "触发通用低质量/坏损表规则 (正文污染、列切分断裂或严重稀疏)"

    # 3. 检查是否为元数据/参考文献/版权信息
    if is_metadata_table(df):
        return False, "判定为论文元数据、作者简介、插图图注或参考文献列表"

    # 4. 空列与破碎列检验（原生提取最常见问题：因空白间距估计错误产生的假性空列）
    empty_col_count = 0
    single_char_col_count = 0
    for c in range(df.shape[1]):
        col_vals = [str(df.iat[r, c]).strip() for r in range(df.shape[0]) if str(df.iat[r, c]).strip() not in ['', 'nan', 'none', 'None']]
        if len(col_vals) == 0:
            empty_col_count += 1
        elif all(len(v) <= 1 for v in col_vals) and len(col_vals) >= 3:
            single_char_col_count += 1

    if df.shape[1] > 3 and empty_col_count >= 2:
        return False, f"存在 {empty_col_count} 个完全空白列，列切分严重受损"

    if single_char_col_count >= 2 and df.shape[1] <= 6 and df.shape[0] >= 3:
        return False, f"存在 {single_char_col_count} 个单字符碎片列，疑似竖排文字被切碎"

    # 5. 图表坐标轴/散点图残片深度检测
    all_text = " ".join(str(v) for v in df.values.flatten() if v is not None and str(v) != 'nan').lower()
    axis_keywords = AXIS_KEYWORDS
    if any(kw in all_text for kw in axis_keywords) and df.shape[0] <= 15:
        return False, "检测到图表/坐标轴刻度残留特征 (散点图/相图误识别)"

    # 6. 表头有效性检测（表头不能整行全为 NaN 或全是未命名无意义列）
    header_strs = [str(c).strip() for c in df.columns]
    unnamed_cnt = sum(
        1
        for c in header_strs
        if not c
        or c.isdigit()
        or bool(re.match(r'^(?:Unnamed(?:\s*[:_]\s*\d+)?|Col(?:umn)?[_\s]*\d+)$', c, re.IGNORECASE))
    )
    if unnamed_cnt == len(header_strs) and df.shape[0] <= 3:
        return False, "表头完全未识别且行数过少，属于残片"

    return True, "合格"


def validate_native_table_dataframe(df: pd.DataFrame, page_idx: int) -> Tuple[bool, str]:
    """
    深度检验单个原生提取出的 DataFrame 数据结构与内容完整性。
    若原始 DataFrame 因未提升表头、含空白占位列或尾注行而未通过初检，
    先尝试通过 postprocess_dataframe 清洗修复后再做终判，避免可修复真表被过早误杀。
    
    返回 (is_valid, failure_reason)
    """
    ok, reason = _validate_native_table_dataframe_raw(df, page_idx)
    if ok or df is None or df.empty or is_font_garbled_dataframe(df):
        return ok, reason

    try:
        try:
            from .table_postprocess import postprocess_dataframe
        except ImportError:
            from table_postprocess import postprocess_dataframe
        cleaned = postprocess_dataframe(df.copy())
        if cleaned is not None and not cleaned.empty and cleaned.shape[0] >= 1 and cleaned.shape[1] >= 2:
            ok_clean, _ = _validate_native_table_dataframe_raw(cleaned, page_idx)
            if ok_clean:
                return True, "合格 (经后处理清洗修复)"
    except Exception:
        pass

    return ok, reason

validate_table_structure = validate_native_table_dataframe


def validate_native_extraction_pipeline(
    native_results: List[Dict[str, Any]],
    pdf_path: str,
    target_pages: List[int],
    vote_summary: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Set[int], List[str]]:
    """
    全流程原生提取综合检验总控模块。
    
    检验项：
    1. 单表数据质量与坏损检验 (validate_native_table_dataframe)；
    2. 页级标题与表数匹配检验 (Page-level caption count vs extracted count)；
    3. 全文献表号连续性与缺失检验 (Table sequence completeness)；
    4. 跨页续表完整性检验 (Continuation table validation)；
    5. 三方投票一致性与低置信度页面检验 (Low confidence fallback)。
    
    返回:
    - valid_native_results: 通过检验的合格原生表格
    - pages_requiring_ocr: 检验失败、必须由 PaddleOCR-VL 接管的页面集合
    - validation_logs: 详细检验日志
    """
    validation_logs = []
    valid_native_results = []
    pages_requiring_ocr = set()

    # 1. 扫描 PDF 全文的真实表标题声明
    page_declarations = scan_pdf_table_declarations(pdf_path)
    all_declared_labels = []
    label_to_declared_page = {}
    for p, decls in page_declarations.items():
        for d in decls:
            if not d.get('is_continuation'):
                lbl = d['label']
                all_declared_labels.append(lbl)
                if lbl not in label_to_declared_page:
                    label_to_declared_page[lbl] = p

    validation_logs.append(f"→ [验证模块] PDF 全文检测到 {len(all_declared_labels)} 个表格标题声明: {all_declared_labels}")

    # 2. 逐一检验原生提取的单个 DataFrame
    page_to_valid_tables = {}
    for r in native_results:
        df = r.get('df')
        p_idx = r.get('page_idx', df.attrs.get('page_idx', 0) if df is not None else 0)
        
        ok, reason = _validate_native_table_dataframe_raw(df, p_idx)
        if not ok and df is not None and not df.empty and not is_font_garbled_dataframe(df):
            try:
                try:
                    from .table_postprocess import postprocess_dataframe
                except ImportError:
                    from table_postprocess import postprocess_dataframe
                cleaned = postprocess_dataframe(df.copy())
                if cleaned is not None and not cleaned.empty and cleaned.shape[0] >= 1 and cleaned.shape[1] >= 2:
                    ok_c, _ = _validate_native_table_dataframe_raw(cleaned, p_idx)
                    if ok_c:
                        r['df'] = cleaned
                        df = cleaned
                        ok = True
                        reason = "合格 (经后处理清洗修复)"
            except Exception:
                pass
        if not ok:
            validation_logs.append(f"  ❌ Page {p_idx + 1} 原生表格检验未通过: {reason} → 标记重走 PaddleOCR-VL")
            pages_requiring_ocr.add(p_idx)
        else:
            valid_native_results.append(r)
            if p_idx not in page_to_valid_tables:
                page_to_valid_tables[p_idx] = []
            page_to_valid_tables[p_idx].append(r)

    # 3. 检验页级声明与提取表数匹配
    for p_idx in target_pages:
        decls = page_declarations.get(p_idx, [])
        non_cont_decls = [d for d in decls if not d.get('is_continuation')]
        extracted_tables = page_to_valid_tables.get(p_idx, [])
        
        if len(non_cont_decls) > 0:
            if len(extracted_tables) < len(non_cont_decls):
                validation_logs.append(f"  ❌ Page {p_idx + 1} 声明了 {len(non_cont_decls)} 个表格，但原生仅提取到 {len(extracted_tables)} 个 (可能存在漏表或多表粘连) → 标记重走 PaddleOCR-VL")
                pages_requiring_ocr.add(p_idx)

        # 检查续表声明页
        cont_decls = [d for d in decls if d.get('is_continuation')]
        if len(cont_decls) > 0:
            # 续表所在页必须纳入 OCR，以保证跨页续表能够无损缝合
            validation_logs.append(f"  ℹ️ Page {p_idx + 1} 检测到续表声明 → 确保纳入 OCR 连续块")
            pages_requiring_ocr.add(p_idx)
            # 前一页也一同纳入保证上下文
            if p_idx - 1 >= 0:
                pages_requiring_ocr.add(p_idx - 1)

    # 4. 检验文献全局表号连续性与空间匹配（兼容中英文双语与中文数字规范键等价匹配）
    extracted_labels = set()
    extracted_canon_keys = set()
    bound_table_ids = set()
    declared_canon_keys = {k for lbl in all_declared_labels if (k := canonicalize_table_label_key(lbl)) is not None}
    for r in valid_native_results:
        df = r.get('df')
        lbl = (df.attrs.get('label') if df is not None and hasattr(df, 'attrs') else None) or r.get('label')
        if lbl:
            fmt_lbl = format_table_label(lbl)
            if fmt_lbl:
                extracted_labels.add(fmt_lbl)
                ck = canonicalize_table_label_key(fmt_lbl)
                if ck is not None:
                    extracted_canon_keys.add(ck)
                if fmt_lbl in all_declared_labels or (ck is not None and ck in declared_canon_keys):
                    bound_table_ids.add(id(r))

    for lbl in all_declared_labels:
        lbl_ck = canonicalize_table_label_key(lbl)
        if lbl not in extracted_labels and (lbl_ck is None or lbl_ck not in extracted_canon_keys):
            decl_p = label_to_declared_page.get(lbl, 0)
            decl_info = next((d for d in page_declarations.get(decl_p, []) if format_table_label(d.get('label')) == lbl), None)
            decl_title = (decl_info.get('title') or "") if decl_info else ""

            # 容错：若 declared_page 上已提取到有效表格且该表未分配冲突表号，尝试自动绑定
            matched_on_page = False
            for r in valid_native_results:
                if id(r) in bound_table_ids:
                    continue
                df = r.get('df')
                r_p = r.get('page_idx', df.attrs.get('page_idx') if df is not None and hasattr(df, 'attrs') else None)
                if r_p == decl_p:
                    r_lbl = (df.attrs.get('label') if df is not None and hasattr(df, 'attrs') else None) or r.get('label')
                    r_fmt = format_table_label(r_lbl) if r_lbl else ""
                    # 如果已有标签且属于其他已被声明的表号，严禁覆盖抢夺！
                    if r_fmt and (r_fmt in all_declared_labels or canonicalize_table_label_key(r_fmt) in declared_canon_keys) and not table_labels_equivalent(r_fmt, lbl):
                        continue

                    # 检查标题相似度或直接未分配明确表号
                    r_title = (df.attrs.get('table_title') if df is not None and hasattr(df, 'attrs') else None) or r.get('table_title', '')
                    title_match = bool(decl_title and r_title and (decl_title in r_title or r_title in decl_title))

                    # 若该页只有一个候选表或标题匹配或未命名，进行安全绑定
                    if not r_fmt or title_match or table_labels_equivalent(r_fmt, lbl) or (r_fmt not in all_declared_labels and canonicalize_table_label_key(r_fmt) not in declared_canon_keys):
                        if df is not None and hasattr(df, 'attrs'):
                            df.attrs['label'] = lbl
                            if decl_title and not df.attrs.get('table_title'):
                                df.attrs['table_title'] = decl_title
                        r['label'] = lbl
                        extracted_labels.add(lbl)
                        bound_table_ids.add(id(r))
                        matched_on_page = True
                        validation_logs.append(f"  ℹ️ Page {decl_p + 1} 成功将原生提取表格绑定至声明表号 [{lbl}]")
                        break
            if not matched_on_page:
                validation_logs.append(f"  ❌ 缺失声明表号 [{lbl}] (所在页: Page {decl_p + 1}) → 标记重走 PaddleOCR-VL")
                pages_requiring_ocr.add(decl_p)

    # 5. 整合三方投票的低置信度页面
    low_confidence_pages = vote_summary.get('low_confidence_pages', set())
    if low_confidence_pages:
        for p in low_confidence_pages:
            validation_logs.append(f"  ⚠️ Page {p + 1} 三方投票分歧较大/低置信度 → 标记重走 PaddleOCR-VL")
            pages_requiring_ocr.add(p)

    # 6. 未提取到任何有效表格但属于候选表格页的页面 (涵盖无标题表、全图表与独立视觉表页)
    for p_idx in target_pages:
        if p_idx not in page_to_valid_tables:
            if p_idx in page_declarations:
                validation_logs.append(f"  ❌ Page {p_idx + 1} 含有表格声明但未获得任何有效原生表格 → 标记重走 PaddleOCR-VL")
            else:
                validation_logs.append(f"  ❌ Page {p_idx + 1} 为候选表格页但未获得任何有效原生表格 → 标记重走 PaddleOCR-VL")
            pages_requiring_ocr.add(p_idx)

    # 7. 扩展跨页上下文（连续 block 处理）
    if pages_requiring_ocr:
        try:
            with fitz.open(pdf_path) as doc:
                num_pages = len(doc)
            expanded_ocr_pages = set(pages_requiring_ocr)
            for p in list(pages_requiring_ocr):
                # 检查后序页是否有续表
                for offset in range(1, 4):
                    next_p = p + offset
                    if next_p < num_pages:
                        if next_p in page_declarations:
                            for d in page_declarations[next_p]:
                                if d.get('is_continuation'):
                                    expanded_ocr_pages.add(next_p)
            pages_requiring_ocr = expanded_ocr_pages
        except Exception:
            pass

    validation_logs.append(f"→ [验证模块完成] 判定合格原生表格: {len(valid_native_results)} 个, 必须由 PaddleOCR-VL 接管页面: {[p+1 for p in sorted(pages_requiring_ocr)]}")
    return valid_native_results, pages_requiring_ocr, validation_logs


_FULLWIDTH_NUM_TRANS = str.maketrans({
    '０': '0', '１': '1', '２': '2', '３': '3', '４': '4',
    '５': '5', '６': '6', '７': '7', '８': '8', '９': '9',
    '．': '.', '－': '-', '−': '-', '﹣': '-', '＋': '+', '，': ',',
})


def _extract_numeric_tokens(text_or_cell: Any) -> List[str]:
    """从文本或单元格值中提取规范化的数字字符串列表（支持全角数字、空格裂分小数、科学计数法、去除千分位逗号、数字区间平展）。"""
    if text_or_cell is None:
        return []
    s = str(text_or_cell).strip()
    if not s or s.lower() in ('nan', 'none', '-', '—', '–', '/'):
        return []
    s = s.translate(_FULLWIDTH_NUM_TRANS)
    # 合并 PDF/OCR 中被空格裂分的小数点（如 "0. 8908" / "10 . 4" -> "0.8908" / "10.4"）
    s = re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.', s)
    # 去除千分位逗号，如 1,234.56 -> 1234.56 (使用零宽断言避免重叠匹配跳过)
    s_clean = re.sub(r'(?<=\d),(?=\d)', '', s)
    # 将数字之间的区间连字符 (10-20, 10–20, 10~20, 10至20) 平展为空格分隔的独立数值
    s_clean = re.sub(r'(?<=\d)\s*[-–~至到]\s*(?=\d)', ' ', s_clean)
    tokens = re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', s_clean)
    normalized = []
    for t in tokens:
        try:
            val = float(t)
            normalized.append(f"{val:g}")
        except Exception:
            normalized.append(t)
    return normalized


def verify_table_numeric_integrity(
    df: pd.DataFrame,
    pdf_path: str,
    page_idx: int,
    bbox: Optional[Union[List[float], Tuple[float, ...]]] = None,
    min_match_ratio: float = 0.7,
    min_recall: float = 0.5,
    coord_format: Optional[str] = None,
) -> Tuple[bool, Dict[str, Any]]:
    """
    针对表格提取结果的本地质量与数值一致性门禁 (Local Quality & Numeric Integrity Gate)。
    
    核心机制：
    1. 旋转感知的坐标反投影：使用 fitz.Rect(bbox) * page.derotation_matrix + cropbox offset 准确定位 PDF 文本流；
    2. 损坏矢量字库与私有编码安全旁路：检测 [\uf000-\uf8ff] 或 \ufffd，遇乱码字库时无条件信任视觉/OCR 结果，跳过拒绝；
    3. 数值双向多重集 (Bidirectional Bag-of-Numbers) 比对：不仅检验提取结果中的数字是否源自 PDF 原文 (precision)，
       更核验 PDF 对应区域内的数字是否被大面积遗漏或截断 (recall)；
    4. 明确区分 'passed' (通过), 'failed' (失败), 'unverified' (无法验证，如无文本层或空区域) 状态，
       杜绝空白文本层在提取到数据时被盲目当成通过。
    """
    if df is None or df.empty:
        return False, {
            "is_valid": False,
            "status": "failed",
            "match_ratio": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "reason": "empty_dataframe",
            "matched_count": 0,
            "total_df_count": 0,
            "pdf_num_count": 0,
            "font_corrupted": False,
        }

    # 从 df.attrs 补充 bbox 与 page_idx
    if bbox is None and hasattr(df, 'attrs'):
        bbox = df.attrs.get('bbox')
    if page_idx is None and hasattr(df, 'attrs'):
        page_idx = df.attrs.get('page_idx', 0)

    if not os.path.exists(pdf_path):
        return False, {
            "is_valid": False,
            "status": "unverified",
            "match_ratio": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "reason": "pdf_not_found_skipped",
            "matched_count": 0,
            "total_df_count": 0,
            "pdf_num_count": 0,
            "font_corrupted": False,
        }

    pdf_text = ""
    doc = None
    converted_bbox = None
    try:
        doc = fitz.open(pdf_path)
        if page_idx < 0 or page_idx >= len(doc):
            return False, {
                "is_valid": False,
                "status": "unverified",
                "match_ratio": 0.0,
                "precision": 0.0,
                "recall": 0.0,
                "reason": "page_idx_out_of_bounds",
                "matched_count": 0,
                "total_df_count": 0,
                "pdf_num_count": 0,
                "font_corrupted": False,
            }
        page = doc[page_idx]

        # 1. 旋转感知的坐标反投影 (Rotation-aware coordinate de-projection)
        if bbox and len(bbox) >= 4:
            bx0, by0, bx1, by1 = bbox[:4]
            orig_bx0, orig_by0, orig_bx1, orig_by1 = bx0, by0, bx1, by1
            w, h = page.rect.width, page.rect.height

            # 坐标系归一化单位判断与统一转换：
            # 1) 0..1 归一化坐标
            # 2) MinerU content_list 0..1000 归一化坐标 (明确按结果格式转换，不能凭数值范围猜测)
            is_norm_1000 = False
            if coord_format in ("norm_1000", "mineru_1000", "1000"):
                is_norm_1000 = True
            elif coord_format in ("points", "pt"):
                is_norm_1000 = False
            elif df is not None and hasattr(df, "attrs"):
                b_fmt = df.attrs.get("bbox_format") or df.attrs.get("coord_format")
                if b_fmt in ("norm_1000", "mineru_1000", "1000"):
                    is_norm_1000 = True
                elif b_fmt in ("points", "pt"):
                    is_norm_1000 = False
                elif df.attrs.get("extractor") in ("mineru_api", "mineru_cli"):
                    is_norm_1000 = True

            if 0 <= bx0 <= 1 and 0 <= bx1 <= 1 and 0 <= by0 <= 1 and 0 <= by1 <= 1 and (bx1 - bx0 < 1.0 or by1 - by0 < 1.0):
                bx0, bx1 = bx0 * w, bx1 * w
                by0, by1 = by0 * h, by1 * h
            elif is_norm_1000:
                norm_bx0, norm_bx1 = (bx0 / 1000.0) * w, (bx1 / 1000.0) * w
                norm_by0, norm_by1 = (by0 / 1000.0) * h, (by1 / 1000.0) * h

                bx0, bx1 = norm_bx0, norm_bx1
                by0, by1 = norm_by0, norm_by1

                # 若原始坐标已完全落在当前页面尺寸范围内 (如部分测试用例或缓存已存为 pt 坐标)，
                # 需核对 norm_1000 与原始 pt 坐标在页面实际数字文本上的吻合度，优先采纳数据吻合度更高的区域
                if orig_bx1 <= w and orig_by1 <= h and df is not None and hasattr(df, "values"):
                    df_tokens = []
                    for v in df.values.flatten():
                        df_tokens.extend(_extract_numeric_tokens(v))
                    if df_tokens:
                        from collections import Counter
                        df_c = Counter(df_tokens)

                        r_norm = fitz.Rect(norm_bx0, norm_by0, norm_bx1, norm_by1).normalize()
                        norm_text = page.get_text("text", clip=r_norm)
                        n_tokens = []
                        for line in norm_text.splitlines():
                            n_tokens.extend(_extract_numeric_tokens(line))
                        norm_match = sum((df_c & Counter(n_tokens)).values())

                        r_pt = fitz.Rect(orig_bx0, orig_by0, orig_bx1, orig_by1).normalize()
                        pt_text = page.get_text("text", clip=r_pt)
                        pt_tokens = []
                        for line in pt_text.splitlines():
                            pt_tokens.extend(_extract_numeric_tokens(line))
                        pt_match = sum((df_c & Counter(pt_tokens)).values())

                        if pt_match > norm_match:
                            bx0, by0, bx1, by1 = orig_bx0, orig_by0, orig_bx1, orig_by1

            converted_bbox = [round(float(bx0), 2), round(float(by0), 2), round(float(bx1), 2), round(float(by1), 2)]
            rect = fitz.Rect(bx0, by0, bx1, by1)
            if hasattr(page, "derotation_matrix"):
                rect = rect * page.derotation_matrix
            rect = rect.normalize()

            # 优先尝试旋转反投影区域
            pdf_text = page.get_text("text", clip=rect)

            # 若反投影区域未取到文本，且存在非零 CropBox 偏移，尝试加入 CropBox 偏移 (防止视觉坐标系原点为 CropBox 相对原点)
            cb = getattr(page, "cropbox", None)
            if not pdf_text.strip() and cb is not None and (cb.x0 != 0 or cb.y0 != 0):
                rect_cb = fitz.Rect(rect.x0 + cb.x0, rect.y0 + cb.y0, rect.x1 + cb.x0, rect.y1 + cb.y0).normalize()
                text_cb = page.get_text("text", clip=rect_cb)
                if text_cb.strip():
                    pdf_text = text_cb
                    rect = rect_cb

            # 若仍未取到文本且页面存在旋转，兜底尝试原始未旋转 Rect (防止输入坐标原本就是未旋转的绝对坐标)
            if not pdf_text.strip() and getattr(page, "rotation", 0) != 0:
                raw_rect = fitz.Rect(bx0, by0, bx1, by1).normalize()
                fallback_text = page.get_text("text", clip=raw_rect)
                if fallback_text.strip():
                    pdf_text = fallback_text
                    rect = raw_rect
        else:
            pdf_text = page.get_text("text")

    except Exception as e_pdf:
        return False, {
            "is_valid": False,
            "status": "unverified",
            "match_ratio": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "reason": f"pdf_read_error_skipped: {e_pdf}",
            "matched_count": 0,
            "total_df_count": 0,
            "pdf_num_count": 0,
            "font_corrupted": False,
        }
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass

    _ext_name = str(df.attrs.get('extractor', '') or '').lower() if hasattr(df, 'attrs') else ''
    _is_text_layer_ext = _ext_name in (
        'find_tables', 'pdfplumber', 'camelot', 'camelot_lattice', 'camelot_stream',
        'pymupdf4llm', 'text_alignment', 'pdf_inspector', 'pdf_inspector_structure', 'gmft',
    )
    if _is_text_layer_ext and is_font_garbled_dataframe(df):
        return False, {
            "is_valid": False,
            "status": "failed",
            "font_corrupted": True,
            "reason": "text_layer_font_garbled",
            "match_ratio": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "matched_count": 0,
            "total_df_count": 0,
            "pdf_num_count": 0,
        }

    # 2. 局部损坏矢量字库与私有编码/控制字符安全旁路 (Private-use / Replacement / C0 control characters)
    _pua_repl_chars = re.findall(r'[\uf000-\uf8ff\ufffd]', pdf_text)
    _c0_ctrl_chars = re.findall(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', pdf_text)
    corrupted_chars = _pua_repl_chars if _pua_repl_chars else (_c0_ctrl_chars if len(_c0_ctrl_chars) >= 2 else [])
    if corrupted_chars:
        print(f"[Validator] 检测到 PDF 矢量文本层包含私有区/控制字符坏损编码 (共 {len(corrupted_chars)} 个，如 U+{ord(corrupted_chars[0]):04X})，矢量字体映射损坏。启动视觉保真信任旁路，跳过数值拒绝。")
        return True, {
            "is_valid": True,
            "status": "passed",
            "font_corrupted": True,
            "reason": "trusted_visual_due_to_broken_font",
            "corrupted_char_count": len(corrupted_chars),
            "match_ratio": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "matched_count": 0,
            "total_df_count": 0,
            "pdf_num_count": 0,
        }

    # 3. 提取数字多重集 (Bag-of-Numbers)
    # 使用 df.values.flatten() 避免重名列时 df[col] 返回二维 DataFrame 导致只遍历出列名的 bug
    cell_nums = []
    for val in df.values.flatten():
        cell_nums.extend(_extract_numeric_tokens(val))

    header_nums = []
    col_strs = [str(col).strip() for col in df.columns]
    is_default_seq_cols = (
        isinstance(df.columns, pd.RangeIndex)
        or col_strs == [str(i) for i in range(len(col_strs))]
        or col_strs == [str(i) for i in range(1, len(col_strs) + 1)]
    )
    if not is_default_seq_cols:
        for col_str in col_strs:
            if not re.match(r'^(?:Unnamed:\s*\d+|Unnamed.*|Col_?\d+|Column_?\d+)$', col_str, re.IGNORECASE):
                header_nums.extend(_extract_numeric_tokens(col_str))

    pdf_nums = _extract_numeric_tokens(pdf_text)
    total_pdf_count = len(pdf_nums)

    from collections import Counter
    pdf_counter = Counter(pdf_nums)
    cell_counter = Counter(cell_nums)
    rem_pdf = pdf_counter - (cell_counter & pdf_counter)
    matched_header_counter = Counter(header_nums) & rem_pdf

    if cell_nums:
        # 将表头中与原文吻合的数字（或独立纯数字表头）纳入 df_nums，既防止首行数据被提升为表头后丢分，又避免测试用合成列名 Val1/Val2 无端拉低 precision
        df_nums = list(cell_nums)
        for h_tok, cnt in matched_header_counter.items():
            df_nums.extend([h_tok] * cnt)
    else:
        df_nums = list(header_nums)

    total_df_count = len(df_nums)

    # 4. 扫描件/纯图片无文本层或 BBox 落在空白处校验
    if not pdf_text.strip():
        if total_df_count == 0:
            return True, {
                "is_valid": True,
                "status": "passed",
                "font_corrupted": False,
                "reason": "text_only_table",
                "match_ratio": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                "matched_count": 0,
                "total_df_count": 0,
                "pdf_num_count": 0,
            }
        info_dict = {
            "is_valid": False,
            "status": "unverified",
            "font_corrupted": False,
            "reason": "scanned_or_empty_text_layer",
            "match_ratio": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "matched_count": 0,
            "total_df_count": total_df_count,
            "pdf_num_count": 0,
        }
        if converted_bbox is not None:
            info_dict["converted_bbox"] = converted_bbox
        return False, info_dict

    # 纯文字表格无需数值比对
    if total_df_count == 0 and total_pdf_count == 0:
        return True, {
            "is_valid": True,
            "status": "passed",
            "font_corrupted": False,
            "reason": "text_only_table",
            "match_ratio": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "matched_count": 0,
            "total_df_count": 0,
            "pdf_num_count": 0,
        }

    # PDF 在对应区域未提取到数字（如错误 bbox 截到空白处或全图无数字）
    if total_pdf_count == 0:
        return False, {
            "is_valid": False,
            "status": "unverified",
            "font_corrupted": False,
            "reason": "no_pdf_numbers_in_bbox",
            "match_ratio": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "matched_count": 0,
            "total_df_count": total_df_count,
            "pdf_num_count": 0,
        }

    if total_df_count == 0 and total_pdf_count > 0:
        return False, {
            "is_valid": False,
            "status": "failed",
            "font_corrupted": False,
            "reason": f"numeric_completeness_failed: table has 0 numbers while PDF contains {total_pdf_count} numbers",
            "match_ratio": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "matched_count": 0,
            "total_df_count": 0,
            "pdf_num_count": total_pdf_count,
        }

    df_counter = Counter(df_nums)
    intersection = df_counter & pdf_counter
    matched_count = sum(intersection.values())

    precision = matched_count / total_df_count if total_df_count > 0 else 1.0
    recall = matched_count / total_pdf_count if total_pdf_count > 0 else 1.0

    # 当 bbox 缺失时，pdf_text 为整页文本（可能包含同页其余表格与正文中的大量数字），
    # 此时不能用整页 total_pdf_count 强行卡死单表 recall，只要单表内部数字精确匹配原文且命中数 > 0 即可通过
    has_valid_bbox = bool(bbox and len(bbox) >= 4)
    effective_min_recall = min_recall if has_valid_bbox else (0.01 if matched_count > 0 else min_recall)

    # 双向一致性校验：precision 检查提取准确率，recall 检查原文数据完整率
    is_valid = (precision >= min_match_ratio and recall >= effective_min_recall)
    status = "passed" if is_valid else "failed"

    if is_valid:
        reason = f"passed_numeric_integrity (ratio: {precision:.1%})"
    elif recall < effective_min_recall and precision >= min_match_ratio:
        reason = f"numeric_completeness_failed: only {matched_count}/{total_pdf_count} PDF numbers recovered ({recall:.1%} < {effective_min_recall:.1%})"
    else:
        reason = f"numeric_integrity_failed: {matched_count}/{total_df_count} numbers matched ({precision:.1%} < {min_match_ratio:.1%})"

    info_dict = {
        "is_valid": is_valid,
        "status": status,
        "match_ratio": precision,
        "precision": precision,
        "recall": recall,
        "matched_count": matched_count,
        "total_df_count": total_df_count,
        "pdf_num_count": total_pdf_count,
        "font_corrupted": False,
        "reason": reason,
    }
    if converted_bbox is not None:
        info_dict["converted_bbox"] = converted_bbox
    return is_valid, info_dict


_FIGURE_PLATE_CAPTION_RE = re.compile(
    r'(?:^|\n|\s)(?:Fig\.?\s*\d+|Figure\s*\d+|Plate\s*[IVX\d]+|Scheme\s*\d+|Map\s*\d+|Photo\s*\d+|'
    r'Graphical\s+abstract|图\s*\d+|图版\s*[一二三四五六七八九十\d]+)',
    re.IGNORECASE,
)


def _max_page_image_coverage(page) -> float:
    """估算单页中最大单张光栅图像占页面可视面积的比例 (0.0~1.0)。"""
    try:
        rect = getattr(page, "rect", None)
        page_area = float(rect.width * rect.height) if rect is not None else 0.0
        if page_area <= 0:
            return 0.0
        imgs = page.get_images(full=True)
        if not imgs:
            return 0.0
        max_cov = 0.0
        for img_info in imgs:
            xref = img_info[0] if isinstance(img_info, (list, tuple)) and img_info else None
            if xref is None:
                continue
            try:
                rects = page.get_image_rects(xref)
                for r in rects or []:
                    area = max(0.0, float(r.width)) * max(0.0, float(r.height))
                    max_cov = max(max_cov, min(1.0, area / page_area))
            except Exception:
                pass
        return max_cov
    except Exception:
        return 0.0


def classify_pdf_scanned_pages(pdf_path: str) -> Dict[str, Any]:
    """
    区分「真正的扫描页/无文本层页」与「现代文本型期刊 PDF 中的纯插图页/地质图版页」。

    判定原则：
    - 整本扫描件或超短文档 (<=3 页，或富文本页占比 <40%)：保守保持既有规则 (`len(images) > 0 and len(words) < 80`)，
      确保真实扫描页（含扫描插表）必被检出；
    - 文本型现代 PDF (总页数 >=4 且富文本页占比 >=40%)：
      1. 含图注/图版声明 (Fig./Figure/Plate/图N/图版) 且无表题声明的页面 → 判定为纯插图页，不标为扫描页；
      2. 含可读可选中文本层 (`len(words) >= 12` 或 `len(words) >= 8` 且最大单图面积占比 <70%) 且无表题 → 不标为扫描页；
      3. 仅真正无文本 (`len(words) < 8`) 且大幅光栅图像 (`max_img_cov >= 0.70`) 才归为扫描页；
         若其位于文档尾部图版区 (全部在最后富文本页之后且位于文档后 40%)，单独标记于 `trailing_plate_pages`。
    """
    result = {
        'scanned_pages': [],
        'pure_image_pages': [],
        'figure_plate_pages': [],
        'trailing_plate_pages': [],
        'total_pages': 0,
        'text_rich_pages': 0,
        'is_text_based_pdf': False,
        'open_failed': False,
    }
    if not pdf_path or not os.path.exists(pdf_path):
        return result

    doc = None
    try:
        doc = fitz.open(pdf_path)
        total_pages = len(doc)
        result['total_pages'] = total_pages
        if total_pages == 0:
            return result

        page_stats = []
        page_texts = {}
        page_has_fig = {}
        page_has_tbl = {}
        text_rich_pages = 0
        last_text_rich_idx = -1
        for p_idx, page in enumerate(doc):
            words = page.get_text("words") or []
            images = page.get_images() or []
            raw_word_cnt = len(words)
            # CJK 文本在 get_text("words") 中往往按整行合并为单个词元，需按汉字数折算等效词数
            cjk_cnt = sum(1 for w in words for ch in str(w[4]) if '\u4e00' <= ch <= '\u9fff')
            word_cnt = max(raw_word_cnt, cjk_cnt // 2)
            if word_cnt >= 80:
                text_rich_pages += 1
                last_text_rich_idx = p_idx
            page_stats.append((p_idx, page, word_cnt, len(images)))

        result['text_rich_pages'] = text_rich_pages
        is_text_based = (total_pages >= 4 and (text_rich_pages / total_pages) >= 0.40)
        result['is_text_based_pdf'] = is_text_based

        doc_has_fig_captions = False
        low_text_img_indices = set()
        if is_text_based:
            for p_idx, page, word_cnt, img_cnt in page_stats:
                txt = (page.get_text("text") or "").strip()
                page_texts[p_idx] = txt
                has_fig = bool(txt and _FIGURE_PLATE_CAPTION_RE.search(txt))
                has_tbl = bool(txt and TABLE_LABEL_RE.search(txt))
                page_has_fig[p_idx] = has_fig
                page_has_tbl[p_idx] = has_tbl
                if has_fig:
                    doc_has_fig_captions = True
                if img_cnt > 0 and word_cnt < 80 and not has_tbl:
                    low_text_img_indices.add(p_idx)

        text_rich_prefix = [0] * (total_pages + 1)
        for p_idx, _, word_cnt, _ in page_stats:
            text_rich_prefix[p_idx + 1] = text_rich_prefix[p_idx] + (1 if word_cnt >= 80 else 0)

        for p_idx, page, word_cnt, img_cnt in page_stats:
            if img_cnt == 0 or word_cnt >= 80:
                continue

            if not is_text_based:
                result['scanned_pages'].append(p_idx)
                if word_cnt < 25:
                    result['pure_image_pages'].append(p_idx)
                continue

            # 文本型现代 PDF：精细区分纯插图页/图版页 vs 真正无文本层扫描页
            has_table_lbl = page_has_tbl.get(p_idx, False)
            has_fig_cap = page_has_fig.get(p_idx, False)

            if has_fig_cap and not has_table_lbl:
                result['figure_plate_pages'].append(p_idx)
                continue

            if has_table_lbl:
                # 该页已有明确文字表题声明，由声明总账追踪，不归类为“未知扫描页”
                if word_cnt < 25:
                    result['pure_image_pages'].append(p_idx)
                continue

            max_cov = _max_page_image_coverage(page)
            if word_cnt >= 12 or (word_cnt >= 8 and max_cov < 0.70):
                result['figure_plate_pages'].append(p_idx)
                continue

            # 相邻页带有图注（如 Springer 整页地质图/显微照片页，图注排在上一页或下一页）
            adj_has_fig = page_has_fig.get(p_idx - 1, False) or page_has_fig.get(p_idx + 1, False)
            if adj_has_fig and text_rich_pages >= 4:
                result['figure_plate_pages'].append(p_idx)
                continue

            # 位于文本型现代论文后半部的纯图版/稿件附页 (含 Elsevier 稿件 Figures 在 Tables 之前排布的情形)
            is_trailing_plate = (
                text_rich_pages >= 5
                and last_text_rich_idx >= 0
                and p_idx > last_text_rich_idx
                and p_idx >= int(total_pages * 0.55)
            )
            in_multi_plate_run = ((p_idx - 1) in low_text_img_indices) or ((p_idx + 1) in low_text_img_indices)
            is_manuscript_fig_block = (
                text_rich_pages >= 5
                and text_rich_prefix[p_idx] >= 5
                and p_idx >= int(total_pages * 0.50)
                and doc_has_fig_captions
                and in_multi_plate_run
            )
            if is_trailing_plate or is_manuscript_fig_block:
                result['trailing_plate_pages'].append(p_idx)
                result['figure_plate_pages'].append(p_idx)
                continue

            # 高度文本化现代期刊论文中的零星孤立整页插图（例如 15-24 页期刊中仅 1-2 页整页地图/图版）
            if (
                total_pages >= 8
                and (text_rich_pages / total_pages) >= 0.75
                and len(low_text_img_indices) <= 2
                and doc_has_fig_captions
            ):
                result['figure_plate_pages'].append(p_idx)
                continue

            if max_cov >= 0.70 or word_cnt == 0:
                result['scanned_pages'].append(p_idx)
                if word_cnt < 25:
                    result['pure_image_pages'].append(p_idx)
            else:
                result['figure_plate_pages'].append(p_idx)
    except Exception:
        result['open_failed'] = True
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
    return result


def cross_check_missed_tables(
    extracted_tables: List[Any],
    pdf_path: str,
) -> Dict[str, Any]:
    """
    交叉比对 PDF 全文表格声明 (scan_pdf_table_declarations) 与已提取表格，
    检测漏检表格 (Missed Tables) 并生成诊断报告。
    """
    page_declarations = scan_pdf_table_declarations(pdf_path)

    declared_tables = []
    declared_labels = set()
    for p_idx, decls in page_declarations.items():
        for d in decls:
            if not d.get('is_continuation'):
                lbl = format_table_label(d.get('label', ''))
                declared_tables.append({
                    'label': lbl or d.get('label'),
                    'canon_key': canonicalize_table_label_key(lbl or d.get('label', '')),
                    'title': d.get('title', ''),
                    'page_idx': p_idx,
                    'raw_line': d.get('raw_line', ''),
                })
                if lbl:
                    declared_labels.add(lbl)

    extracted_labels = set()
    extracted_info = []
    for idx, t in enumerate(extracted_tables):
        if isinstance(t, pd.DataFrame):
            df = t
            p_idx = df.attrs.get('page_idx', None)
            raw_lbl = df.attrs.get('label', '')
            title = df.attrs.get('table_title', '')
        elif isinstance(t, dict):
            df = t.get('df')
            p_idx = t.get('page_idx')
            if p_idx is None and df is not None and hasattr(df, 'attrs'):
                p_idx = df.attrs.get('page_idx', None)
            raw_lbl = t.get('label') or (df.attrs.get('label') if df is not None and hasattr(df, 'attrs') else '')
            title = t.get('title') or (df.attrs.get('table_title') if df is not None and hasattr(df, 'attrs') else '')
        else:
            continue

        if not raw_lbl and title:
            m_lbl = TABLE_LABEL_RE.search(title)
            if m_lbl:
                raw_lbl = m_lbl.group(0)

        fmt_lbl = format_table_label(raw_lbl) if raw_lbl else ""
        if fmt_lbl:
            extracted_labels.add(fmt_lbl)
        extracted_info.append({
            'index': idx,
            'label': fmt_lbl or raw_lbl,
            'canon_key': canonicalize_table_label_key(fmt_lbl or raw_lbl),
            'title': title,
            'page_idx': p_idx,
            'covered_pages': list(df.attrs.get('covered_pages', [])) if df is not None else [],
        })

    missed_tables = []
    for d in declared_tables:
        lbl = d['label']
        d_ck = d.get('canon_key')
        matching = [
            info for info in extracted_info
            if info['label'] == lbl or (d_ck is not None and info.get('canon_key') == d_ck)
        ]
        # Unique labels remain usable for sources without page provenance.
        # Reused labels, however, require independent page coverage.
        repeated = sum(
            other['label'] == lbl or (d_ck is not None and other.get('canon_key') == d_ck)
            for other in declared_tables
        ) > 1
        covered = bool(matching) and (not repeated or any(
            d['page_idx'] == info['page_idx'] or d['page_idx'] in info['covered_pages']
            for info in matching))
        if lbl and not covered:
            missed_tables.append(d)

    # 扫描页检测（精准区分整本扫描页与文本型现代 PDF 的纯插图页/图版页）
    scan_info = classify_pdf_scanned_pages(pdf_path)
    scanned_pages = list(scan_info.get('scanned_pages', []))

    extracted_pages = set()
    for info in extracted_info:
        if info.get('page_idx') is not None:
            extracted_pages.add(info['page_idx'])
        for cp in info.get('covered_pages', []):
            if cp is not None:
                extracted_pages.add(cp)
    uncovered_scanned_pages = [p for p in scanned_pages if p not in extracted_pages]

    is_complete = (len(missed_tables) == 0 and len(uncovered_scanned_pages) == 0)
    coverage_unknown = len(uncovered_scanned_pages) > 0

    report = {
        'declared_count': len(declared_tables),
        'extracted_count': len(extracted_tables),
        'declared_tables': declared_tables,
        'extracted_labels': list(extracted_labels),
        'missed_tables': missed_tables,
        'missed_count': len(missed_tables),
        'is_complete': is_complete,
        'coverage_unknown': coverage_unknown,
        'scanned_pages': scanned_pages,
        'uncovered_scanned_pages': uncovered_scanned_pages,
        'is_text_based_pdf': scan_info.get('is_text_based_pdf', False),
        'figure_plate_pages': scan_info.get('figure_plate_pages', []),
    }
    if missed_tables:
        missed_summary = [f"{m['label']} (Page {m['page_idx']+1})" for m in missed_tables]
        print(f"[Validator] 发现 {len(missed_tables)} 个未被提取的声明表格: {', '.join(missed_summary)}")
    elif coverage_unknown:
        print(f"[Validator] 检测到扫描页面 {[p+1 for p in uncovered_scanned_pages]} 缺少文本层且未提取到表格，表格覆盖未知 (coverage_unknown=True)")
    else:
        print(f"[Validator] 全文表格声明比对完成: 声明 {len(declared_tables)} 个表格，已全覆盖")

    return report
