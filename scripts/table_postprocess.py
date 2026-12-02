#!/usr/bin/env python3
"""
table_postprocess.py — 表格 DataFrame 纯文本后处理（自 extract_zotero_table.py 拆出）。

包含：VLM/Markdown 结构化内容解析、LaTeX/OCR 文本清洗、多行子行展开、
数值类型推断、Excel 公式转义、section 类别推断、续表合并、参考文献换行识别。
仅依赖 pandas，无 PDF / 浏览器等重依赖。
"""

import io
import os
import re
import math
from collections import defaultdict
from typing import List, Optional, Tuple, Dict, Any, Union

import numpy as np
import pandas as pd

try:
    from .common import format_table_label, TABLE_LABEL_PATTERN, TABLE_LABEL_RE, is_markdown_separator, df_map, is_supplementary, canonicalize_table_label_key, table_labels_equivalent, is_table_low_quality, is_metadata_table
except ImportError:
    from common import format_table_label, TABLE_LABEL_PATTERN, TABLE_LABEL_RE, is_markdown_separator, df_map, is_supplementary, canonicalize_table_label_key, table_labels_equivalent, is_table_low_quality, is_metadata_table


def clean_text(val):
    if val is None:
        return ""
    if not isinstance(val, str):
        return val
    val = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f]', '', val)
    val = val.encode('utf-8', 'ignore').decode('utf-8')
    return val.strip()


def read_html_preserving_text(content, **kwargs):
    """Expand HTML spans without losing identifiers or literal NA strings.

    Type inference belongs to postprocessing. Record actual header markup so
    numeric labels such as <th>1</th> are not confused with generated columns.
    """
    from bs4 import BeautifulSoup
    if not content or "<table" not in content.lower():
        return []
    tables = BeautifulSoup(content, 'html.parser').find_all('table')
    if not tables:
        return []
    try:
        dfs = pd.read_html(io.StringIO(content), converters=defaultdict(lambda: str),
                           keep_default_na=False, thousands=None, **kwargs)
        for df, tag in zip(dfs, tables):
            first = tag.find('tr')
            cells = first.find_all(['td', 'th'], recursive=False) if first else []
            if tag.find('thead') is not None or (cells and all(c.name == 'th' for c in cells)):
                df.attrs['header_source'] = 'explicit'
        return dfs
    except (ValueError, IndexError):
        # Fallback: parse each top-level table individually so one malformed/empty <table>
        # does not trigger `list index out of range` or abort valid tables on the page.
        dfs = []
        for tag in tables:
            try:
                sub_dfs = pd.read_html(io.StringIO(str(tag)), converters=defaultdict(lambda: str),
                                      keep_default_na=False, thousands=None, **kwargs)
            except (ValueError, IndexError):
                continue
            first = tag.find('tr')
            cells = first.find_all(['td', 'th'], recursive=False) if first else []
            has_explicit_hdr = tag.find('thead') is not None or (cells and all(c.name == 'th' for c in cells))
            for df in sub_dfs:
                if has_explicit_hdr:
                    df.attrs['header_source'] = 'explicit'
                dfs.append(df)
        return dfs

def parse_structured_vlm_content(content):
    """
    Parses full-document Markdown & HTML text output by PaddleOCR-VL-1.6 / Layout VLM into DataFrames with table labels.
    Handles both HTML <table>...</table> blocks (with rowspan/colspan) and Markdown |---| tables.
    Strictly bounds caption extraction between consecutive tables to prevent multi-table cross-contamination.
    """
    tables = []
    
    # 1. Parse HTML <table> blocks first
    table_re = re.compile(r'<table.*?>.*?</table>', re.DOTALL | re.IGNORECASE)
    div_all_re = re.compile(r'<div[^>]*>(.*?)</div>', re.DOTALL | re.IGNORECASE)
    
    html_matches = list(table_re.finditer(content))
    prev_end = 0
    
    for match in html_matches:
        table_html = match.group(0)
        chunk_before = content[prev_end : match.start()]
        prev_end = match.end()
        # Parse only the inter-table text, never the interior of an HTML cell.
        markdown_tables = parse_structured_markdown_tables(chunk_before)
        tables.extend(markdown_tables)
        if markdown_tables:
            md_rows = list(re.finditer(r'(?m)^[ \t]*\|[^\n]*\|[ \t]*$', chunk_before))
            if md_rows:
                chunk_before = chunk_before[md_rows[-1].end():]
        
        # 提取 chunk_before 尾部的所有 <div> 标签（PaddleOCR-VL 标准 caption 格式）
        divs = [clean_text(m.group(1)) for m in div_all_re.finditer(chunk_before[-1000:]) if clean_text(m.group(1))]
        
        # 检查是否为插图误识别为表格（例如矿物共生顺序图、柱状图等只有图题没有表题的图形）
        has_table_cap = any(TABLE_LABEL_RE.search(d) for d in divs)
        has_fig_cap = any(re.search(r'^(?:图|Fig(?:ure)?\.?)\s*\d+', d, re.IGNORECASE) for d in divs)
        if not has_table_cap and has_fig_cap:
            # 确定为纯插图（如 图4 板溪锑矿床成矿阶段与矿物生成顺序图），跳过
            continue
            
        curr_caption = ""
        # 1. 优先从 <div> 中寻找包含表题的条目并合并可能跨 div 的表描述
        # 若包含中英文双语 caption，优先提取中文表题
        table_div_indices = [i for i, d in enumerate(divs) if TABLE_LABEL_RE.search(d)]
        if table_div_indices:
            # 优先选择包含中文的表题
            cn_indices = [i for i in table_div_indices if re.search(r'[\u4e00-\u9fa5]', divs[i])]
            chosen_idx = cn_indices[-1] if cn_indices else table_div_indices[-1]
            combined_parts = [divs[chosen_idx]]
            if chosen_idx + 1 < len(divs) and not re.search(r'^(?:图|表|Table|Fig)', divs[chosen_idx + 1]):
                combined_parts.append(divs[chosen_idx + 1])
            curr_caption = " ".join(combined_parts)
        else:
            # 回退：从 chunk_before 向上逆序查找最近的表标题行
            cap_lines = []
            rev_lines = [re.sub(r'<[^>]+>', ' ', l).strip() for l in chunk_before.split('\n') if l.strip()]
            rev_lines.reverse()
            for l_c in rev_lines:
                if not l_c:
                    continue
                m_num = re.match(r'^(\d+\.\d+)\s+([^\n]+)', l_c)
                if TABLE_LABEL_RE.search(l_c) and not l_c.startswith(('（', '(')):
                    if any(kw in l_c for kw in ['见表', '从表', '、表', '和表', '或表', '及表']):
                        continue
                    cap_lines.append(l_c)
                    break
                elif m_num and not l_c.startswith(('（', '(')):
                    cap_lines.append(l_c)
                    break
                elif len(l_c) > 60:
                    break
                    
            if cap_lines:
                cap_lines.reverse()
                curr_caption = ' '.join(cap_lines)
            
        curr_caption = clean_latex_and_ocr(curr_caption)
        
        t_num_match = TABLE_LABEL_RE.search(curr_caption)
        m_pure_num = re.search(r'\b\d+\.\d+\b', curr_caption)
        if t_num_match:
            curr_label = format_table_label(t_num_match.group(0))
        elif m_pure_num:
            curr_label = format_table_label(m_pure_num.group(0))
        else:
            curr_label = ""
        
        try:
            html_with_scripts = re.sub(
                r'<sub\b[^>]*>(.*?)</sub>',
                lambda m: (
                    '_{' + re.sub(r'<[^>]+>', '', m.group(1)).strip() + '}'
                    if re.sub(r'<[^>]+>', '', m.group(1)).strip() else ''
                ),
                table_html,
                flags=re.IGNORECASE | re.DOTALL,
            )
            html_with_scripts = re.sub(
                r'<sup\b[^>]*>(.*?)</sup>',
                lambda m: (
                    '^{' + re.sub(r'<[^>]+>', '', m.group(1)).strip() + '}'
                    if re.sub(r'<[^>]+>', '', m.group(1)).strip() else ''
                ),
                html_with_scripts,
                flags=re.IGNORECASE | re.DOTALL,
            )
            dfs = read_html_preserving_text(html_with_scripts)
            if dfs:
                df = dfs[0]
                if isinstance(df.columns, pd.MultiIndex):
                    flat_cols = []
                    for col_tuple in df.columns:
                        parts = [
                            clean_latex_and_ocr(clean_text(str(p)), preserve_scripts=True).strip()
                            for p in col_tuple
                            if p is not None
                            and str(p).strip()
                            and not re.match(r'^(?:unnamed(?:\s*[:_]\s*\d+)?|col(?:umn)?[_\s]*\d+)$', str(p).strip(), re.IGNORECASE)
                            and str(p).lower() not in ['nan', 'none']
                        ]
                        dedup_parts = []
                        for p in parts:
                            if not dedup_parts or p != dedup_parts[-1]:
                                dedup_parts.append(p)
                        flat_cols.append('_'.join(dedup_parts) if dedup_parts else '')
                    df.columns = flat_cols
                if curr_label:
                    df.attrs['label'] = curr_label
                if curr_caption:
                    df.attrs['table_title'] = curr_caption
                df.attrs['extractor'] = 'paddleocr_vl'
                tables.append(df)
        except Exception:
            pass
            
    # Preserve Markdown tables after (or in the absence of) HTML tables.
    tables.extend(parse_structured_markdown_tables(content[prev_end:]))
        
    return tables

def parse_structured_markdown_tables(md_content):
    """Parses markdown text output by PaddleOCR-VL-1.6 / Layout VLM into DataFrames with table labels.

    修复：增加列碎片化检测——当解析出的列数异常多（>30）且单元格填充率极低（<30%）时，
    判定为 OCR 碎片化失败，跳过该表避免产出 889r×131c 类垃圾表。
    """
    tables = []
    lines = md_content.split("\n")
    curr_caption = ""
    curr_label = ""
    curr_table_lines = []
    in_table = False
    
    def _try_parse_table(table_lines, caption, label):
        """Parse markdown table lines into DataFrame with fragmentation guard."""
        try:
            clean_lines = [line for line in table_lines if not is_markdown_separator(line)]
            if len(clean_lines) < 1:
                return None
            csv_data = "\n".join([line.strip()[1:-1] for line in clean_lines])
            if len(clean_lines) == 1:
                raw_cells = [c.strip() for c in clean_lines[0].strip()[1:-1].split('|')]
                if not any(raw_cells):
                    return None
                df = pd.DataFrame([raw_cells], columns=[f"Col_{i+1}" for i in range(len(raw_cells))])
            else:
                df = pd.read_csv(io.StringIO(csv_data), sep=r'\s*\|\s*', engine='python',
                                 dtype=str, keep_default_na=False, na_filter=False)
                df.attrs['header_source'] = 'explicit'
            
            # 碎片化检测：列数 >30 且填充率 <30% -> 跳过
            if df.shape[1] > 30:
                total_cells = df.shape[0] * df.shape[1]
                non_empty = sum(1 for v in df.values.flatten() if v is not None and str(v).strip())
                fill_ratio = non_empty / total_cells if total_cells > 0 else 0
                if fill_ratio < 0.30:
                    print(f"[Postprocess] 跳过碎片化表: {df.shape[0]}r×{df.shape[1]}c, fill={fill_ratio:.1%}")
                    return None
            
            if label:
                df.attrs['label'] = label
            if caption:
                df.attrs['table_title'] = caption
            df.attrs['extractor'] = 'paddleocr_vl'
            return df
        except Exception:
            return None
    
    for l in lines:
        l_str = l.strip()
        m_lbl = re.search(r'(?:^|(?<![a-zA-Z0-9_]))(' + TABLE_LABEL_PATTERN + r'[\.\:\s]*[^\n]*)', l_str, re.I)
        if m_lbl and not in_table:
            curr_caption = m_lbl.group(1).strip()
            m_num = TABLE_LABEL_RE.search(curr_caption)
            if m_num:
                curr_label = format_table_label(m_num.group(0))
                
        if l_str.startswith("|") and l_str.endswith("|"):
            in_table = True
            curr_table_lines.append(l_str)
        else:
            if in_table and curr_table_lines:
                df = _try_parse_table(curr_table_lines, curr_caption, curr_label)
                if df is not None:
                    tables.append(df)
                curr_table_lines = []
                curr_caption = ""
                curr_label = ""
            in_table = False
            
    if in_table and curr_table_lines:
        df = _try_parse_table(curr_table_lines, curr_caption, curr_label)
        if df is not None:
            tables.append(df)
            
    return tables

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
    val = val.replace(r'\Delta', 'Δ').replace(r'\delta', 'δ').replace(r'\mu', 'μ').replace(r'\omega', 'ω').replace(r'\phi', 'φ').replace(r'\beta', 'β').replace(r'\gamma', 'γ')
    val = val.replace(r'\approx', '≈').replace(r'\leq', '≤').replace(r'\geq', '≥').replace(r'\neq', '≠')
    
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


UNICODE_SUP_MAP = {
    '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
    '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9',
    '⁺': '+', '⁻': '-', '⁼': '=', '⁽': '(', '⁾': ')',
    'ⁿ': 'n', 'ⁱ': 'i'
}
UNICODE_SUB_MAP = {
    '₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4',
    '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9',
    '₊': '+', '₋': '-', '₌': '=', '₍': '(', '₎': ')',
    'ₐ': 'a', 'ₑ': 'e', 'ₒ': 'o', 'ₓ': 'x', 'ₕ': 'h',
    'ₖ': 'k', 'ₗ': 'l', 'ₘ': 'm', 'ₙ': 'n', 'ₚ': 'p',
    'ₛ': 's', 'ₜ': 't'
}

def convert_latex_math_to_unicode(text: str) -> str:
    """将常见学术 LaTeX 数学符号转换为标准 Unicode 符号。"""
    if not isinstance(text, str) or not text:
        return text
    t = text
    t = t.replace(r'\pm', '±').replace(r'\times', '×').replace(r'\cdot', '·')
    t = t.replace(r'^\circ', '°').replace(r'^{\circ}', '°').replace(r'\circ', '°').replace(r'\degree', '°')
    t = t.replace(r'\leq', '≤').replace(r'\geq', '≥').replace(r'\neq', '≠').replace(r'\sim', '~')
    t = t.replace(r'\Delta', 'Δ').replace(r'\delta', 'δ').replace(r'\mu', 'μ')
    t = t.replace(r'\alpha', 'α').replace(r'\beta', 'β').replace(r'\gamma', 'γ')
    t = t.replace(r'\theta', 'θ').replace(r'\sigma', 'σ').replace(r'\omega', 'ω').replace(r'\phi', 'φ')
    return t


def parse_academic_runs(text: str) -> List[Tuple[str, Optional[str]]]:
    """
    将包含 LaTeX 上标/下标 (如 10^{-3}, CaCO_3, H_2O, Fe^{3+}) 或 Unicode 上下标 (如 10⁻³, CO₂)
    的学术字符串拆解为可供富文本渲染的文本段列表: [(chunk, vertAlign), ...]
    vertAlign 为 None, 'superscript', 或 'subscript'。
    严格保护 snake_case 变量标识符 (如 sample_id, station_name, table_1) 不被误认为上下标。
    """
    if not isinstance(text, str) or not text:
        return [(text or "", None)]

    t = convert_latex_math_to_unicode(text)
    if t.startswith('$') and t.endswith('$') and len(t) >= 2:
        t = t[1:-1]

    pattern = re.compile(
        r'(\^\{[^}]+\})|'
        r'(_\{[^}]+\})|'
        r'<sup(?:\s+[^>]*)?>(.*?)</sup>|'
        r'<sub(?:\s+[^>]*)?>(.*?)</sub>|'
        r'(\^(?:[+-]?\d+[+-]?|[+-]|[a-zA-Z]))|'
        r'(_\d+[+-]?)|'
        r'([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱ]+)|'
        r'([₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₕₖₗₘₙₚₛₜ]+)',
        re.IGNORECASE
    )

    runs = []
    last_idx = 0
    for m in pattern.finditer(t):
        start, end = m.span()
        sup1, sub1, html_sup, html_sub, sup2, sub2, uni_sup, uni_sub = m.groups()

        # Guard for sub2 (_digits): only treat as subscript if preceding text looks like a chemical symbol,
        # single variable, or bracket, NOT an identifier word like table_1, sample_1, group_1
        if sub2:
            prefix = t[:start]
            pre_match = re.search(r'([a-zA-Z0-9]+)$', prefix)
            if pre_match:
                pre_word = pre_match.group(1)
                if re.match(r'^(?:[a-z]{3,}|[A-Z][a-z]{2,}|nan|none|null)$', pre_word):
                    continue

        if start > last_idx:
            runs.append((t[last_idx:start], None))

        if sup1:
            runs.append((sup1[2:-1], 'superscript'))
        elif sub1:
            runs.append((sub1[2:-1], 'subscript'))
        elif html_sup:
            runs.append((html_sup, 'superscript'))
        elif html_sub:
            runs.append((html_sub, 'subscript'))
        elif sup2:
            runs.append((sup2[1:], 'superscript'))
        elif sub2:
            runs.append((sub2[1:], 'subscript'))
        elif uni_sup:
            converted = ''.join(UNICODE_SUP_MAP.get(c, c) for c in uni_sup)
            runs.append((converted, 'superscript'))
        elif uni_sub:
            converted = ''.join(UNICODE_SUB_MAP.get(c, c) for c in uni_sub)
            runs.append((converted, 'subscript'))
        last_idx = end

    if last_idx < len(t):
        runs.append((t[last_idx:], None))

    return [(r[0], r[1]) for r in runs if r[0]]


NOTE_PREFIX_PATTERN = re.compile(
    r'^(?:'
    r'\*+|\†|\‡|\§|\#|\¶|'
    r'Note\s*[:：]|Notes\s*[:：]|Footnote\s*[:：]|Source\s*[:：]|Sources\s*[:：]|'
    r'Legend\s*[:：]|Abbreviations?\s*[:：]|Abbr\s*[:：]|Remarks?\s*[:：]|'
    r'注\s*[:：]|说明\s*[:：]|数据来源\s*[:：]|附注\s*[:：]|本表\s*[:：]|'
    r'(?:\([a-z0-9]+\)|\[[a-z0-9]+\]|[a-e1-9]\))\s+|'
    r'(?:[a-e])\s+(?=[A-Z\u4e00-\u9fa5])'
    r')',
    re.IGNORECASE
)

STAT_NOTE_PATTERN = re.compile(
    r'(\*+\s*p\s*[<>=]|\bp\s*<\s*0\.\d+|\bp\s*>\s*0\.\d+|\bmean\s*±|\bvalues\s+(?:in\s+parentheses|represent)|\bdiffer\s+significantly|\bnot\s+detected|\b(?:na|bdl)\b\s*[:=]|below\s+detection\s+limit|\bp-value\b)',
    re.IGNORECASE
)

def is_academic_footnote_row(row_values: list, col_count: Optional[int] = None) -> Tuple[bool, str]:
    """
    判断单行是否为学术表格尾注/注释行 (olmOCR 2 启发式特征)。
    返回 (is_note, note_text)。
    """
    if col_count is None:
        col_count = len(row_values) if row_values else 1
    non_empty = []
    for v in row_values:
        if v is None:
            continue
        s = str(v).strip()
        if s and s.lower() not in ('nan', 'none', '-', '--', '—', ''):
            non_empty.append(s)

    if not non_empty:
        return False, ""

    all_same = (len(set(non_empty)) == 1)
    full_text = " ".join(dict.fromkeys(non_empty)) if all_same else " ".join(non_empty)
    full_text_clean = full_text.strip()

    # 1. 明确的尾注前缀 (Note:, 注:, * 等)
    # 若多列行第 0 格为裸序号/括号序号/字母组别，拼接后形如 "1 Granite" 或 "(1) Early stage"，这属于数据行首列编号而非单单元格内的注释前缀
    is_col0_bare_index = (
        len(non_empty) >= 2
        and not all_same
        and bool(re.match(r'^(?:[a-eA-E]|\d{1,3}|[\(\[（【][a-zA-Z0-9]{1,3}[\)\]）】]|\d{1,3}[\.、\)])$', non_empty[0], re.IGNORECASE))
    )
    has_explicit_note_col0 = bool(
        re.match(r'^(?:Note[s]?[:.\s]|注[:：.\s]|备注[:：.\s]|说明[:：.\s]|Source[s]?[:.\s]|Abbreviation[s]?[:.\s]|[*†‡§¶#]+)', non_empty[0], re.IGNORECASE)
    )
    if len(non_empty) >= 3 and not all_same and not has_explicit_note_col0:
        return False, ""
    if NOTE_PREFIX_PATTERN.search(full_text_clean) and not is_col0_bare_index:
        has_multi_data = sum(1 for v in non_empty if is_pure_data_value(v)) >= 2
        if col_count > 1 and len(non_empty) > 2 and has_multi_data:
            pass
        elif len(non_empty) <= 2 or all_same or len(full_text_clean) > 20:
            return True, full_text_clean

    # 2. 显著性检验与统计学说明 (* p < 0.05, mean ± SD 等)
    if STAT_NOTE_PATTERN.search(full_text_clean):
        # 保护多列正常数据行：若为多列表且 > 1 个非空单元格，且包含合法数据值，严禁误判为尾注
        has_valid_data = any(is_pure_data_value(v) for v in non_empty)
        if col_count > 1 and len(non_empty) > 1 and has_valid_data:
            pass
        elif len(non_empty) <= 2 or all_same or len(full_text_clean) > 15:
            return True, full_text_clean

    # 3. 散文解释句：多列表 (col_count > 1) 底部的单单元格/全跨列说明
    # 注意：单列表 (col_count <= 1) 本身每个单元格就是 1 个有效单元格且为正文数据，
    # 严禁在无明确注记前缀 (Note:, 注:, * 等) 时将正文长句误判为尾注
    if col_count > 1 and (len(non_empty) == 1 or all_same) and len(full_text_clean) >= 25:
        num_words = len(full_text_clean.split())
        chinese_count = len(re.findall(r'[\u4e00-\u9fa5]', full_text_clean))
        if num_words >= 5 or chinese_count >= 10:
            num_tokens = sum(1 for tok in re.split(r'[\s,]+', full_text_clean) if re.match(r'^-?\d+(?:\.\d+)?$', tok))
            if num_tokens <= 2:
                return True, full_text_clean

    return False, ""


def separate_table_footnotes(df: pd.DataFrame) -> pd.DataFrame:
    """
    olmOCR 2 启发的学术表格边界与尾注分离启发式算法。
    从表格底部向上扫描并剥离附注/注释行（如 '* p < 0.05', 'Note: ...', 'Source: ...', '注：...'），
    防止其污染数据矩阵，并将提取到的注释存入 df.attrs['footnotes']。
    同时检测第 0 行是否误将表题纳入数据体。
    """
    if df is None or df.empty or len(df) < 2:
        return df

    working_df = df.copy()
    extracted_notes = []

    # 1. 从底部向上剥离尾注
    while len(working_df) > 1:
        last_row_idx = len(working_df) - 1
        last_row_vals = working_df.iloc[last_row_idx].tolist()
        is_note, note_text = is_academic_footnote_row(last_row_vals, working_df.shape[1])
        if is_note:
            extracted_notes.append(note_text)
            working_df = working_df.iloc[:-1].reset_index(drop=True)
        else:
            break

    # 2. 检查顶行 (Row 0) 误包含表题边界
    if len(working_df) > 1:
        row0_vals = [str(v).strip() for v in working_df.iloc[0].tolist() if v is not None and str(v).strip() and str(v).lower() not in ('nan', 'none', '')]
        if len(row0_vals) == 1 or (len(row0_vals) > 1 and len(set(row0_vals)) == 1):
            r0_text = row0_vals[0]
            if TABLE_LABEL_RE.search(r0_text) or re.match(r'^(?:Table|表|Tab\.|Supplementary\s+Table|附表)\s*\d+', r0_text, re.IGNORECASE):
                if not working_df.attrs.get('table_title'):
                    working_df.attrs['table_title'] = r0_text
                if not working_df.attrs.get('label'):
                    m_lbl = TABLE_LABEL_RE.search(r0_text)
                    if m_lbl:
                        working_df.attrs['label'] = format_table_label(m_lbl.group(0))
                working_df = working_df.iloc[1:].reset_index(drop=True)

    # 3. 同步属性
    if extracted_notes:
        extracted_notes.reverse()
        existing = working_df.attrs.get('footnotes', [])
        if isinstance(existing, list):
            working_df.attrs['footnotes'] = existing + extracted_notes
        else:
            working_df.attrs['footnotes'] = [str(existing)] + extracted_notes

    return working_df


def _normalize_squeezed_cell_text(s: str) -> str:
    """规范化全角数字/符号及空格裂分小数点/中圆点小数，便于安全拆分多值挤压单元格。"""
    t = str(s).translate(str.maketrans({
        '０': '0', '１': '1', '２': '2', '３': '3', '４': '4',
        '５': '5', '６': '6', '７': '7', '８': '8', '９': '9',
        '．': '.', '－': '-', '−': '-', '﹣': '-', '＋': '+', '，': ',',
        '～': '~',
    }))
    t = re.sub(r'(?<=\d)\s*\.\s*(?=\d)', '.', t)
    t = re.sub(r'(?<=\d)[∙·•・](?=\d)', '.', t)
    t = re.sub(r'(?<=\d)\s*([~–—±])\s*(?=[-+]?\d)', r'\1', t)
    t = re.sub(r'(?<=\d)\s+-\s+(?=[-+]?\d)', '-', t)
    return t


def expand_squeezed_columns(df):

    """
    检测并拆分因 PDF 提取器列边界合并而挤入单个单元格的空格分隔数值/元素列。
    例如：表头为 'Tb Dy Ho Er Tm Yb Lu Y ΣREE ΣREE+Y'，单元格数据为 '0.03 0.17 0.06 0.14 0.03 0.13 0.03 2.47 1.16 3.64'。
    支持全角数值、空格裂分小数与区间值 (-10.4~-0.2) 安全拆分。
    """
    if df is None or df.empty or df.shape[1] == 0:
        return df

    from collections import Counter

    col_entries = []

    def is_pure_number_token(t: str) -> bool:
        ts = t.strip()
        if re.match(r'^[<>≤≥±~]?\s*[-+]?\d+(?:\.\d+)?(?:[%‰]|×10[-+]?\d+)?$', ts):
            return True
        if re.match(r'^[<>≤≥]?\s*[-+]?\d+(?:\.\d+)?(?:\s*[~–\-—±/至]\s*[-+]?\d+(?:\.\d+)?)+[%‰]?$', ts):
            return True
        return False

    def is_squeezed_row_tokens(parts: list) -> bool:
        if len(parts) < 2:
            return False
        num_cnt = sum(1 for p in parts if is_pure_number_token(p))
        placeholder_cnt = sum(1 for p in parts if p.strip().lower() in ('无', 'nd', 'n.d.', 'bdl', '-', '—', '–', '/'))
        return num_cnt >= 2 and (num_cnt + placeholder_cnt) == len(parts)

    for col_idx in range(df.shape[1]):
        col_name = str(df.columns[col_idx])
        col_series = df.iloc[:, col_idx].tolist()

        non_empty = [str(v).strip() for v in col_series if v is not None and str(v).strip() and str(v).strip().lower() not in ['nan', 'none', '']]
        if not non_empty:
            col_entries.append((col_name, col_series))
            continue

        # 仅统计纯数值/区间测量数据 token 的空格分隔计数（排除中文长句、代码、公式段落）
        numeric_token_counts = []
        for v in non_empty:
            parts = _normalize_squeezed_cell_text(v).split()
            if is_squeezed_row_tokens(parts):
                numeric_token_counts.append(len(parts))

        # 当列内 >= 50% 且至少 3 行非空数据包含 >= 2 个纯数值/区间挤压值时才触发拆分
        if numeric_token_counts and len(non_empty) >= 4:
            cnt = Counter(numeric_token_counts)
            modal_k, modal_freq = cnt.most_common(1)[0]
            should_split = modal_k >= 2 and modal_freq >= 3 and (modal_freq / len(non_empty)) >= 0.5
        else:
            should_split = False

        # 当列内 >= 50% 的非空数据行为包含 >= 2 个数值的挤压值时触发拆分
        if should_split:
            h_norm = _normalize_squeezed_cell_text(col_name)
            h_tokens = [t for t in h_norm.split() if not t.startswith('_') and not t.startswith('Unnamed')]
            if len(h_tokens) == modal_k:
                sub_names = h_tokens
            else:
                sub_names = [f'{col_name}_{i+1}' for i in range(modal_k)]

            print(f"[Postprocess] 自动拆分挤压列: {col_name!r} -> {modal_k} 列: {sub_names}")

            split_rows = []
            for v in col_series:
                if v is None or str(v).strip().lower() in ['nan', 'none', '']:
                    split_rows.append([''] * modal_k)
                else:
                    parts = _normalize_squeezed_cell_text(v).split()
                    if len(parts) == modal_k:
                        split_rows.append(parts)
                    elif len(parts) < modal_k:
                        split_rows.append(parts + [''] * (modal_k - len(parts)))
                    else:
                        # 超过 modal_k 部分合并到最后一列
                        split_rows.append(parts[:modal_k-1] + [' '.join(parts[modal_k-1:])])

            for sub_i, sub_name in enumerate(sub_names):
                col_entries.append((sub_name, [r[sub_i] for r in split_rows]))
        else:
            col_entries.append((col_name, col_series))

    seen_cols = {}
    unique_cols = []
    data_dict = {}
    for cname, series in col_entries:
        base = str(cname)
        if base not in seen_cols:
            seen_cols[base] = 1
            uname = base
        else:
            suffix = seen_cols[base]
            uname = f"{base}_{suffix}"
            while uname in seen_cols:
                suffix += 1
                uname = f"{base}_{suffix}"
            seen_cols[base] = suffix + 1
            seen_cols[uname] = 1
        unique_cols.append(uname)
        data_dict[uname] = series

    res_df = pd.DataFrame(data_dict)
    res_df.columns = unique_cols
    res_df.attrs = getattr(df, 'attrs', {}).copy()
    return res_df


def expand_multiline_subrows(df):
    """
    Expand multi-line merged cells (separated by \\n or \\\\n) into individual structured rows.
    Propagates parent metadata across expanded sub-rows while correctly absorbing single-column
    split identifiers from subsequent rows created by table extractors.
    """
    if df.empty:
        return df
        
    new_rows = []
    num_cols = len(df.columns)
    skip_indices = set()
    row_count = len(df)
    has_multiline = False
    
    for row_pos in range(row_count):
        if row_pos in skip_indices:
            continue
            
        row_iloc = df.iloc[row_pos]
        col_splits = {}
        max_splits = 1
        for col_pos in range(num_cols):
            cell = row_iloc.iloc[col_pos]
            is_na = False
            try:
                is_na = pd.isna(cell)
            except (ValueError, TypeError):
                is_na = False
            val = '' if is_na else str(cell)
            lines = [l.strip() for l in re.split(r'\n|\\n', val) if l.strip()]
            col_splits[col_pos] = lines
            if len(lines) > max_splits:
                max_splits = len(lines)

        if max_splits > 1:
            has_multiline = True
            # Check if subsequent rows contain values only for columns that have fewer lines
            # (e.g. col 0 has 1 line, but following rows have only col 0 filled)
            subsequent_col_values = {}
            lookahead = 1
            while row_pos + lookahead < row_count and lookahead < max_splits:
                next_row = df.iloc[row_pos + lookahead]
                next_non_empty_cols = []
                for cp in range(num_cols):
                    cval = next_row.iloc[cp]
                    if pd.notna(cval) and str(cval).strip():
                        next_non_empty_cols.append(cp)
                
                # If next_row only has values in columns where len(col_splits[cp]) < max_splits
                if next_non_empty_cols and all(len(col_splits[cp]) < max_splits for cp in next_non_empty_cols):
                    for cp in next_non_empty_cols:
                        if cp not in subsequent_col_values:
                            subsequent_col_values[cp] = []
                        subsequent_col_values[cp].append(str(next_row.iloc[cp]).strip())
                    skip_indices.add(row_pos + lookahead)
                    lookahead += 1
                else:
                    break
            
            for cp, extra_vals in subsequent_col_values.items():
                col_splits[cp].extend(extra_vals)
            max_splits = max((len(v) for v in col_splits.values()), default=max_splits)

            for k in range(max_splits):
                row_list = []
                for col_pos in range(num_cols):
                    lines = col_splits[col_pos]
                    if len(lines) == 0:
                        row_list.append('')
                    elif len(lines) == 1:
                        row_list.append(lines[0])
                    elif k < len(lines):
                        row_list.append(lines[k])
                    else:
                        row_list.append('')
                new_rows.append(row_list)
        else:
            new_rows.append([row_iloc.iloc[cp] for cp in range(num_cols)])
            
    if has_multiline:
        res_df = pd.DataFrame(new_rows, columns=df.columns)
        res_df.attrs = df.attrs.copy() if hasattr(df, 'attrs') else {}
        return res_df
    return df

def try_numeric(val):
    if isinstance(val, str):
        val_clean = val.replace(',', '').strip()
        # 保护带前导零的代码字符串（如 001, 08, -001）避免失真转为 1, 8
        if re.match(r'^[+-]?0\d+$', val_clean):
            return val
        # 保护 > 15 位的超长整数/样号/条形码/ID，防止 IEEE 754 精度截断
        if re.match(r'^[+-]?\d+$', val_clean) and len(val_clean.lstrip('+-')) > 15:
            return val
        try:
            if '.' in val_clean or 'e' in val_clean.lower():
                return float(val_clean)
            else:
                return int(val_clean)
        except ValueError:
            pass
    return val

def escape_formula(val):
    if isinstance(val, str) and val.startswith(('=', '+', '-', '@')):
        clean_val = val.replace(',', '').strip()
        # 保护带前导零的代码字符串（如 -001, +02），避免被转换为数值丢失前导零，加单引号防 Excel 解释
        if re.match(r'^[+-]?0\d+$', clean_val):
            return "'" + val
        # 保护 > 15 位的超长整数串，防止 Excel 破坏精度，加单引号转为文本
        if re.match(r'^[+-]?\d+$', clean_val) and len(clean_val.lstrip('+-')) > 15:
            return "'" + val
        try:
            if '.' in clean_val or 'e' in clean_val.lower():
                return float(clean_val)
            else:
                return int(clean_val)
        except ValueError:
            return "'" + val
    return val

def populate_section_categories(df):
    """
    Detect embedded section header rows (e.g. 'Sample BX4-5...', 'Group 1...')
    and propagate category labels into an explicit 'Sample / Ore Type' column.
    """
    if df.empty or len(df.columns) < 2:
        return df
    if is_table_low_quality(df) or is_metadata_table(df):
        return df

    first_col = df.columns[0]
    col0_texts = [str(v).strip() for v in df[first_col].tolist() if pd.notna(v) and str(v).strip()]
    if len(df.columns) == 2 and len(col0_texts) >= 4:
        wrap_prose_cnt = sum(
            1 for t in col0_texts
            if t.endswith('-') or bool(re.match(r'^[a-z][a-z\s,;(\-]{10,}', t)) or '。' in t
        )
        if wrap_prose_cnt / len(col0_texts) >= 0.25:
            return df

    cat_prefix_re = re.compile(
        r'^(?:sample|group|zone|unit|phase|formation|member|type|deposit)\b|^[\s]*(?:区段|样品|分组)',
        re.IGNORECASE,
    )

    has_cat_rows = False
    curr_cat = None
    sample_col_vals = []

    for idx, row in df.iterrows():
        c0_str = str(row[first_col]).strip() if pd.notna(row[first_col]) else ''
        other_cells = [str(x).strip() for x in row.iloc[1:] if pd.notna(x) and str(x).strip()]

        if c0_str:
            is_short_label = (
                len(c0_str) <= 35
                and len(c0_str.split()) <= 5
                and not c0_str.rstrip().endswith(('.', '。', '；', '-', '!', '?'))
            )
            if (
                is_short_label
                and cat_prefix_re.match(c0_str)
                and len(other_cells) <= (len(row) - 1) * 0.3
            ):
                curr_cat = c0_str
                has_cat_rows = True

        sample_col_vals.append(curr_cat)

    if has_cat_rows and 'Sample / Ore Type' not in df.columns:
        df.insert(1, 'Sample / Ore Type', sample_col_vals)

    return df

def strip_embedded_duplicate_headers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Scans the body of a DataFrame (rows 1 to end) for any embedded duplicate header rows
    reprinted across multi-page tables (e.g., repeating column names or unit rows midway through the table).
    """
    if df is None or df.empty or len(df) < 3:
        return df

    real_cols = [
        str(c).strip().lower() for c in df.columns
        if str(c).strip()
        and not str(c).strip().isdigit()
        and not str(c).startswith(('Unnamed', 'Col_', 'col', 'unnamed'))
        and str(c).strip().lower() not in ('nan', 'none', 'null')
    ]
    if not real_cols:
        return df

    rows_to_drop = []
    for r_idx in range(1, len(df)):
        row_vals = [str(v).strip().lower() for v in df.iloc[r_idx] if pd.notna(v) and str(v).strip() and str(v).strip().lower() != 'nan']
        if not row_vals:
            continue
        # 1. 优先检查是否为 "续表" / "(continued)" 跨页注记行
        if len(row_vals) <= 2 and any(re.search(r'^(?:续表|接上表|\(contd|\(continued|continued table)', v) for v in row_vals):
            rows_to_drop.append(r_idx)
            continue
        # 2. 检查是否为跨页重复打印的表头行
        # 真实表头应由非纯数据文本构成，严禁把包含合法数据值的行误删为重复表头
        if len(row_vals) >= 2:
            num_numeric = sum(1 for v in row_vals if is_pure_data_value(v))
            if num_numeric > 0 or (num_numeric / max(1, len(row_vals))) >= 0.25:
                continue

            non_data_vals = [v for v in row_vals if not is_pure_data_value(v)]
            if non_data_vals:
                matches = sum(1 for v in non_data_vals if any(v == c or v in c.split() for c in real_cols))
                if (matches / max(1, len(non_data_vals))) >= 0.75 and matches >= 2:
                    rows_to_drop.append(r_idx)
                    continue

    if rows_to_drop:
        print(f"[Postprocess] 自动剥离跨页重复表头/续表标记行 (共 {len(rows_to_drop)} 行: {rows_to_drop})")
        drop_set = set(rows_to_drop)
        keep_indices = [i for i in range(len(df)) if i not in drop_set]
        attrs = df.attrs.copy() if hasattr(df, 'attrs') else {}
        df = df.iloc[keep_indices].reset_index(drop=True)
        df.attrs = attrs

    return df

_HEADER_KEYWORDS = {
    'sample', 'specimen', 'id', 'name', 'title', 'type', 'category', 'group',
    'item', 'date', 'year', 'month', 'time', 'author', 'description', 'lithology',
    'mineral', 'location', 'formation', 'unit', 'station', 'site', 'method',
    'parameter', 'value', 'total', 'mean', 'average', 'std', 'score', 'ratio',
    'status', 'result', 'note', 'label', 'index', 'variable', 'factor', 'element',
    'country', 'city', 'state', 'province', 'region', 'target', 'source', 'model',
    'class', 'rank', 'level', 'code', 'sum', 'count',
    '样品', '矿物', '岩性', '编号', '点号', '类别', '类型', '名称', '地层', '位置', '含量'
}


def is_default_or_unnamed_columns(cols) -> bool:
    """
    智能判定表头是否为解析器/pandas默认生成的占位列名（如 0, 1, 2 或 Col_1, Col_2, Unnamed: 0 等），
    绝不能将真实数值/年份表头（如 2020, 2021）误判为系统默认列名。
    """
    if cols is None:
        return True
    cols_list = list(cols)
    n = len(cols_list)
    if n == 0:
        return True

    # 1. 0-based 默认整数序列: [0, 1, ..., n-1] 或 ['0', '1', ..., str(n-1)]
    if cols_list == list(range(n)) or [str(c).strip() for c in cols_list] == [str(i) for i in range(n)]:
        return True

    # 3. 检查是否每个列名都是系统生成的无意义占位符 (如 Col_1, Unnamed, nan, 空字符串)
    all_placeholders = all(
        pd.isna(c) or
        str(c).strip() == "" or
        re.match(r'^(?:col[_\s]*\d+|unnamed(?::|\b.*)?|none|nan)$', str(c).strip(), re.IGNORECASE)
        for c in cols_list
    )
    if all_placeholders:
        return True

    return False


def should_promote_first_row(df: pd.DataFrame) -> bool:
    """
    智能判定默认或无表头表格的首行是否应提升为列名。
    防吞数据与防表消失原则：
    1. 单行表 (len(df) < 2) 绝对禁止提升首行（避免整表消失，造成数据吞噬）；
    2. 首行若包含普通数值/科学计数法且该列后续行也是数值（如 A01/13、1e-3/2e-3），该单元格必为数据值而非列名，禁止提升；
    3. 支持科学年份表头（如 2020 / 2021），当首行为年份且后续行为普通数值（非年份）时，识别为年份列名；
    4. 支持文本列名覆盖在数值数据列上（如 Sample, Concentration），允许提升；
    5. 全文本表首行包含常见显式表头关键词时允许提升。
    """
    if df is None or len(df) < 2:
        return False

    def _is_num(val):
        if val is None or pd.isna(val):
            return False
        s = str(val).strip().replace(',', '')
        if not s:
            return False
        if re.fullmatch(r'(?:[<>≤≥]\s*)?[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?', s):
            return True
        if re.fullmatch(r'(?:n\.?\s*d\.?|b\.?d\.?l\.?|n/?a|none|[-–—]+)', s, re.I):
            return True
        try:
            float(s)
            return True
        except (ValueError, TypeError):
            return False

    def _is_yr(val):
        if val is None or pd.isna(val):
            return False
        s = str(val).strip()
        if re.match(r'^(?:18\d\d|19\d\d|20\d\d|2100)$', s):
            return True
        if re.match(r'^(?:FY\s*)?(?:18\d\d|19\d\d|20\d\d)(?:[-/](?:18\d\d|19\d\d|20\d\d|\d{2}))?(?:[A-Za-z])?$', s, re.IGNORECASE):
            return True
        return False

    first_row = [str(x).strip() if pd.notna(x) else '' for x in df.iloc[0]]
    rest_df = df.iloc[1:]

    # 如果首行单元格本身就是系统占位符 (Col_1, Col_2, Unnamed)，绝不能作为表头
    if any(re.match(r'^(?:Col[_\s]*\d+|Unnamed\b)', c, re.IGNORECASE) for c in first_row if c):
        return False

    has_text_over_numeric = False
    has_year_headers = False
    all_year_headers = True

    for col_idx in range(len(first_row)):
        c0 = first_row[col_idx]
        sub_vals = [str(x).strip() for x in rest_df.iloc[:, col_idx] if pd.notna(x) and str(x).strip() != '']
        if not sub_vals:
            all_year_headers = False
            continue

        c0_is_num = _is_num(c0)
        c0_is_yr = _is_yr(c0)
        sub_num_count = sum(1 for v in sub_vals if _is_num(v))
        sub_is_mostly_num = (sub_num_count / len(sub_vals)) >= 0.5
        sub_yr_count = sum(1 for v in sub_vals if _is_yr(v))
        sub_is_mostly_yr = (sub_yr_count / len(sub_vals)) >= 0.5

        if not c0_is_yr or sub_is_mostly_yr:
            all_year_headers = False

        if c0_is_num and not c0_is_yr:
            # 首行该单元格是普通数字或科学计数法 (如 13, 1e-3)
            if sub_is_mostly_num:
                # 后续行也是数值 -> 这是数据列，首行绝非表头
                return False

        if c0_is_yr and sub_is_mostly_num and not sub_is_mostly_yr:
            # 首行为年份，后续行为普通数值指标 -> 真实年份表头
            has_year_headers = True

        if not c0_is_num and c0 and sub_is_mostly_num:
            # 首行为文本标签，后续行为数值 -> 文本表头
            has_text_over_numeric = True

    if has_year_headers or all_year_headers:
        return True
    if has_text_over_numeric:
        return True

    has_header_kw = any(c.lower() in _HEADER_KEYWORDS for c in first_row if c)
    if has_header_kw:
        return True

    # 支持多词复合表头（如 "Deposit Name", "Deposit Type", "Principal Host Rocks" 等全文本汇总表）
    non_empty_fr = [c for c in first_row if c]
    if (
        len(df) >= 2
        and len(non_empty_fr) >= max(2, int(len(first_row) * 0.6))
        and not any(_is_num(c) for c in non_empty_fr)
        and max((len(c) for c in non_empty_fr), default=0) <= 45
        and "。" not in " ".join(non_empty_fr)
    ):
        extended_hdr_tokens = _HEADER_KEYWORDS | {
            "deposit", "rock", "rocks", "host", "age", "stage", "commodity",
            "feature", "characteristic", "composition", "condition",
            "时代", "年龄", "阶段", "特征", "备注", "说明", "单位", "来源", "矿石",
            "要素", "分类", "内容", "模型", "名称", "指标", "项目", "地区", "矿区", "方式", "条件", "范围",
        }
        tok_hits = 0
        for cell_s in non_empty_fr:
            words = [w for w in re.split(r"[\s/_(),;:]+", cell_s.lower()) if w]
            if any(w in extended_hdr_tokens for w in words) or any(
                not kw.isascii() and kw in cell_s for kw in extended_hdr_tokens
            ):
                tok_hits += 1
        if tok_hits >= 1 and (len(non_empty_fr) <= 3 or len(set(non_empty_fr)) <= 3 or tok_hits >= 2):
            return True

    return False


def _clean_vlm_dataframe(df: pd.DataFrame, original_attrs: dict, preserve_scripts: bool = False) -> pd.DataFrame:
    """针对 PaddleOCR-VL-1.6 / MinerU 的零破坏直通管道 (Zero-Destructive Pass-Through)。"""
    # 0. 若表头为纯默认数字或系统占位符 (如 0, 1, 2 或 Col_1, Col_2)，检查首行是否应提升为表头
    is_default_cols = original_attrs.get('header_source') != 'explicit' and is_default_or_unnamed_columns(df.columns)
    if is_default_cols and should_promote_first_row(df):
        first_row = [clean_latex_and_ocr(clean_text(str(x)), preserve_scripts=preserve_scripts).strip() for x in df.iloc[0]]
        df = df.iloc[1:].reset_index(drop=True)
        df.columns = first_row
    elif is_default_cols:
        df.columns = [f"Col_{i+1}" for i in range(len(df.columns))]

    # 1. 规范化表头字符（保留 MultiIndex 展开的真实列名）
    df.columns = [clean_latex_and_ocr(clean_text(str(c)), preserve_scripts=preserve_scripts) if c is not None else f"Col_{i+1}" for i, c in enumerate(df.columns)]
    
    # 确保列名唯一性
    if not df.columns.is_unique:
        seen = set()
        unique_cols = []
        for idx, col in enumerate(df.columns):
            candidate = str(col) if (col is not None and str(col).strip()) else f"Col_{idx+1}"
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
        df.columns = unique_cols

    # 2. 安全单元格清洗与地学符号无损规整（不拆分文本）
    # 区分 Python None/np.nan 与合法的单元格文本 "None"，杜绝误删 "None"
    def _clean_cell(x):
        if x is None:
            return ""
        if isinstance(x, float) and np.isnan(x):
            return ""
        s = str(x)
        return clean_latex_and_ocr(clean_text(s), preserve_scripts=preserve_scripts)

    df = df_map(df, _clean_cell)

    # 3. 剥离跨页拼接中可能残留的印刷重复表头行
    df = strip_embedded_duplicate_headers(df)

    # 3b. 安全拆分确定无疑的多值纯数值/区间挤压列（如 D5KIBZYQ 全角挤压数、3TEXE9KX），并规范化小数点空格
    df = expand_squeezed_columns(df)

    # 4. 去除完全空白行与列（含空字符串 "" 及 MultiIndex Unnamed 占位间隔列）
    df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
    _vlm_cols_to_drop = []
    for _c_idx, _c_name in enumerate(df.columns):
        _cs = str(_c_name).strip().lower()
        _is_ph = (
            _cs in ('', 'nan', 'none', 'null', 'unnamed')
            or _cs.isdigit()
            or bool(re.match(r'^(?:unnamed(?:[\s_:]*\d+)?|col(?:umn)?(?:[\s_:]*\d+)?)$', _cs))
            or bool(re.match(r"^\(\s*(?:['\"]?(?:unnamed(?:[\s_:]*\d+)?(?:_level_\d+)?|nan|none|null)['\"]?\s*,?\s*)+\)$", _cs))
        )
        if _is_ph:
            _col_vals = [str(x).strip() for x in df.iloc[:, _c_idx] if pd.notnull(x) and str(x).strip().strip('\xa0\u3000') not in ('', 'nan', 'none', 'null')]
            if len(_col_vals) == 0 and (len(df.columns) - len(_vlm_cols_to_drop) > 1):
                _vlm_cols_to_drop.append(_c_idx)
    if _vlm_cols_to_drop:
        _keep_idx = [i for i in range(len(df.columns)) if i not in _vlm_cols_to_drop]
        df = df.iloc[:, _keep_idx]

    # 4a. 展开字符串化的 MultiIndex 元组列名（如 "('Tm(℃)', '范围')" -> "Tm(℃) > 范围"）
    _flat_vlm_cols = []
    for _ci, _cn in enumerate(df.columns):
        _s_cn = str(_cn).strip()
        _m_tup = re.match(r"^\(\s*['\"](.+?)['\"]\s*,\s*['\"](.+?)['\"]\s*\)$", _s_cn)
        if isinstance(_cn, tuple):
            _parts = [str(p).strip() for p in _cn if str(p).strip() and not re.match(r'^unnamed(?:[\s_:]*(?:\d+|level_\d+))*$', str(p).strip(), re.I)]
            _dedup = []
            for _p in _parts:
                if not _dedup or _p != _dedup[-1]:
                    _dedup.append(_p)
            _flat_vlm_cols.append(' > '.join(_dedup) if _dedup else f"Col_{_ci+1}")
        elif _m_tup:
            _parts = [p.strip() for p in _m_tup.groups() if p.strip() and not re.match(r'^unnamed(?:[\s_:]*(?:\d+|level_\d+))*$', p.strip(), re.I)]
            _dedup = []
            for _p in _parts:
                if not _dedup or _p != _dedup[-1]:
                    _dedup.append(_p)
            _flat_vlm_cols.append(' > '.join(_dedup) if _dedup else f"Col_{_ci+1}")
        else:
            _flat_vlm_cols.append(_cn)
    if len(set(str(x) for x in _flat_vlm_cols)) < len(_flat_vlm_cols):
        _seen_fvc = {}
        _uniq_fvc = []
        for _fc in _flat_vlm_cols:
            _sfc = str(_fc)
            if _sfc not in _seen_fvc:
                _seen_fvc[_sfc] = 1
                _uniq_fvc.append(_fc)
            else:
                _seen_fvc[_sfc] += 1
                _uniq_fvc.append(f"{_sfc}_{_seen_fvc[_sfc]}")
        _flat_vlm_cols = _uniq_fvc
    df.columns = _flat_vlm_cols

    # 4b. olmOCR 2 学术尾注与注释分离
    df = separate_table_footnotes(df)

    # 5. 数值类型安全推断（使数值列在 Excel 中呈现为可计算的真实数值，同时保护文本标签与前导零编号）
    for col in df.columns:
        vals = df[col].tolist()
        non_empty = [v for v in vals if pd.notna(v) and str(v).strip() != ""]
        if not non_empty:
            continue

        def _can_be_numeric(v):
            if isinstance(v, bool):
                return False
            if isinstance(v, (int, float)):
                return True
            s = str(v).replace(',', '').strip()
            # 保护带前导零的代码/样号（如 001, 08, -001）避免失真
            if re.match(r'^[+-]?0\d+$', s):
                return False
            # 保护 > 15 位的超长整数/样号/条形码/ID，防止 IEEE 754 精度截断
            if re.match(r'^[+-]?\d+$', s) and len(s.lstrip('+-')) > 15:
                return False
            try:
                float(s)
                return True
            except (ValueError, TypeError):
                return False

        num_count = sum(1 for v in non_empty if _can_be_numeric(v))
        # 若非空单元格大部分为数值（例如 >= 50%），安全推断为数值类型
        if num_count / len(non_empty) >= 0.5:
            df[col] = df[col].apply(lambda x: try_numeric(x) if _can_be_numeric(x) else x)

    # 6. 转义 Excel 公式
    df.columns = [escape_formula(c) for c in df.columns]
    df = df_map(df, escape_formula)

    if hasattr(df, 'attrs'):
        current_fn = df.attrs.get('footnotes', [])
        if isinstance(current_fn, str):
            current_fn = [current_fn]
        df.attrs.update(original_attrs)
        if current_fn:
            existing_fn = df.attrs.get('footnotes', [])
            if isinstance(existing_fn, str):
                existing_fn = [existing_fn]
            if not existing_fn:
                df.attrs['footnotes'] = list(current_fn) if isinstance(current_fn, (list, tuple)) else [str(current_fn)]
            elif isinstance(existing_fn, list) and current_fn != existing_fn:
                df.attrs['footnotes'] = list(dict.fromkeys(list(existing_fn) + list(current_fn)))
    return df


def smart_flatten_headers(
    header_rows: List[List[str]],
    delimiter: str = " > ",
    unit_brackets: bool = True
) -> List[str]:
    """
    SMART (Semantic Header Flattening) 启发式多级表头语义展平算法。
    参考: SMART: Semantic Header Flattening and Pseudo-Code-Style Reasoning for LLM-based Complex Table QA
    
    核心机制:
    1. 跨列前向填充 (Colspan Forward-Fill): 顶级表头跨多列时自动延展覆盖其辖下子列;
    2. 语义层级保真拼接 (Hierarchical Lineage): 使用语义层级符号 (' > ' 或 '/') 拼接路径;
    3. 语义冗余消解 (Deduplication): 当子列名已包含父列核心词时自动消解冗余前缀;
    4. 科学单位/计量括号保护: 将尾部单位规范化绑定至叶子节点 (如 '[wt%]' 或 '(g/t)')。
    """
    if header_rows is None:
        return []
    if isinstance(header_rows, pd.MultiIndex):
        if len(header_rows) == 0:
            return []
        header_rows = [
            [col[lvl] if isinstance(col, tuple) and lvl < len(col) else col for col in header_rows]
            for lvl in range(header_rows.nlevels)
        ]
    elif isinstance(header_rows, pd.Index):
        if len(header_rows) == 0:
            return []
        header_rows = [list(header_rows)]
    elif isinstance(header_rows, pd.DataFrame):
        if header_rows.empty:
            return []
        header_rows = header_rows.values.tolist()
    elif isinstance(header_rows, np.ndarray):
        if header_rows.size == 0:
            return []
        header_rows = [header_rows.tolist()] if header_rows.ndim == 1 else header_rows.tolist()
    else:
        header_rows = list(header_rows)
        if not header_rows:
            return []
    if len(header_rows) == 1:
        return [str(c).strip() if str(c).strip() and str(c).lower() != 'nan' else f"Col_{i+1}" for i, c in enumerate(header_rows[0])]

    num_cols = max(len(r) for r in header_rows)
    padded_rows = []
    for r in header_rows:
        row_str = [str(c).strip() if c is not None and str(c).strip().lower() != 'nan' else '' for c in r]
        if len(row_str) < num_cols:
            row_str.extend([''] * (num_cols - len(row_str)))
        padded_rows.append(row_str[:num_cols])

    # 1. 跨列前向填充 (Colspan Forward-Fill，严格受限于上层父分类边界)
    filled_rows = []
    for r_idx, r in enumerate(padded_rows):
        if r_idx < len(padded_rows) - 1:
            filled = []
            curr_parent = ""
            for c_idx, c in enumerate(r):
                # 若存在上层表头，检查当前列的上层父分类是否发生边界切换
                if r_idx > 0 and c_idx > 0:
                    upper_prev = filled_rows[r_idx - 1][c_idx - 1]
                    upper_curr = filled_rows[r_idx - 1][c_idx]
                    if upper_prev != upper_curr:
                        curr_parent = ""
                if c:
                    curr_parent = c
                filled.append(curr_parent if curr_parent else c)
            filled_rows.append(filled)
        else:
            filled_rows.append(r)

    # 2. 逐列语义层级拼接与冗余消解
    flattened_cols = []
    for c_idx in range(num_cols):
        col_hierarchy = []
        for r in filled_rows:
            val = r[c_idx]
            if not val or val.lower() == 'nan':
                continue
            val_clean = clean_latex_and_ocr(clean_text(val)).strip()
            if not val_clean or val_clean.lower() == 'nan':
                continue
            if col_hierarchy and col_hierarchy[-1].lower() == val_clean.lower():
                continue
            col_hierarchy.append(val_clean)

        if not col_hierarchy:
            flattened_cols.append(f"Col_{c_idx+1}")
            continue

        if len(col_hierarchy) == 1:
            flattened_cols.append(col_hierarchy[0])
            continue

        # 3. 语义冗余消解 (例如 父="SiO2 (wt%)", 子="SiO2" -> "SiO2 (wt%)")
        # 采用词边界/Token 级匹配，严禁用无边界子串将短元素名 (如 "S", "C", "O", "Si", "Al") 吞入父表头 (如 "Content", "Composition")
        def _is_header_token_redundant(short_s: str, long_s: str) -> bool:
            s_l = short_s.strip().lower()
            l_l = long_s.strip().lower()
            if s_l == l_l:
                return True
            if len(s_l) <= 2 and s_l.isascii():
                return False
            if s_l.isascii():
                return bool(re.search(r'(?:^|[\s\(\[/,;_\-])' + re.escape(s_l) + r'(?:$|[\s\)\]/,;_\-])', l_l))
            return s_l in l_l

        deduped = []
        for level in col_hierarchy:
            if not deduped:
                deduped.append(level)
            else:
                prev = deduped[-1]
                if len(level) > len(prev) and _is_header_token_redundant(prev, level):
                    deduped[-1] = level
                elif _is_header_token_redundant(level, prev):
                    pass
                else:
                    deduped.append(level)

        joined_name = delimiter.join(deduped)
        flattened_cols.append(joined_name)

    return flattened_cols


def _detect_and_promote_header(df: pd.DataFrame) -> pd.DataFrame:
    """启发式探测并重塑表头，消除正文污染与多层子表头粘连。"""
    first_col_str = str(df.columns[0]).strip()
    _placeholder_col_re = re.compile(r'^(?:unnamed(?:\s*[:_]\s*\d+)?|col(?:umn)?[_\s]*\d+|nan|none|_\d+)$', re.IGNORECASE)
    unnamed_count = sum(
        1 for c in df.columns
        if str(c).strip() == '' or str(c).strip().isdigit() or _placeholder_col_re.match(str(c).strip())
    )
    
    # 严禁将正常的 "Mineral" / "Geol. stage" 首列误判为期刊运行页眉
    first_col_lower = first_col_str.lower()
    is_running_header = (
        first_col_str.isdigit() or 
        re.match(r'^(?:19|20)\d{2}$', first_col_str) or
        any(kw in first_col_lower for kw in ['journal', 'reviews', 'vol.', 'pp.', 'page ', 'et al', 'sciencedirect', 'springer']) or
        (('geol' in first_col_lower or 'mineral' in first_col_lower) and ('/' in first_col_lower or bool(re.search(r'\b(?:19|20)\d{2}\b', first_col_lower))))
    )
    is_default_cols = all(
        isinstance(c, int) or _placeholder_col_re.match(str(c).strip()) or str(c).strip().isdigit() or str(c).strip() == ''
        for c in df.columns
    )
    is_corrupted_header = is_running_header or (unnamed_count >= max(2, len(df.columns) * 0.4)) or is_default_cols

    scientific_kws = [
        'sample', 'mineral', 'location', 'stage', 'type', 'element',
        'composition', 'fluid', 'temperature', 'melting', 'density',
        'th', 'tm', 'formula', 'paragenesis', 'gangue', 'ore',
        'isotope', 'delta', 'δ', 'age', 'date', 'ppm', 'ppb', 'wt', 'wt%', 'at%',
        'sb', 'au', 'cu', 'pb', 'zn', 'as', 'fe', 'sio2', 'tio2', 'al2o3',
        '样品', '矿物', '阶段', '流体', '同位素', '年龄', '地层',
        '温阶', '代号', '岩性', '含量', '品位', '深度', '标高',
        'w_b', '10^', '×10', 'icp', 'la-icp', 'epma', '点号', '测点',
        '矿床类型', '矿床名称', '规模', '大地构造', '控矿构造', '赋矿层位', '矿体形态', '蚀变特征', '成矿年龄', '数据来源'
    ]

    def _matches_scientific_header(row_cells_list: list, row_str_low: str) -> bool:
        cell_low_set = {c.strip().lower() for c in row_cells_list if c.strip()}
        for kw in scientific_kws:
            if len(kw) == 1 and kw.isascii():
                if kw in cell_low_set:
                    return True
            elif kw.isascii() and kw.isalpha():
                if re.search(r'\b' + re.escape(kw) + r'\b', row_str_low):
                    return True
            else:
                if kw in row_str_low:
                    return True
        return False

    # 检查单列角落占位首列名（如 MultiIndex HTML 转换后常见的 ['Unnamed: 0', 'SiO2', 'Al2O3', ...] 且首行 1..N 列为空）
    if not is_corrupted_header and len(df) >= 2 and df.shape[1] >= 2 and _placeholder_col_re.match(first_col_str):
        _rest_real = all(not _placeholder_col_re.match(str(c).strip()) and str(c).strip() != '' for c in df.columns[1:])
        if _rest_real:
            _r0_c0 = str(df.iat[0, 0]).strip()
            _r0_rest_empty = all(
                pd.isna(df.iat[0, _ci]) or str(df.iat[0, _ci]).strip().lower() in ('', 'nan', 'none', 'null')
                for _ci in range(1, df.shape[1])
            )
            if _r0_c0 and _r0_c0.lower() not in ('nan', 'none', 'null') and _r0_rest_empty and len(_r0_c0) <= 30:
                _new_c = list(df.columns)
                _new_c[0] = _r0_c0
                df = df.iloc[1:].reset_index(drop=True)
                df.columns = _new_c
                first_col_str = str(df.columns[0]).strip()

    # 检查第一列列名是否为纯浮点数值/纯数据误当表头（如 33.42, 0.025）
    is_numeric_col_name = bool(re.match(r'^-?\d+(?:\.\d+)?$', first_col_str))
    if is_numeric_col_name and not is_corrupted_header:
        # 首行是纯数值数据，恢复为数据行，表头设为默认占位符待下方促进
        df = pd.DataFrame([list(df.columns)] + df.values.tolist())
        is_corrupted_header = True

    if is_corrupted_header and len(df) > 0:
        best_header_idx = -1
        # 扫描前 80 行寻找真实科学数据表头起始行，彻底剔除上方误卷入的正文段落
        for idx in range(min(80, len(df))):
            row_cells = [str(val).strip() for val in df.iloc[idx]]
            valid_cells = [c for c in row_cells if c and c.lower() not in ('nan', 'none', 'null', '-', '—', '')]
            if not valid_cells:
                continue
            row_str = ' '.join(valid_cells).lower()
            non_num_cells = sum(
                1 for c in valid_cells
                if not c.replace('.', '').replace('-', '').replace(',', '').replace('%', '').replace('+', '').isdigit()
            )
            # 排除纯页眉行、正文陈述句行以及被换行符打包成多行数据块的未切分行
            if max((c.count('\n') for c in valid_cells), default=0) >= 3:
                continue
            if any(kw in row_str for kw in ['reviews', 'sciencedirect', 'vol.', 'pp.', 'page ']):
                continue
            if '。' in row_str or '以期建立' in row_str or '进而研究' in row_str:
                continue
            if _matches_scientific_header(row_cells, row_str):
                best_header_idx = idx
                break
            if idx < 5 and len(valid_cells) >= max(2, int(len(row_cells) * 0.4)) and non_num_cells >= len(valid_cells) * 0.4:
                best_header_idx = idx
                break

        if best_header_idx != -1:
            new_headers = [str(x).strip() for x in df.iloc[best_header_idx]]
            header_consumed = 1
            # 检查是否有第二层或更多层子表头/单位行 (最高支持 3 层)
            header_layers = [new_headers]
            for extra_offset in range(1, 3):
                sub_pos = best_header_idx + extra_offset
                # 至少保留 1 行数据，绝不把全表最后一行也吞并成表头
                if sub_pos + 1 >= len(df):
                    break
                sub_cells = [str(val).strip() for val in df.iloc[sub_pos]]
                sub_non_empty = [c for c in sub_cells if c and c.lower() != 'nan']
                if not sub_non_empty:
                    break
                sub_non_num = sum(1 for c in sub_non_empty if not c.replace('.', '').replace('-', '').replace(',', '').replace('%', '').replace('+', '').replace('~', '').isdigit())
                max_sub_len = max((len(c) for c in sub_non_empty), default=0)
                is_all_units = all(
                    re.match(r'^\(.*\)$', c) or c in ('%', 'wt%', 'wt.%', 'ppm', 'ppb', 'g/t', 'MPa', '°C', '‰')
                    for c in sub_non_empty
                )
                prev_layer = header_layers[-1]
                has_span_gaps = (
                    any(not c or c.lower() == 'nan' for c in prev_layer)
                    or len(sub_non_empty) < len(prev_layer) * 0.85
                    or any(prev_layer[i] == prev_layer[i + 1] and prev_layer[i] for i in range(len(prev_layer) - 1))
                )
                sub_header_tok_re = re.compile(
                    r'^(?:mean|avg|min|max|sd|std|se|2σ|1σ|rsd|n|core|rim|wt%|ppm|ppb|unit|δ\d+[a-z]+|[a-z]{1,2}2?o\d*)$',
                    re.IGNORECASE,
                )
                has_sub_kw = sum(1 for c in sub_non_empty if sub_header_tok_re.match(c)) >= max(2, int(len(sub_non_empty) * 0.4))
                # 下一行显著更偏数值时，说明当前行仍属字段子表头而非首行数据
                next_cells = [str(val).strip() for val in df.iloc[sub_pos + 1] if str(val).strip() not in ('', 'nan')]
                next_num_cnt = sum(1 for c in next_cells if is_pure_data_value(c))
                sub_num_cnt = sum(1 for c in sub_non_empty if is_pure_data_value(c))
                next_much_more_numeric = bool(next_cells) and (next_num_cnt / len(next_cells)) >= 0.5 and (sub_num_cnt / len(sub_non_empty)) < 0.25

                if is_all_units or (
                    sub_non_num >= len(sub_cells) * 0.4
                    and max_sub_len <= 30
                    and (has_span_gaps or has_sub_kw or next_much_more_numeric)
                ):
                    header_layers.append(sub_cells)
                    header_consumed += 1
                else:
                    break
            if len(header_layers) > 1:
                new_headers = smart_flatten_headers(header_layers)

            df.columns = [h if h and h != 'nan' else f"Col_{i+1}" for i, h in enumerate(new_headers)]
            df = df.iloc[best_header_idx + header_consumed:].reset_index(drop=True)

    return df


def _filter_noise_and_placeholders(df: pd.DataFrame) -> pd.DataFrame:
    """清理空列、无有效数据的占位列以及嵌入的跨页噪声行。"""
    # Drop all-NaN columns and trailing empty _nan columns
    df = df.dropna(how='all', axis=1)
    df = df.loc[:, ~df.columns.astype(str).str.lower().str.endswith('_nan')]
    df = df.loc[:, ~df.columns.astype(str).str.lower().str.endswith('_none')]
    
    # Drop any 'Unnamed', 'nan', integer, MultiIndex tuple-Unnamed, or placeholder column that has no real data
    cols_to_drop = []
    # 确保在处理前使用 object 类型，防止写入文本时触发 float64 类型异常
    df = df.astype(object)
    for c_idx, col in enumerate(df.columns):
        col_str = str(col).strip().lower()
        is_tuple_unnamed = (
            (isinstance(col, tuple) and all(
                str(p).strip().lower() in ['', 'nan', 'none', 'null']
                or bool(re.match(r'^unnamed(?:[\s_:]*(?:\d+|level_\d+))*$', str(p).strip().lower()))
                for p in col
            ))
            or bool(re.match(r"^\(\s*(?:['\"]?(?:unnamed(?:[\s_:]*\d+)?(?:_level_\d+)?|nan|none|null)['\"]?\s*,?\s*)+\)$", col_str))
        )
        is_placeholder_col = (
            col_str in ['', 'nan', 'none', 'null', 'unnamed'] or
            col_str.isdigit() or
            is_tuple_unnamed or
            bool(re.match(r'^(?:unnamed(?:[\s_:]*\d+)?|col(?:umn)?(?:[\s_:]*\d+)?)$', col_str))
        )
        # 任何纯空间隔列（所有单元格仅为空白/空串/nan/none，含 HTML 空白占位列）在总列数 > 1 时安全移除
        valid_vals = [
            str(x).strip().strip('\xa0\u3000')
            for x in df.iloc[:, c_idx]
            if pd.notnull(x) and str(x).strip().strip('\xa0\u3000').lower() not in ['', 'nan', 'none', 'null']
        ]
        if len(valid_vals) == 0 and (len(df.columns) - len(cols_to_drop) > 1):
            if is_placeholder_col or col_str == '':
                cols_to_drop.append(c_idx)
    if cols_to_drop:
        _keep_col_indices = [i for i in range(len(df.columns)) if i not in cols_to_drop]
        df = df.iloc[:, _keep_col_indices]

    # 展开 MultiIndex 或字符串化元组列名（如 "('Tm(℃)', '范围')" -> "Tm(℃) > 范围"）
    _flat_cols = []
    for _ci, _cn in enumerate(df.columns):
        _s_cn = str(_cn).strip()
        _m_tup = re.match(r"^\(\s*['\"](.+?)['\"]\s*,\s*['\"](.+?)['\"]\s*\)$", _s_cn)
        if isinstance(_cn, tuple):
            _parts = [str(p).strip() for p in _cn if str(p).strip() and not re.match(r'^unnamed(?:[\s_:]*(?:\d+|level_\d+))*$', str(p).strip(), re.I)]
            _dedup = []
            for _p in _parts:
                if not _dedup or _p != _dedup[-1]:
                    _dedup.append(_p)
            _flat_cols.append(' > '.join(_dedup) if _dedup else f"Col_{_ci+1}")
        elif _m_tup:
            _parts = [p.strip() for p in _m_tup.groups() if p.strip() and not re.match(r'^unnamed(?:[\s_:]*(?:\d+|level_\d+))*$', p.strip(), re.I)]
            _dedup = []
            for _p in _parts:
                if not _dedup or _p != _dedup[-1]:
                    _dedup.append(_p)
            _flat_cols.append(' > '.join(_dedup) if _dedup else f"Col_{_ci+1}")
        else:
            _flat_cols.append(_cn)
    if len(set(str(x) for x in _flat_cols)) < len(_flat_cols):
        _seen_fc = {}
        _uniq_fc = []
        for _fc in _flat_cols:
            _sfc = str(_fc)
            if _sfc not in _seen_fc:
                _seen_fc[_sfc] = 1
                _uniq_fc.append(_fc)
            else:
                _seen_fc[_sfc] += 1
                _uniq_fc.append(f"{_sfc}_{_seen_fc[_sfc]}")
        _flat_cols = _uniq_fc
    df.columns = _flat_cols

    # 识别并过滤噪声行与列索引行（严格依据位置、序列与表头证据）
    rows_to_drop = set()
    prev_was_repeated_header = False
    col_names_lower = [str(c).strip().lower() for c in df.columns]
    real_col_names = {
        c for c in col_names_lower
        if not c.isdigit() and c not in ['', 'nan', 'none', 'null', 'unnamed']
        and not re.match(r'^(?:unnamed|col(?:umn)?)(?:[\s_:]*\d+)?$', c)
    }

    for r_idx in range(len(df)):
        row = df.iloc[r_idx]
        cells = [str(x).strip() for x in row.values if pd.notnull(x) and str(x).strip() != '']
        if not cells:
            continue
        row_text = " ".join(cells)

        # 1. 独立续表标题横幅行 (e.g. "Table 2 (continued)")
        if re.search(r'^\s*(?:Table|表)\s*\d+(?:\.\d+)?.*|\b(?:continued|cont\'d|contd)\b|\bTable\s*\(cont', row_text, re.IGNORECASE):
            num_cells = len(cells)
            non_text_cells = sum(1 for c in cells if re.search(r'\d', c))
            if num_cells <= 2 or non_text_cells == 0:
                rows_to_drop.add(r_idx)
                continue

        # 2. 识别跨页合并后残留的重复表头行 (仅针对真实文本表头，严禁对数字或占位列名匹配)
        num_numeric_in_cells = sum(1 for c in cells if is_pure_data_value(c))
        if num_numeric_in_cells > 0 or (num_numeric_in_cells / max(1, len(cells))) >= 0.25:
            is_repeat_header = False
        else:
            matching_header_cells = sum(1 for c in cells if any(c.lower() == r or c.lower() in r.split() for r in real_col_names)) if real_col_names else 0
            is_repeat_header = len(cells) >= 3 and bool(real_col_names) and (matching_header_cells / len(cells) >= 0.75)
        if is_repeat_header and r_idx > 0:
            rows_to_drop.add(r_idx)
            prev_was_repeated_header = True
            continue

        # 3. 识别列索引行 (必须具有明确的显式语法证据如 (1), (2) 或 [1], [2]，绝不凭单纯裸整数误删合法数据)
        is_valid_position = (r_idx == 0) or prev_was_repeated_header
        if is_valid_position and len(cells) >= 3 and len(cells) == len(df.columns):
            raw_ints = []
            has_explicit_syntax = False
            for c in cells:
                m_idx = re.match(r'^(?:[\(\[]\s*(\d+)\s*[\)\]]|(\d+)(?:\.0+)?)$', c)
                if m_idx:
                    raw_ints.append(int(m_idx.group(1) or m_idx.group(2)))
                    if m_idx.group(1) is not None:
                        has_explicit_syntax = True
                else:
                    break
            if len(raw_ints) == len(cells):
                is_seq = (raw_ints == list(range(len(cells))) or raw_ints == list(range(1, len(cells) + 1)))
                if is_seq and has_explicit_syntax:
                    rows_to_drop.add(r_idx)
                    prev_was_repeated_header = False
                    continue

        prev_was_repeated_header = False

    if rows_to_drop:
        df = df.drop(index=df.index[list(rows_to_drop)]).reset_index(drop=True)
    df = separate_table_footnotes(df)
    return df



def is_paywall_table(df) -> bool:
    """
    检查表格是否为付费墙、登录拦截或Cookie弹窗提示。
    采用严格词边界匹配与强/弱关键词共现策略，彻底避免 parent/different/register of samples 误杀。
    """
    if df is None or df.empty or len(df) > 4:
        return False
    cells_text = ' '.join(str(val) for val in df.values.flatten() if val is not None)
    strong_paywall_patterns = [
        r'\binstitutional\s+login\b',
        r'\bpurchase\s+access\b',
        r'\baccept\s+cookies\b',
        r'\bcookie\s+policy\b',
        r'\bsubscription\s+required\b',
        r'\bsign\s+in\s+to\s+(?:view|access|read)\b',
        r'\baccess\s+through\s+your\s+institution\b',
        r'\brent\s+this\s+article\b',
        r'\bpurchase\s+instant\s+access\b',
    ]
    weak_paywall_terms = [
        r'\blogin\b',
        r'\bsign\s+in\b',
        r'\bsubscription\b',
        r'\brent\b',
        r'\bsubscribe\b',
        r'\bpaywall\b',
        r'\bopenathens\b',
        r'\bshibboleth\b',
    ]
    has_strong = any(re.search(pat, cells_text, re.IGNORECASE) for pat in strong_paywall_patterns)
    weak_hits = sum(1 for pat in weak_paywall_terms if re.search(pat, cells_text, re.IGNORECASE))
    return bool(has_strong or weak_hits >= 2)


def postprocess_dataframe(df, headers=None, preserve_scripts: bool = False):
    """Clean up and format the DataFrame safely and losslessly."""
    if df is None:
        return df

    # 领域模型向下解耦：若传入 ExtractedTable 统一对象，则处理其 underlying df 并同步属性
    if hasattr(df, 'df') and isinstance(df.df, pd.DataFrame):
        df.df = postprocess_dataframe(df.df, headers=headers, preserve_scripts=preserve_scripts)
        if hasattr(df, 'sync_attrs'):
            df.sync_attrs()
        return df

    if df.empty:
        return df
        
    original_attrs = df.attrs.copy() if hasattr(df, 'attrs') else {}
    extractor_name = str(original_attrs.get('extractor', '')).lower()
    source_name = str(original_attrs.get('source', '')).lower()
    is_vlm = (
        original_attrs.get('extractor') in ('mineru_api', 'mineru_cli') or
        str(original_attrs.get('mineru_source', '')).lower() in ('cli', 'api', 'cli_flash') or
        extractor_name in ('paddleocr_vl', 'mineru_api', 'mineru_cli', 'mineru', 'docling', 'teleocr') or
        source_name in ('paddleocr_vl', 'mineru_api', 'mineru_cli', 'mineru', 'docling', 'teleocr') or
        extractor_name.startswith('vlm')
    )

    # 1. 付费墙拦截判定（严格词边界匹配与多关键词共现，彻底避免 parent/different/register of samples 误杀）
    if is_paywall_table(df) or original_attrs.get('rejected_reason') == 'paywall':
        print("Warning: Detected paywall or login warning table. Isolating and rejecting table.")
        res_df = pd.DataFrame()
        res_df.attrs = original_attrs.copy()
        res_df.attrs['rejected_reason'] = 'paywall'
        res_df.attrs['rejected_raw_df'] = df.copy()
        return res_df

    df = df.copy().reset_index(drop=True)

    # 2. 针对 PaddleOCR-VL-1.6 / MinerU 官方高保真结构化表格的零破坏直通管道
    if is_vlm:
        return _clean_vlm_dataframe(df, original_attrs, preserve_scripts=preserve_scripts)

    # 3. 碎片化表检测：列数 >30 且填充率 <30% -> 丢弃
    if df.shape[1] > 30:
        total_cells = df.shape[0] * df.shape[1]
        non_empty = sum(1 for v in df.values.flatten() if v is not None and str(v).strip())
        fill_ratio = non_empty / total_cells if total_cells > 0 else 0
        if fill_ratio < 0.30:
            print(f"[Postprocess] 丢弃碎片化表: {df.shape[0]}r×{df.shape[1]}c, fill={fill_ratio:.1%}")
            return pd.DataFrame()

    # 4. 原生规则 / 本地兜底路径的启发式清洗流水线
    # 若表行极少但多列内部通过 '\n' 打包了大量数据行（典型如缺横线 pdfplumber 1×N 块），先展开再探测表头，
    # 防止 _detect_and_promote_header 将整块数据误提升为列名。
    if len(df) <= 3:
        _multiline_blob_cells = sum(
            1 for r_i in range(len(df)) for c_i in range(df.shape[1])
            if isinstance(df.iat[r_i, c_i], str) and df.iat[r_i, c_i].count('\n') >= 3
        )
        if _multiline_blob_cells >= 2:
            df = expand_multiline_subrows(df)

    # 步骤 A: 表头探测与层级重组
    df = _detect_and_promote_header(df)

    # 步骤 B: 表头覆盖与字符清洗
    if headers:
        if isinstance(headers, str):
            headers = [h.strip() for h in headers.split(',')]
        else:
            headers = list(headers)
        if len(headers) < len(df.columns):
            headers = headers + [f"Col{i}" for i in range(len(headers), len(df.columns))]
        else:
            headers = headers[:len(df.columns)]
        df.columns = headers
        
    df.columns = [clean_latex_and_ocr(clean_text(c), preserve_scripts=preserve_scripts) for c in df.columns]
    df = df_map(df, lambda x: clean_latex_and_ocr(clean_text(x), preserve_scripts=preserve_scripts) if isinstance(x, str) else x)

    # 保证列名唯一
    if not df.columns.is_unique:
        seen = set()
        unique_cols = []
        for idx, col in enumerate(df.columns):
            candidate = str(col) if (col is not None and str(col).strip()) else f"Col_{idx+1}"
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
        df.columns = unique_cols

    # 步骤 C: 行列展开（紧缩列、多行子行、章节分类）
    df = expand_squeezed_columns(df)
    df = expand_multiline_subrows(df)
    df = populate_section_categories(df)

    # 步骤 D: 噪声过滤、占位列清理与 olmOCR 2 启发式尾注分离（内部统一执行一次 separate_table_footnotes，避免双重剥离）
    df = _filter_noise_and_placeholders(df)


    # 步骤 E: 数值类型推断与公式转义
    df = df_map(df, try_numeric)
        
    df = strip_embedded_duplicate_headers(df)

    df.columns = [escape_formula(c) for c in df.columns]
    df = df_map(df, escape_formula)
        
    # 步骤 F: 智能体/大模型语义修复（当启用 LLM 且表头/结构异常时）
    if os.getenv("LLM_TABLE_REASONER_ENABLED") or original_attrs.get('enable_llm'):
        try:
            from llm_reasoner import get_llm_reasoner
            reasoner = get_llm_reasoner()
            if reasoner.is_available():
                unnamed_cols = sum(1 for c in df.columns if str(c).startswith("Unnamed") or not str(c).strip())
                if unnamed_cols > len(df.columns) * 0.4:
                    repaired = reasoner.repair_defective_table(df)
                    if repaired is not None and not repaired.empty:
                        df = repaired
        except Exception:
            pass

    if hasattr(df, 'attrs'):
        new_attrs = df.attrs.copy()
        merged_attrs = original_attrs.copy()
        for k, v in new_attrs.items():
            if v is not None and (k not in merged_attrs or merged_attrs[k] is None or k in ('footnotes', 'table_title', 'label')):
                merged_attrs[k] = v
        df.attrs = merged_attrs
        
    return df


# 别名兼容
postprocess_table = postprocess_dataframe


def clean_extracted_table(df: pd.DataFrame) -> pd.DataFrame:
    """清洗提取后的 DataFrame 单元格文本，保留合法的 'None' 字符串，转换 None/NaN 为 ''。"""
    if df is None or df.empty:
        return df
    original_attrs = df.attrs.copy() if hasattr(df, 'attrs') else {}
    return _clean_vlm_dataframe(df.copy(), original_attrs)



def is_merged_row_table(table):
    """
    Checks if a table extracted via line-based strategy has merged rows.
    This happens when a table lacks horizontal grid lines, causing the extraction 
    to group multiple lines into a single row separated by newlines.
    """
    try:
        rows = table.extract()
        if not rows or len(rows) <= 1:
            return False
        # If the table has very few rows (e.g. <= 3) but cells contain newlines
        if len(rows) <= 3:
            newline_cells = 0
            total_cells = 0
            for r in rows:
                for c in r:
                    if c:
                        total_cells += 1
                        if '\n' in str(c):
                            newline_cells += 1
            if total_cells > 0 and (newline_cells / total_cells) > 0.3:
                return True
    except Exception:
        pass
    return False


def _normalize_col_name(name: str) -> str:
    """学术表头规范化：消除上下标、单位括号、不确定度格式差异与标点空格。"""
    s = str(name).lower().strip()
    # 替换下标与上标数字为普通数字 (如 SiO₂ -> sio2)
    sub_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉⁰¹²³⁴⁵⁶⁷⁸⁹", "01234567890123456789")
    s = s.translate(sub_map)
    # 规整不确定度与误差表示
    s = re.sub(r'1\s*(?:σ|sigma|s\b)', '1sigma', s)
    s = re.sub(r'2\s*(?:σ|sigma|s\b)', '2sigma', s)
    s = s.replace('±', '+/-')
    # 去除括号单位如 (wt%), [ppm], (ppm), (%), (ma)
    s = re.sub(r'[\(\[\{](?:wt\.?%?|ppm|ppb|%|‰|ma|ga|ka|℃|°c)[\)\]\}]', '', s)
    # 去除标点空格
    s = re.sub(r'[\s_\(\)（）\[\]\{\}\.\/\:\-]+', '', s)
    return s


def compute_column_profile(series: pd.Series) -> Dict[str, float]:
    """
    计算单列数据的语义与数据类型特征分布向量（借鉴 DeepDoc 与 MinerU 版面投影特征）。
    包含：数值比例、空值比例、平均文本长度。
    """
    total = len(series)
    if total == 0:
        return {'num_ratio': 0.0, 'empty_ratio': 1.0, 'avg_len': 0.0}
    vals = [str(x).strip() for x in series if pd.notna(x)]
    non_empty = [v for v in vals if v]
    num_cnt = sum(1 for v in non_empty if is_pure_data_value(v))
    empty_cnt = total - len(non_empty)
    avg_l = sum(len(v) for v in non_empty) / max(1, len(non_empty))
    return {
        'num_ratio': num_cnt / max(1, len(non_empty)),
        'empty_ratio': empty_cnt / total,
        'avg_len': avg_l,
    }


def deepdoc_mineru_align_columns(
    df_to_align: pd.DataFrame,
    target_cols: List[str],
    base_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    基于 DeepDoc / MinerU 版面与列投影机制的多页续表自适应列对齐。
    
    核心思想：
    1. 列名语义对齐：学术规范化、缩写匹配与模糊相似度；
    2. 列投影分布对齐 (Column Projection Profile)：当续表缺失表头或为 generic 列名时，
       通过数值比例、文本长度与稀疏度分布投影，计算两表列特征相似度；
    3. 单调动态规划保序投影 (Monotone DP Assignment)：跨页表格严格维持从左至右的物理与语义列序，
       杜绝列穿插与乱序投影，并自动处理列省略、列拆分与补齐；
    4. 空间与相对位置约束：融合相对水平投影中心惩罚，确保局部列与全局列对齐。
    """
    if df_to_align is None or df_to_align.empty:
        return pd.DataFrame(columns=target_cols)

    curr_cols = list(df_to_align.columns)
    if curr_cols == target_cols and base_df is None:
        return df_to_align

    num_rows = len(df_to_align)
    n_curr = len(curr_cols)
    n_target = len(target_cols)

    if n_curr == 0 or n_target == 0:
        return pd.DataFrame(columns=target_cols)

    # 1. 预计算列特征分布向量
    curr_profiles = [compute_column_profile(df_to_align.iloc[:, i]) for i in range(n_curr)]
    base_profiles = []
    if base_df is not None and not base_df.empty:
        base_profiles = [compute_column_profile(base_df.iloc[:, min(j, len(base_df.columns)-1)]) for j in range(n_target)]
    else:
        base_profiles = [{'num_ratio': 0.8 if any(c.isdigit() or c in '±%' for c in str(tc)) else 0.2, 'empty_ratio': 0.05, 'avg_len': 5.0} for tc in target_cols]

    # 2. 构建二维相似度矩阵 S[i][j] (curr_cols[i] -> target_cols[j])
    score_matrix = [[0.0 for _ in range(n_target)] for _ in range(n_curr)]

    for i, c_col in enumerate(curr_cols):
        c_clean = _normalize_col_name(c_col)
        c_is_generic = not c_clean or c_clean.startswith(('unnamed', 'col')) or str(c_col).isdigit() or c_clean in ('none', 'nan', 'null')
        c_prof = curr_profiles[i]
        c_rel_pos = i / max(1, n_curr - 1)

        for j, t_col in enumerate(target_cols):
            t_clean = _normalize_col_name(t_col)
            t_is_generic = not t_clean or t_clean.startswith(('unnamed', 'col')) or str(t_col).isdigit() or t_clean in ('none', 'nan', 'null')
            t_prof = base_profiles[j]
            t_rel_pos = j / max(1, n_target - 1)

            # (1) 列名相似度
            name_sim = 0.0
            if not c_is_generic and not t_is_generic:
                if c_clean == t_clean:
                    name_sim = 1.0
                elif c_clean in t_clean or t_clean in c_clean:
                    name_sim = min(len(c_clean), len(t_clean)) / max(len(c_clean), len(t_clean))
                else:
                    from difflib import SequenceMatcher
                    name_sim = SequenceMatcher(None, c_clean, t_clean).ratio()

            # (2) 数据特征投影分布相似度 (DeepDoc / MinerU)
            num_diff = abs(c_prof['num_ratio'] - t_prof['num_ratio'])
            empty_diff = abs(c_prof['empty_ratio'] - t_prof['empty_ratio'])
            len_diff = min(1.0, abs(c_prof['avg_len'] - t_prof['avg_len']) / 15.0)
            prof_sim = max(0.0, 1.0 - (0.50 * num_diff + 0.30 * empty_diff + 0.20 * len_diff))

            # (3) 物理位置相对跨度单调惩罚
            pos_penalty = abs(c_rel_pos - t_rel_pos)

            # 综合加权
            if not c_is_generic and not t_is_generic:
                score = 0.50 * name_sim + 0.35 * prof_sim + 0.15 * max(0.0, 1.0 - pos_penalty)
            else:
                score = 0.70 * prof_sim + 0.30 * max(0.0, 1.0 - pos_penalty)

            score_matrix[i][j] = score

    # 3. 单调动态规划保序对齐 (Monotone Dynamic Programming Alignment)
    # 支持当前表列跳过 (n_curr > n_target)、目标列省略 (n_curr < n_target) 以及双向单调匹配
    dp = [[0.0 for _ in range(n_target + 1)] for _ in range(n_curr + 1)]
    parent = [[None for _ in range(n_target + 1)] for _ in range(n_curr + 1)]

    for i in range(1, n_curr + 1):
        for j in range(1, n_target + 1):
            # 选项 1: 跳过当前续表列 curr[i-1] (当前列可能是多余/噪声列)
            best_val = dp[i - 1][j]
            best_p = (i - 1, j, None)

            # 选项 2: 目标列 target[j-1] 在续表中未出现 (续表省略了该列)
            if dp[i][j - 1] > best_val:
                best_val = dp[i][j - 1]
                best_p = (i, j - 1, None)

            # 选项 3: 将 curr[i-1] 与 target[j-1] 匹配
            match_score = score_matrix[i - 1][j - 1]
            if dp[i - 1][j - 1] + match_score > best_val:
                best_val = dp[i - 1][j - 1] + match_score
                best_p = (i - 1, j - 1, (i - 1, j - 1))

            dp[i][j] = best_val
            parent[i][j] = best_p

    # 回溯最优单调对齐路径
    curr_to_target = {}
    target_to_curr = {}
    ci, cj = n_curr, n_target
    while ci > 0 and cj > 0:
        p = parent[ci][cj]
        if not p:
            break
        pi, pj, action = p
        if action:
            curr_idx, target_idx = action
            if score_matrix[curr_idx][target_idx] >= 0.20 or n_curr == n_target:
                curr_to_target[curr_idx] = target_idx
                target_to_curr[target_idx] = curr_idx
        ci, cj = pi, pj

    # 4. 根据单调映射顺序构造对齐列 Series
    aligned_series = []
    for j, t_col in enumerate(target_cols):
        if j in target_to_curr:
            src_idx = target_to_curr[j]
            s = df_to_align.iloc[:, src_idx].reset_index(drop=True)
            s.name = t_col
            aligned_series.append(s)
        else:
            aligned_series.append(pd.Series([""] * num_rows, name=t_col))

    res_df = pd.concat(aligned_series, axis=1)
    res_df.columns = target_cols
    res_df.attrs = getattr(df_to_align, 'attrs', {}).copy()
    return res_df


def align_dataframe_columns(
    df_to_align: pd.DataFrame,
    target_cols: List[str],
    base_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    基于 DeepDoc / MinerU 列投影机制，将 df_to_align 对齐至目标列。
    兼容原有签名，支持可选的 base_df 进行数据分布投影。
    """
    return deepdoc_mineru_align_columns(df_to_align, target_cols, base_df=base_df)


def is_pure_data_value(s_in):
    """
    判断字符串是否为纯数据值（包括标准数值、科学计数法、检出限缩写与误差表示）。
    """
    s = str(s_in).strip()
    if not s:
        return False
    s_lower = s.lower().strip()
    # 1. 常见缺失值与检出限缩写 (<, >, b.d., n.d., BDL, ND, NA, Tr, etc.)
    # 注意：严格区分化学元素符号 'Na' (钠) / 'Nd' (钕) 与大写/小写检出限缩写 'NA' / 'ND' / 'bdl' / 'tr'
    if (
        s_lower in ('-', '—', '–', 'n.d.', 'nd', 'bdl', 'b.d.l.', 'b.d.', 'n/a', 'na', 'n.a.', 'tr', 'trace', 'loq', 'lod', 'dl', 'nil', 'none', 'below detection')
        and s not in ('Na', 'Nd')
    ):
        return True
    # 常见地质化学式/同位素/单位/字段词，属于表头文本，非纯数据
    if (re.match(r'^(?:[A-Z][a-z]?\d*)+$', s) or '/' in s or 'δ' in s or '‰' in s or 
        '%' in s or any(w in s_lower for w in ['ppm', 'ppb', 'wt', 'sample', 'spot', 'no.', 'mineral', 'rock', 'age', 'stage', 'type', 'depth'])):
        return False
    # 2. 误差与不确定度符号缩写 (±, 1σ, 2σ, etc.)
    if s_lower in ('1σ', '2σ', '1s', '2s', '±', '1sigma', '2sigma', '±1σ', '±2σ'):
        return True
    # 3. 标准整数、浮点数、科学计数法 (如 123, -4.56, 1.2e-4)
    if re.match(r'^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$', s):
        return True
    # 4. 带检出限/不等号符号的数值 (如 <0.01, >100, ≤0.05, ≥99, ~0.5)
    if re.match(r'^[<>≤≥~]\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$', s):
        return True
    # 5. 带误差与不确定度的数值 (如 12.34±0.56, 12.34 ± 0.56, 12.34(56), 12.3+0.5/-0.2, 12.3(1σ))
    if re.match(r'^-?\d+(?:\.\d+)?\s*±\s*\d+(?:\.\d+)?$', s):
        return True
    if re.match(r'^-?\d+(?:\.\d+)?\s*\(\d+\)$', s):
        return True
    if re.match(r'^-?\d+(?:\.\d+)?\s*[+-]\s*\d+(?:\.\d+)?\s*/\s*[+-]\s*\d+(?:\.\d+)?$', s):
        return True
    if re.match(r'^-?\d+(?:\.\d+)?\s*(?:±\s*\d+(?:\.\d+)?)?\s*(?:1σ|2σ|1s|2s|1sigma|2sigma)$', s, re.IGNORECASE):
        return True
    return False


_CJK_CHAR_RE = re.compile(r'[\u4e00-\u9fff]')
_UNCLOSED_DELIM_PAIRS = (
    ('(', ')'),
    ('（', '）'),
    ('[', ']'),
    ('【', '】'),
    ('{', '}'),
    ('“', '”'),
)
_CONTINUATION_TAIL_WORDS = (
    'and', 'or', 'with', 'of', 'in', 'to', 'for', 'from', 'by', 'the',
    '与', '和', '及', '含', '由',
)
_CONTINUATION_TAIL_CHARS = ('-', '—', '–', ',', '，', '、', ';', '；', '+', '±', '~', '(', '（', '[', '【', '“')
_NON_SPLIT_LOWER_TOKENS = frozenset({'b.d.', 'b.d.l.', 'n.d.', 'nd', 'na', 'n/a', 'wt%', 'ppm', 'ppb', 'tr', 'nil'})


def _closes_unbalanced_delimiter(p_val: str, n_val: str) -> bool:
    """检测上一页单元格是否存在未闭合括号/引号并在下一页单元格中被闭合。"""
    if not p_val or not n_val:
        return False
    for open_ch, close_ch in _UNCLOSED_DELIM_PAIRS:
        if p_val.count(open_ch) > p_val.count(close_ch) and n_val.count(close_ch) > n_val.count(open_ch):
            return True
    return False


def _is_cell_text_truncated(p_val: str, n_val: str) -> bool:
    """判断单列跨页单元格 (p_val, n_val) 是否存在明显的语义/标点截断特征。"""
    if not p_val or not n_val:
        return False
    if is_pure_data_value(p_val) or is_pure_data_value(n_val):
        return False
    if _closes_unbalanced_delimiter(p_val, n_val):
        return True
    if p_val.endswith(_CONTINUATION_TAIL_CHARS):
        return True
    p_low = p_val.lower()
    for word in _CONTINUATION_TAIL_WORDS:
        if len(word) == 1 and _CJK_CHAR_RE.match(word):
            if p_val.endswith(word):
                return True
        elif re.search(rf'(?:^|\s){re.escape(word)}$', p_low):
            return True
    n_low = n_val.lower()
    if n_val[0].islower() and n_low not in _NON_SPLIT_LOWER_TOKENS:
        return True
    if n_val[0] in (')', '）', ']', '】', '}', '”', ',', '，', ';', '；', '、', '%', '‰'):
        return True
    return False


def _join_split_cell_text(p_val: str, n_val: str) -> str:
    """智能拼接跨页截断单元格文本：处理连字符去杠与中英文空格规则。"""
    if not p_val:
        return n_val
    if not n_val:
        return p_val
    if p_val.endswith(('-', '—', '–')):
        return p_val[:-1] + n_val
    if (
        _CJK_CHAR_RE.search(p_val[-1])
        or _CJK_CHAR_RE.search(n_val[0])
        or p_val[-1] in ('(', '（', '[', '【', '“', '、', '，', '；', '/')
        or n_val[0] in (')', '）', ']', '】', '”', ',', '，', ';', '；', '、', '.', '。', '%', '‰')
    ):
        return p_val + n_val
    return p_val + " " + n_val


def predict_cross_page_cell_merge_vector(prev_df: pd.DataFrame, next_df: pd.DataFrame) -> List[int]:
    """
    借鉴 MinerU-Popo 列级单元格合并策略 Q_i = {q_1, ..., q_x} ∈ {0, 1}^x：
    逐列判定跨页边界行 (prev_df.iloc[-1], next_df.iloc[0]) 中哪些列发生了垂直截断需合并。
    严守安全门禁：任意列存在独立数值冲突时整行否决（返回全 0 向量），杜绝数据误并。
    """
    if prev_df is None or next_df is None or prev_df.empty or next_df.empty:
        return []
    n_cols = min(prev_df.shape[1], next_df.shape[1])
    if n_cols <= 0:
        return []

    last_row = [str(x).strip() if pd.notna(x) else "" for x in prev_df.iloc[-1].values[:n_cols]]
    first_row = [str(x).strip() if pd.notna(x) else "" for x in next_df.iloc[0].values[:n_cols]]

    # 硬否决 1：任意列两行各自包含独立纯数值/检出限，绝不可盲目合并
    for i in range(n_cols):
        if last_row[i] and first_row[i] and is_pure_data_value(last_row[i]) and is_pure_data_value(first_row[i]):
            return [0] * n_cols

    col0_empty_in_next = not first_row[0] or first_row[0].lower() in ('nan', 'none', '-', '—')
    col0_hard_split = (
        not col0_empty_in_next
        and bool(last_row[0])
        and (
            (last_row[0].endswith(('-', '—', '–')) and first_row[0][0].islower())
            or _closes_unbalanced_delimiter(last_row[0], first_row[0])
        )
    )
    # 跨页重复分组键（rowspan 在下一页首行重复出现同一分组名，且其余列存在明确文本截断）
    col0_repeated_group_key = (
        not col0_empty_in_next
        and bool(last_row[0])
        and not is_pure_data_value(last_row[0])
        and last_row[0] == first_row[0]
        and any(_is_cell_text_truncated(last_row[j], first_row[j]) for j in range(1, n_cols))
    )

    if not col0_empty_in_next and not col0_hard_split and not col0_repeated_group_key:
        return [0] * n_cols

    q_vec = [0] * n_cols
    has_strong_signal = False

    for j in range(n_cols):
        p_val, n_val = last_row[j], first_row[j]
        if j == 0 and col0_repeated_group_key:
            q_vec[j] = 1
            continue
        if p_val and n_val:
            if _is_cell_text_truncated(p_val, n_val):
                q_vec[j] = 1
                has_strong_signal = True
            else:
                # 某列两行均为独立非截断文本/数值，不可将该整行折叠合并
                return [0] * n_cols
        elif n_val and not p_val:
            # 互补稀疏断行：上页末行该列为空、下页首行有补充内容
            if col0_empty_in_next or col0_hard_split or col0_repeated_group_key:
                q_vec[j] = 1
                if col0_empty_in_next and j > 0:
                    has_strong_signal = True

    if not has_strong_signal:
        return [0] * n_cols
    return q_vec


def merge_cross_page_split_cells(prev_df: pd.DataFrame, next_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    MinerU / MinerU-Popo 跨页断裂单元格列级检测与拼接 (Cross-Page Broken Cell / Split Row Merge)。
    基于列级合并向量 Q_i ∈ {0, 1}^x，在确认无独立数值冲突与新样本键的前提下，
    将跨页被截断的单元格（含未闭合括号、连字符、中英文续行、互补残行及重复分组键续行）无损并入上一页末行。
    """
    if prev_df.empty or next_df.empty or len(prev_df) < 1 or len(next_df) < 1:
        return prev_df, next_df

    q_vec = predict_cross_page_cell_merge_vector(prev_df, next_df)
    if not any(q_vec):
        return prev_df, next_df

    n_cols = len(q_vec)
    last_row = [str(x).strip() if pd.notna(x) else "" for x in prev_df.iloc[-1].values]
    first_row = [str(x).strip() if pd.notna(x) else "" for x in next_df.iloc[0].values]

    merged_last = list(last_row)
    for i in range(n_cols):
        if not q_vec[i]:
            continue
        p_val = merged_last[i]
        n_val = first_row[i]
        if not n_val:
            continue
        if i == 0 and p_val and p_val == n_val:
            # 重复分组键保留单份，避免拼接为 "Granite Granite"
            merged_last[i] = p_val
        elif p_val:
            if is_pure_data_value(p_val) or is_pure_data_value(n_val):
                return prev_df, next_df
            merged_last[i] = _join_split_cell_text(p_val, n_val)
        else:
            merged_last[i] = n_val

    prev_df_copy = prev_df.copy()
    last_row_pos = len(prev_df_copy) - 1
    for col_idx, val in enumerate(merged_last[:prev_df_copy.shape[1]]):
        try:
            prev_df_copy.iat[last_row_pos, col_idx] = val
        except (TypeError, ValueError):
            col_name = prev_df_copy.columns[col_idx]
            prev_df_copy[col_name] = prev_df_copy[col_name].astype(object)
            prev_df_copy.iat[last_row_pos, col_idx] = val
    next_df_copy = next_df.iloc[1:].reset_index(drop=True)
    return prev_df_copy, next_df_copy


def _aggregate_group_footnotes(group: List[pd.DataFrame], target_attrs: Dict[str, Any]) -> None:
    """
    跨页续表脚注与元信息聚合（借鉴 MinerU-Popo 文档级表注关联思想）：
    学术长表的表注通常印在末页底部，聚合所有分块的 footnotes / table_footnote 并去重，防止首表 attrs 覆盖丢失末页表注。
    """
    collected: List[str] = []
    seen = set()

    def _add_note(val):
        if not val:
            return
        if isinstance(val, (list, tuple)):
            for item in val:
                _add_note(item)
            return
        s = str(val).strip()
        if s and s not in seen:
            seen.add(s)
            collected.append(s)

    for g in group:
        attrs = getattr(g, 'attrs', None) or {}
        _add_note(attrs.get('footnotes'))
        _add_note(attrs.get('table_footnote'))

    if collected:
        existing_fn = target_attrs.get('footnotes')
        if isinstance(existing_fn, str):
            target_attrs['footnotes'] = "\n".join(collected)
        else:
            target_attrs['footnotes'] = list(collected)
        if any((getattr(g, 'attrs', None) or {}).get('table_footnote') for g in group):
            target_attrs['table_footnote'] = "\n".join(collected)


def combine_df_group(group):
    group = [df for df in group if df is not None and not df.empty] if group else []
    if not group:
        return None
    if len(group) == 1:
        return group[0]
        
    base_df = group[0]
    base_cols = list(base_df.columns)

    # Detect horizontal column-split tables (e.g. Table 4 Part 1 on Page 17 & Part 2 on Page 18)
    # 必须满足：两表均为具有独立表头文本的横向分块，首列同名，且列名非纯数字或数据特征
    is_horizontal = False
    if len(group) >= 2:
        col1_list = [str(c).strip() for c in group[0].columns[1:]]
        col2_list = [str(c).strip() for c in group[1].columns[1:]]
        has_numeric_cols = sum(1 for c in col2_list if is_pure_data_value(c)) / max(1, len(col2_list)) >= 0.25
        has_named_cols_1 = sum(1 for c in group[0].columns if not str(c).startswith('Unnamed:') and str(c).strip()) >= 2
        has_named_cols_2 = sum(1 for c in group[1].columns if not str(c).startswith('Unnamed:') and str(c).strip()) >= 2
        if not has_numeric_cols and has_named_cols_1 and has_named_cols_2:
            first_c0 = _normalize_col_name(group[0].columns[0])
            first_c1 = _normalize_col_name(group[1].columns[0])
            first_col_compatible = (first_c0 == first_c1 or not first_c0 or not first_c1 or
                                    any(w in first_c0 and w in first_c1 for w in ['sample', 'spot', 'id', 'no', 'site', 'name', 'station']))
            col1_set = set(_normalize_col_name(c) for c in col1_list)
            col2_set = set(_normalize_col_name(c) for c in col2_list)
            row_counts = [len(g) for g in group if g is not None and not g.empty]
            max_rows = max(row_counts) if row_counts else 0
            min_rows = min(row_counts) if row_counts else 0
            rows_compatible = max_rows > 0 and min_rows / max_rows >= 0.5
            if (col1_set and col2_set and
                    len(col1_set & col2_set) / max(1, min(len(col1_set), len(col2_set))) < 0.35 and
                    rows_compatible and first_col_compatible):
                is_horizontal = True
                
    if is_horizontal:
        # Duplicate row keys do not prove an occurrence-to-occurrence mapping.
        # Return an explicit non-merge result; callers retain every fragment.
        if any(not g.iloc[:, 0].astype(str).is_unique or
               g.iloc[:, 0].isna().any() or
               g.iloc[:, 0].astype(str).str.strip().eq('').any() for g in group):
            return None
        merged = group[0].copy()
        first_col = merged.columns[0]
        merged[first_col] = merged[first_col].astype(str)
        
        for next_df in group[1:]:
            if next_df is None or next_df.empty:
                continue
            next_renamed = next_df.rename(columns={next_df.columns[0]: first_col})
            next_renamed[first_col] = next_renamed[first_col].astype(str)
            merged = pd.merge(merged, next_renamed, on=first_col, how='outer', validate='one_to_one')
        merged.attrs = base_df.attrs.copy()
        _aggregate_group_footnotes(group, merged.attrs)
        return merged
        
    concat_rows = [base_df.reset_index(drop=True)]
    for next_df in group[1:]:
        if next_df is None or next_df.empty:
            continue
        next_df = next_df.reset_index(drop=True)
        
        # 保护 pandas 自动生成的 RangeIndex/纯数字序号列名，避免误判为第一行数据
        is_seq_int = (
            isinstance(next_df.columns, pd.RangeIndex) or
            list(next_df.columns) == list(range(len(next_df.columns))) or
            [str(c).strip() for c in next_df.columns] == [str(i) for i in range(len(next_df.columns))]
        )
        # 检查 next_df 的 columns 是否实质上是第一行数据（续表无表头时常见现象）
        next_cols = [str(c).strip() for c in next_df.columns]
        data_col_count = sum(1 for c in next_cols if is_pure_data_value(c))
        is_data_in_columns = next_df.attrs.get('header_source') != 'explicit' and (not is_seq_int) and (data_col_count / max(1, len(next_cols)) >= 0.4)
        
        if is_data_in_columns:
            # 将 next_df.columns 转回为数据首行，并基于 DeepDoc/MinerU 列投影对齐至 base_cols
            full_data = [list(next_df.columns)] + next_df.values.tolist()
            temp_df = pd.DataFrame(full_data, columns=[f"Col_{i}" for i in range(len(next_df.columns))])
            next_df = align_dataframe_columns(temp_df, base_cols, base_df=base_df)
        else:
            # 动态语义对齐：当列数不完全相同或列名略有变动时，执行基于相似度的自适应对齐（不再因列数差 > 6 静默丢弃续表）
            has_named_cols = sum(1 for c in next_df.columns if not str(c).startswith('Unnamed:') and str(c).strip()) >= 2
            if list(next_df.columns) == list(base_cols):
                pass
            elif len(next_df.columns) == len(base_cols):
                if has_named_cols:
                    next_df = align_dataframe_columns(next_df, base_cols, base_df=base_df)
                else:
                    next_df.columns = base_cols
            else:
                if has_named_cols:
                    next_df = align_dataframe_columns(next_df, base_cols, base_df=base_df)
                else:
                    first_row = [str(x).strip() for x in next_df.iloc[0].values if pd.notna(x)] if len(next_df) > 0 else []
                    row_has_named = sum(1 for c in first_row if c and not c.startswith('Unnamed:') and any(_normalize_col_name(c) == _normalize_col_name(b) for b in base_cols)) >= 2
                    if row_has_named:
                        next_df.columns = [str(x).strip() if pd.notna(x) and str(x).strip() else f"Col_{i}" for i, x in enumerate(next_df.iloc[0].values)]
                        next_df = next_df.iloc[1:].reset_index(drop=True)
                        next_df = align_dataframe_columns(next_df, base_cols, base_df=base_df)
                    else:
                        # 运用 DeepDoc / MinerU 列投影自适应映射不同列数分块
                        next_df = align_dataframe_columns(next_df, base_cols, base_df=base_df)

            # 逐行剥离 next_df 顶部的多层重复表头行、序号行、单位行与重复子表头/分节横幅行
            while len(next_df) > 0:
                first_row = [str(x).strip() for x in next_df.iloc[0].values if pd.notna(x)]
                row_str = " ".join(first_row).lower()
                raw_first_ints = []
                has_exp_idx = False
                for c in first_row:
                    m = re.match(r'^(?:[\(\[]\s*(\d+)\s*[\)\]]|(\d+)(?:\.0+)?)$', c)
                    if m:
                        raw_first_ints.append(int(m.group(1) or m.group(2)))
                        if m.group(1) is not None:
                            has_exp_idx = True
                    else:
                        break
                is_seq = len(raw_first_ints) == len(first_row) and (
                    raw_first_ints == list(range(len(first_row))) or
                    raw_first_ints == list(range(1, len(first_row) + 1))
                )
                num_numeric = sum(1 for c in first_row if is_pure_data_value(c))
                first_row_is_data = num_numeric > 0 or (num_numeric / max(1, len(first_row))) >= 0.25
                is_subsequent_text = False
                if len(next_df) > 1:
                    for val in next_df.iloc[1].values:
                        if pd.notnull(val) and not is_pure_data_value(val) and len(str(val).strip()) > 1:
                            is_subsequent_text = True
                            break
                is_index_row = len(first_row) >= 3 and is_seq and (has_exp_idx or (is_subsequent_text and not first_row_is_data))
                non_data_first = [c for c in first_row if c and not is_pure_data_value(c)]
                matches = sum(1 for c in non_data_first if any(_normalize_col_name(c) == _normalize_col_name(b) or _normalize_col_name(c) in _normalize_col_name(b).split() for b in base_cols))
                is_repeat_header = (not first_row_is_data) and bool(base_cols) and len(non_data_first) >= 2 and (matches / max(1, len(non_data_first)) >= 0.75) and matches >= 2
                is_unit_row = len(first_row) > 0 and all(any(u in c.lower() for u in ['wt%', 'ppm', 'ppb', '%', '‰', 'ma', 'ga', 'ka', '℃', '°c']) or c.startswith('(') for c in first_row if c)
                # 续表标题横幅行 (如 "Table 1 (continued)", "Table 1 Continued", "接上表", "Table 1 (cont'd)")
                is_cont_banner = bool(re.search(r'(?:table\s*\d+|表\s*\d+|续表|接上表|续上表|continued|cont\'?d|\(cont\b|cont\.)', row_str)) and len([c for c in first_row if c]) <= 3
                # 跨页重复子表头分类行 (如 "Major elements (wt%)", "Trace elements", "Rare earth elements" 等)
                banner_cells = [c for c in first_row if c]
                is_category_banner = (not first_row_is_data and len(set(banner_cells)) == 1 and
                    bool(re.fullmatch(r'(?:major elements?|trace elements?|rare earth(?: elements?)?|ree|oxides?|isotopes?|samples?|host rocks?|minerals?|主量(?:元素)?|微量(?:元素)?|稀土(?:元素)?|同位素|元素|氧化物|样品)(?:\s*\([^)]*\))?', banner_cells[0], re.I)))
                if is_index_row or is_repeat_header or is_unit_row or is_cont_banner or is_category_banner:
                    next_df = next_df.iloc[1:].reset_index(drop=True)
                else:
                    break
            
        if not next_df.empty:
            if concat_rows and len(concat_rows) > 0 and len(next_df) > 0:
                concat_rows[-1], next_df = merge_cross_page_split_cells(concat_rows[-1], next_df)
            if not next_df.empty:
                concat_rows.append(next_df)
        
    def make_df_columns_unique(df_in):
        seen_cols = {}
        new_col_list = []
        for col_name in df_in.columns:
            col_s = str(col_name) if col_name is not None else "Unnamed"
            if col_s in seen_cols:
                seen_cols[col_s] += 1
                new_col_list.append(f"{col_s}_{seen_cols[col_s]}")
            else:
                seen_cols[col_s] = 0
                new_col_list.append(col_s)
        df_in.columns = new_col_list
        return df_in

    for d in concat_rows:
        make_df_columns_unique(d)
        
    try:
        res = pd.concat(concat_rows, ignore_index=True)
    except Exception:
        # 兼容处理：若不同分块的数据类型冲突（如 float 列与字符串列混存），强制转为 object 避免奔溃
        safe_obj_rows = [make_df_columns_unique(d.astype(object)) for d in concat_rows]
        res = pd.concat(safe_obj_rows, ignore_index=True)
    res.attrs = base_df.attrs.copy()
    _aggregate_group_footnotes(group, res.attrs)
    return res


def _compute_bbox_iou(box1, box2) -> float:
    """计算两个边界框之间的 IoU (Intersection over Union)。"""
    if not box1 or not box2 or len(box1) < 4 or len(box2) < 4:
        return 0.0
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    intersection_area = max(0.0, x_right - x_left) * max(0.0, y_bottom - y_top)
    box1_area = max(0.0, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    box2_area = max(0.0, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union_area = box1_area + box2_area - intersection_area
    if union_area <= 0:
        return 0.0
    return intersection_area / union_area


def is_conflicting_or_distinct_version(df1, df2) -> bool:
    """
    判断两个具有相同表号/标签的表格是否为独立或冲突的版本，而非重复提取。
    若两个表格数据行互不重叠、样本互斥或来源不同且无法对齐，返回 True 以保留双方独立版本。
    """
    if df1 is None or df2 is None:
        return False
    if not isinstance(df1, pd.DataFrame) or not isinstance(df2, pd.DataFrame):
        return False
    if df1.empty or df2.empty:
        return False

    # 提取非空非占位符的有效数据单元格集合 (转为小写字符串)
    def _extract_data_cells(df):
        cells = set()
        for v in df.values.flatten():
            if pd.notna(v):
                s = str(v).strip().lower()
                if s and s not in ('', 'nan', 'none', '-', '—', 'n/a', 'na', 'null'):
                    cells.add(s)
        return cells

    cells1 = _extract_data_cells(df1)
    cells2 = _extract_data_cells(df2)

    # 若任一表无任何有效数据元胞，不构成冲突独立版本
    if not cells1 or not cells2:
        return False

    shared = cells1 & cells2
    min_len = min(len(cells1), len(cells2))
    overlap_ratio = len(shared) / max(1, min_len)

    # 1. 如果有效数据单元格重合度低于 40%，说明两表包含互不相同的样本或数据记录，属于冲突/独立表
    if overlap_ratio < 0.40:
        return True

    # 2. 检查字段列名：若两表核心有效列名明显不一致且公共字段少于一半
    cols1 = set(str(c).lower().strip() for c in df1.columns if not str(c).startswith(('Unnamed', 'Col')) and str(c).strip() not in ('', 'nan', 'none'))
    cols2 = set(str(c).lower().strip() for c in df2.columns if not str(c).startswith(('Unnamed', 'Col')) and str(c).strip() not in ('', 'nan', 'none'))
    if cols1 and cols2:
        common_cols = cols1 & cols2
        jaccard_cols = len(common_cols) / max(1, len(cols1 | cols2))
        if jaccard_cols < 0.40 and overlap_ratio < 0.60:
            return True

    # 3. 来源检查：若一个来自在线（HTML/JATS），另一个来自本地 PDF/OCR，且数据无法完全对齐
    src1 = str(df1.attrs.get('source') or df1.attrs.get('extractor') or '').lower()
    src2 = str(df2.attrs.get('source') or df2.attrs.get('extractor') or '').lower()
    is_diff_provenance = (
        bool('online' in src1 or 'jats' in src1 or 'arxiv' in src1 or 'html' in src1) !=
        bool('online' in src2 or 'jats' in src2 or 'arxiv' in src2 or 'html' in src2)
    )
    if is_diff_provenance and overlap_ratio < 0.80:
        return True

    # 4. 样本—字段—值关联冲突检测（杜绝全表单元格集合相同但样本间数值互换/冲突导致丢表）
    def _norm_val(v):
        if pd.isna(v):
            return ""
        s = str(v).strip().lower().replace(',', '')
        if s in ('', 'nan', 'none', '-', '—', 'n/a', 'na', 'null'):
            return ""
        try:
            f = float(s)
            return f"{f:.6g}"
        except Exception:
            return s

    def _find_sample_key_col(df):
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
                vals = [str(v).strip().lower() for v in df.iloc[:, c_idx] if pd.notna(v) and str(v).strip().lower() not in ('', 'nan', 'none', '-', '—')]
                if len(vals) >= 1:
                    return c_idx

        # 若首列包含文本/离散标识符，作为样本键候选
        if df.shape[1] >= 2:
            vals = [str(v).strip().lower() for v in df.iloc[:, 0] if pd.notna(v) and str(v).strip().lower() not in ('', 'nan', 'none', '-', '—')]
            if len(vals) >= 2 and len(set(vals)) >= 2:
                return 0
        return None

    k1 = _find_sample_key_col(df1)
    k2 = _find_sample_key_col(df2)
    if k1 is not None and k2 is not None:
        s1_map = {}
        for r in range(df1.shape[0]):
            raw_s = df1.iat[r, k1]
            if pd.isna(raw_s):
                continue
            s_key = str(raw_s).strip().lower()
            if s_key not in ('', 'nan', 'none', '-', '—') and s_key not in s1_map:
                s1_map[s_key] = r

        s2_map = {}
        for r in range(df2.shape[0]):
            raw_s = df2.iat[r, k2]
            if pd.isna(raw_s):
                continue
            s_key = str(raw_s).strip().lower()
            if s_key not in ('', 'nan', 'none', '-', '—') and s_key not in s2_map:
                s2_map[s_key] = r

        samples1 = set(s1_map.keys())
        samples2 = set(s2_map.keys())

        if samples1 and samples2:
            common_samples = samples1 & samples2
            min_samples = min(len(samples1), len(samples2))
            sample_overlap = len(common_samples) / max(1, min_samples)

            # 4a. 样本集合重合度低 (<40%)：属于互补分段表或不同独立表
            if sample_overlap < 0.40:
                return True

            # 4b. 共有样本的各字段数值一致性比对
            cols1_clean = {str(c).strip().lower(): idx for idx, c in enumerate(df1.columns)
                           if idx != k1 and not str(c).startswith(('Unnamed', 'Col')) and str(c).strip().lower() not in ('', 'nan', 'none')}
            cols2_clean = {str(c).strip().lower(): idx for idx, c in enumerate(df2.columns)
                           if idx != k2 and not str(c).startswith(('Unnamed', 'Col')) and str(c).strip().lower() not in ('', 'nan', 'none')}
            common_fields = set(cols1_clean.keys()) & set(cols2_clean.keys())

            col_pairs = []
            if common_fields:
                for f in common_fields:
                    col_pairs.append((cols1_clean[f], cols2_clean[f]))
            else:
                non_k1 = [i for i in range(df1.shape[1]) if i != k1]
                non_k2 = [i for i in range(df2.shape[1]) if i != k2]
                col_pairs = list(zip(non_k1, non_k2))

            if col_pairs and common_samples:
                agreed = 0
                conflicted = 0
                for c1_i, c2_i in col_pairs:
                    s_val1 = {}
                    s_val2 = {}
                    for s in common_samples:
                        r1 = s1_map[s]
                        r2 = s2_map[s]
                        v1 = _norm_val(df1.iat[r1, c1_i])
                        v2 = _norm_val(df2.iat[r2, c2_i])
                        if v1 and v2:
                            s_val1[s] = v1
                            s_val2[s] = v2
                            if v1 == v2:
                                agreed += 1
                            else:
                                conflicted += 1

                    # 检查数值是否在样本间发生了互换 (如 A=13, B=25 vs A=25, B=13)
                    samples_with_vals = list(s_val1.keys())
                    for i in range(len(samples_with_vals)):
                        sa = samples_with_vals[i]
                        for j in range(i + 1, len(samples_with_vals)):
                            sb = samples_with_vals[j]
                            if (s_val1[sa] == s_val2[sb] and
                                s_val1[sb] == s_val2[sa] and
                                s_val1[sa] != s_val1[sb]):
                                return True

                total_checked = agreed + conflicted
                if total_checked > 0 and conflicted > 0:
                    conflict_ratio = conflicted / total_checked
                    # 若数值在样本间互换或存在明显数据冲突（冲突数 >= 2 或不同来源且存在数值分歧）
                    if is_diff_provenance:
                        if conflict_ratio >= 0.10 or conflicted >= 1:
                            return True
                    else:
                        if conflicted >= 2 or conflict_ratio >= 0.15:
                            return True
    elif df1.shape == df2.shape and df1.shape[0] >= 2 and df1.shape[1] >= 2:
        # 矩阵/无显式样本列：按行列位置比对数值一致性
        pos_agreed = 0
        pos_conflicted = 0
        cell_vals1 = {}
        cell_vals2 = {}
        for r_i in range(df1.shape[0]):
            for c_i in range(df1.shape[1]):
                v1 = _norm_val(df1.iat[r_i, c_i])
                v2 = _norm_val(df2.iat[r_i, c_i])
                if v1 and v2:
                    cell_vals1[(r_i, c_i)] = v1
                    cell_vals2[(r_i, c_i)] = v2
                    if v1 == v2:
                        pos_agreed += 1
                    else:
                        pos_conflicted += 1

        # 检查矩阵单元格之间是否存在数值互换
        cells_list = list(cell_vals1.keys())
        for i in range(len(cells_list)):
            ca = cells_list[i]
            for j in range(i + 1, len(cells_list)):
                cb = cells_list[j]
                if (cell_vals1[ca] == cell_vals2[cb] and
                    cell_vals1[cb] == cell_vals2[ca] and
                    cell_vals1[ca] != cell_vals1[cb]):
                    return True

        pos_total = pos_agreed + pos_conflicted
        if pos_total > 0 and pos_conflicted > 0:
            if pos_conflicted >= 2 or (pos_conflicted / pos_total) >= 0.15:
                return True

    return False


def _infer_page_height_for_bbox(bbox, attrs: Optional[Dict[str, Any]] = None) -> Optional[float]:
    """推断 bbox 坐标系对应的页面高度（用于 MinerU-Popo 页底/页顶边界连续性判定）。"""
    if not bbox or len(bbox) < 4:
        return None
    attrs = attrs or {}
    ps = attrs.get('page_size')
    if isinstance(ps, (list, tuple)) and len(ps) >= 2:
        try:
            h = float(ps[1])
            if h > 0:
                return h
        except Exception:
            pass
    ph = attrs.get('page_height')
    if ph is not None:
        try:
            h = float(ph)
            if h > 0:
                return h
        except Exception:
            pass
    bf = str(attrs.get('bbox_format') or '').lower()
    if bf in ('1000', 'norm1000', 'mineru_1000', '0-1000'):
        return 1000.0
    return None


def _check_cross_page_geometry(prev_df: pd.DataFrame, curr_df: pd.DataFrame, is_next_page: bool = False) -> Dict[str, Any]:
    """
    借鉴 MinerU-Popo 跨页几何连续性判定：
    1. width_aligned: 宽度比 >= 0.60；
    2. x_misaligned: 水平投影完全错列（如双栏左栏与右栏两个独立窄表，x 重叠比 < 0.25）；
    3. at_page_boundary / far_from_boundary: 当具备明确页面高度或 0-1000 归一化坐标时，
       识别“前表落于页底 + 后表起于页顶”的强边界信号，并拦截“前表在页顶 + 后表在页底”的中间隔正文假续表。
    """
    prev_bbox = (getattr(prev_df, 'attrs', None) or {}).get('bbox')
    curr_bbox = (getattr(curr_df, 'attrs', None) or {}).get('bbox')
    res = {
        "width_aligned": True,
        "x_misaligned": False,
        "at_page_boundary": False,
        "far_from_boundary": False,
    }
    if not (prev_bbox and curr_bbox and len(prev_bbox) >= 4 and len(curr_bbox) >= 4):
        return res
    try:
        px0, py0, px1, py1 = [float(v) for v in prev_bbox[:4]]
        cx0, cy0, cx1, cy1 = [float(v) for v in curr_bbox[:4]]
    except Exception:
        return res

    w_prev = abs(px1 - px0)
    w_curr = abs(cx1 - cx0)
    max_w = max(w_prev, w_curr)
    if max_w > 0:
        if min(w_prev, w_curr) / max_w < 0.60:
            res["width_aligned"] = False
        # 仅当两侧坐标系量级一致时计算水平投影重叠（避免 points 与 0-1000 混比）
        prev_h = _infer_page_height_for_bbox(prev_bbox, getattr(prev_df, 'attrs', None))
        curr_h = _infer_page_height_for_bbox(curr_bbox, getattr(curr_df, 'attrs', None))
        same_scale = (
            (prev_h is None and curr_h is None)
            or (prev_h is not None and curr_h is not None and min(prev_h, curr_h) / max(prev_h, curr_h) >= 0.8)
        )
        if same_scale:
            x_overlap = max(0.0, min(max(px0, px1), max(cx0, cx1)) - max(min(px0, px1), min(cx0, cx1)))
            if x_overlap / max_w < 0.25:
                res["x_misaligned"] = True

        if is_next_page and prev_h and curr_h:
            prev_y1_norm = max(py0, py1) / prev_h
            curr_y0_norm = min(cy0, cy1) / curr_h
            if 0.0 <= prev_y1_norm <= 1.05 and 0.0 <= curr_y0_norm <= 1.05:
                if prev_y1_norm >= 0.55 and curr_y0_norm <= 0.45:
                    res["at_page_boundary"] = True
                elif prev_y1_norm < 0.35 and curr_y0_norm > 0.65:
                    res["far_from_boundary"] = True
    return res


def _column_type_signature_similarity(df1: pd.DataFrame, df2: pd.DataFrame) -> float:
    """计算两张表格逐列值类型画像（numeric / text / empty）的对齐相似度，辅助无表题跨页续表判定。"""
    if df1 is None or df2 is None or df1.empty or df2.empty:
        return 0.0
    n_cols = min(df1.shape[1], df2.shape[1])
    if n_cols <= 0:
        return 0.0

    def _col_kind(df: pd.DataFrame, col_idx: int) -> str:
        vals = [
            str(v).strip()
            for v in df.iloc[:20, col_idx].values
            if pd.notna(v) and str(v).strip() and str(v).strip().lower() not in ('nan', 'none')
        ]
        if not vals:
            return "empty"
        num_cnt = sum(1 for v in vals if is_pure_data_value(v))
        return "numeric" if (num_cnt / len(vals)) >= 0.5 else "text"

    matched = 0
    compared = 0
    for c_i in range(n_cols):
        k1 = _col_kind(df1, c_i)
        k2 = _col_kind(df2, c_i)
        if k1 == "empty" or k2 == "empty":
            continue
        compared += 1
        if k1 == k2:
            matched += 1
    if compared == 0:
        return 0.0
    return matched / compared


def merge_continuation_tables(dfs):
    """
    Merges contiguous or matching continuation DataFrames into single DataFrames per table.
    """
    if not dfs:
        return []

    # 规范化输入：兼容 ExtractedTable 统一对象、dict 管道与原生 pd.DataFrame
    normalized_dfs = []
    for d in dfs:
        if d is None:
            continue
        if hasattr(d, 'to_dataframe'):
            normalized_dfs.append(d.to_dataframe())
        elif hasattr(d, 'df') and isinstance(d.df, pd.DataFrame):
            if hasattr(d, 'sync_attrs'):
                d.sync_attrs()
            normalized_dfs.append(d.df)
        elif isinstance(d, pd.DataFrame):
            normalized_dfs.append(d)
        elif isinstance(d, dict) and 'df' in d:
            df_item = d['df']
            if hasattr(df_item, 'attrs'):
                if 'label' in d and not df_item.attrs.get('label'):
                    df_item.attrs['label'] = d['label']
                if 'table_title' in d and not df_item.attrs.get('table_title'):
                    df_item.attrs['table_title'] = d['table_title']
                if 'page_idx' in d and 'page_idx' not in df_item.attrs:
                    df_item.attrs['page_idx'] = d['page_idx']
            normalized_dfs.append(df_item)

    if not normalized_dfs:
        return []

    # 环境变量与配置开关检查 (MinerU cross-page table merge switch: 支持环境变量优先，fallback 到 load_config)
    try:
        from . import common as _common_mod
        cfg = _common_mod.load_config()
    except Exception:
        try:
            import common as _common_mod
            cfg = _common_mod.load_config()
        except Exception:
            cfg = {}
    env_merge = os.getenv("MINERU_TABLE_MERGE_ENABLE")
    if env_merge is not None:
        merge_enabled = (env_merge.lower() not in ("0", "false", "no", "off"))
    else:
        cfg_merge = cfg.get("MINERU_TABLE_MERGE_ENABLE", True)
        if isinstance(cfg_merge, str):
            merge_enabled = (cfg_merge.lower() not in ("0", "false", "no", "off"))
        else:
            merge_enabled = bool(cfg_merge)
    if not merge_enabled:
        return normalized_dfs

    def norm_label(lbl):
        if not lbl:
            return None
        s = str(lbl).strip()
        is_supp_s = is_supplementary(s)
        m = TABLE_LABEL_RE.search(s)
        target = m.group(0) if m else s
        fmt = format_table_label(target)
        candidate = fmt or target
        clean = re.sub(r'[\s,\-–—]*[\(（]?(?:cont\'?d|continued|cont|续表|续上表|接上表|续)\.?[）\)]?', '', candidate, flags=re.IGNORECASE)
        clean = re.sub(r'^(table|表)\s*([0-9a-zA-Z]+)', r'\1 \2', clean, flags=re.IGNORECASE)
        clean = re.sub(r'[:.\-–—\s]+$', '', clean)
        clean = re.sub(r'\s+', ' ', clean).strip()
        if is_supp_s and clean and not is_supplementary(clean):
            clean = f"Supplementary {clean}"
        return clean if clean else None


    merged_dfs = []
    current_group = []

    def _finalize_merged_group(grp):
        res_combined = combine_df_group(grp)
        if res_combined is None:
            for fragment in grp:
                preserved = fragment.copy()
                preserved.attrs['merge_warning'] = 'ambiguous_horizontal_row_keys'
                preserved.attrs['preserve_fragment'] = True
                merged_dfs.append(preserved)
            return None
        if res_combined is not None:
            all_pages = []
            for g in grp:
                p = g.attrs.get('page_idx')
                if p is not None and p not in all_pages:
                    all_pages.append(p)
                for cp in g.attrs.get('covered_pages', []):
                    if cp not in all_pages:
                        all_pages.append(cp)
            if all_pages:
                res_combined.attrs['covered_pages'] = sorted(all_pages)
                res_combined.attrs['page_idx'] = all_pages[0]
        return res_combined

    for df in normalized_dfs:
        if df is None or df.empty:
            continue

        curr_raw_lbl = df.attrs.get('label')
        if not curr_raw_lbl and df.attrs.get('table_title'):
            m_t = TABLE_LABEL_RE.search(str(df.attrs.get('table_title')))
            curr_raw_lbl = m_t.group(0) if m_t else df.attrs.get('table_title')
        lbl = norm_label(curr_raw_lbl)
        
        if not current_group:
            current_group.append(df)
            continue

        prev_df = current_group[-1]
        anchor_df = current_group[0]
        prev_raw_lbl = prev_df.attrs.get('label')
        if not prev_raw_lbl and prev_df.attrs.get('table_title'):
            m_p = TABLE_LABEL_RE.search(str(prev_df.attrs.get('table_title')))
            prev_raw_lbl = m_p.group(0) if m_p else prev_df.attrs.get('table_title')
        anchor_raw_lbl = anchor_df.attrs.get('label')
        if not anchor_raw_lbl and anchor_df.attrs.get('table_title'):
            m_a = TABLE_LABEL_RE.search(str(anchor_df.attrs.get('table_title')))
            anchor_raw_lbl = m_a.group(0) if m_a else anchor_df.attrs.get('table_title')
        prev_lbl = norm_label(prev_raw_lbl) or norm_label(anchor_raw_lbl)
        prev_page = prev_df.attrs.get('page_idx')
        curr_page = df.attrs.get('page_idx')
        
        # 严格校验：跨页续表满足页码严格递增（curr_page == prev_page + 1）或同属于一个连续提取块
        is_next_page = (
            prev_page is not None and curr_page is not None and (curr_page == prev_page + 1)
        )
        is_same_page = (
            prev_page is not None and curr_page is not None and (curr_page == prev_page)
        )
        is_block_sequence = (prev_page is None and curr_page is None)
        
        # 页面跨度距离约束：防止相隔甚远的独立章节/附表同名表被错误合并为续表 (如跨度超过2页)
        page_dist = abs(curr_page - prev_page) if (prev_page is not None and curr_page is not None) else None
        page_nearby = (page_dist is None) or (page_dist <= 2)

        # 跨页续表必须满足标签等价(含 Table N <-> 表N)且页码邻近(<=2页)，或者明确带有续表标识且页码邻近，或者无标签且列数/语义高度匹配
        is_same_label = bool(lbl and prev_lbl and table_labels_equivalent(lbl, prev_lbl) and page_nearby)
        raw_lbl = str(df.attrs.get('label', '')).lower()
        title_str = str(df.attrs.get('table_title', '')).lower()
        combined_hint = f"{raw_lbl} {title_str}"
        is_explicit_cont = bool(re.search(r'(?:续表|接上表|续上表|（续）|\(续\)|continued|cont\'?d|\(cont\b|cont\.)', combined_hint) or df.attrs.get('is_continuation')) and page_nearby
        
        # MinerU / MinerU-Popo 跨页续表判定 1: 列名归一化与全局锚点同步重合度 (prev_df + anchor_df)
        def _is_placeholder_col(c_val) -> bool:
            s_val = str(c_val).strip()
            return (
                not s_val
                or bool(re.match(r'^(?:Unnamed(?:\s*[:_]\s*\d+)?|Col(?:umn)?[_\s]*\d+)$', s_val, re.IGNORECASE))
            )

        norm_curr_cols = set(_normalize_col_name(c) for c in df.columns if c is not None and not _is_placeholder_col(c))
        norm_prev_cols = set(_normalize_col_name(c) for c in prev_df.columns if c is not None and not _is_placeholder_col(c))
        norm_anchor_cols = set(_normalize_col_name(c) for c in anchor_df.columns if c is not None and not _is_placeholder_col(c))

        inter_prev = norm_curr_cols & norm_prev_cols
        union_prev = norm_curr_cols | norm_prev_cols
        jaccard_prev = len(inter_prev) / max(1, len(union_prev)) if union_prev else 0.0

        inter_anchor = norm_curr_cols & norm_anchor_cols
        union_anchor = norm_curr_cols | norm_anchor_cols
        jaccard_anchor = len(inter_anchor) / max(1, len(union_anchor)) if union_anchor else 0.0

        inter_cols = inter_anchor if len(inter_anchor) > len(inter_prev) else inter_prev
        col_jaccard = max(jaccard_prev, jaccard_anchor)

        ref_col_cnt = anchor_df.shape[1] if len(inter_anchor) > len(inter_prev) else prev_df.shape[1]
        min_col_cnt = min(df.shape[1], ref_col_cnt) if df.shape[1] > 0 and ref_col_cnt > 0 else 0
        common_col_thresh = 1 if min_col_cnt == 1 else 2
        has_common_cols = len(inter_cols) >= common_col_thresh
        min_col_diff = min(abs(df.shape[1] - prev_df.shape[1]), abs(df.shape[1] - anchor_df.shape[1]))

        # 小表安全防护：若续表列名实质上是数据行（如检出限、误差、纯数值），则确系续表首行（保护 RangeIndex）
        is_seq_int = (
            isinstance(df.columns, pd.RangeIndex) or
            list(df.columns) == list(range(len(df.columns))) or
            [str(c).strip() for c in df.columns] == [str(i) for i in range(len(df.columns))]
        )
        cols_are_data = df.attrs.get('header_source') != 'explicit' and (not is_seq_int) and (sum(1 for c in df.columns if is_pure_data_value(c)) / max(1, len(df.columns)) >= 0.3)

        # MinerU / MinerU-Popo 跨页续表判定 2: 几何对齐（宽度比 + 水平投影防跨栏误并 + 页底/页顶边界连续性）
        prev_bbox = prev_df.attrs.get('bbox')
        curr_bbox = df.attrs.get('bbox')
        geom_prev = _check_cross_page_geometry(prev_df, df, is_next_page=is_next_page)
        geom_anchor = _check_cross_page_geometry(anchor_df, df, is_next_page=is_next_page) if anchor_df is not prev_df else geom_prev
        width_aligned = geom_prev["width_aligned"] or geom_anchor["width_aligned"]
        x_misaligned = geom_prev["x_misaligned"] and geom_anchor["x_misaligned"]
        far_from_boundary = geom_prev["far_from_boundary"]

        # MinerU 跨页续表判定 3: 表头独立性与联合条件判定
        has_placeholder_or_seq_cols = is_seq_int or all(_is_placeholder_col(c) for c in df.columns)
        has_distinct_header = (not cols_are_data) and (not is_seq_int) and any(not _is_placeholder_col(c) for c in df.columns)
        if has_distinct_header and not has_common_cols and not is_explicit_cont:
            cols_match = False
        else:
            if is_explicit_cont or cols_are_data or has_placeholder_or_seq_cols:
                cols_match = has_common_cols or (min_col_diff <= (1 if has_placeholder_or_seq_cols and not is_explicit_cont else 2) and width_aligned)
            else:
                cols_match = (col_jaccard >= 0.35 or has_common_cols) and width_aligned and (min_col_diff <= 2)

        # MinerU 跨页续表判定 4: 小表独立性保护——仅当后表带有独立真实表头且列集合与前表不重合时才独立保留；
        # 若为无表头/占位列/重复同构表头的续表尾段（<6行），允许并入前表避免尾部数据丢失
        is_small_unlabeled_independent = (
            df.shape[0] < 6 and
            not is_explicit_cont and
            not cols_are_data and
            has_distinct_header and
            (col_jaccard < 0.40 or not has_common_cols)
        )

        # MinerU-Popo 启发式增强：无表题相邻跨页续表（如连续附录无题长表，prev_lbl 与 lbl 均为空）
        # 严格要求相邻页 + 几何对齐 + 列数高度一致 + 列值类型画像高度吻合，避免误并独立无题表
        type_sim = max(
            _column_type_signature_similarity(prev_df, df),
            _column_type_signature_similarity(anchor_df, df) if anchor_df is not prev_df else 0.0,
        )
        is_untitled_adjacent_cont = (
            not prev_lbl
            and not lbl
            and is_next_page
            and width_aligned
            and not x_misaligned
            and not far_from_boundary
            and min_col_diff <= 1
            and cols_match
            and not is_small_unlabeled_independent
            and (cols_are_data or has_placeholder_or_seq_cols or col_jaccard >= 0.50 or is_explicit_cont)
            and (type_sim >= 0.70 or col_jaccard >= 0.60 or is_explicit_cont)
        )

        # 对无标签/跨引擎无坐标续表应用严格防误并护栏（防止 text_alignment / bbox=None 碎片吞并或列集合爆炸为 33 列稀疏矩阵）
        src_prev = str(prev_df.attrs.get('source') or prev_df.attrs.get('extractor') or '').lower()
        src_curr = str(df.attrs.get('source') or df.attrs.get('extractor') or '').lower()
        _low_tier_bboxless = {'text_alignment', 'pdf_inspector'}
        _cross_engine_unboxed = bool(
            (prev_bbox is None or curr_bbox is None)
            and src_prev and src_curr and src_prev != src_curr
            and (src_prev in _low_tier_bboxless or src_curr in _low_tier_bboxless)
        )
        _col_union_explosion = bool(
            not is_same_label
            and not is_explicit_cont
            and not has_placeholder_or_seq_cols
            and not cols_are_data
            and (len(norm_curr_cols | norm_prev_cols) > max(len(norm_curr_cols), len(norm_prev_cols)) + 3)
        )
        geom_blocks_unlabeled = (
            (not is_explicit_cont)
            and (not is_same_label)
            and (x_misaligned or far_from_boundary or _cross_engine_unboxed or _col_union_explosion)
        )

        is_unlabeled_cont = (
            not geom_blocks_unlabeled
            and (
                (
                    (not lbl or is_explicit_cont or cols_are_data)
                    and (is_next_page or is_block_sequence or (page_dist is not None and 1 <= page_dist <= 2))
                    and bool(prev_lbl)
                    and cols_match
                    and not is_small_unlabeled_independent
                )
                or is_untitled_adjacent_cont
            )
        )

        def _extract_table_id(label_or_title):
            if not label_or_title:
                return None
            nl = norm_label(label_or_title)
            if nl:
                ck = canonicalize_table_label_key(nl)
                if ck is not None:
                    return f"{ck[0]}:{ck[1]}"
                m = TABLE_LABEL_RE.search(nl)
                if m:
                    ck_m = canonicalize_table_label_key(m.group(0))
                    if ck_m is not None:
                        return f"{ck_m[0]}:{ck_m[1]}"
                    return m.group(0).lower().replace(' ', '')
                m_simple = re.search(r'(?:table|表|tab\.)\s*([0-9a-zA-Z\.\-_]+)', nl, re.IGNORECASE)
                if m_simple:
                    ck_s = canonicalize_table_label_key(m_simple.group(0))
                    if ck_s is not None:
                        return f"{ck_s[0]}:{ck_s[1]}"
                    return f"table{m_simple.group(1).lower()}"
                return None
            return None

        curr_tid = _extract_table_id(lbl) or _extract_table_id(df.attrs.get('table_title'))
        prev_tid = _extract_table_id(prev_lbl) or _extract_table_id(prev_df.attrs.get('table_title'))
        # 仅当两张表均明确具有互相冲突的不同表号（如 Table 1 vs Table 2）时，才判定为表号冲突。
        # 描述性续表标题（如 Chemical composition (continued)）未指定冲突表号，绝不视为表号冲突。
        has_label_conflict = bool(
            (curr_tid and prev_tid and curr_tid != prev_tid) or
            (lbl and prev_lbl and curr_tid is None and prev_tid is None and not is_explicit_cont and not df.attrs.get('is_continuation') and not table_labels_equivalent(lbl, prev_lbl))
        )

        if has_label_conflict:
            combined = _finalize_merged_group(current_group)
            if combined is not None:
                merged_dfs.append(combined)
            current_group = [df]
            continue

        effective_prev_lbl = prev_df.attrs.get('label')
        if not effective_prev_lbl and prev_raw_lbl:
            m_ep = TABLE_LABEL_RE.search(str(prev_raw_lbl))
            effective_prev_lbl = format_table_label(m_ep.group(0)) if m_ep else prev_raw_lbl

        is_same_page_cont = is_same_page and not has_label_conflict and bool(is_explicit_cont or df.attrs.get('is_continuation'))

        src_prev = str(prev_df.attrs.get('source') or prev_df.attrs.get('extractor') or '').lower()
        src_curr = str(df.attrs.get('source') or df.attrs.get('extractor') or '').lower()
        is_diff_prov = (
            bool('online' in src_prev or 'jats' in src_prev or 'arxiv' in src_prev or 'html' in src_prev) !=
            bool('online' in src_curr or 'jats' in src_curr or 'arxiv' in src_curr or 'html' in src_curr)
        )

        # 1. 来源不同（在线 vs 本地 PDF）且未对齐：绝不可合并为同一张表的续表，直接保留双方独立版本
        if is_diff_prov and is_conflicting_or_distinct_version(prev_df, df):
            combined = _finalize_merged_group(current_group)
            if combined is not None:
                merged_dfs.append(combined)
            current_group = [df]
            continue

        if is_same_page and is_same_label:
            # 检查是否为同页续表片段：若显式包含续表标识或 is_continuation 属性，且空间分离 (IoU < 0.1)，按同页续表纵向追加拼接
            iou = _compute_bbox_iou(prev_bbox, curr_bbox)
            if is_same_page_cont and (not prev_bbox or not curr_bbox or iou < 0.1):
                if (not df.attrs.get('label') or df.attrs.get('is_continuation')) and effective_prev_lbl:
                    df.attrs['label'] = effective_prev_lbl
                if not prev_df.attrs.get('label') and effective_prev_lbl:
                    prev_df.attrs['label'] = effective_prev_lbl
                if (not df.attrs.get('table_title') or df.attrs.get('is_continuation')) and prev_df.attrs.get('table_title'):
                    df.attrs['table_title'] = prev_df.attrs.get('table_title')
                current_group.append(df)
                continue

            # 检查是否为无法对齐的冲突独立版本（如同一页内数据互不重合的独立表格）
            # 必须保留双方独立版本，杜绝在导出前再次粗暴去重致使样本丢失
            if is_conflicting_or_distinct_version(prev_df, df):
                combined = _finalize_merged_group(current_group)
                if combined is not None:
                    merged_dfs.append(combined)
                current_group = [df]
                continue

            # 否则确系同页同标签重复提取，保留质量更好/单元格更完整的版本，不作追加；并继承更优的中文表号/标题
            if df.size > prev_df.size:
                if (
                    prev_df.attrs.get('label')
                    and not str(prev_df.attrs.get('label', '')).startswith('Table ')
                    and str(df.attrs.get('label', '')).startswith('Table ')
                    and table_labels_equivalent(prev_df.attrs.get('label'), df.attrs.get('label'))
                ):
                    df.attrs['label'] = prev_df.attrs['label']
                    if prev_df.attrs.get('table_title') and not re.search(r'[\u4e00-\u9fff]', str(df.attrs.get('table_title') or '')):
                        df.attrs['table_title'] = prev_df.attrs['table_title']
                current_group[-1] = df
            elif (
                df.attrs.get('label')
                and not str(df.attrs.get('label', '')).startswith('Table ')
                and str(prev_df.attrs.get('label', '')).startswith('Table ')
                and table_labels_equivalent(df.attrs.get('label'), prev_df.attrs.get('label'))
            ):
                prev_df.attrs['label'] = df.attrs['label']
                if df.attrs.get('table_title') and not re.search(r'[\u4e00-\u9fff]', str(prev_df.attrs.get('table_title') or '')):
                    prev_df.attrs['table_title'] = df.attrs['table_title']
            continue

        if is_same_page_cont and cols_match and not has_label_conflict:
            iou = _compute_bbox_iou(prev_bbox, curr_bbox)
            if not prev_bbox or not curr_bbox or iou < 0.1:
                if (not df.attrs.get('label') or df.attrs.get('is_continuation')) and effective_prev_lbl:
                    df.attrs['label'] = effective_prev_lbl
                if not prev_df.attrs.get('label') and effective_prev_lbl:
                    prev_df.attrs['label'] = effective_prev_lbl
                if (not df.attrs.get('table_title') or df.attrs.get('is_continuation')) and prev_df.attrs.get('table_title'):
                    df.attrs['table_title'] = prev_df.attrs.get('table_title')
                current_group.append(df)
                continue

        if is_same_label or is_unlabeled_cont:
            if (not df.attrs.get('label') or df.attrs.get('is_continuation')) and effective_prev_lbl:
                df.attrs['label'] = effective_prev_lbl
            if not prev_df.attrs.get('label') and effective_prev_lbl:
                prev_df.attrs['label'] = effective_prev_lbl
            if (not df.attrs.get('table_title') or df.attrs.get('is_continuation')) and prev_df.attrs.get('table_title'):
                df.attrs['table_title'] = prev_df.attrs.get('table_title')
            current_group.append(df)
        else:
            combined = _finalize_merged_group(current_group)
            if combined is not None:
                merged_dfs.append(combined)
            current_group = [df]

    if current_group:
        combined = _finalize_merged_group(current_group)
        if combined is not None:
            merged_dfs.append(combined)

    # 可选 MinerU-Popo 文档级后处理钩子（默认关闭；配置为 auto 时检测到 CUDA / Apple Silicon M 系列自动开启）
    if len(merged_dfs) >= 2:
        try:
            try:
                from . import mineru_popo as _popo_mod
            except ImportError:
                import mineru_popo as _popo_mod
            _popo_on, _ = _popo_mod.should_enable_mineru_popo(config=cfg)
            if _popo_on:
                merged_dfs = _popo_mod.run_popo_postprocess_hook(merged_dfs, config=cfg)
        except Exception:
            pass

    return merged_dfs


def is_line_wrapped_reference(lines, idx):
    """
    Checks if lines[idx] matching the table pattern is actually a body text reference
    wrapped from the previous line.
    """
    if idx <= 0:
        return False
    prev_line = lines[idx-1].strip()
    if not prev_line:
        return False
        
    # If the match is deep inside a text block (preceded by substantial body text),
    # it is a body text reference, not a standalone caption.
    preceding_text_len = sum(len(l) for l in lines[:idx])
    if preceding_text_len > 120:
        return True
        
    # Check the current line text after the matched table label
    curr_line = lines[idx].strip()
    pattern = r'^((?:[Tt][Aa][Bb][Ll][Ee]|[Tt][Aa][Bb][Ll][Ee][Aa][Uu][Xx]?|[Tt][Aa][Bb]\.|表|[Ss][Uu][Pp][Pp][Ll][Ee][Mm][Ee][Nn][Tt][Aa][Rr][Yy]\s+[Mm][Aa][Tt][Ee][Rr][Ii][Aa][Ll]|[Aa][Dd][Dd][Ii][Tt][Ii][Oo][Nn][Aa][Ll]\s+[Tt][Aa][Bb][Ll][Ee]|[Aa][Dd][Dd][Ii][Tt][Ii][Oo][Nn][Aa][Ll]\s+[Ff][Ii][Ll][Ee])\s*(?:[Ss]\s*)?(\d+|[IVXLCDMivxlcdm]+|ni|rn|[A-Z]))'
    match = re.match(pattern, curr_line)
    if match:
        label = match.group(1)
        remaining_text = curr_line[len(label):].strip()
        # If there is a substantial title after the label (e.g. more than 10 characters),
        # then it is a real caption, not a simple reference, so do NOT treat it as wrapped.
        clean_rem = re.sub(r'^[\.\:\-\—\–\s]+', '', remaining_text).strip()
        if len(clean_rem) > 10:
            return False
            
    # If the previous line explicitly ends with reference prepositions
    if re.search(r'\b(?:in|see|shown|presented|supp|suppl|supplementary|fig|figure)\s*$', prev_line, re.IGNORECASE):
        return True
    # If the previous line doesn't end with sentence-ending punctuation AND is long enough to be a body line
    if not re.search(r'[\.\!\?\:]\s*$', prev_line) and len(prev_line) > 35:
        return True
    return False
