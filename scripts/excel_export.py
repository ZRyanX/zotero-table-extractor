#!/usr/bin/env python3
"""
excel_export.py — 表格 Excel 导出（自 extract_zotero_table.py 拆出）。

包含：安全文件名、列宽自适应、多表 Excel 写出
（写出前过滤附表/元数据表，并合并跨页续表）。
"""

import os
import re
import tempfile
import zipfile

import pandas as pd

# Shared helpers (supplementary / metadata table filtering, label formatting)
try:
    from .common import (
        is_supplementary, is_metadata_table, is_table_low_quality,
        format_table_label, TABLE_LABEL_PATTERN, TABLE_LABEL_RE, is_valid_xlsx_filename,
        canonicalize_table_label_key, is_table_squeezed, is_font_garbled_dataframe, df_map,
    )
except ImportError:
    from common import (
        is_supplementary, is_metadata_table, is_table_low_quality,
        format_table_label, TABLE_LABEL_PATTERN, TABLE_LABEL_RE, is_valid_xlsx_filename,
        canonicalize_table_label_key, is_table_squeezed, is_font_garbled_dataframe, df_map,
    )

_ILLEGAL_XML_CHARS_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]')


def _sanitize_excel_value(val):
    """Strip XML 1.0 illegal control characters while preserving non-string scalars and legal whitespace."""
    if isinstance(val, str):
        return _ILLEGAL_XML_CHARS_RE.sub('', val)
    return val


def _sanitize_excel_df(df):
    """Return a shallow-copied DataFrame with XML-illegal control characters removed from headers and cells."""
    if df is None or not isinstance(df, pd.DataFrame):
        return df
    out = df.copy()
    out.columns = [_sanitize_excel_value(c) if isinstance(c, str) else c for c in out.columns]
    for idx in range(out.shape[1]):
        col_series = out.iloc[:, idx]
        if col_series.dtype == object or pd.api.types.is_string_dtype(col_series.dtype):
            cleaned_vals = [_sanitize_excel_value(v) for v in col_series.tolist()]
            if pd.api.types.is_string_dtype(col_series.dtype):
                out.isetitem(idx, pd.Series(cleaned_vals, index=out.index, dtype=col_series.dtype))
            else:
                out.isetitem(idx, cleaned_vals)
    if hasattr(df, 'attrs'):
        out.attrs = dict(df.attrs)
    return out


def _is_valid_xlsx_archive(file_path: str) -> bool:
    """Verify an .xlsx path is a non-empty valid ZIP container with [Content_Types].xml and a worksheet."""
    try:
        if not file_path or not os.path.isfile(file_path) or os.path.getsize(file_path) < 512:
            return False
        with zipfile.ZipFile(file_path, 'r') as zf:
            names = set(zf.namelist())
            return '[Content_Types].xml' in names and any(n.startswith('xl/worksheets/') for n in names)
    except Exception:
        return False

# Table post-processing helpers
try:
    from .table_postprocess import (
        postprocess_dataframe, merge_continuation_tables, is_paywall_table,
        parse_academic_runs, convert_latex_math_to_unicode, is_conflicting_or_distinct_version
    )
except ImportError:
    from table_postprocess import (
        postprocess_dataframe, merge_continuation_tables, is_paywall_table,
        parse_academic_runs, convert_latex_math_to_unicode, is_conflicting_or_distinct_version
    )


def make_safe_filename(name):
    """Clean string to make it safe for folder/file names."""
    # Replace illegal characters
    safe = re.sub(r'[\\/*?:"<>|]', '_', name)
    # Remove extra spaces
    safe = re.sub(r'\s+', ' ', safe)
    return safe[:120].strip().strip('.') # Limit length to prevent path length issues


def format_academic_rich_text(val):
    """
    将包含学术上下标 (如 ^{...}, _{...}, 10^{-3}, CaCO_3, H_2O, Fe^{3+})
    或 Unicode 上下标 (如 10⁻³, CO₂) 的单元格转换为 openpyxl 原生 CellRichText。
    保留数值型单元格 (int, float) 毫发无损，确保计算与统计公式不被破坏。
    若不支持 rich text 或无格式标记，平滑回退为原值或标准字符串。
    """
    if val is None or not isinstance(val, str):
        return val

    val = _sanitize_excel_value(val)
    s = val.strip()
    if not s:
        return val

    # 保护公式 (=SUM(...) 等)、纯数值和带逗号的数值表达 (避免破坏公式与计算)
    if s.startswith('=') or re.match(r'^[+-]?(?:\d+(?:,\d+)*(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?$', s):
        return val

    try:
        from openpyxl.cell.rich_text import CellRichText, TextBlock
        from openpyxl.cell.text import InlineFont
    except ImportError:
        return val

    try:
        runs = parse_academic_runs(s)
        has_scripts = any(align in ('superscript', 'subscript') for _, align in runs)
        if not has_scripts:
            converted = convert_latex_math_to_unicode(s)
            return converted

        rt = CellRichText()
        for chunk, align in runs:
            if not chunk:
                continue
            if align in ('superscript', 'subscript'):
                rt.append(TextBlock(InlineFont(vertAlign=align), chunk))
            else:
                rt.append(TextBlock(InlineFont(), chunk))
        return rt
    except Exception:
        return val


def autofit_excel_columns(file_path, title=None, footnotes=None, sheet_footnotes=None):
    """Auto-fit column widths in the output Excel sheet atomically and ensure macOS QuickLook compatibility."""
    auto_tmp = None
    wb = None
    try:
        from openpyxl import load_workbook
        wb = load_workbook(file_path, rich_text=True)
        
        # Ensure Dublin Core & Office core properties are populated for macOS QuickLook / Finder preview
        wb.properties.creator = "Zotero Table Extractor"
        wb.properties.lastModifiedBy = "Zotero Table Extractor"
        if title:
            wb.properties.title = _sanitize_excel_value(str(title))[:100]

        if sheet_footnotes is None and footnotes is not None:
            if isinstance(footnotes, dict):
                sheet_footnotes = footnotes
            elif isinstance(footnotes, (list, tuple, str)):
                sheet_footnotes = {"*default*": footnotes if isinstance(footnotes, (list, tuple)) else [str(footnotes)]}
            
        for sheet in wb.worksheets:
            # 写入该 Sheet 对应表格的学术尾注 / 附注
            notes_to_add = []
            if sheet_footnotes:
                if sheet.title in sheet_footnotes:
                    notes_to_add = sheet_footnotes[sheet.title]
                elif "*default*" in sheet_footnotes and (len(wb.worksheets) == 1 or not any(s in sheet_footnotes for s in wb.sheetnames)):
                    notes_to_add = sheet_footnotes["*default*"]
            elif footnotes:
                notes_to_add = footnotes if isinstance(footnotes, (list, tuple)) else [str(footnotes)]

            if isinstance(notes_to_add, str):
                notes_to_add = [notes_to_add]

            if notes_to_add:
                _note_prefix_re = re.compile(r'^(?:Note|Notes|注|备注|说明|其中|单位|数据来源|资料来源|\*|†|‡)', re.IGNORECASE)
                _looks_like_unprefixed_prose_dump = (
                    sheet.max_row <= 3
                    and len(notes_to_add) >= 3
                    and not any(_note_prefix_re.match(str(fn).strip()) for fn in notes_to_add if fn)
                    and sum(1 for fn in notes_to_add if fn and len(str(fn).strip()) > 30 and ('。' in str(fn) or '. ' in str(fn))) >= 2
                )
                if not _looks_like_unprefixed_prose_dump:
                    existing_first_col = {str(row[0].value).strip() for row in sheet.iter_rows() if row and row[0].value is not None}
                    for fn in notes_to_add:
                        if fn and str(fn).strip():
                            fn_str = _sanitize_excel_value(str(fn).strip())
                            if fn_str not in existing_first_col:
                                sheet.append([format_academic_rich_text(fn_str)])
                                existing_first_col.add(fn_str)

            # 应用学术上下标富文本渲染并保护超长数字串
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.value is not None:
                        val_str = _sanitize_excel_value(str(cell.value)).strip()
                        val_clean = val_str.lstrip('+-')
                        # 保护 > 15 位的超长整数/样号/条形码/ID 显式作为文本单元格存储 ('s')，杜绝 Excel IEEE 754 截断
                        if val_clean.isdigit() and len(val_clean) > 15:
                            cell.value = str(val_str)
                            cell.data_type = 's'
                            continue

                        if isinstance(cell.value, str):
                            clean_cell_val = _sanitize_excel_value(cell.value)
                            if clean_cell_val is not cell.value:
                                cell.value = clean_cell_val
                            if getattr(cell, 'data_type', None) == 'f' or clean_cell_val.startswith('='):
                                continue
                            new_val = format_academic_rich_text(clean_cell_val)
                            if new_val is not cell.value:
                                cell.value = new_val

            for col in sheet.columns:
                max_len = 0
                col_letter = col[0].column_letter
                # 采样前 200 行计算列宽，避免超大表格遍历耗时
                for row_idx, cell in enumerate(col):
                    if row_idx >= 200:
                        break
                    if cell.value is not None:
                        lines = str(cell.value).split('\n')
                        for line in lines:
                            max_len = max(max_len, len(str(line)))
                sheet.column_dimensions[col_letter].width = max(min(max_len + 3, 50), 10)
        # Write via temp file + ZIP check so an openpyxl serialization error never truncates target to 279B
        fd, auto_tmp = tempfile.mkstemp(
            dir=os.path.dirname(os.path.abspath(file_path)),
            suffix='.xlsx',
            prefix='tbl_autofit_',
        )
        os.close(fd)
        wb.save(auto_tmp)
        wb.close()
        wb = None
        if not _is_valid_xlsx_archive(auto_tmp):
            raise ValueError(f"Auto-fitted workbook validation failed for {file_path}")
        os.replace(auto_tmp, file_path)
    except Exception as e:
        print(f"Warning: Failed to auto-fit column widths: {e}")
    finally:
        if wb is not None:
            try:
                wb.close()
            except Exception:
                pass
        if auto_tmp and os.path.exists(auto_tmp):
            try:
                os.remove(auto_tmp)
            except Exception:
                pass



def _load_excel_with_attrs(tbl_path, output_path=None):
    """从磁盘加载 Excel 表格，并尽可能恢复其 .attrs 元数据 (标题、页码等)，避免 pandas 重读导致 001 变 1、NA 变 NaN、公式丢失。"""
    existing_df = None
    try:
        from openpyxl import load_workbook
        wb = load_workbook(tbl_path, data_only=False, rich_text=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        if rows:
            headers = [str(c) if c is not None else "" for c in rows[0]]
            data = rows[1:]
            existing_df = pd.DataFrame(data, columns=headers)
        else:
            existing_df = pd.DataFrame()
        if not hasattr(existing_df, 'attrs'):
            existing_df.attrs = {}
        if wb.properties and wb.properties.title:
            existing_df.attrs['table_title'] = wb.properties.title
            existing_df.attrs['label'] = wb.properties.title
        wb.close()
    except Exception:
        existing_df = None

    if existing_df is None:
        try:
            existing_df = pd.read_excel(tbl_path, keep_default_na=False)
        except Exception:
            existing_df = pd.DataFrame()
        if not hasattr(existing_df, 'attrs'):
            existing_df.attrs = {}
    if output_path:
        cap_file = os.path.join(output_path, "table_captions.txt")
        if os.path.exists(cap_file):
            base = os.path.splitext(os.path.basename(tbl_path))[0]
            try:
                with open(cap_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        line_s = line.strip()
                        if not line_s or line_s.startswith("#"):
                            continue
                        if '\t' in line_s:
                            k, v = line_s.split('\t', 1)
                        elif ':' in line_s:
                            k, v = line_s.split(':', 1)
                        else:
                            continue
                        if k.strip() == base or make_safe_filename(k.strip()) == base:
                            existing_df.attrs['table_title'] = v.strip()
                            existing_df.attrs['label'] = k.strip()
                            break
            except Exception:
                pass
    return existing_df


def _write_table_atomic(df, path, title=None, footnotes=None):
    """Do not truncate a previously valid workbook if serialization fails."""
    fd, temporary = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix='.xlsx', prefix='tbl_export_')
    os.close(fd)
    try:
        clean_df = _sanitize_excel_df(df)
        clean_df.to_excel(temporary, index=False)
        autofit_excel_columns(temporary, title=title, footnotes=footnotes)
        if not _is_valid_xlsx_archive(temporary):
            raise IOError(f"Generated workbook failed integrity check: {path}")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def save_tables_to_excel(dataframes, output_path, headers=None, single_file=True, skip_labels=None, skip_supplementary=False):
    """
    Saves a list of DataFrames to Excel.
    If single_file is True, saves to a single file with multiple sheets (if more than 1 df).
    Otherwise, saves to output_path directory as Table 1.xlsx, Table 2.xlsx, etc.
    """
    if not dataframes:
        return False

    if single_file and not str(output_path).lower().endswith('.xlsx'):
        single_file = False

    # 0. 规范化输入：无缝兼容 ExtractedTable 统一对象、dict 管道与原生 pd.DataFrame
    norm_dfs = []
    for d in dataframes:
        if d is None:
            continue
        if hasattr(d, 'to_dataframe'):
            norm_dfs.append(d.to_dataframe())
        elif hasattr(d, 'df') and isinstance(d.df, pd.DataFrame):
            if hasattr(d, 'sync_attrs'):
                d.sync_attrs()
            norm_dfs.append(d.df)
        elif isinstance(d, dict) and 'df' in d:
            df_item = d['df']
            if hasattr(df_item, 'attrs'):
                for k in ('label', 'table_title', 'caption', 'page_idx', 'extractor', 'source'):
                    if k in d and k not in df_item.attrs:
                        df_item.attrs[k] = d[k]
            norm_dfs.append(df_item)
        elif isinstance(d, pd.DataFrame):
            norm_dfs.append(d)

    if not norm_dfs:
        return False

    # 0. 隔离被识别为付费墙/登录警告的表格（避免被续表合并引擎误当作空表丢弃）
    active_dfs = []
    paywall_rej_count = 0
    for df in norm_dfs:
        if df is not None and (df.attrs.get('rejected_reason') == 'paywall' or is_paywall_table(df)):
            raw_rej = df.attrs.get('rejected_raw_df', df)
            if raw_rej is not None and not raw_rej.empty:
                rej_dir = output_path if (os.path.isdir(output_path) or not output_path.endswith('.xlsx')) else os.path.dirname(output_path)
                rej_dir = os.path.join(rej_dir, "rejected")
                os.makedirs(rej_dir, exist_ok=True)
                paywall_rej_count += 1
                rej_path = os.path.join(rej_dir, f"paywall_table_{paywall_rej_count}.xlsx")
                try:
                    rej_export = raw_rej.copy()
                    if hasattr(rej_export, 'attrs') and 'rejected_raw_df' in rej_export.attrs:
                        rej_export.attrs = {k: v for k, v in rej_export.attrs.items() if k != 'rejected_raw_df'}
                    _sanitize_excel_df(rej_export).to_excel(rej_path, index=False)
                    autofit_excel_columns(rej_path)
                    print(f"Isolated paywall table to: {rej_path}")
                except Exception as e_rej:
                    print(f"Failed to isolate paywall table: {e_rej}")
            continue
        active_dfs.append(df)

    if not active_dfs:
        print(f"[Export Warning] 输入 {len(norm_dfs)} 个候选表格全部被隔离为付费墙/登录警告表 (paywall={paywall_rej_count})，跳过导出。")
        return False

    # 1. 预先合并跨页未命名续表/同名续表，避免未命名 1 行续表被 postprocess 当作空表过滤
    try:
        merged_raw_dfs = merge_continuation_tables(active_dfs)
    except Exception as e_merge:
        print(f"[Export Warning] 跨页续表合并异常，保留未合并分表继续导出: {e_merge}")
        merged_raw_dfs = active_dfs

    skip_canon_keys = set()
    if skip_labels:
        for _sl in skip_labels:
            _ck_sl = canonicalize_table_label_key(str(_sl))
            if _ck_sl is not None:
                skip_canon_keys.add(_ck_sl)

    cleaned_dfs = []
    drop_stats = {"empty": 0, "supplementary": 0, "skip_labels": 0, "paywall": paywall_rej_count, "postprocess_empty": 0, "metadata": 0, "low_quality": 0}
    for df in merged_raw_dfs:
        if df is None or df.empty:
            drop_stats["empty"] += 1
            continue
        label = df.attrs.get('label')
        title = df.attrs.get('table_title')
        if skip_supplementary and is_supplementary(label or title):
            print(f"[Filter] 跳过附表: {label or title or '未命名'}")
            drop_stats["supplementary"] += 1
            continue
        if skip_labels and (label or title):
            check_label = format_table_label(label or title)
            safe_check = make_safe_filename(check_label)
            ck_check = canonicalize_table_label_key(check_label or label or title)
            if safe_check in skip_labels or (ck_check is not None and ck_check in skip_canon_keys):
                print(f"[Filter] 表格 {safe_check} 已由先前步骤提取，跳过以避免重复")
                drop_stats["skip_labels"] += 1
                continue
        raw_garbled = is_font_garbled_dataframe(df)
        raw_txt_joined = "\n".join(
            [str(c) for c in getattr(df, 'columns', [])]
            + [str(v) for v in df.values.flatten() if v is not None]
        )
        raw_c0_cnt = len(re.findall(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', raw_txt_joined))
        raw_non_c0_garbled = is_font_garbled_dataframe(
            df_map(df, lambda x: re.sub(r'[\x00-\x08\x0b\x0e-\x1f\x7f]', '', x) if isinstance(x, str) else x)
        ) if raw_c0_cnt >= 2 else raw_garbled
        # 仅当原始表存在非 C0 字体坏损（PUA/FFFD/cid/ASCII 移位乱码），或 C0 控制符密度极高时前置过滤；
        # 允许少量混入正常词中的 XML 非法控制符进入 postprocess_dataframe 执行透明清洗。
        if raw_non_c0_garbled or (raw_c0_cnt >= 6 and (raw_c0_cnt / max(1, len(raw_txt_joined))) >= 0.12):
            print(f"[Filter] 过滤字体损坏/乱码伪表: {title or label or '未命名'}")
            drop_stats["low_quality"] += 1
            continue
        proc = postprocess_dataframe(df, headers, preserve_scripts=True)
        if proc is not None and proc.attrs.get('rejected_reason') == 'paywall':
            raw_rej = proc.attrs.get('rejected_raw_df', df)
            if raw_rej is not None and not raw_rej.empty:
                rej_dir = output_path if (os.path.isdir(output_path) or not output_path.endswith('.xlsx')) else os.path.dirname(output_path)
                rej_dir = os.path.join(rej_dir, "rejected")
                os.makedirs(rej_dir, exist_ok=True)
                paywall_rej_count += 1
                rej_path = os.path.join(rej_dir, f"paywall_table_{paywall_rej_count}.xlsx")
                try:
                    rej_export = _sanitize_excel_df(raw_rej.copy())
                    if hasattr(rej_export, 'attrs') and 'rejected_raw_df' in rej_export.attrs:
                        rej_export.attrs = {k: v for k, v in rej_export.attrs.items() if k != 'rejected_raw_df'}
                    rej_export.to_excel(rej_path, index=False)
                    autofit_excel_columns(rej_path)
                    print(f"Isolated paywall table to: {rej_path}")
                except Exception as e_rej:
                    print(f"Failed to isolate paywall table: {e_rej}")
            drop_stats["paywall"] += 1
            continue

        if proc is not None and not proc.empty:
            _has_nonempty_body = any(
                v is not None and str(v).strip() and str(v).strip().lower() not in ('nan', 'none')
                for v in proc.values.flatten()
            )
            if not _has_nonempty_body:
                drop_stats["postprocess_empty"] += 1
                continue
            # 防止尾注剥离器先吞掉正文长句或图注而令残表绕过质量门禁，随后在 autofit 回写为伪表
            _proc_footnotes = proc.attrs.get('footnotes') if hasattr(proc, 'attrs') else None
            if _proc_footnotes and isinstance(_proc_footnotes, (list, tuple)):
                _fn_unprefixed_prose = sum(
                    1 for _fn in _proc_footnotes
                    if _fn and not re.match(r'^(?:Note|Notes|注|备注|说明|其中|单位|数据来源|资料来源|\*|†|‡)', str(_fn).strip(), re.IGNORECASE)
                    and len(str(_fn).strip()) > 25
                    and ('。' in str(_fn) or '. ' in str(_fn) or 'Fig' in str(_fn) or '图' in str(_fn) or len(str(_fn).split()) >= 6)
                )
                if (
                    (len(_proc_footnotes) >= max(2, len(proc)) and _fn_unprefixed_prose >= 2)
                    or (len(proc) <= 2 and _fn_unprefixed_prose >= 1)
                ) and (
                    is_table_low_quality(df)
                    or is_metadata_table(df)
                    or (len(proc) <= 2 and len(_proc_footnotes) > len(proc))
                ):
                    print(f"[Filter] 过滤剥离尾注前属低质量/正文碎片的伪表: {proc.attrs.get('table_title') or proc.attrs.get('label') or '未命名'}")
                    drop_stats["low_quality"] += 1
                    continue
            if is_metadata_table(proc):
                print(f"[Filter] 过滤非数据表/元数据表: {proc.attrs.get('table_title') or proc.attrs.get('label') or '未命名'}")
                drop_stats["metadata"] += 1
                continue
            if is_table_low_quality(proc):
                print(f"[Filter] 过滤低质量/伪表: {proc.attrs.get('table_title') or proc.attrs.get('label') or '未命名'}")
                drop_stats["low_quality"] += 1
                continue
            cleaned_dfs.append(proc)
        else:
            drop_stats["postprocess_empty"] += 1

    if not cleaned_dfs:
        reasons_str = ", ".join(f"{k}={v}" for k, v in drop_stats.items() if v > 0) or "unknown"
        print(f"[Export Warning] 输入 {len(norm_dfs)} 个候选表格经导出质量过滤后剩余 0 个有效表格 ({reasons_str})。")
        return False
        
    if single_file:
        # Ensure target directory exists (use absolute path to avoid cross-device link issues)
        target_dir = os.path.dirname(os.path.abspath(output_path))
        if target_dir and not os.path.exists(target_dir):
            os.makedirs(target_dir, exist_ok=True)

        fd, temp_xlsx = tempfile.mkstemp(dir=target_dir, prefix="tbl_export_", suffix=".xlsx")
        os.close(fd)

        try:
            # 补漏模式：若既有工作簿存在，使用 openpyxl 原生读取并追加，
            # 严格保留既有 Sheet 的原样数据 (如 '001' 不被转为 1、'NA' 保留、公式 =SUM(...) 不丢失)
            wb_existing = None
            if skip_labels and os.path.exists(output_path) and os.path.isfile(output_path):
                try:
                    from openpyxl import load_workbook
                    wb_existing = load_workbook(output_path, data_only=False, rich_text=True)
                except Exception:
                    wb_existing = None

            if wb_existing is not None:
                has_chapter_labels = any(
                    bool(re.match(r'^(?:附表|附录表|表|Supplementary\s+Table|Table)\s*\d+[\-–—\.]\d+', str(d.attrs.get('label', '')).strip(), re.IGNORECASE))
                    for d in cleaned_dfs
                )
                main_count = 0
                supp_count = 0
                unlabelled_count = 0
                for df in cleaned_dfs:
                    label = df.attrs.get('label')
                    title = df.attrs.get('table_title')
                    is_supp = is_supplementary(label or title)

                    if label:
                        sheet_name = re.sub(r'[\\/*?:\[\]]', '_', label)[:31].strip()
                    else:
                        if has_chapter_labels:
                            unlabelled_count += 1
                            sheet_name = f"unlabelled_{unlabelled_count}"
                        elif is_supp:
                            supp_count += 1
                            sheet_name = f"Supplementary Table {supp_count}"
                        else:
                            main_count += 1
                            sheet_name = f"Table {main_count}"

                    used_sheet_names = set(wb_existing.sheetnames)
                    orig_sheet_name = sheet_name
                    if sheet_name in used_sheet_names:
                        curr_p = df.attrs.get('page_idx')
                        src_str = str(df.attrs.get('source') or df.attrs.get('extractor') or '').lower()
                        is_distant = (curr_p is not None and curr_p >= 2)
                        is_online = bool('online' in src_str or 'jats' in src_str or 'arxiv' in src_str or 'html' in src_str)

                        if is_distant:
                            candidate = f"{orig_sheet_name[:25]}_p{curr_p + 1}"
                        elif is_online:
                            candidate = f"{orig_sheet_name[:22]} (Online)"
                        elif 'pdf' in src_str:
                            candidate = f"{orig_sheet_name[:25]} (PDF)"
                        else:
                            candidate = f"{orig_sheet_name[:26]} (v2)"

                        if candidate not in used_sheet_names:
                            sheet_name = candidate
                        else:
                            suffix = 2
                            while sheet_name in used_sheet_names:
                                sheet_name = f"{orig_sheet_name[:25]} (v{suffix})"
                                suffix += 1

                    ws = wb_existing.create_sheet(title=sheet_name)
                    clean_s_df = _sanitize_excel_df(df)
                    ws.append([str(c) for c in clean_s_df.columns])
                    for row in clean_s_df.itertuples(index=False):
                        ws.append([None if pd.isnull(val) else val for val in row])
                    fn_list = df.attrs.get('footnotes', [])
                    if fn_list:
                        for fn in (fn_list if isinstance(fn_list, list) else [str(fn_list)]):
                            if fn and str(fn).strip():
                                ws.append([format_academic_rich_text(_sanitize_excel_value(str(fn).strip()))])

                wb_existing.save(temp_xlsx)
                wb_existing.close()
                autofit_excel_columns(temp_xlsx)
            else:
                sheets_to_write = []
                main_count = 0
                supp_count = 0
                unlabelled_count = 0
                has_chapter_labels = any(
                    bool(re.match(r'^(?:附表|附录表|表|Supplementary\s+Table|Table)\s*\d+[\-–—\.]\d+', str(d.attrs.get('label', '')).strip(), re.IGNORECASE))
                    for d in cleaned_dfs
                )
                for idx, df in enumerate(cleaned_dfs):
                    label = df.attrs.get('label')
                    title = df.attrs.get('table_title')
                    is_supp = is_supplementary(label or title)

                    if label:
                        sheet_name = re.sub(r'[\\/*?:\[\]]', '_', label)[:31].strip()
                    else:
                        if has_chapter_labels:
                            unlabelled_count += 1
                            sheet_name = f"unlabelled_{unlabelled_count}"
                        elif is_supp:
                            supp_count += 1
                            sheet_name = f"Supplementary Table {supp_count}"
                        else:
                            main_count += 1
                            sheet_name = f"Table {main_count}"

                    used_sheet_names = [s[0] for s in sheets_to_write]
                    orig_sheet_name = sheet_name
                    if sheet_name in used_sheet_names:
                        curr_p = df.attrs.get('page_idx')
                        existing_p = None
                        existing_src = ""
                        for s_name, s_df in sheets_to_write:
                            if s_name == orig_sheet_name:
                                existing_p = s_df.attrs.get('page_idx')
                                existing_src = str(s_df.attrs.get('source') or s_df.attrs.get('extractor') or '').lower()
                                break

                        src_str = str(df.attrs.get('source') or df.attrs.get('extractor') or '').lower()
                        is_distant = (
                            (curr_p is not None and existing_p is not None and abs(curr_p - existing_p) >= 2) or
                            (curr_p is not None and curr_p >= 2 and existing_p is None)
                        )
                        is_diff_provenance = (
                            bool('online' in src_str or 'jats' in src_str or 'arxiv' in src_str or 'html' in src_str) !=
                            bool('online' in existing_src or 'jats' in existing_src or 'arxiv' in existing_src or 'html' in existing_src)
                        )

                        if is_distant:
                            candidate = f"{orig_sheet_name[:25]}_p{curr_p + 1}"
                        elif is_diff_provenance:
                            if 'online' in src_str or 'jats' in src_str or 'arxiv' in src_str or 'html' in src_str:
                                candidate = f"{orig_sheet_name[:22]} (Online)"
                            else:
                                candidate = f"{orig_sheet_name[:25]} (PDF)"
                        elif 'pdf' in src_str and 'online' not in src_str and not existing_src:
                            candidate = f"{orig_sheet_name[:25]} (PDF)"
                        else:
                            candidate = f"{orig_sheet_name[:26]} (v2)"

                        if candidate not in used_sheet_names:
                            sheet_name = candidate
                        else:
                            suffix = 2
                            while sheet_name in used_sheet_names:
                                sheet_name = f"{orig_sheet_name[:25]} (v{suffix})"
                                suffix += 1

                    sheets_to_write.append((sheet_name, df))

                with pd.ExcelWriter(temp_xlsx) as writer:
                    for s_name, s_df in sheets_to_write:
                        _sanitize_excel_df(s_df).to_excel(writer, sheet_name=s_name, index=False)

                sheet_fn_map = {
                    s_name: (s_df.attrs.get('footnotes') or s_df.attrs.get('table_footnote'))
                    for s_name, s_df in sheets_to_write
                    if (s_df.attrs.get('footnotes') or s_df.attrs.get('table_footnote'))
                }
                autofit_excel_columns(temp_xlsx, sheet_footnotes=sheet_fn_map)
            if not _is_valid_xlsx_archive(temp_xlsx):
                raise IOError(f"Generated multi-sheet workbook failed integrity check: {output_path}")
            try:
                os.replace(temp_xlsx, output_path)
            except OSError:
                import shutil
                shutil.move(temp_xlsx, output_path)
        except Exception:
            if os.path.exists(temp_xlsx):
                try:
                    os.remove(temp_xlsx)
                except Exception:
                    pass
            raise
        print(f"Saved {len(cleaned_dfs)} tables to Excel file: {output_path}")
    else:
        # Output is a directory, save individual Table X.xlsx files
        if not os.path.exists(output_path):
            os.makedirs(output_path, exist_ok=True)
            
        captions = []
        main_count = 0
        supp_count = 0
        unlabelled_count = 0
        written_files = {}  # tbl_path -> DataFrame (with preserved .attrs)
        written_canon_keys = {}  # (kind, num) -> tbl_path

        has_chapter_labels = any(
            bool(re.match(r'^(?:附表|附录表|表|Supplementary\s+Table|Table)\s*\d+[\-–—\.]\d+', str(d.attrs.get('label', '')).strip(), re.IGNORECASE))
            for d in cleaned_dfs
        )

        def _extract_candidate_file_label(d_item):
            t_str = d_item.attrs.get('table_title') or ""
            l_str = d_item.attrs.get('label') or ""
            ext_lbl = ""
            has_spec = bool(
                l_str and (
                    re.search(r'(?:_T\d+|_S\d+|MOESM\d+_ESM)', l_str, re.IGNORECASE)
                    or re.match(r'^(?:附表|附录表|表|Supplementary\s+Table|Supplemental\s+Table|Table)\s*[A-Za-z]?\d+[\.\-–—]\d+', l_str.strip(), re.IGNORECASE)
                )
            )
            if t_str and not has_spec:
                t_match = TABLE_LABEL_RE.search(t_str)
                if t_match:
                    ext_lbl = format_table_label(t_match.group(0))
            if not ext_lbl and l_str:
                is_gen_ph = bool(re.match(r'^(?:Table\s*\d+|表\s*\d+)$', l_str.strip(), re.IGNORECASE))
                if is_gen_ph and has_chapter_labels:
                    ext_lbl = ""
                else:
                    l_match = None if has_spec else TABLE_LABEL_RE.search(l_str)
                    if l_match:
                        ext_lbl = format_table_label(l_match.group(0))
                    else:
                        ext_lbl = format_table_label(l_str)
            if ext_lbl and re.match(r'^Table\s+[a-z]{2,}$', ext_lbl, re.IGNORECASE):
                ext_lbl = ""
            is_s = is_supplementary(l_str or t_str)
            if is_s and ext_lbl and not is_supplementary(ext_lbl):
                m_pe = re.match(r'^Table\s+(\d+(?:[-.]\d+)?[a-z]?)$', ext_lbl, re.IGNORECASE)
                m_pc = re.match(r'^表\s*(\d+(?:[-.]\d+)?[a-z]?)$', ext_lbl)
                if m_pe:
                    ext_lbl = f"Supplementary Table {m_pe.group(1)}"
                elif m_pc:
                    ext_lbl = f"附表{m_pc.group(1)}"
            return ext_lbl

        # 双语规范化预扫描：若同一 canonical key 同时存在中文(表5/附表1)与英文(Table 5)版本，
        # 统一收敛为同一个规范文件名（优先中文标签）和完整中文标题，杜绝中英文同表双出。
        canon_preferred_label = {}
        canon_preferred_title = {}
        for _d_scan in cleaned_dfs:
            _ext_l = _extract_candidate_file_label(_d_scan)
            if not _ext_l:
                continue
            _ck = canonicalize_table_label_key(_ext_l)
            if _ck is None:
                continue
            _cur_pref = canon_preferred_label.get(_ck)
            if _cur_pref is None or (str(_cur_pref).startswith('Table ') and not str(_ext_l).startswith('Table ')):
                canon_preferred_label[_ck] = _ext_l
            elif str(_cur_pref).lower().startswith('supplementary table') and str(_ext_l).startswith('附表'):
                canon_preferred_label[_ck] = _ext_l
            _t_scan = str(_d_scan.attrs.get('table_title') or '').strip()
            if _t_scan:
                _prev_t = canon_preferred_title.get(_ck, '')
                _has_cn_t = bool(re.search(r'[\u4e00-\u9fff]', _t_scan))
                _prev_cn_t = bool(re.search(r'[\u4e00-\u9fff]', _prev_t))
                _has_explicit_lbl_t = bool(TABLE_LABEL_RE.match(_t_scan))
                _prev_explicit_lbl_t = bool(TABLE_LABEL_RE.match(_prev_t))
                if (
                    not _prev_t
                    or (_has_cn_t and _has_explicit_lbl_t and not (_prev_cn_t and _prev_explicit_lbl_t))
                    or (len(_t_scan) > len(_prev_t) and _has_cn_t >= _prev_cn_t and _has_explicit_lbl_t >= _prev_explicit_lbl_t)
                ):
                    canon_preferred_title[_ck] = _t_scan

        for idx, df in enumerate(cleaned_dfs):
            # Try to resolve title/caption and label from attrs
            title = df.attrs.get('table_title') or ""
            label = df.attrs.get('label') or ""
            
            # 语种感知
            is_cn = bool(
                re.search(r'[\u4e00-\u9fa5]', title) or 
                re.search(r'[\u4e00-\u9fa5]', label) or 
                (df.size > 0 and re.search(r'[\u4e00-\u9fa5]', ''.join(str(c) for c in df.columns[:5])))
            )
            
            if not label and not title:
                label = f"表{idx+1}" if is_cn else f"Table {idx+1}"

            extracted_label = _extract_candidate_file_label(df)
            is_supp = is_supplementary(label or title)
            ck_curr = canonicalize_table_label_key(extracted_label) if extracted_label else None
            if ck_curr is not None and ck_curr in canon_preferred_label:
                extracted_label = canon_preferred_label[ck_curr]
            if ck_curr is not None and ck_curr in canon_preferred_title:
                pref_t = canon_preferred_title[ck_curr]
                if not title or (not TABLE_LABEL_RE.match(str(title).strip()) and TABLE_LABEL_RE.match(pref_t)):
                    title = pref_t
                    df.attrs['table_title'] = title

            if extracted_label:
                file_label = extracted_label
                df.attrs['label'] = file_label
            else:
                # 若全文普遍使用多级章节表号（如 表1-1、表1.1），无表题的零散表格碎片导出为 unlabelled_N
                if has_chapter_labels:
                    unlabelled_count += 1
                    file_label = f"unlabelled_{unlabelled_count}"
                    print(f"Exporting unlabelled table fragment on page {df.attrs.get('page_idx')} as {file_label} in chapter document...")
                else:
                    # 语种感知回退（中文文献用 表1、附表1；英文文献用 Table 1、Table S1）
                    if is_supp:
                        supp_count += 1
                        file_label = f"附表{supp_count}" if is_cn else f"Table S{supp_count}"
                    else:
                        main_count += 1
                        file_label = f"表{main_count}" if is_cn else f"Table {main_count}"
                    while True:
                        _ck_fb = canonicalize_table_label_key(file_label)
                        if _ck_fb is None or (_ck_fb not in canon_preferred_label and _ck_fb not in written_canon_keys):
                            break
                        if is_supp:
                            supp_count += 1
                            file_label = f"附表{supp_count}" if is_cn else f"Table S{supp_count}"
                        else:
                            main_count += 1
                            file_label = f"表{main_count}" if is_cn else f"Table {main_count}"
                ck_curr = canonicalize_table_label_key(file_label)
                
            file_label = file_label.replace('\xa0', ' ').strip()
            safe_label = make_safe_filename(file_label)
            
            if skip_labels and (safe_label in skip_labels or (ck_curr is not None and ck_curr in skip_canon_keys)):
                print(f"Table {safe_label} was already successfully extracted online. Skipping PDF version to preserve quality.")
                continue
            
            if ck_curr is not None and ck_curr in written_canon_keys:
                tbl_path = written_canon_keys[ck_curr]
            else:
                tbl_path = os.path.join(output_path, f"{safe_label}.xlsx")
            
            # Check if this file already exists (e.g. from an earlier page or part of a continued table)
            if os.path.exists(tbl_path):
                print(f"File {tbl_path} already exists. Merging dataframes...")
                try:
                    if tbl_path in written_files:
                        existing_df = written_files[tbl_path]
                    else:
                        existing_df = _load_excel_with_attrs(tbl_path, output_path)
                    
                    # Determine relationship between new df and existing_df
                    cols1 = [str(c).lower().strip() for c in existing_df.columns]
                    cols2 = [str(c).lower().strip() for c in df.columns]
                    
                    compare_cols1 = [c for c in cols1 if 'unnamed' not in c]
                    compare_cols2 = [c for c in cols2 if 'unnamed' not in c]
                    
                    intersection = set(compare_cols1).intersection(set(compare_cols2))
                    overlap_ratio = len(intersection) / max(len(compare_cols1), len(compare_cols2)) if compare_cols1 and compare_cols2 else 0

                    # 判断是否为同一张大表的跨页续表部分（续表应纵向拼接）
                    title_str = str(df.attrs.get('table_title', '')).lower()
                    is_cont_part = (
                        bool(re.search(r'(?:续表|接上表|continued|\(cont\)|cont\.)', title_str)) or
                        '(续)' in str(df.attrs.get('table_title', '')) or
                        bool(df.attrs.get('is_continuation'))
                    )
                    is_cont_part = is_cont_part and not df.attrs.get('preserve_fragment')
                    
                    sq_ex = is_table_squeezed(existing_df)
                    sq_df = is_table_squeezed(df)
                    curr_p = df.attrs.get('page_idx')
                    existing_p = existing_df.attrs.get('page_idx')
                    is_distant_table = False
                    if curr_p is not None and existing_p is not None and abs(curr_p - existing_p) >= 2:
                        is_distant_table = True
                    elif curr_p is not None and curr_p >= 2 and existing_p is not None and existing_p < 2:
                        is_distant_table = True
                    elif curr_p is not None and curr_p >= 2 and existing_p is None and not (sq_ex ^ sq_df):
                        # 现有表缺少页码属性(非列挤压冲突)但当前表在后方页面(>=第3页)，保留为独立表
                        is_distant_table = True

                    if is_cont_part:
                        from table_postprocess import combine_df_group
                        print("-> Detected continuation fragment. Merging with existing table...")
                        df_to_save = combine_df_group([existing_df, df])
                        if df_to_save is None:
                            # Ambiguous row keys: preserve the new fragment separately.
                            part = 2
                            while os.path.exists(tbl_path) or tbl_path in written_files:
                                tbl_path = os.path.join(output_path, f"{safe_label}_part{part}.xlsx")
                                part += 1
                            df_to_save = df
                    elif is_distant_table:
                        # 检查是否为同名但位于不同章节/页面的独立数据表（如论文作者笔误重复表号，或远隔页面）
                        p_num = curr_p + 1 if curr_p is not None else idx + 1
                        tbl_path = os.path.join(output_path, f"{safe_label}_p{p_num}.xlsx")
                        suffix_i = 2
                        while os.path.exists(tbl_path) or tbl_path in written_files:
                            tbl_path = os.path.join(output_path, f"{safe_label}_p{p_num}_{suffix_i}.xlsx")
                            suffix_i += 1
                        df_to_save = df
                        print(f"-> Detected distinct table on page {p_num} sharing label {safe_label}. Saving as {tbl_path}...")
                    elif df.attrs.get('preserve_fragment') or existing_df.attrs.get('preserve_fragment') or is_conflicting_or_distinct_version(existing_df, df):
                        # 若一方为高质量/高优先引擎结果而另一方为明显残缺占位列或低优先规则误切/列挤压，避免生成冗余 _v2 污染文件
                        def _ph_ratio(d_frame):
                            if d_frame is None or d_frame.shape[1] == 0:
                                return 1.0
                            ph = sum(
                                1 for c in d_frame.columns
                                if re.match(r'^(?:unnamed(?:\s*[:_]\s*\d+)?|col(?:umn)?[_\s]*\d+|\d+)$', str(c).strip(), re.I)
                                or (len(str(c)) > 45 and ' > ' in str(c))
                            )
                            return ph / max(1, d_frame.shape[1])

                        def _tier_rank(d_frame):
                            src = f"{d_frame.attrs.get('extractor', '')} {d_frame.attrs.get('source', '')}".lower()
                            if any(k in src for k in ('mineru', 'paddleocr_vl', 'ppstructure_vlm', 'elsevier', 'jats', 'springer', 'arxiv', 'ncbipmc', 'online')):
                                return 2
                            if any(k in src for k in ('text_alignment', 'find_tables', 'pdfplumber', 'camelot', 'img2table')):
                                return 0
                            return 1

                        no_preserve = not df.attrs.get('preserve_fragment') and not existing_df.attrs.get('preserve_fragment')
                        ex_cells = int(existing_df.dropna(how='all').notna().sum().sum())
                        df_cells = int(df.dropna(how='all').notna().sum().sum())
                        ph_ex, ph_df = _ph_ratio(existing_df), _ph_ratio(df)
                        rk_ex, rk_df = _tier_rank(existing_df), _tier_rank(df)

                        if no_preserve and (
                            (ph_df >= 0.45 and ph_ex < 0.25)
                            or (rk_ex > rk_df and rk_df == 0 and ex_cells >= df_cells * 0.70)
                            or (sq_df and not sq_ex and existing_df.shape[1] >= max(2, df.shape[1]))
                            or (existing_df.shape[1] >= 3 and df.shape[1] == 1 and ex_cells >= df_cells)
                        ):
                            print(f"-> Keeping clean higher-tier version for {safe_label}, skipping redundant noisy duplicate...")
                            df_to_save = existing_df
                        elif no_preserve and (
                            (ph_ex >= 0.45 and ph_df < 0.25)
                            or (rk_df > rk_ex and rk_ex == 0 and df_cells >= ex_cells * 0.70)
                            or (sq_ex and not sq_df and df.shape[1] >= max(2, existing_df.shape[1]))
                            or (df.shape[1] >= 3 and existing_df.shape[1] == 1 and df_cells >= ex_cells)
                        ):
                            print(f"-> Replacing noisy lower-tier version with clean {safe_label}...")
                            df_to_save = df
                        else:
                            # 冲突独立版本另存为独立版本文件，杜绝覆盖导致数据丢失
                            tbl_path = os.path.join(output_path, f"{safe_label}_v2.xlsx")
                            suffix_i = 3
                            while os.path.exists(tbl_path) or tbl_path in written_files:
                                tbl_path = os.path.join(output_path, f"{safe_label}_v{suffix_i}.xlsx")
                                suffix_i += 1
                            df_to_save = df
                            print(f"-> Detected conflicting unaligned version for {safe_label}. Saving as {tbl_path}...")
                    elif overlap_ratio >= 0.5:
                        existing_valid_cells = existing_df.dropna(how='all').notna().sum().sum()
                        new_valid_cells = df.dropna(how='all').notna().sum().sum()
                        
                        # 若已有表经过跨页多页拼合且信息量显著更多，保护多页合并版本
                        if existing_valid_cells > new_valid_cells * 1.4 and len(existing_df) > len(df) * 1.3:
                            print("-> Keeping larger multi-page existing version...")
                            df_to_save = existing_df
                        elif df.attrs.get('extractor') in ('paddleocr_vl', 'ppstructure_vlm'):
                            print("-> High-priority OCR table replaces existing version...")
                            df_to_save = df
                        else:
                            df_to_save = df if new_valid_cells >= existing_valid_cells else existing_df
                    else:
                        if df.attrs.get('extractor') in ('paddleocr_vl', 'ppstructure_vlm') or df.size >= existing_df.size:
                            print("-> High-priority OCR table replaces lower-priority version...")
                            df_to_save = df
                        else:
                            print("-> Keeping existing higher-quality table...")
                            df_to_save = existing_df
                            
                    # 严格保留胜出版本的 .attrs 元数据，仅用落选副本补齐缺失标题/标签
                    loser_df = df if df_to_save is existing_df else existing_df
                    saved_attrs = dict(getattr(loser_df, 'attrs', {}))
                    saved_attrs.update({k: v for k, v in getattr(df_to_save, 'attrs', {}).items() if v is not None})
                    if ck_curr is not None and ck_curr in canon_preferred_label:
                        saved_attrs['label'] = canon_preferred_label[ck_curr]
                    if ck_curr is not None and ck_curr in canon_preferred_title:
                        _cur_saved_t = str(saved_attrs.get('table_title') or '').strip()
                        if not _cur_saved_t or (not TABLE_LABEL_RE.match(_cur_saved_t) and TABLE_LABEL_RE.match(canon_preferred_title[ck_curr])):
                            saved_attrs['table_title'] = canon_preferred_title[ck_curr]
                    if not hasattr(df_to_save, 'attrs') or df_to_save.attrs is None:
                        df_to_save.attrs = {}
                    df_to_save.attrs.update(saved_attrs)
                        
                    _write_table_atomic(df_to_save, tbl_path, title=df_to_save.attrs.get('table_title') or title or file_label, footnotes=df_to_save.attrs.get('footnotes') or df_to_save.attrs.get('table_footnote'))
                    written_files[tbl_path] = df_to_save
                    if ck_curr is not None and not is_distant_table and '_v' not in os.path.basename(tbl_path):
                        written_canon_keys[ck_curr] = tbl_path
                    print(f"Saved: {tbl_path}")
                except Exception as e:
                    print(f"Error merging dataframes for {tbl_path}: {e}")
                    raise
            else:
                _write_table_atomic(df, tbl_path, title=title or file_label, footnotes=df.attrs.get('footnotes') or df.attrs.get('table_footnote'))
                written_files[tbl_path] = df
                if ck_curr is not None:
                    written_canon_keys[ck_curr] = tbl_path
                print(f"Saved: {tbl_path}")
            
            # Collect caption info
            actual_base = os.path.splitext(os.path.basename(tbl_path))[0]
            full_title = title.strip() if title and title.strip() else file_label
            captions.append((actual_base, full_title))
            
        # Write table_captions.txt in the same directory
        captions_path = os.path.join(output_path, "table_captions.txt")
        best_captions = {}
        if os.path.exists(captions_path):
            try:
                with open(captions_path, "r", encoding="utf-8") as f_ex:
                    for line in f_ex:
                        line_s = line.strip()
                        if line_s and not line_s.startswith("#") and "\t" in line_s:
                            k, v = line_s.split("\t", 1)
                            if v.strip():
                                best_captions[k.strip()] = v.strip()
            except Exception:
                pass

        # Also inspect existing .xlsx files on disk to ensure all present tables are listed
        import glob
        for fpath in glob.glob(os.path.join(output_path, "*.xlsx")):
            if not is_valid_xlsx_filename(fpath):
                continue
            fname = os.path.splitext(os.path.basename(fpath))[0]
            if fname not in best_captions:
                best_captions[fname] = fname

        for lbl, cap in captions:
            if lbl not in best_captions or (len(cap) > len(best_captions[lbl]) and cap != lbl):
                best_captions[lbl] = cap
                
        # 仅保留磁盘上实际存在的 .xlsx 文件对应表头
        best_captions = {k: (v if v.strip() else k) for k, v in best_captions.items() if os.path.exists(os.path.join(output_path, f"{k}.xlsx"))}

        if best_captions:
            # Convert back to natural sorted list
            sorted_captions = list(best_captions.items())
            try:
                def natural_sort_key(item):
                    return [int(c) if c.isdigit() else c.lower() for c in re.split(r'(\d+)', str(item[0]))]
                sorted_captions.sort(key=natural_sort_key)
            except Exception:
                pass
                
            # 自动检测表号不连续与跳号异常（例如 表6-4 到 表6-6 之间跳过 表6-5）
            anomalies = []
            chapter_groups = {}
            for lbl, cap in sorted_captions:
                m_chap = re.search(r'(\d+)[\-–—\.](\d+)', lbl)
                m_single = re.search(r'^(?:表|Table\s*)(\d+)$', lbl, re.IGNORECASE)
                if m_chap:
                    chap, sec = int(m_chap.group(1)), int(m_chap.group(2))
                    chapter_groups.setdefault(chap, []).append((sec, lbl))
                elif m_single:
                    chapter_groups.setdefault(0, []).append((int(m_single.group(1)), lbl))

            for chap, items in chapter_groups.items():
                items.sort(key=lambda x: x[0])
                nums = [x[0] for x in items]
                for i in range(len(nums) - 1):
                    if nums[i+1] - nums[i] > 1:
                        missing = [f"第{chap}章 表{chap}-{x}" if chap > 0 else f"表{x}" for x in range(nums[i]+1, nums[i+1])]
                        anomalies.append(f"【表序跳号注意】: 存在不连续表号，缺失: {', '.join(missing)}")

            captions_path = os.path.join(output_path, "table_captions.txt")
            try:
                with open(captions_path, "w", encoding="utf-8") as f:
                    if anomalies:
                        f.write("# ========================================================\n")
                        f.write("# 【表序号与排版完整性诊断提示】：\n")
                        for a in anomalies:
                            f.write(f"# {a}\n")
                        f.write("# ========================================================\n\n")
                    for lbl, cap in sorted_captions:
                        # Tab-separated: Label \t Title
                        f.write(f"{lbl}\t{cap}\n")
                print(f"Saved table captions to: {captions_path}")
            except Exception as e:
                print(f"Warning: Failed to save captions file: {e}")
            
    return True
