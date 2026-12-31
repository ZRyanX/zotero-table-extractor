import os
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from unittest import mock
from unittest.mock import MagicMock, patch

import fitz
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import common
import excel_export
import ocr_client
import pdf_table_extractor as pte
import table_postprocess as tp
import table_validator as tv
from online import graph as online_graph
from online import strategies as online_strategies


class TestMacosParityFixes(unittest.TestCase):
    def test_is_valid_xlsx_filename_skips_appledouble_and_office_locks(self):
        self.assertTrue(common.is_valid_xlsx_filename("Table 1.xlsx"))
        self.assertTrue(common.is_valid_xlsx_filename("/tmp/out/表4-1.xlsx"))
        self.assertFalse(common.is_valid_xlsx_filename("._Table 1.xlsx"))
        self.assertFalse(common.is_valid_xlsx_filename("/tmp/out/._Table 1.xlsx"))
        self.assertFalse(common.is_valid_xlsx_filename("~$Table 1.xlsx"))
        self.assertFalse(common.is_valid_xlsx_filename("notes.txt"))

    def test_gmft_hf_offline_if_cached_accepts_base_and_v1_structure_repos(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            det_snap = os.path.join(tmpdir, "models--microsoft--table-transformer-detection", "snapshots", "rev1")
            rec_snap = os.path.join(tmpdir, "models--microsoft--table-transformer-structure-recognition", "snapshots", "rev1")
            os.makedirs(det_snap, exist_ok=True)
            with open(os.path.join(det_snap, "config.json"), "w", encoding="utf-8") as f:
                f.write("{}")

            class DummyHC:
                HF_HUB_CACHE = tmpdir
                HF_HUB_OFFLINE = False

            orig_offline = os.environ.pop("HF_HUB_OFFLINE", None)
            try:
                fake_pkg = type(sys)("huggingface_hub")
                fake_pkg.constants = DummyHC
                with mock.patch.dict(sys.modules, {"huggingface_hub": fake_pkg, "huggingface_hub.constants": DummyHC}):
                    # Missing recognition repo -> must NOT activate
                    with pte._gmft_hf_offline_if_cached():
                        self.assertFalse(DummyHC.HF_HUB_OFFLINE)

                    # gmft 0.4.4 base recognition repo present -> MUST activate
                    os.makedirs(rec_snap, exist_ok=True)
                    with open(os.path.join(rec_snap, "config.json"), "w", encoding="utf-8") as f:
                        f.write("{}")
                    with pte._gmft_hf_offline_if_cached():
                        self.assertTrue(DummyHC.HF_HUB_OFFLINE)
                        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
            finally:
                if orig_offline is not None:
                    os.environ["HF_HUB_OFFLINE"] = orig_offline
                else:
                    os.environ.pop("HF_HUB_OFFLINE", None)

    def test_merge_cross_page_split_cells_handles_single_column_pandas_string_dtype(self):
        # Reproduces pandas 3.0 StringDtype failure in PGGWHY42 (shape=(N, 1))
        prev_df = pd.DataFrame({"Sample": ["A-1", "Unclosed parenthesis (mineral"]})
        next_df = pd.DataFrame({"Sample": ["assemblage detail)", "B-2"]})
        p_new, n_new = tp.merge_cross_page_split_cells(prev_df, next_df)
        self.assertIn("assemblage detail)", str(p_new.iat[-1, 0]))
        self.assertEqual(len(n_new), 1)
        self.assertEqual(str(n_new.iat[0, 0]), "B-2")

    def test_excel_export_sanitizes_control_chars_and_preserves_valid_zip_on_autofit_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame({
                "Header\x0bCol": ["abc\x00def", "ok_text", "bad\x1fctrl\ufffe"],
                "Val": [1.23, 4.56, 7.89],
            })
            df.attrs["table_title"] = "Table 1\ufffe title"
            out_dir = os.path.join(tmpdir, "out")
            ok = excel_export.save_tables_to_excel([df], out_dir, single_file=False)
            self.assertTrue(ok)
            out_files = [f for f in os.listdir(out_dir) if common.is_valid_xlsx_filename(f)]
            self.assertEqual(len(out_files), 1)
            xlsx_path = os.path.join(out_dir, out_files[0])
            self.assertTrue(excel_export._is_valid_xlsx_archive(xlsx_path))
            read_back = pd.read_excel(xlsx_path)
            self.assertIn("HeaderCol", list(read_back.columns))
            self.assertEqual(str(read_back.iat[0, 0]), "abcdef")
            self.assertEqual(str(read_back.iat[2, 0]), "badctrl")

            # Simulate openpyxl failure inside autofit_excel_columns -> existing valid zip must NOT corrupt to 279B
            with mock.patch("openpyxl.Workbook.save", side_effect=RuntimeError("simulated openpyxl failure")):
                excel_export.autofit_excel_columns(xlsx_path, title="Test")
            self.assertTrue(excel_export._is_valid_xlsx_archive(xlsx_path))
            with zipfile.ZipFile(xlsx_path, "r") as zf:
                self.assertIn("[Content_Types].xml", zf.namelist())

    def test_save_tables_to_excel_survives_merge_continuation_exception(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            df = pd.DataFrame({"Element": ["Sb", "As"], "Content": ["12.3", "4.5"]})
            df.attrs["label"] = "Table 1"
            out_dir = os.path.join(tmpdir, "fallback_out")
            with mock.patch.object(excel_export, "merge_continuation_tables", side_effect=ValueError("simulated merge error")):
                ok = excel_export.save_tables_to_excel([df], out_dir, single_file=False)
            self.assertTrue(ok)
            self.assertTrue(os.path.exists(os.path.join(out_dir, "Table 1.xlsx")))

    def test_pseudo_table_and_elsevier_masthead_filters(self):
        # 1. Spaced Elsevier A R T I C L E  I N F O masthead -> rejected as metadata
        df_els = pd.DataFrame({
            "A R T I C L E  I N F O": ["Keywords: Sb deposit", "Accepted 1 May 2020"],
            "A B S T R A C T": ["The Xikuangshan deposit is...", "Summary text here"],
        })
        self.assertTrue(common.is_metadata_table(df_els))

        # 2. 2-col running PDF prose -> rejected as low quality
        df_prose = pd.DataFrame({
            "phenocrysts just north of the": [
                "biotite granodiorite is the",
                "previous workers is the most",
                "formation process was tied to",
                "alteration of the host rock in",
            ],
            "mafic schlieren or containing": [
                "are present locally within the",
                "which occurred as a zone",
                "sericitization one and then",
                "evidence of chilled margins of",
            ],
        })
        self.assertTrue(common.is_table_low_quality(df_prose))

        # 3. Genuine 2-col structured summary table -> preserved
        df_real_summary = pd.DataFrame({
            "Property": ["Ore type", "Mineral composition", "Orebody shapes", "Host rock"],
            "Characteristic": [
                "Pure stibnite ore with quartz and barite",
                "Stibnite, pyrite, minor cinnabar and scheelite",
                "Moderately dipping bedded and podiform bodies",
                "Devonian carbonate limestone and shale",
            ],
        })
        self.assertFalse(common.is_table_low_quality(df_real_summary))

        # 4. High-sparsity ColN pseudo-matrix -> rejected
        cols = ["Col1", "Col2", "Col3", "Col4", "The", "Zaozigou", "Col7", "Col8"]
        rows = [["", "", "", "", "Figure", "", "Under", ""] if i % 2 == 0 else ["", "A", "", "", "", "", "", ""] for i in range(10)]
        df_sparse = pd.DataFrame(rows, columns=cols)
        self.assertTrue(common.is_table_low_quality(df_sparse))

        # 5. Narrow TOC pseudo-table -> rejected; Wide 11-col REE table -> preserved
        df_toc = pd.DataFrame({
            "Col1": ["1.1 研究背景 .............. 1", "1.2 地质概况 .............. 5", "1.3.1 研究内容 ............ 21", "2.1 样品采集 .............. 25"]
        })
        self.assertTrue(common.is_table_low_quality(df_toc))

        df_ree = pd.DataFrame({
            el: [0.12, 1.45, 2.34, 0.56]
            for el in ["La", "Ce", "Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Y", "Lu"]
        })
        self.assertFalse(common.is_table_low_quality(df_ree))

    def test_scan_pdf_table_declarations_skips_multipage_toc_past_page_5(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = os.path.join(tmpdir, "thesis_toc.pdf")
            doc = fitz.open()
            for idx in range(50):
                page = doc.new_page()
                if idx == 7:
                    page.insert_text((50, 60), "List of Tables\nTable 1 Geochemistry data\nTable 2 Isotope data")
                elif idx == 20:
                    page.insert_text((50, 60), "Table 3 Real measured trace element concentrations")
            doc.save(pdf_path)
            doc.close()
            decls = tv.scan_pdf_table_declarations(pdf_path)
            self.assertNotIn(7, decls)
            self.assertIn(20, decls)

    def test_elsevier_supplementary_prioritizes_excel_before_pdf_and_race_drains_on_cancel(self):
        seen_eids = []

        def fake_get(url, headers=None, params=None, timeout=20, proxies=None, cancel_event=None):
            class Resp:
                def __init__(self, status_code=200, json_data=None, content=b""):
                    self.status_code = status_code
                    self._json = json_data
                    self.content = content
                def json(self):
                    return self._json

            if "attachment" in str(url) or "/object/doi/" in url:
                return Resp(200, json_data={
                    "attachment-metadata-response": {
                        "attachment": [
                            {"filename": "mmc1.pdf", "mimetype": "application/pdf", "eid": "EID_PDF", "ref": "mmc1"},
                            {"filename": "mmc2.xlsx", "mimetype": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "eid": "EID_XLSX", "ref": "mmc2"},
                        ]
                    }
                })
            eid = url.rsplit("/", 1)[-1]
            seen_eids.append(eid)
            return Resp(404)

        with mock.patch.object(online_strategies, "_elsevier_api_get", side_effect=fake_get):
            online_strategies.extract_elsevier_supplementary_tables("10.1016/j.oregeorev.2020.100001", "fake_key")
        self.assertEqual(seen_eids, ["EID_XLSX", "EID_PDF"])

        # Test _race_candidates drains authoritative channel shortly after cancel_event is set
        cancel_ev = threading.Event()

        def slow_auth():
            time.sleep(0.15)
            return [pd.DataFrame({"Sb": [10.1, 20.2], "Au": [0.5, 1.2]})]

        def trigger_cancel():
            time.sleep(0.05)
            cancel_ev.set()

        t_cancel = threading.Thread(target=trigger_cancel, daemon=True)
        t_cancel.start()
        dfs, winner = online_graph._race_candidates(
            [("ElsevierXML", slow_auth)],
            cancel_event=cancel_ev,
            authoritative_names={"ElsevierXML"},
        )
        t_cancel.join(timeout=1.0)
        self.assertEqual(winner, "ElsevierXML")
        self.assertEqual(len(dfs), 1)

    def test_metadata_summary_protection_header_promotion_and_v2_dedup(self):
        # 1. Genuine physicochemical summary table with citations in a row must NOT be flagged as metadata
        df_phys = pd.DataFrame({
            "Physicochemical parameter": ["Mineral assemblages", "Temperature (°C)", "Log fO2(g)", "pH"],
            "Early-ore stage": ["stibnite", "161 to 294", "-37 to -45", "<5 (Reyes, 1991; Hedenquist et al., 1996)"],
            "Late-ore stage": ["stibnite + arsenian pyrite", "113 to 255", "-46 to -55", "5-7 (Reyes, 1991; Hedenquist et al., 2000)"],
        })
        self.assertFalse(common.is_metadata_table(df_phys))

        # 2. Ultra-sparse 2-col map OCR, 1-col (2,1) copyright snippet, download banner, and 4-col bibliography
        df_map_2c = pd.DataFrame([["", ""] if i % 4 else ["t", ""] for i in range(16)], columns=["Fig.3 40 km", "Col2"])
        self.assertTrue(common.is_table_low_quality(df_map_2c))

        df_copy_1c = pd.DataFrame({"Notice": ["© 2010 The Authors", ""]})
        self.assertTrue(common.is_table_low_quality(df_copy_1c))

        df_bib_4c = pd.DataFrame([
            ["Volchanskaya et al., 1983, p. 95-110", "Doklady Akad. Sci. SSSR, v. 162, no. 4", "Vladimirov et al., 1941, p. 12", "Russ. Geol. Geophys., 1995, p. 22"],
            ["Smith et al., 2001, vol. 5, pp. 10-20", "Acad. Sci., 2004, p. 45", "Jones et al., 2012, no. 2", "Geophys. J., 2018, pp. 1-9"],
        ], columns=["Col1", "Col2", "Col3", "Col4"])
        self.assertTrue(common.is_metadata_table(df_bib_4c))

        # 3. Promote Col1..Col5 placeholder headers for multi-word all-text summary tables (both standard & VLM paths)
        for ext in ("pdfplumber", "mineru_cli"):
            df_unnamed = pd.DataFrame([
                ["Deposit Name", "Commodity", "Deposit Type", "Principal Host Rocks", "Age of Host Rocks"],
                ["Xikuangshan", "Sb", "Carbonate-hosted", "Limestone", "Devonian"],
                ["Banxi", "Sb", "Vein", "Slate", "Neoproterozoic"],
            ], columns=["Col1", "Col2", "Col3", "Col4", "Col5"])
            df_unnamed.attrs["extractor"] = ext
            cleaned = tp.postprocess_dataframe(df_unnamed)
            self.assertEqual(list(cleaned.columns), ["Deposit Name", "Commodity", "Deposit Type", "Principal Host Rocks", "Age of Host Rocks"])
            self.assertEqual(len(cleaned), 2)

        # 4. save_tables_to_excel drops low-quality tables and suppresses noisy lower-tier _v2 duplicates
        with tempfile.TemporaryDirectory() as tmpdir:
            df_bad_2c = pd.DataFrame([["", ""] if i % 4 else ["u", ""] for i in range(16)], columns=["Fig.3", "Col2"])
            ok_bad = excel_export.save_tables_to_excel([df_bad_2c], tmpdir, single_file=False)
            self.assertFalse(ok_bad)

            df_clean = pd.DataFrame({"Sample": ["S1", "S2", "S3"], "Sb_ppm": [12.1, 15.4, 9.8], "Au_ppb": [3.2, 4.1, 2.9]})
            df_clean.attrs["label"] = "Table 2"
            df_clean.attrs["extractor"] = "mineru_cli"

            df_noisy = pd.DataFrame({
                "Table > Rock and ore > Basalt > extra long corrupted header path": ["X1", "X2", "X3"],
                "Col2": ["a", "b", "c"],
                "Col3": ["d", "e", "f"],
            })
            df_noisy.attrs["label"] = "Table 2"
            df_noisy.attrs["extractor"] = "find_tables"

            ok_dup = excel_export.save_tables_to_excel([df_clean, df_noisy], tmpdir, single_file=False)
            self.assertTrue(ok_dup)
            out_files = sorted(f for f in os.listdir(tmpdir) if common.is_valid_xlsx_filename(f))
            self.assertEqual(out_files, ["Table 2.xlsx"])

    def test_round4_mineru_cli_timeout_and_budget_deduction(self):
        """MinerU CLI timeout must not trigger duplicate REST retry; non-timeout CLI failure deducts elapsed time; Step 2 keeps fallback reserve."""
        with tempfile.TemporaryDirectory() as td:
            pdf_path = os.path.join(td, "broken_trailer.pdf")
            doc = fitz.open()
            doc.new_page().insert_text((50, 50), "Table 1. Data\nSample Sb\nS1 1.2")
            doc.save(pdf_path)
            doc.close()

            fake_cli = MagicMock()
            fake_cli.is_available.return_value = True
            fake_cli.extract.return_value = {"success": False, "error": "timeout (20s)", "dfs": [], "markdown": ""}
            fake_rest = MagicMock()

            with patch.object(ocr_client, "is_mineru_cli_available", return_value=True), \
                 patch.object(ocr_client, "MinerUCLIClient", return_value=fake_cli), \
                 patch.object(ocr_client, "MinerUClient", return_value=fake_rest):
                res_struct = ocr_client.call_mineru_structured_api(
                    pdf_path, config={"MINERU_API_KEY": "tok", "MINERU_USE_CLI": "auto"}, timeout=20
                )
                res_md = ocr_client.call_mineru_api(
                    pdf_path, config={"MINERU_API_KEY": "tok", "MINERU_USE_CLI": "auto"}, timeout=20
                )
            self.assertEqual(res_struct, [])
            self.assertEqual(res_md, "")
            fake_rest.submit_task.assert_not_called()
            fake_rest.poll_task.assert_not_called()

            # Non-timeout CLI crash consuming 6s of 20s must pass reduced timeout <= 14s to poll_task
            def slow_fail(*a, **k):
                time.sleep(1.1)
                return {"success": False, "error": "cli crash", "dfs": [], "markdown": ""}

            fake_cli.extract.side_effect = slow_fail
            fake_rest.submit_task.return_value = "tid-1"
            fake_rest.poll_task.return_value = {"success": True, "data": {}}
            fake_rest.parse_mineru_structured_result.return_value = []
            with patch.object(ocr_client, "is_mineru_cli_available", return_value=True), \
                 patch.object(ocr_client, "MinerUCLIClient", return_value=fake_cli), \
                 patch.object(ocr_client, "MinerUClient", return_value=fake_rest):
                ocr_client.call_mineru_structured_api(
                    pdf_path, config={"MINERU_API_KEY": "tok", "MINERU_USE_CLI": "auto"}, timeout=15
                )
            called_timeout = fake_rest.poll_task.call_args.kwargs.get("timeout")
            self.assertLessEqual(called_timeout, 14)

            # Budget reserve: when inspector_tables is empty and MinerU returns empty after 1s, Step 2 find_tables still runs
            df_ft = pd.DataFrame([["S1", "1.2"], ["S2", "2.3"]], columns=["Sample", "Sb"])
            df_ft.attrs.update({"page_idx": 0, "extractor": "find_tables"})
            seen_mineru_t = {}

            def cap_mineru(*a, **k):
                seen_mineru_t["t"] = k.get("timeout")
                return []

            with patch.object(pte, "classify_and_extract_via_inspector", return_value={
                    "pdf_type": "text_based", "confidence": 1.0, "pages_with_tables": [], "tables": [], "structure_tables": [], "_structure_tree_ran": True
                 }), \
                 patch.object(ocr_client, "is_mineru_available", return_value=True), \
                 patch.object(ocr_client, "call_mineru_structured_api", side_effect=cap_mineru), \
                 patch.object(pte, "extract_via_find_tables", return_value=[{"df": df_ft, "page_idx": 0, "table_idx": 0, "bbox": [40, 40, 300, 140]}]) as m_ft, \
                 patch.object(pte, "extract_via_pdfplumber", return_value=[]), \
                 patch.object(pte, "extract_via_camelot", return_value=[]), \
                 patch.object(pte, "extract_via_img2table", return_value=[]), \
                 patch.object(pte, "extract_via_gmft", return_value=[]), \
                 patch.object(pte, "extract_via_pymupdf4llm", return_value=[]), \
                 patch.object(pte, "extract_via_rapid_table", return_value=[]), \
                 patch.object(pte, "extract_via_text_alignment", return_value=[]):
                res, _ = pte._do_extract_tables_from_pdf(pdf_path, use_ocr_fallback=False, time_budget_s=100.0)
            self.assertLessEqual(seen_mineru_t["t"], 75)
            m_ft.assert_called_once()
            self.assertEqual(len(res), 1)

    def test_round4_agent_bridge_requires_stdout_tty(self):
        """Batch workers with piped stdout must not trigger Agent Bridge even when stdin is inherited TTY."""
        import io as _io
        fake_stdin = MagicMock()
        fake_stdin.isatty.return_value = True
        fake_stdout = _io.StringIO()  # isatty() == False
        bad_df = pd.DataFrame([["Col1", "Col2"], ["a", "b"]], columns=["Unnamed: 0", "Unnamed: 1"])
        with tempfile.TemporaryDirectory() as td:
            with patch.dict(os.environ, {"AGENT_BRIDGE_DIR": td}, clear=False), \
                 patch.object(sys, "stdin", fake_stdin), \
                 patch.object(sys, "stdout", fake_stdout):
                os.environ.pop("AGENT_INTERACTIVE", None)
                os.environ.pop("AGENT_BRIDGE_WAIT", None)
                os.environ.pop("AGENT_BRIDGE_ENABLED", None)
                out = pte.verify_and_rescue_table_with_agent(bad_df, "dummy.pdf", 0, "Table 1")
            self.assertEqual(os.listdir(td), [])
            self.assertIs(out, bad_df)

    def test_round4_elsevier_cancel_preserves_xocs_and_docx_labels(self):
        """ElsevierXML preserves XOCS body tables if attachment fetch blocks on cancel, and .docx tables get distinct filenames."""
        import online.strategies as strat
        import online.graph as ograph

        cancel_ev = threading.Event()
        partial_out = []
        xocs_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<full-text-retrieval-response xmlns:ce="http://www.elsevier.com/xml/common/dtd">'
            '<originalText><ce:table id="tbl1"><ce:label>Table 1</ce:label><ce:caption><ce:simple-para>Ore grade</ce:simple-para></ce:caption>'
            '<tgroup cols="2"><thead><row><entry>Sample</entry><entry>Sb</entry></row></thead>'
            '<tbody><row><entry>A1</entry><entry>12.5</entry></row><row><entry>A2</entry><entry>18.4</entry></row></tbody></tgroup>'
            '</ce:table></originalText></full-text-retrieval-response>'
        )
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.headers = {}
        fake_resp.text = xocs_xml

        def blocking_supp(*a, **k):
            cancel_ev.set()
            time.sleep(2.2)
            return []

        with patch.object(strat, "load_config", return_value={"ELSEVIER_API_KEY": "k"}), \
             patch.object(strat, "build_elsevier_headers", return_value={"X-ELS-APIKey": "k"}), \
             patch.object(strat, "_elsevier_api_get", return_value=fake_resp), \
             patch.object(strat, "extract_elsevier_supplementary_tables", side_effect=blocking_supp):
            dfs, winner = ograph._race_candidates(
                [("ElsevierXML", lambda: strat.extract_tables_via_elsevier_api("10.1016/j.test.1", cancel_event=cancel_ev, partial_tables_out=partial_out))],
                cancel_event=cancel_ev,
                authoritative_names={"ElsevierXML"},
                partial_sinks={"ElsevierXML": partial_out},
            )
        self.assertEqual(winner, "ElsevierXML")
        self.assertEqual(len(dfs), 1)

        # .docx supplementary table naming via _parse_supplementary_bytes & save_tables_to_excel
        import io as _io, zipfile
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Sample</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Sb</w:t></w:r></w:p></w:tc></w:tr>'
            '<w:tr><w:tc><w:p><w:r><w:t>X1</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>10.1</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Sample</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Au</w:t></w:r></w:p></w:tc></w:tr>'
            '<w:tr><w:tc><w:p><w:r><w:t>Y1</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>3.2</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '</w:body></w:document>'
        )
        zbuf = _io.BytesIO()
        with zipfile.ZipFile(zbuf, "w") as zf:
            zf.writestr("word/document.xml", doc_xml)
        supp_dfs = strat._parse_supplementary_bytes(zbuf.getvalue(), "mmc1.docx")
        self.assertEqual(len(supp_dfs), 2)
        with tempfile.TemporaryDirectory() as td:
            ok = excel_export.save_tables_to_excel(supp_dfs, td, single_file=False)
            self.assertTrue(ok)
            fns = sorted(f for f in os.listdir(td) if common.is_valid_xlsx_filename(f))
            self.assertEqual(fns, ["Supplementary Table mmc1-T1.xlsx", "Supplementary Table mmc1-T2.xlsx"])

    def test_round4_validator_c0_fullwidth_prose_and_ocr_replace_and_captions(self):
        """Test C0/fullwidth/space-decimal validator, English prose decl guard, no naive empty-decl fallback, C0 OCR replace, and 2-pass captions."""
        import table_validator as tv
        import extract_zotero_table as ezt

        self.assertEqual(tv._extract_numeric_tokens("１０． ４ 和 0. 8908"), ["10.4", "0.8908"])

        with tempfile.TemporaryDirectory() as td:
            c0_pdf = os.path.join(td, "c0.pdf")
            doc = fitz.open()
            doc.new_page().insert_text((50, 50), "Sample \x01\x02\x03\x04 12.5")
            doc.save(c0_pdf)
            doc.close()
            df_min = pd.DataFrame([["S1", "99.9"]], columns=["Sample", "Sb"])
            ok, info = tv.verify_table_numeric_integrity(df_min, c0_pdf, 0)
            self.assertTrue(ok)
            self.assertTrue(info.get("font_corrupted"))

            # English prose declaration rejected & scan_pdf_table_expected_labels returns empty instead of naive fallback
            prose_pdf = os.path.join(td, "prose_only.pdf")
            doc = fitz.open()
            doc.new_page().insert_text(
                (50, 50),
                "rocks of southern New Brunswick are reported in\n"
                "Table 13. These samples were collected from outcrops\n"
                + "narrative " * 30,
            )
            doc.save(prose_pdf)
            doc.close()
            self.assertEqual(tv.scan_pdf_table_declarations(prose_pdf), {})
            lbls, cnt = ezt.scan_pdf_table_expected_labels(prose_pdf)
            self.assertEqual((lbls, cnt), (set(), 0))

            # C0/PUA native table replaced by clean OCR
            df_garbled = pd.DataFrame([["\x01\x02\x03", "\ufffd\ufffd"], ["\x04\x05\x06", "\ufffd\ufffd"]], columns=["A", "B"])
            df_clean_ocr = pd.DataFrame([["S1", "12.5"], ["S2", "18.1"]], columns=["Sample", "Sb"])
            self.assertTrue(pte._should_replace_with_ocr({"df": df_garbled}, {"df": df_clean_ocr}))

            # Caption validation & 2-pass reconciliation
            is_val_cn, raw_l, _ = pte.is_valid_caption_line("表1 中国部分锑矿床地球化学特征")
            self.assertTrue(is_val_cn)
            self.assertEqual(raw_l, "表1")
            is_val_prose, _, _ = pte.is_valid_caption_line("表1中列出了部分数据，如下所示。")
            self.assertFalse(is_val_prose)

            cap_pdf = os.path.join(td, "two_pass.pdf")
            doc = fitz.open()
            doc.new_page().insert_text((50, 50), "Appendix data without title")
            doc.new_page().insert_text((50, 50), "Table 1. Real geochemistry table")
            doc.save(cap_pdf)
            doc.close()
            r0 = {"df": pd.DataFrame([["A", "1.1"], ["B", "2.2"]], columns=["Sample", "Sb"]), "page_idx": 0, "table_idx": 0}
            r1 = {"df": pd.DataFrame([["C", "3.3"], ["D", "4.4"]], columns=["Sample", "Sb"]), "page_idx": 1, "table_idx": 0}
            rec = pte.reconcile_table_captions([r0, r1], cap_pdf)
            self.assertEqual(rec[1]["df"].attrs.get("label"), "Table 1")
            self.assertNotEqual(rec[0]["df"].attrs.get("label"), "Table 1")

    def test_round4_postprocess_quality_gates_and_export(self):
        """Test Col_1 subscript guard, MultiIndex empty spacer drop, WE76N3Q5 blank-row skip, cross-engine merge guard, and prose gates."""
        # 1. Col_1 literal vs SiO_2 subscript
        self.assertEqual(tp.parse_academic_runs("Col_1"), [("Col_1", None)])
        self.assertEqual(tp.parse_academic_runs("SiO_2"), [("SiO", None), ("2", "subscript")])

        # 2. WE76N3Q5 leading all-nan rows skipped before promoting real header
        df_we = pd.DataFrame([
            [np.nan, np.nan, np.nan],
            ["Stage", "Number", "As"],
            ["Sbn2", "GTS-22-1", "0.298"],
        ], columns=["Col_1", "Col_2", "Col_3"])
        proc_we = tp.postprocess_dataframe(df_we)
        self.assertEqual(list(proc_we.columns), ["Stage", "Number", "As"])

        # 3. M4GZCHE9 MultiIndex tuple spacer columns dropped & valid headers flattened
        df_m4 = pd.DataFrame([
            ["脉1", "S1", "I", "50", "55", "", "210", "220", ""],
            ["脉2", "S2", "II", "60", "65", "", "230", "240", ""],
            ["脉3", "S3", "I", "70", "75", "", "250", "260", ""],
        ], columns=[
            "('石英脉类型', '石英脉类型')",
            "('样品编号', '样品编号')",
            "('包裹体类型', '包裹体类型')",
            "('Tm(℃)', '范围')",
            "('Tm(℃)', '平均值')",
            "('Unnamed: 5_level_0', 'Unnamed: 5_level_1')",
            "('Th(℃)', '范围')",
            "('Th(℃)', '平均值')",
            "",
        ])
        proc_m4 = tp.postprocess_dataframe(df_m4)
        self.assertEqual(proc_m4.shape[1], 7)
        self.assertIn("Tm(℃) > 范围", proc_m4.columns)
        self.assertFalse(common.is_table_low_quality(proc_m4))

        # 4. D5KIBZYQ fullwidth space-split decimal & range squeeze split in VLM pipeline
        df_d5 = pd.DataFrame([
            ["１３ＸＺＹ－０８", "２８ －１０． ４～－０． ２ ３～９． ６ ０． ４～１４． ４"],
            ["１３ＸＺＹ－１１", "３０ －８． ９～－０． １ ３． ３～９． ５ ０． ８～１２． ２"],
            ["１３ＸＺＹ－１６", "８ －９． ４～－０． １ 无 ０． ２～１３． ３"],
            ["１３ＸＺＹ－２０", "１４ －２． １～－１． ７ ２． ３～５． １ １． １～４． ２"],
        ], columns=["样品号", "数目 冰点/℃ 熔化温度/℃ 盐度/%"])
        df_d5.attrs["extractor"] = "mineru_api"
        proc_d5 = tp.postprocess_dataframe(df_d5)
        self.assertEqual(proc_d5.shape[1], 5)

        # 5. Cross-engine bbox=None text_alignment merge blocked
        df_p16 = pd.DataFrame([["说明文字", "A", "B", "C", "D", "E"]], columns=["H1", "H2", "H3", "H4", "H5", "H6"])
        df_p16.attrs.update({"page_idx": 15, "extractor": "text_alignment", "bbox": None})
        df_p17 = pd.DataFrame([["M1", "M2", "1.1", "2.2", "3.3", "4.4"]], columns=["X1", "X2", "X3", "X4", "X5", "X6"])
        df_p17.attrs.update({"page_idx": 16, "extractor": "mineru_api", "label": "表2", "bbox": [50, 50, 400, 300]})
        merged = tp.merge_continuation_tables([df_p16, df_p17])
        self.assertEqual(len(merged), 2)

        # 6. Quality gates: 5TQGQI5D/表2 & PGGWHY42 scale bar blocked, while 2YU3TVTT/表1 & 4B3NHFW7/表6-1 preserved
        df_prose_col = pd.DataFrame([
            ["2022）。这些矿床通常是大型或中型规模。藏南锑矿带...", np.nan, np.nan, np.nan, np.nan, np.nan],
            ["矿带、藏北锑矿带锑矿床都为碎屑岩热液型矿床。", np.nan, np.nan, np.nan, np.nan, np.nan],
            ["美多锑矿床、扎西康锑矿床等是典型的矿床类型。", np.nan, np.nan, np.nan, np.nan, np.nan],
        ] + [[f"Site {i}", np.nan, np.nan, np.nan, np.nan, np.nan] for i in range(6)], columns=["并与一些深部源含矿热液流体叠加", "Col_2", "Col_3", "Col_4", "Col_5", "Col_6"])
        df_prose_col.attrs["label"] = "表2"
        self.assertTrue(common.is_table_low_quality(df_prose_col) or common.is_metadata_table(df_prose_col))

        df_author_meta = pd.DataFrame([
            ["Geology", "in China,", np.nan, np.nan, np.nan, np.nan],
            ["中国地质科学院矿产资源研究所", np.nan, np.nan, np.nan, np.nan, np.nan],
            ["西藏锑矿分布研究", np.nan, np.nan, np.nan, np.nan, np.nan],
        ], columns=["Li", "Yang,", "Song", "Col_4", "Tang", "Chen"])
        df_author_meta.attrs["label"] = "表1"
        self.assertTrue(common.is_metadata_table(df_author_meta))

        df_scale = pd.DataFrame([["py"], ["0 7 cm"]], columns=["0 10 cm"])
        df_scale.attrs["label"] = "Table S4"
        self.assertTrue(common.is_table_low_quality(df_scale))

        df_2yu = pd.DataFrame([
            ["PD6-B5", "锰铁碳酸盐", "225", "-7.2"],
            ["PD6-B5", "锰铁碳酸盐", "265", "-8.7"],
            ["PD6-B6", "石英", "273", "-6.2"],
        ], columns=["扎西康个成矿期次阶段包裹体测温实验数据表 > 样品号"] * 4)
        self.assertFalse(common.is_metadata_table(df_2yu))

        df_4b = pd.DataFrame([
            ["北矿段", "变石英砂岩", "矿区西南部", "层间破碎带控矿", "呈灰白-黄褐色、局部紫色,粗粒结构,块状构造", "硅化、辉锑矿化"],
            ["南矿段", "灰黑色页岩", "矿区北部", "近东西向断裂控矿", "表面光滑,丝绢光泽,隐晶质结构,页片状构造", "黄铁矿化、碳酸盐化"],
            ["东矿段", "含碳硅质岩", "矿区东部", "节理和裂隙发育", "薄层状碳质硅质岩夹灰岩,微晶结构,块状构造", "绢云母化"],
        ], columns=["矿段", "岩性", "分布", "构造情况", "岩性描述", "蚀变"])
        self.assertFalse(common.is_metadata_table(df_4b))

        # 7. Pre-footnote prose leakage blocked in save_tables_to_excel (6GUIRF87/Table 1 pattern)
        df_fn_leak = pd.DataFrame([
            ["Data line", "1.0"],
            ["All samples were collected from the Xikuangshan antimony deposit in Hunan province.", np.nan],
            ["The mineralization occurred during the Late Cretaceous hydrothermal event.", np.nan],
            ["Additional geochemical analyses were conducted at the state key laboratory.", np.nan],
        ], columns=["Sample", "Value"])
        df_fn_leak.attrs["label"] = "Table 1"
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(excel_export.save_tables_to_excel([df_fn_leak], td, single_file=False))

    def test_round2_font_garble_and_frontmatter_s9tcpqng(self):
        import table_validator as tv
        import pdf_table_extractor as pte
        import excel_export

        # 1. ASCII-shifted Type1 font garble rejected pre- and post-clean across pipeline
        df_garble = pd.DataFrame([
            ["123456789:;<=>", "ABCDEF", "#$%&'()*+),-", "[]^`"],
            ["JKLMNOPQM", "QRSTUVW", "@ABCDEFG", "12345"],
            ["!\"#$%&'()", "*+,-./01", "23456789:;", "<=>?@"],
            ["HIJKLMNOP", "QRSTUVWXY", "Z[\\]^_`abc", "defgh"],
        ], columns=["ColA", "ColB", "ColC", "ColD"])
        self.assertTrue(common.is_font_garbled_dataframe(df_garble))
        self.assertTrue(common.is_table_low_quality(df_garble))
        self.assertTrue(pte._is_table_low_quality_after_clean({"df": df_garble.copy()}))
        ok_raw, _ = tv.validate_native_table_dataframe(df_garble, 4)
        self.assertFalse(ok_raw)
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(excel_export.save_tables_to_excel([df_garble], td, single_file=False))

        # 2. False-positive protection on legitimate scientific strings
        df_clean_sci = pd.DataFrame([
            ["19XKSS-47@Stb1", "149~310", "100|200", "-63.6 to -62.6"],
            ["19XKSS-48@Stb2", "2.3 to 3.0", "(25%–30%),", "n.d."],
            ["Sample***", " quartz", "Sb2S3", "185±5"],
        ], columns=["Sample", "Th(℃)", "Ratio", "δ34S(‰)"])
        self.assertFalse(common.is_font_garbled_dataframe(df_clean_sci))
        self.assertFalse(common.is_table_low_quality(df_clean_sci))

        # 3. Wide front-matter abstract/keyword grid rejected even after header promotion
        cols_fm = [f"Col_{i}" for i in range(12)]
        df_fm = pd.DataFrame([
            ["Geol.", "Prospecting", "2013", "49(2)", "Abstract：Antimony", "is", "an", "important", "mineral", "in", "China", "."],
            ["Wang", "Y.", "et", "al.", "Key", "words：", "Antimony", "deposit;", "metallogenic", "belt;", "China;", "resource"],
            ["Author", "Inst.", "CAGS", "Beijing", "This", "paper", "summarizes", "major", "belts", "and", "potential", "."],
            ["Email", "foo@bar.cn", "Fund", "NSFC", "Results", "show", "three", "provinces", "hold", "large", "reserves", "."],
        ], columns=cols_fm)
        df_fm.attrs["label"] = "表2"
        self.assertTrue(common.is_metadata_table(df_fm))
        self.assertTrue(pte._is_table_low_quality_after_clean({"df": df_fm.copy()}))
        df_fm_promoted = pd.DataFrame([
            ["deposits", "occur", "mainly", "in", "South", "China", "with", "high", "grade", "ore", "bodies", "."],
            ["metallogenic", "belts", "show", "strong", "structural", "control", "and", "potential", "for", "new", "finds", "."],
        ], columns=[
            "Abstract：Antimony", "is", "an", "important", "Key > China;", "Words：", "Antimony", "Belts",
            "Resource", "CAGS", "Beijing", "Potential",
        ])
        self.assertTrue(common.is_metadata_table(df_fm_promoted))
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(excel_export.save_tables_to_excel([df_fm_promoted], td, single_file=False))

        # 4. Garbled native vs clean OCR replacement works even across ASCII shift & bilingual Table 1 vs 表1
        nat_garbled = {
            "df": df_garble.copy(),
            "page_idx": 4,
            "extractor": "camelot_lattice",
            "label": "Table 1",
        }
        nat_garbled["df"].attrs.update({"label": "Table 1", "page_idx": 4})
        ocr_clean = {
            "df": df_clean_sci.copy(),
            "page_idx": 4,
            "extractor": "mineru_api",
            "label": "表1",
        }
        ocr_clean["df"].attrs.update({"label": "表1", "table_title": "表1 锑矿床特征", "page_idx": 4})
        self.assertTrue(pte._should_replace_with_ocr(nat_garbled, ocr_clean))
        merged_rec = pte.reconcile_native_and_ocr_tables([nat_garbled], [ocr_clean], [4])
        self.assertEqual(len(merged_rec), 1)
        self.assertEqual(merged_rec[0]["df"].attrs.get("extractor", ocr_clean["extractor"]), "mineru_api")

    def test_round2_midword_prose_and_dedup_2pyfpzpl(self):
        import pdf_table_extractor as pte

        # 1. Mid-word split prose + Figure caption rejected
        df_prose_split = pd.DataFrame([
            ["Geolog", "ical investi", "gations of", "the Awreith"],
            ["minerali", "zation in", "dicate", "hydrothermal"],
            ["Figure 1.", "Geologi", "cal map", "of study area"],
            ["distrib", "ution along", "the fault", "zone."],
        ], columns=["C1", "C2", "C3", "C4"])
        self.assertTrue(common.is_midword_split_prose_table(df_prose_split))
        self.assertTrue(common.is_table_low_quality(df_prose_split))

        # 2. Valid short-unit & range rows are NOT treated as mid-word prose splits
        df_valid_units = pd.DataFrame([
            ["1400 m | poor", "Sb2S3", "6.5 to 8.2", "–63.6 to –62.6"],
            ["12 m | stibnite", "Quartz", "n.d.", "210–230"],
            ["850 m | rich", "Pyrite", "149~310", "12.5±0.3"],
        ], columns=["Depth | Grade", "Mineral", "Th(℃)", "δ34S(‰)"])
        self.assertFalse(common.is_midword_split_prose_table(df_valid_units))
        self.assertFalse(common.is_table_low_quality(df_valid_units))

        # 3. _dedup_same_page_tables: 3-col gmft beats 1-col pdf_inspector and suppresses bloated img2table
        rows_gmft = [[f"S-{i}", f"{10+i}.{i}", "Stibnite"] for i in range(12)]
        df_gmft = pd.DataFrame(rows_gmft, columns=["Sample", "Sb(%)", "Mineral"])
        df_gmft.attrs.update({"extractor": "gmft", "page_idx": 3})

        df_insp_1col = pd.DataFrame([[f"S-{i} {10+i}.{i} Stibnite"] for i in range(13)], columns=["All"])
        df_insp_1col.attrs.update({"extractor": "pdf_inspector", "page_idx": 3})

        rows_img = [[f"Prose paragraph {i} S-{i} {10+i}.{i}", "Stibnite", f"{11+i}.{i}", "Note"] for i in range(6)]
        # Include majority of gmft tokens inside img2table while using oversized prose-polluted bbox
        rows_img[0] = ["S-0 10.0 Stibnite S-1 11.1", "S-2 12.2", "S-3 13.3", "S-4 14.4"]
        rows_img[1] = ["S-5 15.5 S-6 16.6 S-7 17.7", "S-8 18.8", "S-9 19.9", "S-10 20.10"]
        df_img = pd.DataFrame(rows_img, columns=["Sample", "Mineral", "Sb(%)", "Extra"])
        df_img.attrs.update({"extractor": "img2table", "page_idx": 3})

        deduped = pte._dedup_same_page_tables([
            {"df": df_insp_1col, "page_idx": 3, "extractor": "pdf_inspector", "bbox": [50, 200, 500, 420]},
            {"df": df_gmft, "page_idx": 3, "extractor": "gmft", "bbox": [52, 202, 498, 418]},
            {"df": df_img, "page_idx": 3, "extractor": "img2table", "bbox": [30, 80, 560, 720]},
        ])
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0]["extractor"], "gmft")
        self.assertEqual(deduped[0]["df"].shape, (12, 3))

    def test_round2_bilingual_canonical_label_dedup_a4lpzfjc(self):
        import ocr_client
        import pdf_table_extractor as pte
        import table_postprocess as tp
        import excel_export

        # 1. Canonicalization & equivalence
        self.assertEqual(common.canonicalize_table_label_key("Table 5"), ("main", "5"))
        self.assertEqual(common.canonicalize_table_label_key("表5"), ("main", "5"))
        self.assertEqual(common.canonicalize_table_label_key("Ｔａｂｌｅ　５"), ("main", "5"))
        self.assertEqual(common.canonicalize_table_label_key("Supplementary Table S1"), ("supp", "1"))
        self.assertEqual(common.canonicalize_table_label_key("附表1"), ("supp", "1"))
        self.assertEqual(common.canonicalize_table_label_key("Table 5-2"), ("main", "5-2"))
        self.assertIsNone(common.canonicalize_table_label_key("Table of contents"))
        self.assertTrue(common.table_labels_equivalent("Table 5", "表5"))
        self.assertTrue(common.table_labels_equivalent("Table S1", "附表1"))
        self.assertFalse(common.table_labels_equivalent("Table 5", "Table 6"))

        # 2. MinerU archive bilingual dedup (_is_same_mineru_table), native/OCR reconciliation, continuation merge, and save_tables_to_excel
        import json
        html_tbl = "<table><tr><th>Sample</th><th>Val</th></tr><tr><td>WX-1</td><td>10.5</td></tr></table>"
        with tempfile.TemporaryDirectory() as td_arc:
            with open(os.path.join(td_arc, "content_list.json"), "w", encoding="utf-8") as f:
                json.dump([{"type": "table", "page_idx": 5, "table_caption": ["表5 流体包裹体"], "table_body": html_tbl}], f)
            with open(os.path.join(td_arc, "middle.json"), "w", encoding="utf-8") as f:
                json.dump({"pdf_info": [{"page_idx": 5, "para_blocks": [{"type": "table", "blocks": [
                    {"type": "table_caption", "lines": [{"spans": [{"content": "Table 5 Fluid inclusions"}]}]},
                    {"type": "table_body", "lines": [{"spans": [{"html": html_tbl}]}]},
                ]}]}]}, f)
            arc_dfs = ocr_client.extract_mineru_structured_archive(td_arc)
            self.assertEqual(len(arc_dfs), 1)

        df_mineru = pd.DataFrame(
            [[f"WX-{i}", f"{200+i}", f"{1.1+i*0.1:.1f}", "Pyrite", "I", "3.2", "0.4", "150", "8.1", "OK"] for i in range(7)],
            columns=["Sample", "T1", "Sal", "Min", "Stage", "A", "B", "C", "D", "Note"],
        )
        df_mineru.attrs.update({
            "label": "Table 5",
            "table_title": "表 沃溪金锑钨矿床流体包裹体数据 Table 5 Fluid inclusion data of Woxi deposit",
            "page_idx": 5,
            "extractor": "mineru_api",
        })

        # Squeezed 2-col find_tables variant labeled 表5
        df_squeezed = pd.DataFrame(
            [[f"WX-{i}", f"{200+i} {1.1+i*0.1:.1f} Pyrite I 3.2 0.4 150 8.1 OK"] for i in range(7)],
            columns=["Sample", "Data Values Summary"],
        )
        df_squeezed.attrs.update({
            "label": "表5",
            "table_title": "表5 沃溪金锑钨矿床流体包裹体测温数据",
            "page_idx": 5,
            "extractor": "find_tables",
        })

        # merge_continuation_tables should not crash or mis-concatenate into 14 rows
        merged_cont = tp.merge_continuation_tables([df_mineru.copy(), df_squeezed.copy()])
        for mdf in merged_cont:
            self.assertLessEqual(len(mdf), 7)

        # save_tables_to_excel must unify bilingual variants onto single 表5.xlsx (7, 10)
        with tempfile.TemporaryDirectory() as td:
            ok = excel_export.save_tables_to_excel([df_mineru.copy(), df_squeezed.copy()], td, single_file=False)
            self.assertTrue(ok)
            xlsx_files = sorted(f for f in os.listdir(td) if f.endswith(".xlsx"))
            self.assertEqual(xlsx_files, ["表5.xlsx"])
            saved = pd.read_excel(os.path.join(td, "表5.xlsx"))
            self.assertEqual(saved.shape, (7, 10))

    def test_round3_root_cause_fixes(self):
        import pdf_table_extractor as pte
        import table_postprocess as tp

        # 1. Extractor rank variant handling keeps paddleocr_vl_crop & gmft_tatr above camelot
        self.assertGreater(pte._extractor_rank_for_dedup({"extractor": "paddleocr_vl_crop"}), pte._extractor_rank_for_dedup({"extractor": "camelot"}))
        self.assertGreater(pte._extractor_rank_for_dedup({"extractor": "gmft_tatr"}), pte._extractor_rank_for_dedup({"extractor": "camelot"}))
        self.assertGreater(pte._extractor_rank_for_dedup({"extractor": "mineru_cli"}), pte._extractor_rank_for_dedup({"extractor": "camelot"}))

        # 2. populate_section_categories must not inject 'Sample / Ore Type' into wrapped prose
        df_prose_cat = pd.DataFrame([
            ["sample matrix grains are ar-", "Element"],
            ["ranged in a highly irregular way.", "54.25"],
            ["samples were collected near the", "14.77"],
            ["zone along the eastern contact-", "15.43"],
            ["ed veinlet margin in the shaft.", "8.14"],
            ["confirmed by optical inspection-", "3.55"],
            ["ing the quartz-galena boundary.", "5.87"],
            ["in thin sections from the pit.", "8.69"],
        ], columns=["also confirms that the grains in the sample matrix are ar-", "Table 1. EDX"])
        out_cat = tp.populate_section_categories(df_prose_cat.copy())
        self.assertNotIn("Sample / Ore Type", out_cat.columns)
        self.assertTrue(common.is_table_low_quality(out_cat))

        # 3. 8-col References grid and fullwidth-ASCII funding/author-bio box are rejected
        df_refs = pd.DataFrame([
            ["[1]", "Ravi, R. (2018).", "Mine waste study.", "https://doi.org/10.1016/j.oregeorev.2018.01", "[2]", "Mandal, B. (2021).", "Exploration.", "1-15."],
            ["[3]", "Aslam, M. (2007).", "Geology of Chitral.", "Records Geol. Surv.", "[4]", "Wellmer, F. (2003).", "Resources.", "108-119."],
            ["[5]", "Smith, J. (2019).", "Antimony veins.", "Ore Geol. Rev.", "[6]", "Li, W. (2020).", "Stibnite.", "20-35."],
        ], columns=["References", "Col2", "Col3", "Col4", "[7] Khan, A. (2016).", "Col6", "Mineralogy.", "Col8"])
        self.assertTrue(common.is_metadata_table(df_refs))

        df_fw_bio = pd.DataFrame([
            ["本文受国家自然科学基金重点项目", "湖南省地质院科研项目", "和江西省自然科学"],
            ["（４１９３０４２８）", "联合资助", "（２０２２４ＢＡＢ２１３０４０）"],
            ["男", "构造地质学与矿床学方向", "，Ｅ⁃ｍａｉｌ： ｃｕｇｌｉｂｉｎ＠ １６３． ｃoｍ"],
            ["年生", "博士", "高级工程师"],
        ], columns=["ｒｅｓｐｅｃｔｉｖｅｌｙ） ａｎｄ", "ｉｎｄｉｃａｔｅ ｄｉｆｆｅｒｅｎｃｅｓ", "ｉｎ ｆｌｕｉｄ ｐｒoｐｅｒｔｉｅｓ"])
        self.assertTrue(common.is_metadata_table(df_fw_bio))

        # 4. Chopped Chinese prose & Chinese figure scale-bar & U+E000 PUA rejected cleanly
        df_cn_chop = pd.DataFrame([
            ["（", "６. １９ × １０"],
            ["） ，", "离子以类质同象的形式进入矿物晶格，"],
            ["样品有效测点的含量相对较低，", "存在于可见的微米级矿物包裹体中；"],
            ["（２） 存在于不可见的纳米级微粒中，", "ｅｔ ａｌ ． ， ２０１７； Ｚｈａｎｇ ． ， ２０２２ｂ） 。"],
            ["表明早期流体与晚期流体存在明显差异，", "并导致元素迁移富集；"],
            ["（３） 因此认为成矿过程具有多阶段性。", "这一认识与同位素证据一致。"],
        ], columns=["－ ６ 样品有效测点的含量", "以类质同象的形式进入"])
        self.assertTrue(common.is_table_low_quality(df_cn_chop))

        df_fig_1c = pd.DataFrame([["图 7"], ["沃溪Sb-Au-W矿床手标本图像"], ["(a) 石英脉; (b) 辉锑矿"]], columns=["50µm\n20µm"])
        self.assertTrue(common.is_table_low_quality(df_fig_1c))

        df_pua_low = pd.DataFrame([["Ｐｂ\ue5cf"], ["Ｃｕ\ue5d2"], ["Ｈｇ\ue562"]], columns=["第 ４ 章\ue5d2"])
        self.assertTrue(common.is_font_garbled_dataframe(df_pua_low))

        # 5. 1-row multiline blob expands before header promotion, and 5TQGQI5D Table 3 headers promote cleanly
        df_1r_blob = pd.DataFrame([
            ["测点号\nS-1\nS-2\nS-3\nS-4", "Co\n33.6\n22.1\n40.5\n65.5", "Ni\n66.9\n32.7\n74.7\n177.0"],
        ], columns=["Col_1", "Col_2", "Col_3"])
        self.assertTrue(common.is_table_squeezed(df_1r_blob))
        pp_blob = tp.postprocess_dataframe(df_1r_blob.copy())
        self.assertEqual(list(pp_blob.columns), ["测点号", "Co", "Ni"])
        self.assertEqual(len(pp_blob), 4)

        df_5t_t3 = pd.DataFrame([
            ["模型要素", "模型要素", "特征描述内容", "要素分类"],
            ["模型要素", "模型要素", "碎屑岩热液型锑矿床", "要素分类"],
            ["成矿环境", "成矿时代", "中新世", "重要"],
        ], columns=[0, 1, 2, 3])
        self.assertTrue(tp.should_promote_first_row(df_5t_t3))
        df_5t_t3.attrs["extractor"] = "mineru_api"
        pp_5t = tp.postprocess_dataframe(df_5t_t3.copy())
        self.assertEqual(list(pp_5t.columns), ["模型要素", "模型要素_1", "特征描述内容", "要素分类"])

        # 6. False-positive protection on legitimate mineral paragenesis, S-isotope summary, and lowercase rock tables
        df_paragen = pd.DataFrame([
            ["Kurai-Kobdo", "Ag-tetrahedrite, chalcopyrite, pyrite", "Siderite, quartz, calcite", "Cinnabar, stibnite"],
            [np.nan, "Siderite, quartz, calcite, ankerite, sericite, chlorite", "Quartz, calcite, sericite", "Quartz, calcite, dolomite"],
            ["Terekta-Tolbonur", "Ag-tetrahedrite, bournonite, sphalerite, galena", "Hg-Ag-tetrahedrite, pyrite", "Cinnabar, pyrite, stibnite"],
        ], columns=["Metallogenic belts", "Ag-Sb", "Cu-Ag-Sb-Hg", "Sb-Hg"])
        self.assertFalse(common.is_metadata_table(df_paragen))
        self.assertFalse(common.is_table_low_quality(df_paragen))

        df_s_iso = pd.DataFrame([
            ["黄铁矿", "－１３．６～－９．８", "文献［１３］"],
            ["黄铁矿", "－１４．３～－９．８；均值－１２．９，", "文献［１３］"],
            ["辉锑矿", "－３．１～＋２．１；均值－１．２", "文献［１３］"],
            ["辉锑矿", "－４．２～＋７．０；均值＋１．８", "文献［１５］"],
        ], columns=["辉锑矿", "－１４．３～－１２．１", "Col3"])
        self.assertFalse(common.is_metadata_table(df_s_iso))
        self.assertFalse(common.is_table_low_quality(df_s_iso))

        df_rock = pd.DataFrame([
            [f"NW-{i}", "quartz-rich granitoid (metaluminous)", "Whole-rock major and trace elements"]
            for i in range(10)
        ], columns=["NW-71514-4 (d)", "granodiorite (peraluminous)", "Whole-rock major and trace elements"])
        self.assertFalse(common.is_table_low_quality(df_rock))
        self.assertFalse(common.is_metadata_table(df_rock))

        df_hear_iso = pd.DataFrame([
            ["ZXK-1", "闪锌矿", "0．292", "39．0 ± 2．60", "−29.6 to −28.1", "3.2 (0.21)", "- 3.4 to - 1.4 (7)"],
            ["ZXK-2", "菱铁矿", "0．293", "55．8 ± 3．70", "−28.7 to −27.0", "2170 (487)", "- 3.6 to - 2.8 (14)"],
            ["ZXK-3", "石英", "0．393", "1．49 ± 0．10", "−29.3 to −28.1", "513 (262)", "- 4.3 to - 0.5 (43)"],
        ], columns=["编号", "矿物", "质量(g)", "4He", "TFM", "Rb (LOD)", "Tm-ice"])
        self.assertFalse(common.is_table_squeezed(df_hear_iso))
        self.assertFalse(common.is_table_low_quality(df_hear_iso))
        self.assertFalse(common.is_metadata_table(df_hear_iso))

    def test_round3_residual_guards(self):
        import common
        import excel_export

        # 1. Symbol-font PUA brackets in footnotes must not mark clean isotope tables as garbled
        df_sym_fn = pd.DataFrame([
            ["ML-1", 0.037, 0.2826, 157.0, -6.1],
            ["ML-2", 0.053, 0.2827, 159.7, -1.9],
            ["ML-3", 0.023, 0.2828, 155.9, 2.8],
            ["注：ε(0)=\uf05b(176Hf/177Hf)\uf02d1\uf05d\uf0b410000；\uf0b1\uf06dm", np.nan, np.nan, np.nan, np.nan],
        ], columns=["测点号", "176Yb/177Hf", "176Hf/177Hf", "t(Ma)", "εHf(0)"])
        self.assertFalse(common.is_font_garbled_dataframe(df_sym_fn))
        self.assertFalse(common.is_table_low_quality(df_sym_fn))

        # 2. Zero-body header-only tables rejected in common + excel_export
        df_zero_body = pd.DataFrame([[None, None]], columns=["B", "A"])
        self.assertTrue(common.is_table_low_quality(df_zero_body))
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(excel_export.save_tables_to_excel([df_zero_body.copy()], td, single_file=False))

        # 3. Map legend, 2-col scale bar, labeled 1-col subfig/journal noise, wrapped prose, 1-col debris
        df_map = pd.DataFrame([
            ["LU LS", "QCS", np.nan],
            ["Stb-qz", "Sulfosalts", "LB"],
        ], columns=["Col1", "Ro Ro", "50 km"])
        self.assertTrue(common.is_table_low_quality(df_map))

        df_scale2 = pd.DataFrame([
            ["(e)\nApy\n0\n7 cm", "(f)\n0\n1 cm"],
        ], columns=["Col1", "Col2"])
        self.assertTrue(common.is_table_low_quality(df_scale2))

        df_subfig = pd.DataFrame([["(b)"], ["(d)"]], columns=["Au Ast"])
        df_subfig.attrs["label"] = "Table 9"
        self.assertTrue(common.is_table_low_quality(df_subfig))

        df_j1c = pd.DataFrame([["第9卷 第2期 云南地质 1990年6月"], ["(一)锑矿产出"]], columns=["0"])
        df_j1c.attrs["label"] = "表1"
        self.assertTrue(common.is_table_low_quality(df_j1c))

        df_en_1c = pd.DataFrame([
            ["proportions of Ag, As, Mo and Sb values in samples from auriferous"],
            ["exhibit"],
            ["similar"],
            ["trends to As, Mo, Sb, Zn and Pb between zones"],
            ["which are approximately four times higher than in altered rocks"],
        ] * 4, columns=["Alteration and mineralization features\n21"])
        self.assertTrue(common.is_table_low_quality(df_en_1c))

        df_debris_1c = pd.DataFrame([[v] for v in [".", "3EF", "3", "3H", "1", "A"] * 2], columns=["E"])
        self.assertTrue(common.is_table_low_quality(df_debris_1c))

        # 4. Pre-strip figure caption footnote pseudo-table rejected in excel_export
        df_fig_fn = pd.DataFrame([
            [np.nan, "F41 那 锑（金）矿预测区 主成矿期 1600"],
            ["300 图4三家村金（锑）矿找矿远景 Fig. 4 Distribution Map Key Words: Sb", np.nan],
        ], columns=["3期 张勤等:木利锑矿", "3期 张勤等:木利锑矿1"])
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(excel_export.save_tables_to_excel([df_fig_fn.copy()], td, single_file=False))


if __name__ == "__main__":
    unittest.main()
