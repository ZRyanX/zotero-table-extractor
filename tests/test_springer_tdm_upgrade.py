import io
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(TESTS_DIR, ".."))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
for p in (REPO_ROOT, SCRIPTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import scripts.batch_planner as batch_planner
import scripts.common as common
import scripts.extract_zotero_table as ezt
import scripts.online as online_pkg
import scripts.online.graph as graph
import scripts.online.negative_cache as negative_cache
import scripts.online.strategies as strategies


SAMPLE_SPRINGER_JATS = """<?xml version="1.0" encoding="UTF-8"?>
<response>
  <records>
    <article>
      <body>
        <table-wrap id="Tab1">
          <label>Table 1</label>
          <caption><p>Major element compositions</p></caption>
          <table>
            <thead>
              <tr><th>Sample</th><th>SiO<sub>2</sub></th><th>Au (ppb)</th></tr>
            </thead>
            <tbody>
              <tr><td>S-01</td><td>68.4</td><td>14.2</td></tr>
              <tr><td>S-02</td><td>70.1</td><td>9.8</td></tr>
            </tbody>
          </table>
        </table-wrap>
      </body>
    </article>
  </records>
</response>
"""

SAMPLE_SPRINGER_JATS_WITH_MOESM = """<?xml version="1.0" encoding="UTF-8"?>
<response xmlns:xlink="http://www.w3.org/1999/xlink">
  <records>
    <article>
      <body>
        <table-wrap id="Tab1">
          <label>Table 1</label>
          <caption><p>Main table</p></caption>
          <table>
            <thead><tr><th>Sample</th><th>Value</th></tr></thead>
            <tbody><tr><td>A1</td><td>1.23</td></tr><tr><td>A2</td><td>4.56</td></tr></tbody>
          </table>
        </table-wrap>
        <sec id="SecESM">
          <supplementary-material id="MOESM1">
            <caption><p>Supplementary Table S1 data</p></caption>
            <media xlink:href="MediaObjects/126_2024_1333_MOESM1_ESM.csv"/>
          </supplementary-material>
          <supplementary-material id="MOESM2">
            <caption><p>Supplementary Figure S1</p></caption>
            <media xlink:href="126_2024_1333_MOESM2_ESM.png"/>
          </supplementary-material>
          <supplementary-material id="MOESM3">
            <caption><p>Supplementary Dataset</p></caption>
            <media xlink:href="126_2024_1333_MOESM3_ESM.xlsx"/>
          </supplementary-material>
        </sec>
      </body>
    </article>
  </records>
</response>
"""

EMPTY_RESPONSE_XML = "<response><query>doi:\"10.1007/s00208-025-03286-4\"</query><records/></response>"


class TestSpringerTDMStatusAndEntitlement(unittest.TestCase):
    def setUp(self):
        strategies.reset_springer_tdm_state()

    def tearDown(self):
        strategies.reset_springer_tdm_state()

    def test_fetch_status_mapping_circuit_breaker_and_negative_cache(self):
        doi = "10.1007/s00208-025-03286-4"

        # 1. Missing / placeholder key
        self.assertEqual(
            strategies.fetch_springer_tdm_xml(doi, api_key="", config={"SPRINGER_API_KEY": ""}),
            (None, "no_key"),
        )
        self.assertEqual(
            strategies.fetch_springer_tdm_xml(doi, api_key="your-springer-api-key", config={}),
            (None, "no_key"),
        )
        self.assertEqual(
            strategies.fetch_springer_tdm_xml(doi, api_key="valid-k", config={"SPRINGER_TDM_ENABLED": False}),
            (None, "disabled"),
        )

        # 2. HTTP 401 -> invalid_key + per-key in-process circuit breaker skips 2nd request
        with patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=401, text="denied", headers={})) as m401:
            self.assertEqual(
                strategies.fetch_springer_tdm_xml(doi, api_key="bad-key-1", config={"SPRINGER_TDM_ENABLED": True}),
                (None, "invalid_key"),
            )
            self.assertEqual(
                strategies.fetch_springer_tdm_xml(doi, api_key="bad-key-1", config={"SPRINGER_TDM_ENABLED": True}),
                (None, "invalid_key"),
            )
            self.assertEqual(m401.call_count, 1)

        # Different key is NOT blocked by bad-key-1's circuit breaker
        with patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=200, text=SAMPLE_SPRINGER_JATS, headers={})) as m_ok:
            xml, st = strategies.fetch_springer_tdm_xml(doi, api_key="good-key/metric", config={"SPRINGER_TDM_ENABLED": True})
            self.assertEqual(st, "ok")
            self.assertIn("<body", xml)
            self.assertEqual(m_ok.call_count, 1)
            called_url = m_ok.call_args[0][0]
            self.assertIn("api_key=good-key%2Fmetric", called_url)
            # Ambient proxy bypass when NETWORK_PROXY is unset
            self.assertEqual(m_ok.call_args[1]["proxies"], {"http": None, "https": None})
            self.assertEqual(m_ok.call_args[1]["timeout"], (10, 45))

        # 3. HTTP 403 and HTTP 200 without <body> -> not_entitled (never poisons negative cache)
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "neg_sp.sqlite")
            cfg = {"SPRINGER_API_KEY": "oa-key", "SPRINGER_TDM_ENABLED": True, "NEGATIVE_CACHE_ENABLED": True, "NEGATIVE_CACHE_DB_PATH": db_path}
            with patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=403, text="", headers={})):
                self.assertEqual(strategies.fetch_springer_tdm_xml(doi, config=cfg), (None, "not_entitled"))
            with patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=200, text=EMPTY_RESPONSE_XML, headers={})):
                self.assertEqual(strategies.fetch_springer_tdm_xml(doi, config=cfg), (None, "not_entitled"))
            self.assertIsNone(negative_cache.is_negatively_cached("springer_tdm", url=strategies.SPRINGER_TDM_URL, doi=doi, db_path=db_path))

            # 4. Persistent HTTP 429 -> rate_limited + records negative cache so next call skips HTTP
            with patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=429, text="", headers={"Retry-After": "1"})) as m429, \
                 patch.object(strategies.time, "sleep") as m_sleep:
                self.assertEqual(strategies.fetch_springer_tdm_xml(doi, config=cfg), (None, "rate_limited"))
                self.assertEqual(m429.call_count, 2)
                m_sleep.assert_called_once_with(1.0)
                # Next request hits negative cache immediately (no extra HTTP call)
                self.assertEqual(strategies.fetch_springer_tdm_xml(doi, config=cfg), (None, "rate_limited"))
                self.assertEqual(m429.call_count, 2)

    def test_explicit_network_proxy_passed_and_premium_key_redacted(self):
        secret = "PREM_KEY_777/metric9"
        buf = io.StringIO()
        cfg = {"SPRINGER_API_KEY": secret, "SPRINGER_TDM_ENABLED": True, "NETWORK_PROXY": "http://127.0.0.1:7890"}
        with patch.object(strategies.requests, "get", side_effect=RuntimeError(f"fail api_key={secret} encoded={secret.replace('/', '%2F')}")) as m_get, \
             patch("sys.stdout", buf):
            xml, st = strategies.fetch_springer_tdm_xml("10.1007/s00126-024-01333-9", config=cfg)
        self.assertIsNone(xml)
        self.assertEqual(st, "error:RuntimeError")
        self.assertEqual(m_get.call_args[1]["proxies"], {"http": "http://127.0.0.1:7890", "https": "http://127.0.0.1:7890"})
        out = buf.getvalue()
        self.assertNotIn("PREM_KEY_777", out)
        self.assertNotIn("metric9", out)
        self.assertIn("***", out)

    def test_validate_springer_key_probes_paywalled_doi(self):
        # no_key
        v_empty = strategies.validate_springer_key(api_key="", config={"SPRINGER_API_KEY": ""})
        self.assertEqual(v_empty["status"], "no_key")
        self.assertFalse(v_empty["entitled"])

        # entitled
        seen = []

        def fake_entitled(url, **kwargs):
            seen.append(url)
            return SimpleNamespace(status_code=200, text=SAMPLE_SPRINGER_JATS, headers={})

        with patch.object(strategies.requests, "get", side_effect=fake_entitled):
            v_ok = strategies.validate_springer_key(api_key="entitled-key", config={})
        self.assertEqual(v_ok["status"], "entitled")
        self.assertTrue(v_ok["entitled"])
        self.assertEqual(v_ok["probe_doi"], strategies.SPRINGER_ENTITLEMENT_PROBE_DOI)
        self.assertIn(strategies.SPRINGER_ENTITLEMENT_PROBE_DOI, seen[0])

        # not_entitled
        with patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=200, text=EMPTY_RESPONSE_XML, headers={})):
            v_no = strategies.validate_springer_key(api_key="oa-only-key", config={})
        self.assertEqual(v_no["status"], "not_entitled")
        self.assertFalse(v_no["entitled"])

        # invalid_key
        with patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=401, text="", headers={})):
            v_bad = strategies.validate_springer_key(api_key="bad-key", config={})
        self.assertEqual(v_bad["status"], "invalid_key")
        self.assertFalse(v_bad["entitled"])


class TestSpringerTDMMoesmSupplementary(unittest.TestCase):
    def setUp(self):
        strategies.reset_springer_tdm_state()

    def test_extract_springer_jats_supplementary_candidates_filters_images_and_builds_esm_urls(self):
        cands = strategies._extract_springer_jats_supplementary_candidates(
            SAMPLE_SPRINGER_JATS_WITH_MOESM,
            "10.1007/s00126-024-01333-9",
        )
        urls = [c["url"] for c in cands]
        self.assertEqual(len(urls), 2)
        self.assertIn(
            "https://static-content.springer.com/esm/art%3A10.1007%2Fs00126-024-01333-9/MediaObjects/126_2024_1333_MOESM1_ESM.csv",
            urls,
        )
        self.assertIn(
            "https://static-content.springer.com/esm/art%3A10.1007%2Fs00126-024-01333-9/MediaObjects/126_2024_1333_MOESM3_ESM.xlsx",
            urls,
        )
        self.assertFalse(any(u.endswith(".png") for u in urls))

    def test_extract_tables_via_springer_tdm_pulls_main_and_moesm_without_browser(self):
        supp_df = pd.DataFrame({"Elem": ["Cu", "Pb"], "Conc": ["120", "45"]})
        supp_df.attrs["label"] = "MOESM1_ESM"
        meta = {}
        with patch.object(strategies, "load_config", return_value={"SPRINGER_API_KEY": "k-moesm", "SPRINGER_TDM_ENABLED": True}), \
             patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=200, text=SAMPLE_SPRINGER_JATS_WITH_MOESM, headers={})), \
             patch.object(strategies, "extract_builtin_supplementary_tables", return_value=[supp_df]) as mock_supp:
            dfs = strategies.extract_tables_via_springer_tdm(
                "10.1007/s00126-024-01333-9",
                meta_out=meta,
            )
        self.assertEqual(len(dfs), 2)
        self.assertEqual(dfs[0].attrs.get("source"), "springer_tdm_jats")
        self.assertEqual(dfs[1].attrs.get("source"), "springer_tdm_supplementary")
        self.assertEqual(meta["status"], "ok")
        self.assertEqual(meta["main_tables"], 1)
        self.assertEqual(meta["supp_tables"], 1)
        mock_supp.assert_called_once()

        # Respects skip_supplementary=True
        with patch.object(strategies, "load_config", return_value={"SPRINGER_API_KEY": "k-moesm", "SPRINGER_TDM_ENABLED": True}), \
             patch.object(strategies.requests, "get", return_value=SimpleNamespace(status_code=200, text=SAMPLE_SPRINGER_JATS_WITH_MOESM, headers={})), \
             patch.object(strategies, "extract_builtin_supplementary_tables") as mock_supp_skip:
            dfs_main_only = strategies.extract_tables_via_springer_tdm(
                "10.1007/s00126-024-01333-9",
                skip_supplementary=True,
            )
        self.assertEqual(len(dfs_main_only), 1)
        mock_supp_skip.assert_not_called()


class TestSpringerTDMBrowserlessFastLaneRouting(unittest.TestCase):
    def test_extract_tables_online_fast_lane_skips_url_resolution_http_and_browser(self):
        tdm_df = pd.DataFrame({"Sample": ["S1", "S2"], "Au": ["12.3", "14.5"]})
        cfg = {"SPRINGER_API_KEY": "entitled-key", "SPRINGER_TDM_ENABLED": True}
        with patch.object(graph, "load_config", return_value=cfg), \
             patch.object(graph, "extract_tables_via_springer_tdm", return_value=[tdm_df]) as mock_tdm, \
             patch.object(graph, "resolve_doi_canonical_url") as mock_doi_res, \
             patch.object(graph, "extract_tables_via_direct_http") as mock_http, \
             patch.object(graph, "extract_tables_via_unpaywall") as mock_unpaywall, \
             patch.object(graph, "extract_tables_via_crawl4ai") as mock_c4a:
            dfs, title = graph.extract_tables_online(
                "dummy_paper.pdf",
                pre_resolved={"doi": "10.1007/s00126-024-01333-9", "title": "Ore Paper", "url": None, "is_cnki": False},
                race=True,
            )
        self.assertEqual(len(dfs), 1)
        self.assertEqual(title, "Ore Paper")
        mock_tdm.assert_called_once()
        mock_doi_res.assert_not_called()
        mock_http.assert_not_called()
        mock_unpaywall.assert_not_called()
        mock_c4a.assert_not_called()

    def test_race_extract_fast_lane_runs_before_direct_http_and_yields_cleanly_on_miss(self):
        tdm_df = pd.DataFrame({"Sample": ["S1", "S2"], "Au": ["12.3", "14.5"]})
        http_df = pd.DataFrame({"Sample": ["S3", "S4", "S5"], "Cu": ["30.0", "40.0", "50.0"]})
        cfg = {
            "SPRINGER_API_KEY": "entitled-key",
            "SPRINGER_TDM_ENABLED": True,
            "NCBI_PMC_ENABLED": False,
            "ARXIV_HTML_ENABLED": False,
        }
        # Hit: DirectHTTP and Unpaywall are never touched
        with patch.object(graph, "load_config", return_value=cfg), \
             patch.object(graph, "extract_tables_via_springer_tdm", return_value=[tdm_df]) as mock_tdm, \
             patch.object(graph, "extract_tables_via_direct_http") as mock_http, \
             patch.object(graph, "extract_tables_via_unpaywall") as mock_unpaywall:
            dfs, history = graph._race_extract({
                "url": "https://link.springer.com/article/10.1007/s00126-024-01333-9",
                "doi": "10.1007/s00126-024-01333-9",
                "is_cnki": False,
                "table_idx": "all",
            })
        self.assertEqual(len(dfs), 1)
        self.assertEqual(history, ["general-tier1:SpringerTDM"])
        mock_tdm.assert_called_once()
        mock_http.assert_not_called()
        mock_unpaywall.assert_not_called()

        # Miss (e.g. not_entitled): yields to DirectHTTP and does NOT invoke SpringerTDM twice
        with patch.object(graph, "load_config", return_value=cfg), \
             patch.object(graph, "extract_tables_via_springer_tdm", return_value=[]) as mock_tdm2, \
             patch.object(graph, "extract_tables_via_direct_http", return_value=[http_df]) as mock_http2, \
             patch.object(graph, "extract_tables_via_unpaywall", return_value=[]):
            dfs2, history2 = graph._race_extract({
                "url": "https://link.springer.com/article/10.1007/s00126-024-01333-9",
                "doi": "10.1007/s00126-024-01333-9",
                "is_cnki": False,
                "table_idx": "all",
            })
        self.assertEqual(len(dfs2), 1)
        self.assertEqual(history2, ["general-tier1:DirectHTTP"])
        mock_tdm2.assert_called_once()
        mock_http2.assert_called_once()

    def test_sequential_dag_routes_springer_tdm_first_without_loop(self):
        http_df = pd.DataFrame({"Sample": ["S1", "S2"], "Val": ["1", "2"]})
        cfg = {"SPRINGER_API_KEY": "entitled-key", "SPRINGER_TDM_ENABLED": True}

        # When TDM succeeds: ResolveMetadataNode -> SpringerTDMNode -> done (DirectHTTP never called)
        tdm_df = pd.DataFrame({"Sample": ["S1", "S2"], "Au": ["11", "22"]})
        with patch.object(graph, "load_config", return_value=cfg), \
             patch.object(graph, "extract_tables_via_springer_tdm", return_value=[tdm_df]) as mock_tdm, \
             patch.object(graph, "extract_tables_via_direct_http") as mock_http:
            dfs, _ = graph.extract_tables_online(
                "https://link.springer.com/article/10.1007/s00126-024-01333-9",
                race=False,
            )
        self.assertEqual(len(dfs), 1)
        mock_tdm.assert_called_once()
        mock_http.assert_not_called()

        # When TDM misses: SpringerTDMNode -> DirectHTTPNode (no loop back to SpringerTDMNode)
        with patch.object(graph, "load_config", return_value=cfg), \
             patch.object(graph, "extract_tables_via_springer_tdm", return_value=[]) as mock_tdm2, \
             patch.object(graph, "extract_tables_via_direct_http", return_value=[http_df]) as mock_http2:
            dfs2, _ = graph.extract_tables_online(
                "https://link.springer.com/article/10.1007/s00126-024-01333-9",
                race=False,
            )
        self.assertEqual(len(dfs2), 1)
        mock_tdm2.assert_called_once()
        mock_http2.assert_called_once()

    def test_nature_article_url_extracts_10_1038_doi(self):
        self.assertEqual(
            strategies._extract_doi_from_url("https://www.nature.com/articles/s41586-024-00012-3"),
            "10.1038/s41586-024-00012-3",
        )


class TestPlannerCompanionCliAndSetupPaths(unittest.TestCase):
    def test_batch_planner_classifies_springer_and_elsevier_by_doi(self):
        self.assertEqual(
            batch_planner._classify_publisher("https://doi.org/10.1007/s00126-024-01333-9", False, doi="10.1007/s00126-024-01333-9"),
            "springer",
        )
        self.assertEqual(
            batch_planner._classify_publisher(None, False, doi="10.1016/j.oregeorev.2024.100001"),
            "elsevier",
        )
        self.assertEqual(
            batch_planner._classify_publisher("https://bmcgenomics.biomedcentral.com/articles/10.1186/s12864-024-0001-x", False),
            "springer",
        )

    def test_common_companion_scansci_data_dir_and_key_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_scansci = os.path.join(tmp, "custom_scansci")
            os.makedirs(custom_scansci, exist_ok=True)
            with open(os.path.join(custom_scansci, "config.json"), "w", encoding="utf-8") as fh:
                json.dump({"springer_api_key": "sc_custom_1234567890"}, fh)
            cfg_file = os.path.join(tmp, "config.json")
            with open(cfg_file, "w", encoding="utf-8") as fh:
                json.dump({}, fh)

            clean_env = {
                "SCANSCI_PDF_DATA_DIR": custom_scansci,
                "SCANSCI_PDF_PROXY": "http://127.0.0.1:8888",
            }
            with patch.dict(os.environ, clean_env, clear=True), \
                 patch.object(common, "get_config_path", return_value=cfg_file), \
                 patch.object(common, "_discover_companion_downloader_roots", return_value=[]):
                cfg = common.load_config()
                self.assertEqual(cfg["SPRINGER_API_KEY"], "sc_custom_1234567890")
                self.assertEqual(cfg["NETWORK_PROXY"], "http://127.0.0.1:8888")
                info = common.resolve_springer_api_key_info(cfg)
                self.assertTrue(info["configured"])
                self.assertIn("companion", info["source"])
                self.assertNotIn("sc_custom_1234567890", info["preview"])

    def test_extract_zotero_table_accepts_bare_doi_and_springer_key_cli(self):
        captured = {}

        def fake_process(target, args, is_batch=False, plan=None):
            captured["target"] = target
            captured["doi"] = getattr(args, "doi", None)
            captured["plan"] = plan
            captured["env_key"] = os.environ.get("SPRINGER_API_KEY")
            return True

        with patch.object(ezt, "process_single_pdf", side_effect=fake_process), \
             patch.dict(os.environ, {}, clear=False), \
             patch.object(sys, "argv", [
                 "extract_zotero_table.py",
                 "--pdf", "10.1007/s00126-024-01333-9",
                 "--output", tempfile.gettempdir(),
                 "--springer-key", "cli-sp-key-999",
             ]):
            rc = ezt.main()
        self.assertEqual(rc, 0)
        self.assertEqual(captured["target"], "https://doi.org/10.1007/s00126-024-01333-9")
        self.assertEqual(captured["doi"], "10.1007/s00126-024-01333-9")
        self.assertEqual(captured["plan"], {"doi": "10.1007/s00126-024-01333-9"})
        self.assertEqual(captured["env_key"], "cli-sp-key-999")

    def test_setup_paths_check_springer_json_outputs_pure_valid_json(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("root_setup_paths_sp_test", os.path.join(REPO_ROOT, "setup_paths.py"))
        sp_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sp_mod)

        buf = io.StringIO()
        with patch.object(strategies, "validate_springer_key", return_value={
            "status": "entitled",
            "entitled": True,
            "probe_doi": strategies.SPRINGER_ENTITLEMENT_PROBE_DOI,
            "tdm_enabled": True,
            "detail": "subscription full text available",
        }), patch("sys.stdout", buf):
            report = sp_mod.run_springer_check(api_key="test_secret_12345678", as_json=True)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["status"], "entitled")
        self.assertTrue(parsed["entitled"])
        self.assertEqual(report["status"], "entitled")
        self.assertNotIn("test_secret_12345678", buf.getvalue())

    def test_online_package_exports_new_springer_tdm_symbols(self):
        for sym in (
            "SPRINGER_TDM_URL",
            "SPRINGER_ENTITLEMENT_PROBE_DOI",
            "is_springer_tdm_configured",
            "fetch_springer_tdm_xml",
            "validate_springer_key",
            "reset_springer_tdm_state",
        ):
            self.assertTrue(hasattr(online_pkg, sym), f"Missing export {sym} in scripts.online")

    def test_setup_env_check_readiness_tracks_springer_api_key(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("root_setup_env_sp_test", os.path.join(REPO_ROOT, "setup_env.py"))
        se_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(se_mod)

        with tempfile.TemporaryDirectory() as tmp:
            fake_root = se_mod.Path(tmp)
            (fake_root / "config.json").write_text(json.dumps({"SPRINGER_API_KEY": "sp-ready-key"}), encoding="utf-8")
            with patch.object(se_mod, "ROOT_DIR", fake_root), \
                 patch.object(common, "load_config", return_value={"SPRINGER_API_KEY": "sp-ready-key"}):
                rep = se_mod.check_readiness()
        self.assertTrue(rep["credentials_configured"].get("SPRINGER_API_KEY"))


if __name__ == "__main__":
    unittest.main()
