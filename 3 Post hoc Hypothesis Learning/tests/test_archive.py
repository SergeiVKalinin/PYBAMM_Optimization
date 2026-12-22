"""Contract tests for archive ingestion; all fixture observations are fabricated."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import posthoc_archive as archive
from posthoc_features import extract_features, executed_command_key
from make_fixture import make_fixture


def rewrite_manifest(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    manifest["artifacts"] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            data = path.read_bytes()
            manifest["artifacts"].append(dict(path=path.relative_to(root).as_posix(), bytes=len(data),
                                              sha256=hashlib.sha256(data).hexdigest()))
    (root / "manifest.json").write_text(json.dumps(manifest))


def write_ledger(root, records):
    (Path(root) / "evaluations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


class ArchiveContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory(prefix="posthoc_archive_tests_")
        cls.base = make_fixture(Path(cls.work.name) / "native_synthetic", per_family=4)

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def clone(self):
        target = Path(tempfile.mkdtemp(dir=self.work.name)) / "run"
        shutil.copytree(self.base, target)
        return target

    def test_native_dedup_shared_controls_and_partial_exclusions(self):
        a = archive.open_local_archive(self.base)
        result = archive.build_dataset(a, extract_features, executed_command_key)
        complete = [r for r in a.records if r["target_reached"]]
        expected = len({r["physical_program_key"] for r in complete})
        self.assertEqual(len(result["frame"]), expected)
        self.assertEqual(len(result["aliases"]), len(complete))
        self.assertEqual(len(result["exclusions"]), len(a.records)-len(complete))
        self.assertEqual(result["source"]["cache_hits"], 4)
        self.assertGreater(result["source"]["logical_history_rows"], len(a.records))
        initial = result["frame"].query("grammar == 'shared'")
        self.assertEqual(len(initial), 2)
        self.assertTrue(initial.grammar_memberships.str.contains("fourier").all())
        self.assertTrue(initial.grammar_memberships.str.contains("hold").all())
        self.assertTrue(initial.seed.eq(-1).all())
        self.assertTrue(result["frame"].group_id.is_unique)
        self.assertTrue(result["frame"].sample_id.str.startswith(a.source["run_id"]+":").all())

    def test_diagnostic_flags_do_not_change_primary_cohort(self):
        root = self.clone()
        rows = archive.read_rows(root, "evaluations")
        row = next(r for r in rows if r["target_reached"] and r["method"] != "initial")
        row["within_diagnostic_window"] = False
        cid = row["candidate_id"]
        write_ledger(root, rows); rewrite_manifest(root)
        a = archive.open_local_archive(root)
        main = archive.build_dataset(a, extract_features, executed_command_key)
        stratum = archive.build_dataset(a, extract_features, executed_command_key, "within_diagnostic_window")
        self.assertIn(cid, set(main["frame"].candidate_id))
        self.assertNotIn(cid, set(stratum["frame"].candidate_id))

    def test_csv_fallback_parses_nested_json_and_booleans(self):
        root = self.clone()
        rows = archive.read_rows(root, "evaluations")
        csv_rows = [{k: json.dumps(v) if isinstance(v, (dict,list)) else v for k,v in r.items()} for r in rows]
        pd.DataFrame(csv_rows).to_csv(root / "evaluations.csv", index=False)
        (root / "evaluations.jsonl").unlink(); rewrite_manifest(root)
        a = archive.open_local_archive(root)
        self.assertEqual(len(a.records), len(rows))
        self.assertIsInstance(a.records[0]["protocol"], dict)
        self.assertTrue(archive.is_true(a.records[0]["target_reached"]))
        result = archive.build_dataset(a, extract_features, executed_command_key)
        self.assertGreater(len(result["frame"]), 20)

    def test_duplicate_candidate_ids_rejected(self):
        root = self.clone()
        rows = archive.read_rows(root, "evaluations")
        rows.append(copy.deepcopy(rows[0])); write_ledger(root, rows); rewrite_manifest(root)
        with self.assertRaisesRegex(ValueError, "unique"):
            archive.open_local_archive(root)

    def test_bad_schema_rejected(self):
        root = self.clone()
        cfg = json.loads((root / "config.json").read_text());cfg["schema_version"] = "9"
        (root / "config.json").write_text(json.dumps(cfg)); rewrite_manifest(root)
        with self.assertRaisesRegex(ValueError, "schema"):
            archive.open_local_archive(root)

    def test_manifest_table_checksum_failure_is_fatal(self):
        root = self.clone()
        with (root / "evaluations.jsonl").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "checksum|size"):
            archive.open_local_archive(root)

    def test_manifest_trace_checksum_failure_is_fatal(self):
        root = self.clone()
        a = archive.open_local_archive(root)
        first = next(r for r in a.records if r["target_reached"])
        with (root / first["trace_path"]).open("ab") as f:
            f.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "checksum|size|integrity"):
            archive.build_dataset(a, extract_features, executed_command_key)

    def test_config_manifest_run_identity_must_agree(self):
        root = self.clone()
        cfg = json.loads((root / "config.json").read_text());cfg["run_id"] = "another_run"
        (root / "config.json").write_text(json.dumps(cfg)); rewrite_manifest(root)
        with self.assertRaisesRegex(ValueError, "run|identity"):
            archive.open_local_archive(root)

    def test_conflicting_protocol_copies_rejected(self):
        root = self.clone()
        rows = archive.read_jsonl(root / "protocols.jsonl")
        rows[0]["protocol"]["segments"][0]["coeff"][0] -= 1
        (root / "protocols.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        rewrite_manifest(root)
        with self.assertRaisesRegex(ValueError, "protocol|conflict"):
            archive.open_local_archive(root)

    def test_started_run_selection_is_clear_and_explicit(self):
        inventory = pd.DataFrame([dict(run_id="new", path="2 Evolutionary Control/results2/new",
                                       status="started", updated_utc="2026-12-22",has_evaluations=False)])
        with self.assertRaisesRegex(archive.ArchiveNotReady, "not uploaded|metadata"):
            archive.select_run(inventory)
        with self.assertRaises(archive.ArchiveNotReady):
            archive.select_run(inventory, allow_partial=True)
        inventory.loc[0,"has_evaluations"] = True
        with self.assertRaises(archive.ArchiveNotReady):
            archive.select_run(inventory)
        self.assertEqual(archive.select_run(inventory,allow_partial=True)["run_id"], "new")

    def test_new_started_run_does_not_silently_fall_back_to_older_completed(self):
        inventory = pd.DataFrame([
            dict(run_id="old_light",path="2 Evolutionary Control/results/old_light",status="completed",
                 updated_utc="2026-12-21",has_evaluations=True),
            dict(run_id="new_full",path="2 Evolutionary Control/results2/new_full",status="started",
                 updated_utc="2026-12-22",has_evaluations=False),
        ])
        with self.assertRaisesRegex(archive.ArchiveNotReady,"new_full"):
            archive.select_run(inventory)
        self.assertEqual(archive.select_run(inventory,run_id="old_light")["run_id"],"old_light")

    def test_integer_float_equivalent_protocol_copies_are_accepted(self):
        root = self.clone()
        rows = archive.read_jsonl(root / "protocols.jsonl")
        segment = rows[0]["protocol"]["segments"][0]
        segment["duration_s"] = int(segment["duration_s"])
        segment["coeff"] = [int(value) for value in segment["coeff"]]
        (root / "protocols.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
        rewrite_manifest(root)
        self.assertGreater(len(archive.open_local_archive(root).records),0)

    def test_zip_roundtrip_and_traversal_rejection(self):
        root = Path(tempfile.mkdtemp(dir=self.work.name))
        good = root / "good.zip"
        with zipfile.ZipFile(good,"w") as z:
            for p in self.base.rglob("*"):
                if p.is_file(): z.write(p,"native/"+p.relative_to(self.base).as_posix())
        a = archive.open_zip_archive(good, root / "cache")
        self.assertEqual(a.manifest["run_id"],self.base.name)
        bad = root / "bad.zip"
        with zipfile.ZipFile(bad,"w") as z:
            z.writestr("../escaped.txt",b"should not be written")
        with self.assertRaisesRegex(ValueError,"relative path"):
            archive.open_zip_archive(bad,root / "bad_cache")
        self.assertFalse((root / "escaped.txt").exists())

    def test_zip_symlink_rejected(self):
        root = Path(tempfile.mkdtemp(dir=self.work.name)); path = root / "link.zip"
        info = zipfile.ZipInfo("link");info.create_system = 3;info.external_attr = 0o120777 << 16
        with zipfile.ZipFile(path,"w") as z:
            z.writestr(info,"/tmp/target")
        with self.assertRaisesRegex(ValueError,"Symbolic links"):
            archive.open_zip_archive(path,root / "cache")

    def test_snapshot_pins_raw_reads_to_resolved_commit(self):
        sha = "a"*40; tree = "b"*40
        p = "2 Evolutionary Control/results2/x/manifest.json"
        calls = []
        def fake_http(url,token=None):
            calls.append(url)
            if "/commits/" in url:
                return json.dumps(dict(sha=sha,commit=dict(tree=dict(sha=tree)))).encode()
            if "/git/trees/" in url:
                return json.dumps(dict(truncated=False,tree=[dict(path=p,type="blob"),dict(path=p.replace("manifest.json","evaluations.jsonl"),type="blob")])).encode()
            self.assertIn("/"+sha+"/",url)
            return json.dumps(dict(run_id="x",status="completed",updated_utc="2026-12-22")).encode()
        with patch.object(archive,"_http",fake_http):
            snapshot = archive.GitHubSnapshot(ref="main")
            inventory = snapshot.discover()
        self.assertEqual(snapshot.commit,sha)
        self.assertEqual(inventory.iloc[0]["commit"],sha)
        self.assertEqual(len(calls),3)

    def test_split_artifacts_validate_each_piece(self):
        snapshot = object.__new__(archive.GitHubSnapshot)
        p = "2 Evolutionary Control/results2/x/traces/a.npz"
        content = b"abcdefg"
        parts = [content[:3],content[3:]]
        metadata = dict(original_path="traces/a.npz",original_bytes=len(content),sha256=hashlib.sha256(content).hexdigest(),
                        parts=[dict(path=f"traces/a.npz.part{i:04d}",bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for i,b in enumerate(parts)])
        data = {p+".parts.json":json.dumps(metadata).encode(),p+".part0000":parts[0],p+".part0001":parts[1]}
        snapshot.files = {k:{} for k in data};snapshot.raw = lambda path:data[path]
        self.assertEqual(snapshot.artifact(p),content)
        data[p+".part0001"] = b"bad!"
        with self.assertRaisesRegex(ValueError,"integrity"):
            snapshot.artifact(p)

    def test_physical_and_executed_groups_form_transitive_union(self):
        root = self.clone()
        rows = [r for r in archive.read_rows(root,"evaluations") if r["target_reached"] and r["method"] != "initial"][:3]
        # A~B by physical key, B~C by executed-command key. All must share one group.
        for index,row in enumerate(rows):
            row["physical_program_key"] = "physical_1" if index<2 else "physical_2"
            trace_path = root / row["trace_path"]
            with np.load(trace_path,allow_pickle=False) as z:
                trace = {k:z[k] for k in z.files}
            trace["test_equivalence"] = np.array([1 if index==0 else 2])
            np.savez_compressed(trace_path,**trace)
        write_ledger(root,rows);rewrite_manifest(root)
        a = archive.open_local_archive(root)
        def stub_features(trace,protocol,config):
            return ({"base__duration_min":(trace["t_s"][-1]-trace["t_s"][0])/60},
                    [dict(name="base__duration_min",group="baseline",family="duration",expression="duration",units="min")],{})
        result = archive.build_dataset(a,stub_features,lambda trace:str(trace["test_equivalence"][0]))
        self.assertEqual(len(result["frame"]),1)
        self.assertEqual(result["aliases"].group_id.nunique(),1)


if __name__ == "__main__":
    unittest.main()
