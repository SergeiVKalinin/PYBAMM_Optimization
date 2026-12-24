"""Offline correctness tests for the notebook's GitHub publication workflow.

The fake Git repository implements only the endpoints used by ah_github. No
network requests or remote writes occur. The fixture token is deliberately fake.
"""
from __future__ import annotations

import base64
import copy
import io
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.parse
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'modules'))
import ah_github as export

FAKE_TOKEN='FAKE_TEST_TOKEN_NEVER_USE_FOR_AUTHENTICATION_913'


class FakeGit:
    """Small content-addressed repository with realistic ref-race semantics."""
    def __init__(self, *, race=False, lost_patch_response=False, tamper_manifest=False):
        self.route='repos/example/repository'
        self.blobs={'seed-blob':b'preserve unrelated content\n'}
        self.trees={'base-tree':{'unrelated.txt':'seed-blob',
            '2 Evolutionary Control/current_full_run.json':'seed-blob'}}
        self.commits={'base-commit':{'tree':{'sha':'base-tree'},'parents':[]}}
        self.head='base-commit'; self.calls=[]; self.number=0
        self.race=race; self.race_injected=False
        self.lost_patch_response=lost_patch_response; self.response_lost=False
        self.tamper_manifest=tamper_manifest

    def identifier(self,prefix):
        self.number+=1
        return f'{prefix}-{self.number}'

    def request(self,token,method,route,payload=None,retries=2):
        if token!=FAKE_TOKEN:
            raise AssertionError('Unexpected fixture credential')
        # Deliberately do not retain the authentication argument in audit calls.
        self.calls.append((method,route,copy.deepcopy(payload)))
        plain,_,query=route.partition('?')
        if method=='GET' and plain==self.route:
            return {'archived':False,'permissions':{'push':True}}
        if method=='GET' and plain==self.route+'/git/ref/heads/main':
            return {'object':{'sha':self.head}}
        if method=='GET' and plain.startswith(self.route+'/git/commits/'):
            return copy.deepcopy(self.commits[plain.rsplit('/',1)[-1]])
        if method=='GET' and plain.startswith(self.route+'/contents/'):
            path=urllib.parse.unquote(plain[len(self.route+'/contents/'):])
            ref=urllib.parse.parse_qs(query).get('ref',['main'])[0]
            commit=self.head if ref=='main' else ref
            tree=self.trees[self.commits[commit]['tree']['sha']]
            if path not in tree:
                raise export.GitHubExportError('Not Found',status=404)
            data=self.blobs[tree[path]]
            if self.tamper_manifest and ref!='main' and path.endswith('/manifest.json'):
                data=b'{"tampered": true}'
            return {'content':base64.b64encode(data).decode('ascii'),'encoding':'base64'}
        if method=='POST' and plain==self.route+'/git/blobs':
            assert payload['encoding']=='base64'
            sha=self.identifier('blob')
            self.blobs[sha]=base64.b64decode(payload['content'])
            return {'sha':sha}
        if method=='POST' and plain==self.route+'/git/trees':
            assert 'base_tree' in payload,'Publication must preserve the existing repository tree'
            tree=copy.deepcopy(self.trees[payload['base_tree']])
            for item in payload['tree']:
                assert item['mode']=='100644' and item['type']=='blob'
                assert item['sha'] in self.blobs
                tree[item['path']]=item['sha']
            sha=self.identifier('tree');self.trees[sha]=tree
            return {'sha':sha}
        if method=='POST' and plain==self.route+'/git/commits':
            sha=self.identifier('commit')
            self.commits[sha]={'tree':{'sha':payload['tree']},'parents':list(payload['parents'])}
            return {'sha':sha}
        if method=='PATCH' and plain==self.route+'/git/refs/heads/main':
            if payload.get('force') is not False:
                raise AssertionError('Ref updates must explicitly be non-forced')
            if self.race and not self.race_injected:
                self.race_injected=True
                tree=copy.deepcopy(self.trees[self.commits[self.head]['tree']['sha']])
                tree['concurrent_scientific_result.csv']='seed-blob'
                sha=self.identifier('concurrent-tree');self.trees[sha]=tree
                previous=self.head;self.head=self.identifier('concurrent-commit')
                self.commits[self.head]={'tree':{'sha':sha},'parents':[previous]}
                raise export.GitHubExportError('Update is not a fast forward',status=409)
            desired=payload['sha']
            if self.head not in self.commits[desired]['parents']:
                raise export.GitHubExportError('Update is not a fast forward',status=422)
            self.head=desired
            if self.lost_patch_response and not self.response_lost:
                self.response_lost=True
                raise export.GitHubExportError('GitHub network request failed; local results are preserved.')
            return {'object':{'sha':self.head}}
        raise AssertionError(f'Unexpected fake API request: {method} {route}')

    def paths(self):
        return self.trees[self.commits[self.head]['tree']['sha']]

    def calls_to(self,method,suffix):
        return [c for c in self.calls if c[0]==method and c[1].endswith(suffix)]


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.run=Path(self.temp.name)/'20261222T120000Z_active_light_test'
        self.run.mkdir()
        self.manifest={'run_id':self.run.name,'created_utc':'2026-12-22T12:00:00Z','status':'started'}
        (self.run/'manifest.json').write_text(json.dumps(self.manifest))
        (self.run/'config.json').write_text('{"profile":"LIGHT"}')
        (self.run/'environment.json').write_text('{"python":"fixture"}')
        (self.run/'observations.csv').write_text('candidate_id,damage\nx,0.001\n')
        self.cfg={'github':{'mode':'required','repository':'example/repository','branch':'main',
            'results_path':'4 Hypothesis Based Discovery/results','max_commit_retries':3}}
        self.destination='4 Hypothesis Based Discovery/results/'+self.run.name

    def tearDown(self):
        self.temp.cleanup()

    def publish(self,fake,stage='completed'):
        with patch.object(export,'_request',side_effect=fake.request),patch.object(export,'github_token',return_value=FAKE_TOKEN):
            with redirect_stdout(io.StringIO()) as output:
                result=export.publish_results(self.run,self.cfg,stage)
        self.assertNotIn(FAKE_TOKEN,output.getvalue())
        return result

    def test_preserves_repository_and_verifies_manifest(self):
        fake=FakeGit();result=self.publish(fake)
        self.assertEqual(result['status'],'published')
        self.assertTrue(result['manifest_verified'])
        self.assertEqual(result['commit_sha'],fake.head)
        self.assertEqual(fake.paths()['unrelated.txt'],'seed-blob')
        self.assertEqual(fake.paths()['2 Evolutionary Control/current_full_run.json'],'seed-blob')
        self.assertIn(self.destination+'/observations.csv',fake.paths())
        self.assertTrue(all(call[2]['force'] is False for call in fake.calls_to('PATCH','/git/refs/heads/main')))
        manifests=[c for c in fake.calls if c[0]=='GET' and '/manifest.json?ref=' in urllib.parse.unquote(c[1])]
        self.assertTrue(any(c[1].endswith('?ref='+fake.head) for c in manifests))
        self.assertEqual(fake.blobs[fake.paths()[self.destination+'/manifest.json']],(self.run/'manifest.json').read_bytes())

    def test_unchanged_blob_cache_and_changed_file(self):
        fake=FakeGit();self.publish(fake)
        initial=len(fake.calls_to('POST','/git/blobs'))
        self.assertEqual(initial,4)
        self.publish(fake)
        self.assertEqual(len(fake.calls_to('POST','/git/blobs')),initial)
        (self.run/'observations.csv').write_text('candidate_id,damage\nx,0.001\ny,0.002\n')
        self.publish(fake)
        self.assertEqual(len(fake.calls_to('POST','/git/blobs')),initial+1)
        self.assertNotIn(self.destination+'/.github_blob_cache.json',fake.paths())

    def test_concurrent_branch_change_rebuilds_without_losing_either_run(self):
        fake=FakeGit(race=True);result=self.publish(fake)
        self.assertEqual(result['status'],'published')
        self.assertTrue(fake.race_injected)
        self.assertIn('concurrent_scientific_result.csv',fake.paths())
        self.assertIn(self.destination+'/observations.csv',fake.paths())
        trees=fake.calls_to('POST','/git/trees')
        self.assertEqual(len(trees),2)
        self.assertNotEqual(trees[0][2]['base_tree'],trees[1][2]['base_tree'])
        self.assertEqual(len(fake.calls_to('PATCH','/git/refs/heads/main')),2)

    def test_lost_patch_response_is_verified_without_duplicate_commit(self):
        fake=FakeGit(lost_patch_response=True);result=self.publish(fake)
        self.assertTrue(result['manifest_verified'])
        self.assertEqual(len(fake.calls_to('POST','/git/commits')),1)
        self.assertEqual(len(fake.calls_to('PATCH','/git/refs/heads/main')),1)

    def test_mismatched_remote_manifest_is_not_reported_as_success(self):
        fake=FakeGit(tamper_manifest=True)
        with self.assertRaisesRegex(export.GitHubExportError,'manifest differs'):
            self.publish(fake)
        self.assertTrue((self.run/'observations.csv').exists())

    def test_credentials_never_enter_artifacts_receipts_or_payloads(self):
        fake=FakeGit();result=self.publish(fake)
        self.assertNotIn(FAKE_TOKEN,json.dumps(result))
        self.assertNotIn(FAKE_TOKEN,json.dumps(fake.calls))
        for path in self.run.rglob('*'):
            if path.is_file(): self.assertNotIn(FAKE_TOKEN.encode(),path.read_bytes())
        for blob in fake.blobs.values(): self.assertNotIn(FAKE_TOKEN.encode(),blob)

    def test_required_preflight_without_secret_aborts_before_expensive_work(self):
        expensive_started=[]
        with patch.object(export,'github_token',return_value=None),patch.object(export,'_request') as request:
            with self.assertRaisesRegex(export.GitHubExportError,'GITHUB_TOKEN'):
                export.preflight_publish(self.run,self.cfg)
                expensive_started.append(True)
        self.assertFalse(expensive_started)
        request.assert_not_called()

    def test_preflight_only_publishes_small_run_identity_bundle(self):
        fake=FakeGit();result=self.publish(fake,stage='started')
        self.assertEqual(result['published_files'],3)
        self.assertNotIn(self.destination+'/observations.csv',fake.paths())
        self.assertIn(self.destination+'/manifest.json',fake.paths())

    def test_errors_redact_secret_and_keep_local_observations(self):
        cfg=copy.deepcopy(self.cfg);cfg['github']['mode']='auto'
        with patch.object(export,'github_token',return_value=FAKE_TOKEN),patch.object(export,'_request',side_effect=RuntimeError('fixture error '+FAKE_TOKEN)):
            with redirect_stdout(io.StringIO()) as output:
                result=export.publish_results(self.run,cfg)
        self.assertEqual(result['status'],'failed')
        self.assertNotIn(FAKE_TOKEN,json.dumps(result)+output.getvalue())
        self.assertIn('[redacted]',result['error'])
        self.assertTrue((self.run/'observations.csv').exists())

    def test_http_error_redacts_secret_in_server_message(self):
        body=io.BytesIO(json.dumps({'message':'Denied '+FAKE_TOKEN}).encode())
        error=urllib.error.HTTPError('https://api.github.com/fixture',401,'Unauthorized',{},body)
        with patch.object(export.urllib.request,'urlopen',side_effect=error):
            with self.assertRaises(export.GitHubExportError) as caught:
                export._request(FAKE_TOKEN,'GET','repos/example/repository')
        self.assertNotIn(FAKE_TOKEN,str(caught.exception))
        self.assertEqual(caught.exception.status,401)


if __name__=='__main__':
    unittest.main(verbosity=2)

