"""Exercise incremental saving and conflict checks without network or credentials."""
import base64
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.parse import unquote
import results_github as gh


class FakeRemote:
    def __init__(self):
        self.files={'other.txt':b'untouched'}
        self.blobs={}
        self.head='c0'
        self.commits=0
        self.race=False
    def store(self,data):
        sha=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        self.blobs[sha]=data
        return sha
    def request(self,token,method,route,payload=None,retries=2):
        path=unquote(route.removeprefix('repos/'+gh.REPO+'/'))
        if path.startswith('git/ref/'):
            return {'object':{'sha':self.head}}
        if path.startswith('contents/'):
            name=path[9:].split('?')[0]
            if name not in self.files:
                raise gh.GitHubExportError('missing',404)
            return {'content':base64.b64encode(self.files[name])}
        if path.startswith('git/blobs/'):
            return {'content':base64.b64encode(self.blobs[path.split('/')[-1]])}
        if path=='git/blobs':
            return {'sha':self.store(base64.b64decode(payload['content']))}
        if path.startswith('git/commits/'):
            return {'tree':{'sha':'tree'+self.head}}
        if path=='git/trees':
            assert payload['base_tree']=='tree'+self.head
            self.updates={}
            for item in payload['tree']:
                if 'content' in item:
                    raw=item['content'].encode()
                    self.store(raw)
                else:
                    raw=self.blobs[item['sha']]
                self.updates[item['path']]=raw
            return {'sha':'t'}
        if path=='git/commits':
            assert payload['parents']==[self.head]
            self.commits+=1
            return {'sha':'c'+str(self.commits)}
        if path.startswith('git/refs/'):
            assert not payload['force']
            if self.race:
                self.head='unrelated'
                self.race=False
                raise gh.GitHubExportError('conflict',422)
            self.files.update(self.updates)
            self.head=payload['sha']
            return {}
        raise AssertionError((method,path))


class TestPublish(unittest.TestCase):
    def test_publish_resume_and_race(self):
        remote=FakeRemote()
        with TemporaryDirectory() as base,patch.object(gh,'github_token',return_value='fixture'),patch.object(gh,'_request',remote.request):
            a=Path(base)/'machine1/medium_light_771_run01'
            b=Path(base)/'machine2/medium_light_771_run01'
            for root in (a,b):
                root.mkdir(parents=True)
                (root/'settings.json').write_text('{"mode":"medium"}')
            (a/'passwords.csv').write_text('excluded')
            (a/'auth.json').write_text('excluded')
            run=gh.GitHubRun(a).begin()
            self.assertEqual(set(run.previous),{'settings.json'})
            sub=a/'fold_67890/restart_00'
            sub.mkdir(parents=True)
            (sub/'generation_000.json').write_text('{"generation":0}')
            (sub/'pending.json').write_text('excluded')
            remote.race=True
            run.save('generation 1')
            self.assertEqual(len(remote.updates),2)
            (a/'bank_67890.csv').write_bytes(b'x'*900001)
            (a/'parity.png').write_bytes(b'plot data')
            run.save('complete')
            self.assertEqual(len(remote.updates),3)
            self.assertEqual(remote.files['other.txt'],b'untouched')
            mirror=gh.GitHubRun(b).begin()
            for path in mirror.previous:
                self.assertEqual((a/path).read_bytes(),(b/path).read_bytes())
            self.assertEqual(len(mirror.previous),4)
            (b/'settings.json').write_text('{"mode":"full"}')
            with self.assertRaises(gh.GitHubExportError):
                gh.GitHubRun(b).begin()
            remote.files[run.dest+'/progress.json']=b'{}'
            (a/'metrics.csv').write_text('score')
            with self.assertRaises(gh.GitHubExportError):
                run.save('conflict')
    def test_off_and_missing_token(self):
        with TemporaryDirectory() as tmp,patch.object(gh,'github_token',return_value=None):
            with self.assertRaises(gh.GitHubExportError):
                gh.GitHubRun(tmp)
            gh.GitHubRun(tmp,False).begin().save('local')


if __name__=='__main__':
    unittest.main()
