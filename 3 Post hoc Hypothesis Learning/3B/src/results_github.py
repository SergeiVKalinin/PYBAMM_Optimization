"""Incremental GitHub publication and recovery of ShapeNet run files.

The token lookup and HTTP transport follow the project's active_v5/ah_github.py.
Publications are atomic fast-forwards. Only recognized study outputs are included.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


class GitHubExportError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def github_token():
    """Get a notebook-runtime secret without exposing it in outputs."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        from google.colab import userdata
        token = userdata.get("GITHUB_TOKEN")
        return str(token).strip() if token else None
    except (ImportError, KeyError, RuntimeError):
        return None
    except Exception:
        # Colab's SecretNotFoundError and NotebookAccessError are optional types.
        return None


def _request(token, method, route, payload=None, retries=2):
    url = "https://api.github.com/" + route.lstrip("/")
    encoded = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "PyBaMM-Evolutionary-ShapeNet", "X-GitHub-Api-Version": "2022-11-28",
        "Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(url, data=encoded, method=method, headers=headers)
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = response.read()
                return json.loads(data) if data else {}
        except urllib.error.HTTPError as exc:
            content = exc.read()
            try:
                message = json.loads(content).get("message", "GitHub request failed")
            except (ValueError, UnicodeError):
                message = "GitHub request failed"
            message = (str(message).replace(token, "[redacted]") if token else str(message))[:300]
            if exc.code in {429, 500, 502, 503, 504} and attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 8))
                continue
            raise GitHubExportError(f"GitHub HTTP {exc.code} · {message}", status=exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            # A reference update may have succeeded despite a network timeout.
            # Its caller checks the branch before deciding whether to retry.
            if method == "GET" and attempt < retries:
                time.sleep(min(2 ** (attempt + 1), 8))
                continue
            raise GitHubExportError("GitHub network request failed. Local files are preserved.") from None



REPO='SergeiVKalinin/PYBAMM_Optimization'
BASE='3 Post hoc Hypothesis Learning/3B/results_v2'
BRANCH='main'
# Never traverse sideways into the cache, source tree or credential files.
OUTPUT=re.compile(
    r'(?:settings|reuse)\.json|(?:fronts|library|metrics|heldout|stability)\.csv|(?:parity|08_validation)\.png'
    r'|tutorial/(?:history\.json|network\.json|responses\.npz|demo_parameters\.csv|0[1-3]_demo_[a-z_]+\.png)'
    r'|fold_\d+/(?:(?:initial_bank|initial_weights|refit_\d+|weights_\d+)\.json|(?:operations|restart_winners|validation)\.csv)'
    r'|fold_\d+/restart_\d+/(?:generation_\d+\.json|0[4-7]_[a-z_]+\.png|'
    r'(?:best_lineage|candidates|gene_changes|gene_frequency|operator_counts)\.csv)'
    r'|(?:single_bank/)?(?:ga_\d+\.json|(?:bank|descriptors)_\d+\.csv|symbol_run\.json|'
    r'symbol_(?:selected|predictions|metrics|candidates)\.csv|symbol_checkpoints/\d+_(?:D|teacher)_[a-f0-9]{64}\.json)')
def digest(data):
    return hashlib.sha256(data).hexdigest()


def _encode(obj):
    return json.dumps(obj,sort_keys=True,indent=1,allow_nan=False).encode()


def _allowed(root,name):
    p=root/name
    if not OUTPUT.fullmatch(name) or p.resolve()!=p.absolute():
        raise GitHubExportError('Invalid study file or link in run directory.')
    return p


class GitHubRun:
    """Save new and changed study files. A remote run has one immutable configuration."""
    def __init__(self,root,enabled=True):
        self.root=Path(root).resolve()
        self.enabled=enabled
        self.dest=BASE+'/'+self.root.name
        self.remote_url='https://github.com/'+REPO+'/tree/'+BRANCH+'/'+urllib.parse.quote(self.dest)
        if not re.fullmatch(r'[A-Za-z0-9_-]+',self.root.name):
            raise ValueError('Use a simple run name.')
        self.previous={}
        self.remote_hash=None
        self.filecache={}
        self._token=None
        if enabled:
            self._token=github_token()
            if not self._token:
                raise GitHubExportError(
                    'Enable notebook access to GITHUB_TOKEN in Colab Secrets. It needs Contents read/write '
                    'on '+REPO+'. No long training job has been started by this setup cell.')

    def api(self,method,path,payload=None):
        return _request(self._token,method,'repos/'+REPO+'/'+path,payload)

    def _head(self):
        return self.api('GET','git/ref/heads/'+BRANCH)['object']['sha']

    def _manifest(self,head):
        path='contents/'+urllib.parse.quote(self.dest+'/progress.json')+'?ref='+head
        try:
            r=self.api('GET',path)
        except GitHubExportError as exc:
            if exc.status==404:
                return None,None
            raise
        data=base64.b64decode(r['content'])
        return digest(data),json.loads(data)

    def _checked_data(self,meta):
        r=self.api('GET','git/blobs/'+meta['blob'])
        body=base64.b64decode(r['content'])
        if len(body)!=meta['size'] or digest(body)!=meta['sha256']:
            raise GitHubExportError('Remote checkpoint checksum mismatch.')
        return body

    def begin(self):
        """Restore absent files and test real write access before expensive work."""
        if not self.enabled:
            print('GitHub autosave disabled. Checkpoints remain in the configured local folder.')
            return self
        config=json.loads((self.root/'settings.json').read_text())
        head=self._head()
        old_hash,old=self._manifest(head)
        if old is not None:
            if old.get('run')!=self.root.name or old.get('settings')!=config:
                raise GitHubExportError('Different remote settings. Select another RUN_LABEL.')
            self.previous=old['files']
            self.remote_hash=old_hash
            restored=0
            for name,meta in self.previous.items():
                path=_allowed(self.root,name)
                if path.exists():
                    if digest(path.read_bytes())!=meta['sha256'] and (
                        name.endswith('settings.json') or '/generation_' in name or
                        name.endswith('initial_bank.json') or '/refit_' in name):
                        raise GitHubExportError('Incompatible local and remote checkpoints. Change RUN_LABEL.')
                    continue
                body=self._checked_data(meta)
                path.parent.mkdir(exist_ok=True,parents=True)
                tmp=path.with_suffix('.download')
                tmp.write_bytes(body)
                tmp.replace(path)
                restored+=1
            print(f'Restored {restored} files · previous milestone {old["stage"]}')
        else:
            # A folder without our manifest is not an owned run.
            try:
                self.api('GET','contents/'+urllib.parse.quote(self.dest)+'?ref='+head)
            except GitHubExportError as exc:
                if exc.status!=404:
                    raise
            else:
                raise GitHubExportError('Remote folder is occupied without a manifest. Change RUN_LABEL.')
        self.save('setup' if old is None else old['stage'],force_check=True)
        print('GitHub results',self.remote_url)
        return self

    def _scan(self):
        files={}
        changes=[]
        for p in sorted(self.root.rglob('*')):
            name=p.relative_to(self.root).as_posix()
            if p.is_symlink() or not p.is_file() or not OUTPUT.fullmatch(name):
                continue
            _allowed(self.root,name)
            st=p.stat()
            signature=(st.st_size,st.st_mtime_ns)
            cached=self.filecache.get(name)
            if cached and cached[0]==signature and name in self.previous and cached[1]==self.previous[name]['sha256']:
                files[name]=self.previous[name]
                continue
            data=p.read_bytes()
            sha=digest(data)
            self.filecache[name]=(signature,sha)
            old=self.previous.get(name)
            if old and old['sha256']==sha:
                files[name]=old
                continue
            if len(data)>40_000_000:
                raise GitHubExportError('Unexpectedly large output '+name+'. Local copy preserved.')
            # JSON and CSV files can be created directly in a single tree request.
            git_oid=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
            files[name]=dict(blob=git_oid,size=len(data),sha256=sha)
            changes.append((name,data))
        if set(self.previous)-set(files):
            raise GitHubExportError('Missing local study files. Rerun setup to restore them.')
        return files,changes

    def save(self,stage,force_check=False):
        """Publish one atomic commit. Never roll back another writer or use force."""
        if not self.enabled:
            return
        files,changes=self._scan()
        if not changes and not force_check and stage!='complete':
            return
        manifest=dict(run=self.root.name,settings=json.loads((self.root/'settings.json').read_text()),
                      stage=stage,files=files,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                      checkpoint_count=sum('/generation_' in n for n in files))
        encoded=_encode(manifest)
        updates=[]
        budget=2_500_000
        for name,body in changes+[('progress.json',encoded)]:
            entry=dict(path=self.dest+'/'+name,type='blob',mode='100644')
            if name.endswith(('.csv','.json')) and len(body)<min(budget,700000):
                entry['content']=body.decode('utf-8')
                budget-=len(body)
            else:
                payload={'encoding':'base64','content':base64.b64encode(body).decode('ascii')}
                entry['sha']=self.api('POST','git/blobs',payload)['sha']
                if name in files and entry['sha']!=files[name]['blob']:
                    raise GitHubExportError('GitHub blob integrity check failed.')
            updates.append(entry)
        for _ in range(4):
            head=self._head()
            actual,_old=self._manifest(head)
            if actual!=self.remote_hash:
                raise GitHubExportError('Another writer updated this run. Reopen setup or use a different RUN_LABEL.')
            base=self.api('GET','git/commits/'+head)['tree']['sha']
            tree=self.api('POST','git/trees',{'base_tree':base,'tree':updates})['sha']
            commit=self.api('POST','git/commits',dict(message=f'3B {self.root.name} · {stage}',
                                                    tree=tree,parents=[head]))['sha']
            try:
                self.api('PATCH','git/refs/heads/'+BRANCH,{'sha':commit,'force':False})
            except GitHubExportError:
                latest=self._head()
                if latest==head:
                    raise
                if latest!=commit and self._manifest(latest)[0]!=digest(encoded):
                    continue
            verified,_=self._manifest(commit)
            if verified!=digest(encoded):
                raise GitHubExportError('Remote verification failed. The runtime copy is intact.')
            self.remote_hash=verified
            self.previous=files
            print(f'GitHub verified · {stage} · {len(changes)} changed files · {commit[:9]}',flush=True)
            return
        raise GitHubExportError('Repeated concurrent branch updates. Rerun the cell to retry from local checkpoints.')


def save_existing(root):
    """Publish completed files of an original v2 run still in the current runtime."""
    run=GitHubRun(root).begin()
    run.save('existing runtime backup')
    return run.remote_url
