"""Verify and merge an H200 result backup while preserving local conflicts.

Never loads weights, runs models, modifies notebooks, or evaluates predictions.
Existing local configs stay active; server configs are retained as provenance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import time
import zipfile

ALLOWED=('runs','results','checkpoints','configs','data/prepared_100_v1','data/prepared','data/prepared_pilot100')
EXACT={'refinement_dev_v1_screen20.log','dev_confidence_audit_v1.log'}
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def import_results(root,archive,expected,tag='h200_results_import_2026-12-13'):
    root,archive=root.resolve(),archive.resolve()
    assert root.name=='Proyecto_Final_CV'
    actual=sha(archive)
    if actual!=expected:raise ValueError(f'Archive checksum mismatch: {actual}')
    assert tag and '/' not in tag and '..' not in tag
    backup=root/'local_backups'/tag
    backup.mkdir(parents=True,exist_ok=False)
    staged=backup/'incoming';staged.mkdir()
    with zipfile.ZipFile(archive) as z:
        manifest=json.loads(z.read('H200_RESULTS_MANIFEST.json'))
        files=manifest['files'];assert len(files)>0
        assert set(z.namelist())==set(files)|{'H200_RESULTS_MANIFEST.json'}
        for i,(name,record) in enumerate(files.items(),1):
            rel=PurePosixPath(name)
            if rel.is_absolute() or '..' in rel.parts or not (name in EXACT or any(name.startswith(x+'/') for x in ALLOWED)):
                raise ValueError(f'Unsafe or out-of-scope archive member: {name}')
            dest=staged/Path(*rel.parts)
            dest.parent.mkdir(parents=True,exist_ok=True)
            h=hashlib.sha256();count=0
            with z.open(name) as src,dest.open('xb') as dst:
                for b in iter(lambda:src.read(4*1024*1024),b''):
                    dst.write(b);h.update(b);count+=len(b)
            assert count==record['bytes'] and h.hexdigest()==record['sha256'],name
            if i%200==0:print('VERIFIED',i,'/',len(files),flush=True)
    (backup/'H200_RESULTS_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    changes=[]
    for name,record in files.items():
        src=staged/name;dest=root/name
        for parent in (dest,*dest.parents):
            if parent==root.parent:break
            if parent.is_symlink():raise ValueError(f'Local symlink requires inspection: {parent}')
        if dest.is_file() and sha(dest)==record['sha256']:
            src.unlink();action='identical'
        elif name.startswith('configs/') and dest.exists():
            saved=backup/'server_configs'/Path(name).relative_to('configs')
            saved.parent.mkdir(parents=True,exist_ok=True);shutil.move(src,saved)
            action='server_config_preserved_local_config_unchanged'
        else:
            previous=None
            if dest.exists():
                previous=backup/'before_merge'/name
                previous.parent.mkdir(parents=True,exist_ok=True);shutil.move(dest,previous)
            dest.parent.mkdir(parents=True,exist_ok=True)
            os.replace(src,dest)
            action='restored_missing' if previous is None else 'replaced_previous_preserved'
        changes.append({'path':name,'action':action})
    counts={a:sum(r['action']==a for r in changes) for a in sorted({r['action'] for r in changes})}
    report={'status':'merged_verified_results','root':str(root),'archive':str(archive),'archive_sha256':actual,
            'files_verified':len(files),'action_counts':counts,'changes':changes,
            'notebooks_modified':False,'models_executed':False,'evaluation_executed':False,
            'completed_unix':time.time()}
    (backup/'IMPORT_REPORT.json').write_text(json.dumps(report,indent=2))
    print('IMPORT_COMPLETE',json.dumps({k:v for k,v in report.items() if k!='changes'}),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--sha256',required=True)
    p.add_argument('--backup-tag',default='h200_results_import_2026-12-13')
    a=p.parse_args();import_results(a.root,a.archive,a.sha256,a.backup_tag)
