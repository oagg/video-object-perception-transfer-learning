"""Check restored evidence readability without models or metric recomputation."""
from pathlib import Path
import hashlib
import json
import time
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
BACKUP=ROOT/'local_backups/h200_results_import_2026-12-13'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main():
    manifest=json.loads((BACKUP/'H200_RESULTS_MANIFEST.json').read_text())
    files=manifest['files'];checked={'json':0,'video':0,'npz':0};errors=[]
    start=time.time()
    for i,(name,record) in enumerate(files.items(),1):
        p=ROOT/name
        if name.startswith('configs/') and (BACKUP/'server_configs'/p.name).exists():
            p=BACKUP/'server_configs'/p.name
        try:
            assert p.stat().st_size==record['bytes'],'size mismatch'
            if p.suffix=='.json':
                with p.open() as f:json.load(f)
                checked['json']+=1
            elif p.suffix=='.mp4':
                cap=cv2.VideoCapture(str(p))
                try:
                    assert cap.isOpened(),'decoder cannot open video'
                    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));n=0
                    while True:
                        ok,_=cap.read()
                        if not ok:break
                        n+=1
                    assert n>0 and n==expected,f'{n}/{expected} frames decoded'
                finally:cap.release()
                checked['video']+=1
            elif p.suffix=='.npz':
                with np.load(p,allow_pickle=False) as value:
                    for key in value.files:
                        a=value[key]
                        assert a.dtype!=object,'unexpected pickled array'
                checked['npz']+=1
        except Exception as e:errors.append({'path':name,'error':str(e)})
        if i%200==0:print('READABILITY_CHECK',i,'/',len(files),checked,flush=True)
    # Link documented aggregate results to the restored original run metrics.
    snapshots=json.loads((ROOT/'results/observed/final_summary.json').read_text())
    for split,run in [('dev','dev_compare_sam_clip'),('holdout','final_holdout')]:
        value=json.loads((ROOT/'runs/exp100_v1'/run/'metrics.json').read_text())
        scope=json.loads((ROOT/'runs/exp100_v1'/run/'evaluation_scope.json').read_text())
        assert scope['split']==split and not scope['partial_run']
        assert len(scope['video_ids'])==snapshots['splits'][split]['videos']
        annotation=ROOT/'data/prepared_100_v1'/f'{split}.json'
        assert sha(annotation)==scope['annotation_sha256']
        for variant,row in snapshots['splits'][split]['variants'].items():
            assert abs(value['variants'][variant]['video']['AP']-row['AP'])<1e-12
    known={'checkpoints/sam2.1_hiera_base_plus.pt':'a2345aede8715ab1d5d31b4a509fb160c5a4af1970f199d9054ccfb746c004c5',
           'runs/exp100_v1/sam_adapt/best.pt':'ab63654d464a2003e5a83106d59d137d997526849c722e49f86928710ac0803f'}
    assert all(sha(ROOT/name)==digest for name,digest in known.items())
    local_exports={}
    for vid in [17,25,27,30]:
        original=Path.home()/'Downloads'/f'video_{vid}.mp4'
        restored=ROOT/'runs/exp100_v1/final_holdout'/f'video_{vid}.mp4'
        if original.is_file() and restored.is_file():local_exports[str(vid)]=sha(original)==sha(restored)
    report={'status':'readable_and_consistent' if not errors else 'readability_errors_need_review',
            'file_count':len(files),'readability_checked':checked,'errors':errors,
            'dev_videos':418,'holdout_videos':419,'original_run_AP_matches_saved_summary':True,
            'prepared_annotations_match_run_scope_hashes':True,'known_SAM_checkpoint_hashes_match':True,
            'downloads_MP4_identical_to_restored_holdout':local_exports,
            'seconds':round(time.time()-start,1),'models_executed':False,'metrics_recomputed':False}
    (BACKUP/'READABILITY_REPORT.json').write_text(json.dumps(report,indent=2))
    print('READABILITY_COMPLETE',json.dumps(report),flush=True)
    assert not errors,'See READABILITY_REPORT.json'

if __name__=='__main__':main()
