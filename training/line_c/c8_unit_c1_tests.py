"""C-1 synthetic gate regression. Only C0 protocol files read from real repo."""
import argparse, copy, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from datetime import datetime, timezone, timedelta
import c8_authorization as A


def main(repo,out):
    out.mkdir(parents=True,exist_ok=False)
    proto = A.load_protocol_identity(repo)
    results=[]
    def check(name,fn,expected=None):
        try:
            fn()
            actual='accepted'; passed=expected is None
        except Exception as e:
            actual=f'{type(e).__name__}: {e}'
            passed=expected is not None and isinstance(e,A.AuthError) and expected in str(e)
        results.append(dict(case=name,expected=expected or 'accepted',actual=actual,passed=passed))
    with tempfile.TemporaryDirectory(prefix='c8-c1-synthetic-') as td:
        base=Path(td)
        def fixture(name):
            root=base/name; root.mkdir(); (root/'SYNTHETIC_TEST_ONLY').touch()
            p=root/'runs/LINE-C-C0-PROTOCOL-FINAL'; p.mkdir(parents=True)
            for f in ('FREEZE.json','experiment_matrix.csv'):
                shutil.copyfile(repo/'runs/LINE-C-C0-PROTOCOL-FINAL'/f,p/f)
            assets=root/'assets'; assets.mkdir()
            entries=[]
            def add(name,content,role,eid=None):
                p=assets/name;p.write_bytes(content)
                row=dict(path=name,sha256=A.sha256_file(p),bytes=p.stat().st_size,role=role)
                if eid: row.update(experiment_id=eid,trainable_params=proto['params'][eid])
                entries.append(row)
            for eid in proto['trained']:
                add(eid+'.pt',eid.encode(),'checkpoint',eid)
                add(eid+'.json',json.dumps(dict(experiment_id=eid,params=proto['params'][eid])).encode(),'config',eid)
            add('thresholds.json',b'{}','threshold_registry');add('split.npz',b'synthetic','data_dependency')
            now=datetime.now(timezone.utc)
            fz=dict(schema=A.FREEZE_SCHEMA,status='FROZEN',synthetic=True,protocol_sha256=A.PROTOCOL_SHA,matrix_sha256=A.MATRIX_SHA,created_at=(now-timedelta(minutes=2)).isoformat(),ids={k:proto[k] for k in ('trained','c8','excluded')},assets=entries)
            fp=assets/'freeze.json';fp.write_text(json.dumps(fz),encoding='utf-8')
            op=root/'out'; ap=dict(schema=A.APPROVAL_SCHEMA,approved_by='SYNTHETIC_TEST_ONLY',synthetic=True,scope=A.SCOPE,approved_at=(now-timedelta(minutes=1)).isoformat(),freeze_sha256=A.sha256_file(fp),output_dir=str(op))
            af=assets/'approval.json';af.write_text(json.dumps(ap),encoding='utf-8')
            return root,assets,fz,fp,ap,af,op
        root,assets,fz,fp,ap,af,op=fixture('main')
        def vf(**kw):return A.validate_freeze(dict(fz,**kw),proto,assets)
        def va(**kw):return A.validate_approval(dict(ap,**kw),fp,op,True)
        def claim():return A.authorize_and_claim(root,fp,af,op,synthetic=True)
        check('valid freeze and approval',lambda:(vf(),va()))
        # Missing approval is an expected OS error, checked by exact type separately.
        try:A.authorize_and_claim(root,fp,assets/'missing.json',op,synthetic=True)
        except FileNotFoundError as e:results.append(dict(case='missing approval',expected='FileNotFoundError',actual=type(e).__name__,passed=True))
        else:results.append(dict(case='missing approval',passed=False))
        for name,kw,msg in [
            ('empty approver',{'approved_by':' '},'approved_by'),('null approver',{'approved_by':None},'approved_by'),
            ('invalid time',{'approved_at':'bad'},'not a valid ISO'),('no timezone',{'approved_at':'2020-01-01T00:00:00'},'timezone'),
            ('early approval',{'approved_at':'2000-01-01T00:00:00Z'},'outside freeze-to-now'),('future approval',{'approved_at':'2099-01-01T00:00:00Z'},'outside freeze-to-now'),
            ('wrong binding',{'freeze_sha256':'0'*64},'not bound'),('nonboolean synthetic',{'synthetic':'false'},'boolean'),('real approval in synthetic namespace',{'synthetic':False},'synthetic-only')]:
            check(name,lambda kw=kw:va(**kw),msg)
        check('future freeze',lambda:vf(created_at='2099-01-01T00:00:00Z'),'future freeze')
        check('candidate',lambda:vf(status='CANDIDATE'),'not FROZEN')
        for k in ('trained','c8','excluded'):
            ids=copy.deepcopy(fz['ids']);ids[k]=['fake'+str(i) for i in range(len(ids[k]))] if k=='trained' else ids[k][:-1]
            check('wrong '+k,lambda ids=ids:vf(ids=ids),'authoritative set')
        rows=fz['assets']
        check('only one checkpoint',lambda:vf(assets=rows[:1]),'incomplete')
        check('missing role',lambda:vf(assets=rows[:-1]),'required dependency')
        check('empty assets',lambda:vf(assets=[]),'empty')
        check('nested map rejected',lambda:vf(assets={'models':rows,'nested':{'missing':'0'*64}}),'unsupported')
        check('duplicate path',lambda:vf(assets=rows+[rows[0]]),'duplicate asset path')
        for role in ('checkpoint','config','threshold_registry'):
            a=next(r for r in rows if r['role']==role); p=assets/a['path']; old=p.read_bytes();p.write_bytes(b'X'+old[1:]);check(role+' sha',vf,'sha mismatch');p.write_bytes(old)
        a=next(r for r in rows if r['role']=='config');p=assets/a['path'];old=p.read_bytes();p.write_text('{"experiment_id":"FAKE","params":1}',encoding='utf-8'); altered=copy.deepcopy(rows);b=next(r for r in altered if r['path']==a['path']);b.update(sha256=A.sha256_file(p),bytes=p.stat().st_size);check('wrong config with valid sha',lambda:vf(assets=altered),'config identity');p.write_bytes(old)
        p=assets/'split.npz';old=p.read_bytes();p.unlink();check('missing dependency file',vf,'asset missing');p.write_bytes(old)
        check('path escape',lambda:A.verify_assets([dict(rows[0],path='../escape')],assets),'path escape')
        check('absolute path',lambda:A.verify_assets([dict(rows[0],path=str(assets/rows[0]['path']))],assets),'absolute path')
        try:(assets/'outside-link').symlink_to(base, target_is_directory=True)
        except OSError as e:results.append(dict(case='symlink escape',expected='path escapes root',actual=str(e),passed=None))
        else:check('symlink escape',lambda:A.verify_assets([dict(rows[0],path='outside-link/none')],assets),'path escapes root')
        dup=assets/'dup.json';dup.write_text('{"a":1,"a":2}');check('duplicate JSON',lambda:A.load_json_strict(dup),'duplicate json key')
        mp=root/'runs/LINE-C-C0-PROTOCOL-FINAL/experiment_matrix.csv';old=mp.read_bytes();mp.write_bytes(old+b'\n');check('matrix SHA',lambda:A.load_protocol_identity(root),'matrix sha mismatch');mp.write_bytes(old)
        check('real entry disabled',lambda:A.authorize_and_claim(root,fp,af,op),'real execution disabled')
        check('no lock state',lambda:A.transition(root,op,'STARTED'),'lock missing')
        op.mkdir();check('existing output',claim,'output dir exists');op.rmdir()
        check('unified claim',claim)
        alt=root/'alternate';ap2=dict(ap,output_dir=str(alt));af2=assets/'approval2.json';af2.write_text(json.dumps(ap2));check('changed output second claim',lambda:A.authorize_and_claim(root,fp,af2,alt,synthetic=True),'already claimed')
        check('skip state',lambda:A.transition(root,op,'STATS_COMPLETE'),'illegal transition')
        state=op/'state.json';old=state.read_bytes();state.write_text('{}');check('empty state',lambda:A.transition(root,op,'PREDICTIONS_COMPLETE'),'invalid execution state');state.write_bytes(old)
        check('prediction complete',lambda:A.transition(root,op,'PREDICTIONS_COMPLETE'))
        check('reverse transition',lambda:A.transition(root,op,'STARTED'),'illegal transition')
        check('stats complete',lambda:A.transition(root,op,'STATS_COMPLETE'));check('completed',lambda:A.transition(root,op,'COMPLETED'));check('terminal',lambda:A.transition(root,op,'STARTED'),'terminal')
        (out/'completed_state.json').write_bytes(state.read_bytes())
        r,_,_,f,_,a,o=fixture('failure');A.authorize_and_claim(r,f,a,o,synthetic=True);check('failed state',lambda:A.transition(r,o,'FAILED','synthetic failure'));check('failed restart',lambda:A.transition(r,o,'STARTED'),'terminal')
        r,_,_,f,_,a,o=fixture('init_failure');orig=A.prepare_output_root
        def inject(_):raise A.AuthError('injected init failure')
        A.prepare_output_root=inject
        try:check('initialization failure',lambda:A.authorize_and_claim(r,f,a,o,synthetic=True),'injected init failure')
        finally:A.prepare_output_root=orig
        check('retry after init failure',lambda:A.authorize_and_claim(r,f,a,o,synthetic=True),'already claimed')
        (out/'init_failure.json').write_bytes((r/'.c8-synthetic-init-failure.json').read_bytes())
        r,_,_,f,_,a,o=fixture('concurrent')
        code="import sys; from pathlib import Path; import c8_authorization as A\ntry: A.authorize_and_claim(*map(Path,sys.argv[1:]),synthetic=True); print('ok')\nexcept A.AuthError as e:\n if 'already claimed' not in str(e) and 'output dir exists' not in str(e): raise\n print('rejected:',e)"
        ps=[subprocess.Popen([sys.executable,'-c',code,*map(str,(r,f,a,o))],cwd=Path(__file__).parent,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) for _ in range(2)]
        got=[dict(stdout=x[0].strip(),stderr=x[1].strip(),returncode=p.returncode) for p in ps for x in [p.communicate(timeout=120)]]
        passed=all(x['returncode']==0 for x in got) and sum(x['stdout']=='ok' for x in got)==1 and sum(x['stdout'].startswith('rejected:') for x in got)==1
        results.append(dict(case='concurrent unified entry',expected='one success one rejection',actual=got,passed=passed))
    report=dict(n=len(results),n_pass=sum(x['passed'] is True for x in results),n_skipped=sum(x['passed'] is None for x in results),results=results,source_sha256=A.sha256_file(Path(A.__file__)),protocol_sha256=A.PROTOCOL_SHA,matrix_sha256=A.MATRIX_SHA)
    report['status']='PASS' if all(x['passed'] is not False for x in results) else 'FAIL'
    (out/'authorization_tests.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='results'},indent=2));return int(report['status']!='PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();sys.exit(main(a.repo.resolve(),a.out.resolve()))
