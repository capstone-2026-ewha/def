"""연도별 시점 세기 — 저장소마다 연초 시점(그 해 1월 1일 직전의 메인 브랜치 커밋)을 찍고,
전체 SWE-bench(2,294) 이슈를 자기 연도의 시점에 대조한다. 작업 트리 없이 임시 인덱스로 git apply --check.
분류: 그대로(정답 패치 적용됨) / 고쳐짐(거꾸로 적용됨) / 불일치 / 파일없음.
출력: yearsnap_counts.json, yearsnap_detail.jsonl, 요약 표(stdout)."""
import os, sys, json, subprocess, tempfile, collections
import pandas as pd
import os as _os; RECOSPAN_ROOT = _os.environ.get('RECOSPAN_ROOT') or _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
ROOT=RECOSPAN_ROOT
OUT=f'{ROOT}/results/yearsnap'
REPOS={'astropy/astropy': 'astropy__astropy-12907', 'django/django': 'django__django-11019', 'matplotlib/matplotlib': 'matplotlib__matplotlib-18869', 'mwaskom/seaborn': 'mwaskom__seaborn-2848', 'pallets/flask': 'pallets__flask-4045', 'psf/requests': 'psf__requests-1963', 'pydata/xarray': 'pydata__xarray-3364', 'pylint-dev/pylint': 'pylint-dev__pylint-5859', 'pytest-dev/pytest': 'pytest-dev__pytest-11148', 'scikit-learn/scikit-learn': 'scikit-learn__scikit-learn-10508', 'sphinx-doc/sphinx': 'sphinx-doc__sphinx-10325', 'sympy/sympy': 'sympy__sympy-12419'}
YEARS=range(2015,2024)
df=pd.read_parquet(f'{ROOT}/data/swebench_full/test-00000-of-00001.parquet')
lite=set(json.load(open(f'{ROOT}/data/swebench_lite/gold.json')))
df['year']=df['created_at'].astype(str).str[:4].astype(int)
def git(d,*a,env=None,inp=None):
    return subprocess.run(('git','-C',d)+a,capture_output=True,text=True,errors='ignore',env=env,input=inp)
def patch_files(p):
    return [l.split(' b/',1)[1].strip() for l in p.splitlines() if l.startswith('diff --git ')]
counts={}; det=open(f'{OUT}/yearsnap_detail.jsonl','w')
for repo,clone in REPOS.items():
    d=f'{ROOT}/data/repos/{clone}'
    br='origin/main' if git(d,'rev-parse','--verify','-q','origin/main').returncode==0 else 'origin/master'
    sub=df[df.repo==repo]
    for y in YEARS:
        snap=git(d,'rev-list','-1','--first-parent',f'--before={y}-01-01',br).stdout.strip()
        if not snap: continue
        iss=sub[sub.year==y]
        if len(iss)==0: continue
        idx=tempfile.NamedTemporaryFile(delete=False).name; os.unlink(idx)
        env=dict(os.environ,GIT_INDEX_FILE=idx)
        assert git(d,'read-tree',snap,env=env).returncode==0, (repo,y,snap)
        c=collections.Counter(); c1=collections.Counter(); cl=collections.Counter()
        for _,r in iss.iterrows():
            files=patch_files(r.patch); single=len(files)==1
            exist=all(git(d,'cat-file','-e',f'{snap}:{f}').returncode==0 for f in files)
            if not exist: cls='파일없음'
            elif git(d,'apply','--cached','--check','-',env=env,inp=r.patch).returncode==0: cls='그대로'
            elif git(d,'apply','--cached','--check','-R','-',env=env,inp=r.patch).returncode==0: cls='고쳐짐'
            else: cls='불일치'
            c[cls]+=1
            if single: c1[cls]+=1
            if r.instance_id in lite: cl[cls]+=1
            det.write(json.dumps({'repo':repo,'year':y,'snap':snap,'inst':r.instance_id,'cls':cls,'single':single,'lite':r.instance_id in lite,'nfile':len(files)},ensure_ascii=False)+'\n')
        os.unlink(idx)
        counts[f'{repo.split("/")[-1]}:{y}']={'snap':snap,'n':len(iss),'all':dict(c),'single':dict(c1),'lite':dict(cl)}
        print(f"{repo.split('/')[-1]:13s} {y}  시점 {snap[:8]}  이슈 {len(iss):4d}  그대로 {c['그대로']:4d}  (단일파일 {c1['그대로']:4d}, Lite {cl['그대로']:3d})  고쳐짐 {c['고쳐짐']:3d}  불일치 {c['불일치']:4d}  파일없음 {c['파일없음']:3d}",flush=True)
det.close(); json.dump(counts,open(f'{OUT}/yearsnap_counts.json','w'),ensure_ascii=False,indent=1)
print('저장:',OUT)
