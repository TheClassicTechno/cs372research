"""Local design check only. No generation, uploads or portfolio simulation."""
from pathlib import Path
import hashlib
import json
import sys
from decimal import Decimal
import yaml

ROOT=Path(__file__).resolve().parents[1]
ARMS=('neutral','cap','trigger','both')


def conditions(arm,proposal,revision):
    p,r=map(lambda x: Decimal(str(x)),(proposal,revision))
    if arm not in ARMS or not (p.is_finite() and r.is_finite()) or min(p,r)<0:
        raise ValueError('Missing or invalid condition')
    fired=p>=Decimal('0.10') and r<p*Decimal('0.8')
    return {'extra_revisions':1,'nudge':fired and arm in ('trigger','both'),
            'apply_limit':arm in ('cap','both')}


def respects_limit(proposal,retry):
    """Check shifts from the original proposal in fractional portfolio units."""
    if not proposal or not retry:
        raise ValueError('Missing allocation')
    def weights(values):
        out={k:Decimal(str(v)) for k,v in values.items()}
        if any(not w.is_finite() or w<0 or w>1 for w in out.values()) or abs(sum(out.values())-1)>Decimal('0.000001'):
            raise ValueError('Expected fully invested long-only weights')
        return out
    a,b=weights(proposal),weights(retry)
    changes=[abs(a.get(k,0)-b.get(k,0)) for k in a.keys()|b.keys()]
    return sum(d>0 for d in changes)<=2 and max(changes)<=Decimal('0.05')


def prepare(root):
    rows=json.loads((root/'PACKAGE_MANIFEST.json').read_text())['runs']
    base=[x for x in rows if x['ablation']==7 and x['condition']=='baseline']
    if len(base)!=35 or len({x['scenario'] for x in base})!=35:
        raise ValueError('Incomplete baseline')
    hashes={}
    def load(rel):
        raw=(ROOT/rel).read_bytes()
        hashes[rel]=hashlib.sha256(raw).hexdigest()
        return yaml.safe_load(raw)
    for role in ('technical','macro'):
        for tier in ('standard','enriched_intense'):
            profile=load(f'config/agent_profiles/{role}_{tier}.yaml')
            for parts in profile['system_prompts'].values():
                for part in parts:
                    if part.endswith('.txt'):
                        path='multi_agent/prompts/'+part
                        hashes[path]=hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
    cells=[]
    for row in sorted(base,key=lambda x:x['scenario']):
        name=row['scenario']
        cfg=load('config/scenarios/baseline_sweep/'+name+'.yaml')
        if not cfg.get('tickers') or not cfg.get('invest_quarter'):
            raise ValueError('Missing universe or period')
        metrics=root/row['path']/'rounds/round_001/metrics'
        p,r=[json.loads((metrics/f'js_divergence{s}.json').read_text())['js_divergence']
             for s in ('_propose','')]
        cells.append({'scenario':name,'quarter':cfg['invest_quarter'],
                      'illustrative_only':{arm:conditions(arm,p,r) for arm in ARMS}})
    return {'input_hashes':hashes,'cells':cells}


if __name__=='__main__':
    print(json.dumps(prepare(Path(sys.argv[1])),indent=2))
