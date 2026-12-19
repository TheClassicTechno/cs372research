"""Verify and rescore the original CS372 archive without executing downloaded code."""
import hashlib
import json
import math
from pathlib import Path
from statistics import correlation, mean
import sys

PILLARS = {'logical_validity','evidential_support','alternative_consideration','causal_alignment'}


def score(response):
    values = response['pillar_scores']
    if set(values) != PILLARS or any(type(x) not in (float,int) or not 0 <= x <= 1 for x in values.values()):
        raise ValueError('Bad pillar scores')
    return mean(values.values())


def audit(root):
    manifest = json.loads((root/'PACKAGE_MANIFEST.json').read_text())
    paths = set()
    for item in manifest['files']:
        path = (root/item['path']).resolve()
        if not path.is_relative_to(root.resolve()) or path in paths:
            raise ValueError('Invalid archive path')
        paths.add(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
            raise ValueError('Checksum mismatch')
    if len(paths)!=10970:
        raise ValueError('Unexpected archive size')
    rows = {}
    count = 0
    enriched = 0
    for item in manifest['runs']:
        directory = root/item['path']
        def read(p):
            if p.resolve() not in paths:
                raise ValueError('Unverified record')
            return json.loads(p.read_text())
        m = read(directory/'manifest.json')
        a,b = m['config_paths'][:2]
        key = (Path(b).stem,item['ablation'],'baseline' if 'baseline' in Path(a).name.lower() else 'treatment')
        if (key in rows or key!=(item['scenario'],item['ablation'],item['condition'])
            or directory.parent.name!='vskarich_ablation_'+str(key[1])):
            raise ValueError('Bad panel membership')
        profiles = m['agent_profile_names']
        enriched += bool(profiles) and all(x.endswith('_enriched_intense') for x in profiles.values())
        crit = read(directory/'final/pid_crit_all_rounds.json')[-1]['crit']
        metrics = read(directory/'_dashboard/financial_metrics.json')
        scores=[]
        if set(profiles)!=set(crit['rho_i']):
            raise ValueError('Missing roles')
        for role,saved in crit['rho_i'].items():
            source = directory/'rounds/round_001/CRIT'/role
            p = source/'prompt.txt'
            if p.resolve() not in paths or p.read_text().count('=== USER PROMPT ===')!=1:
                raise ValueError('Unexpected prompt')
            actual=score(read(source/'response.txt'))
            if not math.isclose(actual,saved,abs_tol=1e-8):
                raise ValueError('Score mismatch')
            scores.append(actual)
            count+=1
        rho=crit['rho_bar']
        if abs(mean(scores)-rho)>0.000051:
            raise ValueError('Run mean mismatch')
        row=(rho,metrics['daily_metrics_annualized_sharpe'],metrics['daily_metrics_total_return_pct'])
        if row!=tuple(item[k] for k in ('rho_bar','sharpe','total_return')):
            raise ValueError('Manifest mismatch')
        rows[key]=row
    scenarios={key[0] for key in rows}
    if len(scenarios)!=35 or count!=490 or set(rows)!={(s,a,c) for s in scenarios for a in (7,8,10) for c in ('baseline','treatment')}:
        raise ValueError('Incomplete panel')
    x,y,z=zip(*rows.values())
    return dict(files=len(paths),runs=len(rows),scenarios=len(scenarios),agent_scores=count,
                all_roles_enriched_runs=enriched,sharpe_r=correlation(x,y),return_r=correlation(x,z))


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
