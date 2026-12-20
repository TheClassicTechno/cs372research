"""Mask explicit issuer references. Never send the lookup table to a model."""
import hashlib
import json
import re
import sys
from pathlib import Path

NAMES = dict(line.split(':') for line in """AAPL:Apple
AMD:Advanced Micro Devices
AMT:American Tower
AMZN:Amazon|AWS
AVGO:Broadcom
BAC:Bank of America|BofA
BLK:BlackRock
CAT:Caterpillar
COP:ConocoPhillips|Conoco Phillips
COST:Costco
CVX:Chevron
DAL:Delta Air Lines|Delta Airlines|Delta
DE:Deere
DIS:Disney
GOOG:Alphabet|Google|GOOGL
GS:Goldman Sachs|Goldman
HD:Home Depot
JNJ:Johnson & Johnson|Johnson and Johnson|J&J
JPM:JPMorgan|JP Morgan|J.P. Morgan|JPMorgan Chase
LLY:Eli Lilly|Lilly
META:Meta Platforms|Meta|Facebook|Instagram
MS:Morgan Stanley
MSFT:Microsoft|Azure
NFLX:Netflix
NKE:Nike
NVDA:Nvidia
OXY:Occidental
PFE:Pfizer
PG:Procter & Gamble|Procter and Gamble|P&G
PLD:Prologis
RTX:Raytheon|RTX Corporation
SLB:Schlumberger
TSLA:Tesla
UNH:UnitedHealth|UnitedHealthcare|United Health
WMT:Walmart|Wal-Mart
XOM:Exxon|ExxonMobil|Exxon Mobil""".splitlines())
ALIASES = {a.casefold(): k for k,v in NAMES.items() for a in v.split('|')}
SYMBOLS = {k.casefold(): k for k in NAMES}
# Preserve ordinary words such as "cost" and "de". Require uppercase for tickers.
LEFT, RIGHT = r'(?<![A-Za-z0-9])', r'(?![A-Za-z0-9])'
def pattern(words):
    return '|'.join(map(re.escape, sorted(words, key=len, reverse=True)))

MATCH = re.compile(LEFT+'(?:(?i:'+pattern(ALIASES)+')|'+pattern(NAMES)+')'+RIGHT)
RESERVED = re.compile(r'Asset\d{3}', re.I)

CUES = "iPhone|iPad|App Store|iCloud|MacBook|iOS|YouTube|Android|Prime|TSMC|Intel|Musk|Visa|Boeing|ChatGPT|Windows|Xbox|OpenAI|CUDA|GeForce|Blackwell|Disney+|Hulu|WhatsApp|Reality Labs|Optum|Ozempic|Mounjaro|Jardiance|Paxlovid|Comirnaty|Starlink|Cybertruck|Model Y|Model 3|Supercharger".split('|')
CUE = re.compile(LEFT+'(?:'+pattern(CUES)+')'+RIGHT, re.I)
AUDIT = re.compile(LEFT+'(?:'+'|'.join(map(re.escape, ALIASES))+')'+RIGHT, re.I)

def validate(text, strong=False):
    words = re.findall(r'[A-Za-z0-9]+', text)
    if set(words).intersection(NAMES) or AUDIT.search(text) or (strong and CUE.search(text)):
        raise ValueError('Issuer remains in rendered input')

class Mask:
    def __init__(self, scenario, seed):
        order = sorted(NAMES, key=lambda s: hashlib.sha256(
            json.dumps([scenario, seed, s]).encode()).digest())
        self.encode = {s: f'Asset{i:03d}' for i,s in enumerate(order,1)}
        self.decode = {v:k for k,v in self.encode.items()}
        self.decode['_CASH_'] = '_CASH_'

    def render(self, text, strong=False):
        if RESERVED.search(text):
            raise ValueError('Reserved name in input')
        def replace(match):
            word = match.group().casefold()
            return self.encode[ALIASES.get(word) or SYMBOLS[word]]
        masked = MATCH.sub(replace, text)
        if strong:
            masked = CUE.sub("[REDACTED]", masked)
        validate(masked, strong)
        return masked

    def portfolio(self, weights, universe):
        if not weights or not weights.keys() <= self.decode.keys():
            raise ValueError('Unknown asset or empty portfolio')
        original = {self.decode[k]:v for k,v in weights.items()}
        if not original.keys() <= set(universe):
            raise ValueError('Outside allocation universe')
        return original

def audit(root):
    runs = json.loads((root/'PACKAGE_MANIFEST.json').read_text())['runs']
    base = [x for x in runs if x['ablation']==7 and x['condition']=='baseline']
    if len(base)!=35 or len({x['scenario'] for x in base})!=35:
        raise ValueError('Incomplete baseline')
    seen = set()
    if len(runs)!=210 or len({x['path'] for x in runs})!=210 or any(
        {r['scenario'] for r in runs if r['ablation']==a and r['condition']==c}
        != {r['scenario'] for r in base} for a in (7,8,10) for c in ('baseline','treatment')
    ):
        raise ValueError('Incomplete archive')
    total = 0
    for row in runs:
        folder = root/row['path']
        memo, = folder.rglob('memo.txt')
        prompts = list(folder.rglob('prompt.txt'))
        expected = {7:8,8:12,10:8}[row['ablation']]
        extra = {7:2,8:3,10:1}[row['ablation']] if row['condition']=='treatment' else 0
        total += len(prompts)
        if len(prompts) not in (expected,expected+extra):
            raise ValueError('Unexpected prompt count')
        assets = re.search(r'(?m)^- Allocation universe: (.*)',memo.read_text())[1].split(', ')
        seen.update(assets)
        for seed in (17,29):
            mask = Mask(row['scenario'],seed)
            for path in [memo]+prompts:
                mask.render(path.read_text(), strong=True)
            values = {s:i for i,s in enumerate(assets)}
            if mask.portfolio({mask.render(s):v for s,v in values.items()}, assets)!=values:
                raise ValueError('Round trip failed')
    if seen != set(NAMES)|{'_CASH_'}:
        raise ValueError('Unexpected universe')
    return dict(scenarios=len(base), issuers=len(NAMES), aliases=len(ALIASES), cues=len(CUES),
                memos=len(runs), prompts=total, seeds=[17,29], residual_dictionary_hits=0)

if __name__ == '__main__':
    print(json.dumps(audit(Path(sys.argv[1]))))
