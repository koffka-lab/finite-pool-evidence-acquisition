"""Resolve references after moving complete branches between the documents."""
from pathlib import Path
import re,json
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1]; M=ROOT/'manuscript'
INPUT=re.compile(r'\\input\{([^}]+)\}');LABEL=re.compile(r'\\label\{([^}]+)\}');REF=re.compile(r'\\(eqref|ref|autoref)\{([^}]+)\}')
def closure(start):
    out={}
    def visit(n):
        if n in out or n=='preamble':return
        s=(M/(n+'.tex')).read_text();out[n]=s
        for q in INPUT.findall(s):visit(q)
    visit(start);return out
def occurrences(start):
    found=[]
    def visit(n,stack):
        if n in stack:raise ValueError('Cyclic TeX input: '+n)
        if n=='preamble':return
        found.append(n)
        for child in INPUT.findall((M/(n+'.tex')).read_text()):visit(child,stack+(n,))
    visit(start,())
    return found
def labels(files):
    d=defaultdict(list)
    for name,text in files.items():
        for lab in LABEL.findall(text):d[lab].append(name)
    return dict(d)
def main():
    docs={'main':closure('manuscript'),'supplement':closure('supplement')};labs={k:labels(v) for k,v in docs.items()}
    expanded={}
    for kind,start in (('main','manuscript'),('supplement','supplement')):
        seen=defaultdict(list)
        for n in occurrences(start):
            for lab in LABEL.findall((M/(n+'.tex')).read_text()):seen[lab].append(n)
        expanded[kind]=dict(seen)
    duplicates={k:{lab:src for lab,src in v.items() if len(src)>1} for k,v in expanded.items()}
    if any(duplicates.values()):raise ValueError(f'Duplicate labels: {duplicates}')
    updates=[];unresolved=[]
    for kind,files in docs.items():
        own=labs[kind];other=labs['supplement' if kind=='main' else 'main'];prefix='S-' if kind=='main' else 'main-'
        for name,text in files.items():
            def fix(mt):
                label=mt[2];bare=label
                for pfx in ('S-','main-'):
                    if bare.startswith(pfx):bare=bare[len(pfx):];break
                if label in own:target=label
                elif label.startswith(prefix) and bare in other:target=prefix+bare
                elif bare in own:target=bare
                elif bare in other:target=prefix+bare
                else:
                    target=label;unresolved.append({'document':kind,'file':name,'label':label})
                return '\\'+mt[1]+'{'+target+'}'
            changed=REF.sub(fix,text)
            if changed!=text:(M/(name+'.tex')).write_text(changed);updates.append(name)
    receipt={'updated_files':updates,'unresolved_references':unresolved,'labels':{k:len(v) for k,v in labs.items()},'duplicate_labels':duplicates}
    (ROOT/'novelty/cross_reference_check.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':main()
