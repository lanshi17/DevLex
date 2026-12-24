"""Merge Qwen4 slang output into enriched v3 candidate catalog and validate."""
from __future__ import annotations
import argparse, json
from collections import Counter
from pathlib import Path
from devlex_ml.catalog import load_concepts

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--catalog-dir',default='data/concepts_v3_candidates/catalog_enriched')
    ap.add_argument('--slang-file',required=True)
    ap.add_argument('--manifest',default='data/concepts_v3_candidates/enrichment_manifest.json')
    args=ap.parse_args()
    slang={}; slang_meta={}
    for line in Path(args.slang_file).read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        try:
            r=json.loads(line); vals=[str(x).strip() for x in r.get('slang',[]) if str(x).strip()]
            if vals:
                slang[r['key']]=vals
                slang_meta[r['key']]={'source': r.get('source') or 'Qwen4-35B-A3B (v3 candidate enrichment)', 'fallback': bool(r.get('fallback'))}
        except Exception: pass
    base=Path(args.catalog_dir); files=sorted(base.glob('*.json'))
    by_domain={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in files}
    filled=0; missing=[]
    for domain,rows in by_domain.items():
        for c in rows:
            if c.get('status')!='web_extracted_candidate': continue
            key=f"{domain}|{c['concept_id']}"
            vals=slang.get(key)
            if vals:
                meta=slang_meta.get(key,{})
                src=meta.get('source','Qwen4-35B-A3B (v3 candidate enrichment)')
                c['slang']=vals
                c['slang_records']=[{'expr':v,'register':'community_slang','source':src,'recorded_at':'2026-12'} for v in vals]
                c['slang_source']='template_fallback' if meta.get('fallback') else 'Qwen4-35B-A3B'
                filled+=1
            elif c.get('slang'):
                filled+=1
            else:
                missing.append(key)
            if not c.get('aliases'):
                fallback = str(c.get('chinese_term') or c.get('canonical_term') or '').strip()
                if fallback:
                    c['aliases'] = [fallback]
        (base/f'{domain}.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    validated=load_concepts(base)
    stats={f:{'total':len(rows),'candidates':sum(1 for c in rows if c.get('status')=='web_extracted_candidate'),'with_chinese':sum(1 for c in rows if str(c.get('chinese_term') or '').strip()),'with_slang':sum(1 for c in rows if c.get('slang')),'with_aliases':sum(1 for c in rows if c.get('aliases')),'with_related':sum(1 for c in rows if c.get('related_terms')),'with_confusable':sum(1 for c in rows if c.get('confusable_terms')),'with_disambiguation':sum(1 for c in rows if c.get('disambiguation')),'with_keywords':sum(1 for c in rows if c.get('search_keywords'))} for f,rows in by_domain.items()}
    manifest={'total':len(validated),'validated':True,'slang_entries_loaded':len(slang),'candidates_with_slang':filled,'candidates_missing_slang':len(missing),'slang_qwen4':sum(1 for v in slang_meta.values() if not v.get('fallback')),'slang_template_fallback':sum(1 for v in slang_meta.values() if v.get('fallback')),'domains':stats}
    Path(args.manifest).write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps(manifest,indent=2,ensure_ascii=False))
    if missing: print('missing slang sample',missing[:20])
if __name__=='__main__': main()
