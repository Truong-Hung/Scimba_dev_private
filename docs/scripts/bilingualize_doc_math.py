"""Make doc_math pages bilingual. Usage: apply.py <doc_math folder> <translation folder>
Translation files: <page>.fr with lines '#N french inner html' (N = segment number from seg.py)."""
import re,sys,os,glob
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from seg import segments
CSS='''/* lang-toggle:begin */
html[data-lang="fr"] [lang="en"]{display:none!important}
html:not([data-lang="fr"]) [lang="fr"]{display:none!important}
.wrap{position:relative}
.langsw{position:absolute;top:30px;right:0;display:inline-flex;border:1px solid var(--line);border-radius:999px;overflow:hidden;background:var(--panel)}
.langsw button{font:500 12px/1 "IBM Plex Sans",system-ui,sans-serif;letter-spacing:.06em;color:var(--ink-2);background:transparent;border:0;padding:6px 11px;cursor:pointer}
.langsw button:hover{color:var(--ink)}
.langsw button:focus-visible{outline:2px solid var(--accent);outline-offset:-2px}
.langsw button[aria-pressed="true"]{background:var(--accent);color:var(--bg)}
html[data-lang="fr"] .code-ref::before{content:"Dans le code"}
html[data-lang="fr"] .warn::before{content:"Remarque"}
header{padding-right:96px}
@media (max-width:520px){.langsw{top:12px}header{padding-right:0;padding-top:34px}}
/* lang-toggle:end */
'''
JS='''<script>
/* lang-toggle:begin */
(function(){
  var K="scimba-doc-lang",d=document.documentElement,l="en";
  try{l=localStorage.getItem(K)==="fr"?"fr":"en"}catch(e){}
  function set(v,save){
    d.setAttribute("data-lang",v);d.setAttribute("lang",v);
    var m=document.querySelector('meta[name="title-fr"]');
    if(!document.querySelector("title[data-en]")){var t=document.querySelector("title");if(t)t.setAttribute("data-en",t.textContent)}
    var t=document.querySelector("title");
    if(t)t.textContent=(v==="fr"&&m)?m.content:t.getAttribute("data-en");
    var b=document.querySelectorAll(".langsw button");
    for(var i=0;i<b.length;i++)b[i].setAttribute("aria-pressed",b[i].getAttribute("data-set-lang")===v?"true":"false");
    if(save){try{localStorage.setItem(K,v)}catch(e){}}
  }
  set(l,false);
  document.addEventListener("DOMContentLoaded",function(){set(l,false)});
  document.addEventListener("click",function(e){
    var b=e.target.closest&&e.target.closest("[data-set-lang]");
    if(b){l=b.getAttribute("data-set-lang");set(l,true)}
  });
  window.addEventListener("storage",function(e){if(e.key===K){l=e.newValue==="fr"?"fr":"en";set(l,false)}});
})();
/* lang-toggle:end */
</script>
'''
BTN='<div class="langsw" role="group" aria-label="Language / Langue"><button type="button" data-set-lang="en" aria-pressed="true">EN</button><button type="button" data-set-lang="fr" aria-pressed="false">FR</button></div>\n'
TITLES={'rom/index':'Documentation mathématique du ROM','mapping/index':'Documentation mathématique du mapping','01_patch_mappings':'Applications de patch','02_macro_meshes':'Macro-maillages','03_bsplines':'Géométrie B-spline','04_fitting_gluing':'Ajustement et recollement de splines','05_field_spaces':'Espaces de champs','01_reduced_bases':'Bases réduites','02_basis_construction':'Construction des bases réduites','03_hyper_reduction':'Hyper-réduction','04_reduced_models':'Modèles réduits','05_nonlinear_models':'Modèles réduits non linéaires'}
def parse(path):
    d={};cur=None
    if not os.path.exists(path): return d
    for line in open(path).read().split('\n'):
        m=re.match(r'#(\d+) (.*)$',line)
        if m: cur=int(m.group(1)); d[cur]=m.group(2)
        elif cur is not None and line.strip(): d[cur]+='\n'+line
    return d
def read_titles(tdir):
    """French page titles from <tdir>/titles.txt, lines 'page<TAB>title'."""
    path=os.path.join(tdir,'titles.txt'); d={}
    if os.path.exists(path):
        for line in open(path).read().split('\n'):
            if '\t' in line:
                n,t=line.split('\t',1); d[n.strip().removesuffix('.html')]=t.strip()
    return d
def main(folder,tdir):
    pages=sorted(glob.glob(folder+'/*.html'))
    names=[os.path.basename(p)[:-5] for p in pages]
    titles=read_titles(tdir)
    tr={n:parse(os.path.join(tdir,n+'.fr')) for n in names}
    texts={n:open(p).read() for n,p in zip(names,pages)}
    segs={n:segments(texts[n]) for n in names}
    gmap={}
    for n in names:
        for i,s in enumerate(segs[n]):
            if i in tr[n]: gmap.setdefault(s[5],tr[n][i])
    for n,p in zip(names,pages):
        t=texts[n]
        if 'lang-toggle:begin' in t: print('already done',n); continue
        out=[];pos=0;missing=[]
        for i,(s,e,ie,iee,kind,inner) in enumerate(segs[n]):
            fr=tr[n].get(i) or gmap.get(inner)
            if not fr: missing.append((i,inner[:60])); continue
            out.append(t[pos:s]); pos=e
            elem=t[s:e]
            if kind in('cell',):
                out.append(t[s:ie]+f'<span lang="en">{inner}</span><span lang="fr">{fr}</span>'+t[iee:e])
            else:
                om=re.match(r'<(\w+)',elem); tag=om.group(1)
                open_en=re.sub(r'^<'+tag,'<'+tag+' lang="en"',t[s:ie],1)
                open_fr=re.sub(r'^<'+tag+r'(\s+id="[^"]*")?','<'+tag+' lang="fr"',t[s:ie],1)
                open_fr=re.sub(r'\s+id="[^"]*"','',open_fr)
                close=t[iee:e]
                out.append(open_en+inner+close+'\n'+open_fr+fr+close)
        out.append(t[pos:]); t=''.join(out)
        # layout spans (manual) in page 01
        t=t.replace('<span class="c1">space 0 (velocity, n₀·k₀ entries)</span><span class="c3">space 1 (pressure, n₁ entries)</span>',
         '<span class="c1"><span lang="en">space 0 (velocity, n₀·k₀ entries)</span><span lang="fr">espace 0 (vitesse, n₀·k₀ entrées)</span></span><span class="c3"><span lang="en">space 1 (pressure, n₁ entries)</span><span lang="fr">espace 1 (pression, n₁ entrées)</span></span>')
        t=t.replace('</style>\n','</style>\n',1)
        t=t.replace('</style>',CSS+'</style>',1)
        t=t.replace('<script>\nwindow.MathJax',JS+'<script>\nwindow.MathJax',1) if '<script>\nwindow.MathJax' in t else t.replace('</style>\n','</style>\n'+JS,1)
        module=os.path.basename(os.path.dirname(os.path.abspath(folder)))
        t=t.replace('<title>','<meta name="title-fr" content="'+(titles.get(n) or TITLES.get(module+'/'+n,TITLES.get(n)))+'">\n<title>',1)
        t=t.replace('<header>\n','<header>\n'+BTN,1)
        assert 'langsw' in t.split('<header>')[1][:400], n
        open(p,'w').write(t)
        print(n,len(segs[n]),'segments, missing',len(missing))
        for m in missing: print('   MISSING',m)
if __name__=='__main__':
    main(sys.argv[1],sys.argv[2])
