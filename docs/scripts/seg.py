import re,sys,json
TAG=re.compile(r'<(/?)([a-zA-Z][a-zA-Z0-9]*)([^>]*)>')
VOID={'meta','link','br','hr','img'}
BLOCK={'p','h1','h2','h3','li','div_warn','div_title'}
def strip_words(s):
    s=re.sub(r'\\\((.*?)\\\)','',s,flags=re.S)
    s=re.sub(r'\\\[(.*?)\\\]','',s,flags=re.S)
    s=re.sub(r'<code>.*?</code>','',s,flags=re.S)
    s=re.sub(r'<[^>]+>','',s)
    s=re.sub(r'&\w+;','',s)
    return s
def segments(text):
    """return list of (start,end,innerstart,innerend,kind,opentag) for translatable elements"""
    # restrict to body: after </script> of mathjax
    b=text.index('<div class="wrap">')
    st=[];out=[]
    for m in TAG.finditer(text,b):
        close,name,attrs=m.groups()
        if name in VOID: continue
        if not close:
            kind=None
            cls=re.search(r'class="([^"]*)"',attrs); cls=cls.group(1).split() if cls else []
            if name in('p','h1','h2','h3','li'): kind=name
            elif name=='div' and 'warn' in cls: kind='block'
            elif name=='div' and 'title' in cls: kind='block'
            elif name=='div' and 'eyebrow' in cls: kind='cell'
            elif name in('th','td'): kind='cell'
            elif name=='a' and 'tab' in cls: kind='cell'
            elif name=='span' and 'label' in cls: kind='cell'
            st.append((name,m.start(),m.end(),kind))
        else:
            # pop to matching
            while st and st[-1][0]!=name: st.pop()
            if not st: continue
            n,s,ie,kind=st.pop()
            if kind:
                out.append((s,m.end(),ie,m.start(),kind))
    out.sort()
    res=[]
    for s,e,ie,iee,kind in out:
        inner=text[ie:iee]
        w=strip_words(inner)
        if not re.search(r'[A-Za-zÀ-ÿ]{2,}',w): continue
        if re.search(r'<(p|ul|ol|div|h\d|table)\b',inner): continue
        res.append((s,e,ie,iee,kind,inner))
    return res
if __name__=='__main__':
    p=sys.argv[1]
    t=open(p).read()
    for i,(s,e,ie,iee,kind,inner) in enumerate(segments(t)):
        print(f'#{i} [{kind}] {inner}')
