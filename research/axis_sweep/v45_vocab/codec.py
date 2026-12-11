#!/usr/bin/env python3
"""词级 codec：把同一份真实莎剧语料切词，取 top-255 高频词 + UNK ⇒ V=256 > B=64。

目的：制造真实 LLM 的条件「词表远大于槽数」，检验 v43/v44 的
`jC = clip(token_id, 0, B-1)` 恒等槽索引在 V>B 时是否还成立。
语料与字符级实验完全同源（precision_retrieval.corpus.load_corpus），
只换分词粒度；两臂（内容臂 + ring）用同一份 ids / 同一 V / 同 seed。
"""
import sys,re,hashlib,json
import numpy as np
sys.path.insert(0,'/data/workspace')
from precision_retrieval.corpus import load_corpus

TOP=255   # + 1 个 UNK = 256

class WordCodec:
    def __init__(self,text,top=TOP):
        toks=re.findall(r"[a-z']+|[^a-z\s']",text.lower())
        from collections import Counter
        cnt=Counter(toks)
        self.syms=['<unk>']+[w for w,_ in cnt.most_common(top)]
        self.sym2id={w:i for i,w in enumerate(self.syms)}
        self.id2sym={i:w for w,i in self.sym2id.items()}
        self.V=len(self.syms)
        unk=self.sym2id['<unk>']
        self.ids=np.array([self.sym2id.get(w,unk) for w in toks],dtype=np.int64)
        self.unk_rate=float((self.ids==unk).mean())
        self.n_tokens=int(self.ids.size)
        self.n_types=len(cnt)
    def describe(self):
        return dict(V=self.V,n_tokens=self.n_tokens,n_types=self.n_types,
                    unk_rate=round(self.unk_rate,4),
                    top10=self.syms[1:11],
                    ids_sha256=hashlib.sha256(self.ids.tobytes()).hexdigest()[:16])

def load_data(seed=20261207,val_frac=0.2,top=TOP):
    text,meta=load_corpus()
    cc=WordCodec(text,top=top)
    n=cc.ids.size;cut=int(n*(1-val_frac))
    return cc,cc.ids[:cut],cc.ids[cut:],meta

if __name__=='__main__':
    cc,tr,va,meta=load_data()
    d=cc.describe();d['text_sha256']=meta.get('sha256','')[:16] if isinstance(meta,dict) else str(meta)[:16]
    print(json.dumps(d,indent=1,ensure_ascii=False))
    print('train',tr.size,'val',va.size)
    print('id 分布 head:',np.bincount(tr,minlength=cc.V)[:12].tolist())
    print('id>63 占比:',float((tr>63).mean()))
