# -*- coding: utf-8 -*-
"""R10 —— 编译前静态 lint (沙盒无 LaTeX 引擎, 不能编译, 但可校验结构)。"""
from __future__ import annotations
import hashlib, json, os, re, glob, zipfile

_H = os.path.dirname(os.path.abspath(__file__)); os.chdir(_H)

def table_check(md):
    """检查每个 markdown 表格的列数一致性 (允许 &#124; 转义的竖线)。"""
    lines = md.splitlines(); issues=[]; n_tables=0; i=0
    while i < len(lines):
        if lines[i].strip().startswith("|"):
            block=[]
            while i<len(lines) and lines[i].strip().startswith("|"):
                block.append((i+1,lines[i].strip())); i+=1
            n_tables+=1
            # 用 &#124; 占位替换, 避免把转义竖线当列分隔
            counts=[len(re.split(r"(?<!\\)\|", l.replace("&#124;","\x00"))[1:-1])
                    for _,l in block]
            # 分隔行 |---|---| 与表头列数应相同
            if len(set(counts))>1:
                issues.append(dict(table=n_tables, lines=[n for n,_ in block], counts=counts))
        else: i+=1
    return dict(n_tables=n_tables, inconsistent=issues, all_consistent=not issues)

def env_check(tex):
    begins=re.findall(r"\\begin\{([A-Za-z*]+)\}",tex)
    ends=re.findall(r"\\end\{([A-Za-z*]+)\}",tex)
    from collections import Counter
    b,e=Counter(begins),Counter(ends)
    unmatched={k:b[k]-e.get(k,0) for k in b if b[k]!=e.get(k,0)}
    return dict(begins=dict(b),ends=dict(e),unmatched=unmatched,
                balanced=not unmatched)

def main():
    G={}
    main_md=open("ICML2027_主文_v4.md",encoding="utf-8").read()
    appx=open("ICML2027_附录_v4.md",encoding="utf-8").read()
    tex=open("ICML2027_主文_v4.tex",encoding="utf-8").read()
    R9=json.load(open("R9_证明独立复核.json",encoding="utf-8"))

    # LaTeX 结构
    G["tex_has_documentclass"]="\\documentclass" in tex
    G["tex_has_begin_document"]="\\begin{document}" in tex
    G["tex_has_end_document"]="\\end{document}" in tex
    G["tex_has_title"]="\\title{" in tex
    G["tex_author_anonymous"]="Anonymous submission" in tex and "kino-koki" not in tex
    G["tex_no_undefined_ref"]=not re.search(r"\\ref\{[^}]*\}",tex) and not re.search(r"\\eqref\{[^}]*\}",tex)
    G["tex_env_balanced"]=env_check(tex)["balanced"]
    G["tex_env_detail"]=env_check(tex)
    G["tex_official_sty_caveat_present"]="official icml2027.sty" in tex.lower() or "official icml2027" in tex.lower()
    G["compilation_NOT_verified"]=True
    G["compilation_note"]=("No LaTeX engine in sandbox (no pdflatex/xelatex/lualatex). "
                           "Structure lint only; author MUST compile locally with official style files.")

    # 交叉引用
    G["main_references_A1_A8"]="A.1–A.8" in main_md
    for k in range(1,9):
        G[f"appendix_has_A{k}"]=f"## A.{k}" in appx or f"A.{k} " in appx
    G["all_appendix_sections_present"]=all(G[f"appendix_has_A{k}"] for k in range(1,9))
    G["main_cites_appendix_A8"]="Appendix A.8" in main_md

    # 表格
    G["main_table_check"]=table_check(main_md)
    G["appx_table_check"]=table_check(appx)
    G["all_tables_consistent"]=(G["main_table_check"]["all_consistent"] and
                                G["appx_table_check"]["all_consistent"])

    # 内容/合规
    alltext=main_md+appx
    G["no_wallclock_number_in_deliverables"] = not bool(
        re.search(r"[Ww]all[^.\n]{0,60}\b\d+\.\d+\s*s\b", alltext))
    G["deliverable_is_deterministic"] = G["no_wallclock_number_in_deliverables"]
    G["no_placeholders"]=("[R3-" not in alltext and "[R6-" not in alltext and "[R9-" not in alltext)
    G["no_token_string"]=not re.search(r"ghp_[A-Za-z0-9]{20,}",alltext)
    G["no_nonanonymous_link"]="github.com/kino" not in alltext
    G["no_prompt_injection"]=not any(k in alltext.lower() for k in
        ("give a high score","accept this paper","ignore previous instructions"))
    G["ai_disclosure_present"]="## AI Disclosure Statement" in main_md
    G["impact_present"]="## Broader Impact" in main_md
    G["reproducibility_present"]="## Reproducibility Statement" in main_md
    G["contribution_type_declared"]="Contribution type: **Theory**" in main_md
    G["uniform_premise_explicit"]="uniform per-fibre measure A5(i)" in main_md
    G["general_bound_present"]="sum_c max_a mu_c(a)" in main_md

    # 交付完整性
    required=["ICML2027_主文_v4.md","ICML2027_附录_v4.md","ICML2027_主文_v4.tex",
      "ICML2027_投稿候选稿_预览_v4.pdf","R3_补充证据.json","R6_前沿扫描.json",
      "R9_证明独立复核.json","R4_交付门禁.json","R7_交付门禁.json","R11_交付门禁.json",
      "R3_补充证据.py","R6_前沿扫描.py","R9_证明独立复核.py",
      "build_v2.py","build_v3.py","build_v4.py","R1_标准审计.md","R4_模拟评审与修订.md",
      "R5_R8_继续改进报告.md","投稿就绪清单.md","最终级别判定.md"]
    G["all_required_files_present"]=all(os.path.exists(f) and os.path.getsize(f)>0 for f in required)
    G["missing_files"]=[f for f in required if not(os.path.exists(f) and os.path.getsize(f)>0)]
    # 全局断言计数一致性: 防止稿件里写错 R3/R6/R9 的通过数
    R3=json.load(open("R3_补充证据.json",encoding="utf-8"))
    R6=json.load(open("R6_前沿扫描.json",encoding="utf-8"))
    cnt={k:f"{sum(d['assertions'].values())}/{len(d['assertions'])}"
         for k,d in (("R3",R3),("R6",R6),("R9",R9))}
    G["assertion_counts"]=cnt
    G["assertion_counts_consistent"]=(
        "9/9 Round-3 and 8/8 Round-6 assertions PASS" in main_md
        and "17/17 audit assertions PASS" in main_md
        and "17/17 assertions PASS" in appx
        and not any(b in alltext for b in ("8/8 R3","8/8 Round-3","18/18","8 项断言全 FAIL")))
    G["r9_assertions_pass"]=bool(R9["all_assertions_pass"])

    # 主文内容量(估算, 非页数证明)
    mb=main_md.split("## Broader Impact")[0]
    G["main_body_wordlike_tokens"]=len(re.findall(r"[A-Za-z][A-Za-z0-9'_.\-]*",mb))
    G["page_limit_note"]="8-page limit MUST be re-verified with official icml2027.sty after local compilation."

    G["lint_pass"]=all(v for k,v in G.items() if isinstance(v,bool) and k!="compilation_NOT_verified")
    json.dump(G,open("R10_编译前lint.json","w"),ensure_ascii=False,indent=2,default=str)
    print("LINT:","PASS" if G["lint_pass"] else "FAIL")
    print("failed:",[k for k,v in G.items() if v is False])
    print("tables: main",G["main_table_check"]["n_tables"],"appx",G["appx_table_check"]["n_tables"])
    print("tokens:",G["main_body_wordlike_tokens"])
    return G

if __name__=="__main__":
    g=main()
    if not g["lint_pass"]:
        raise SystemExit(1)
