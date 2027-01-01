#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""200M / 10h 单卡「真跑出数字」编排器（纯 stdlib + PyYAML 编排，无 torch 依赖）。

四种模式：
    --plan     生成预注册协议 docs/ICML_PROTOCOL.json/.md（不训练）
    --check    本地静态自证：引用文件 / CLI 参数 / YAML / 预算复算 / 闸门结构
    --execute  真机严格串联执行三阶段，写 docs/ICML_EXECUTION.json（本环境不具备）
    --report   回填执行与 harness 结果，生成 docs/ICML_FINDINGS.md（缺数据不伪造）

公平契约：三臂同参数预算（--param-align）、同语料、同 token 预算、同 seeds、
同 warmup/weight_decay/lr_floor；**严格串联**（sgc → transformer → mamba2），
任一阶段非 0 立即停止并登记，不跳阶段、不挑档报。

术语口径：`python -m simplcore.core.eval.equal_budget` 每次调用内部同时跑
sc 臂与一个 baseline 臂（配对对照）；主 sgc 预训练用 train CLI 产出 ckpt 与
收敛证据。两种证据口径不同，**不得冲抵**（见 docs/ICML_PROTOCOL.md）。
"""
from __future__ import annotations
import argparse, json, re, shlex, subprocess, sys, time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plan_train_budget import params_from_config, flops_per_token, budget  # noqa: E402

CONFIG = "configs/pretrain/general-200m.yaml"
TRAIN_CLI = ROOT / "simplcore/core/training/train/cli.py"
EVAL_CLI = ROOT / "simplcore/core/eval/equal_budget.py"
HOURS = 10.0
TFLOPS = 480.0          # BW1000 fp16 峰值（假设值）
MFU = 0.4               # 假设值，真机须 --dry-run 实测吞吐回填
RATIO = 20.0
SEEDS = (1234, 1235, 1236)
CORPUS = "data/processed/zh"
OUT_ROOT = "runs/icml"
PROTOCOL_JSON = ROOT / "docs/ICML_PROTOCOL.json"
PROTOCOL_MD = ROOT / "docs/ICML_PROTOCOL.md"
EXECUTION_JSON = ROOT / "docs/ICML_EXECUTION.json"
FINDINGS_MD = ROOT / "docs/ICML_FINDINGS.md"

GATES = (
    ("G1", "参数账与 model.num_params() 逐位一致；与 200M 配方登记值核对"),
    ("G2", "三臂 train/val loss 真降、无炸训；写 ckpt 可 --resume 续训"),
    ("G3", "实测吞吐回填 --mfu 后，复算器 coverage ≥ 100%（20× 口径）"),
    ("G4", "等预算配对 CI 与 Parity Gate 全 Arms 如实列出，不挑档/不冲抵"),
    ("G5", "标准 benchmark 结果标注权重来源、训练预算、tokenizer、解码参数、seed"),
    ("G6", "§9 不撤销；tiny 真训、机制对照、条件计算算力台各自成立"),
)
BENCHMARKS = ("WikiText-103 ppl", "LAMBADA", "MMLU", "HumanEval",
              "MT-Bench", "FLORES", "XTREME")


def recompute():
    cfg = yaml.safe_load((ROOT / CONFIG).read_text(encoding="utf-8"))
    p = params_from_config(cfg["model"])
    f = flops_per_token(p, int(cfg["train"]["seq_len"]))
    b = budget(p, f["total"], hours=HOURS, tflops=TFLOPS, mfu=MFU,
               cards=1, ratio=RATIO,
               global_batch_tokens=int(cfg["train"]["global_batch_tokens"]))
    return cfg, p, f, b


def stages(cfg, b):
    """三阶段命令（严格串联，先 SGC 再两个对照臂）。"""
    tok = int(b["trainable_tokens"])
    steps = int(b["steps_at_budget"])
    A = ["python", "-m", "simplcore.core.train", "--config", CONFIG,
         "--data-dir", CORPUS, "--seq-len", str(cfg["train"]["seq_len"]),
         "--global-batch-tokens", str(cfg["train"]["global_batch_tokens"]),
         "--micro-batch", str(cfg["train"]["micro_batch"]),
         "--lr", str(cfg["train"]["lr"]), "--warmup", str(cfg["train"]["warmup"]),
         "--max-steps", str(steps), "--time-budget-min", str(int(HOURS * 60)),
         "--save-every", str(cfg["train"]["save_every"]),
         "--eval-every", str(cfg["train"]["eval_every"]),
         "--out-dir", f"{OUT_ROOT}/sgc"]
    out = [dict(stage="A", arm="sgc", role="主预训练（ckpt / 收敛证据）", cmd=A,
                cli=str(TRAIN_CLI.relative_to(ROOT)))]
    for i, base in enumerate(("transformer", "mamba2"), start=1):
        cmd = ["python", "-m", "simplcore.core.eval.equal_budget",
               "--preset", "small", "--baseline", base,
               "--mode", "equal_token", "--tokens", str(tok),
               "--corpus", CORPUS, "--param-align",
               "--seeds", *[str(s) for s in SEEDS],
               "--out", f"{OUT_ROOT}/{base}.json"]
        out.append(dict(stage="BC"[i - 1], arm=base,
                        role="等预算配对对照（内部同时跑 sc 臂）", cmd=cmd,
                        cli=str(EVAL_CLI.relative_to(ROOT))))
    return out


def cli_flags(path):
    """提取 CLI 源码里 add_argument 登记的 option 字符串（含引号原样）。"""
    src = path.read_text(encoding="utf-8")
    return set(re.findall(r'"(--[a-z0-9\-]+)"', src))


def static_check(verbose=True):
    cfg, p, f, b = recompute()
    ss = stages(cfg, b)
    checks = []
    def ck(name, ok, detail=""):
        checks.append(dict(item=name, ok=bool(ok), detail=detail))
    ck("配方 YAML 合法且为 200M 量级",
       180e6 < p["total"] < 220e6, f"total={p['total']/1e6:.2f}M")
    ck("10h 单卡 20× 不欠训", b["sufficient"],
       f"coverage={b['coverage']*100:.1f}%")
    ck("步数与配方 max_steps 自洽",
       abs(b["steps_at_budget"] - cfg["train"]["max_steps"]) < 100,
       f"budget={b['steps_at_budget']:.0f} cfg={cfg['train']['max_steps']}")
    for s in ss:
        flags = cli_flags(ROOT / s["cli"])
        used = [a for a in s["cmd"] if a.startswith("--")]
        bad = [a for a in used if a not in flags]
        ck(f"{s['stage']}/{s['arm']} 命令参数被 CLI 接受", not bad, ",".join(bad))
        ck(f"{s['stage']}/{s['arm']} 引用 CLI 存在", (ROOT / s["cli"]).is_file())
    for f_ in (CONFIG, "scripts/plan_train_budget.py", "scripts/train_30m_dialogue.py",
               "simplcore/core/training/sft.py", "benchmarks/README.md",
               "docs/TRAIN_BUDGET_PLAN.md", "docs/PRETRAIN_TO_ALIGNMENT_PLAN.md",
               "docs/TRAIN_EFFICIENCY_PLAN.md", "docs/PRODUCTION_TRAIN_REPORT_V3.md"):
        ck(f"引用文件 {f_}", (ROOT / f_).is_file())
    ck("严格串联顺序", [s["arm"] for s in ss] == ["sgc", "transformer", "mamba2"])
    ck("三臂同 seeds", all("--seeds" in s["cmd"] or s["stage"] == "A" for s in ss))
    own = (ROOT / "scripts/run_icml_experiment.py").read_text(encoding="utf-8")
    ck("编排器自身无 torch 依赖",
       not re.search(r"^\s*import torch\s*$", own, re.M))
    if verbose:
        for c in checks:
            print(f"  [{'PASS' if c['ok'] else 'FAIL'}] {c['item']}" + (f"  {c['detail']}" if c['detail'] else ""))
    return checks, (cfg, p, f, b, ss)


def write_plan():
    checks, (cfg, p, f, b, ss) = static_check(verbose=False)
    out = dict(
        protocol="200M / 10h 单卡预注册实验协议（本轮不训练、无 torch/GPU）",
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        config=CONFIG, hardware="BW1000 fp16 480 TFLOPS（假设）",
        assumptions=dict(hours=HOURS, tflops=TFLOPS, mfu=MFU,
                         chinchilla_ratio=RATIO, seeds=list(SEEDS),
                         note="MFU/峰值为假设；真机须 --dry-run 实测吞吐回填"),
        params=p, flops=f, budget=b,
        stages=[dict(stage=s["stage"], arm=s["arm"], role=s["role"],
                     cmd=" ".join(shlex.quote(x) for x in s["cmd"])) for s in ss],
        gates=[dict(id=g, criterion=c, status="NOT_EXECUTED") for g, c in GATES],
        benchmarks=list(BENCHMARKS),
        optional_axes_not_in_main_table=[
            dict(axis="潜空间预测未来表征作为自监督预训练目标（JEPA 理念）",
                 entry="docs/JEPA_IDEA_INTEGRATION.md §5 / docs/JEPA_SGC_PROPOSITIONS.md",
                 status="mechanism_properties_only_NOT_EXECUTED",
                 note="要真训才算数；不进主表结论、不替代 §1 的质量证据"),
        ],
        unique_capabilities=[
            "O(1) 常驻状态（与 L 无关）；会话状态可跨实例无损迁移（simplcore/production/migrate.py）",
            "训练走 FFT（O(L log L)）、推理走二阶 IIR（O(1)/token）",
            "冻结 LSH 确定性硬路由（sgc_hash_route=E），无 softmax / 无成对打分",
            "解析稳态增益归一与 6·N 硬边界可复算（docs/TRAIN_EFFICIENCY_PLAN.md）",
        ],
        static_checks=checks,
        honesty=dict(training_executed=False, execution_log="docs/ICML_EXECUTION.json",
                     no_trained_weights_claimed=True, section9_not_revoked=True,
                     tables_not_offset=True),
    )
    PROTOCOL_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    L = []; A = L.append
    A("# 200M / 10h 单卡预注册实验协议（可一键执行）")
    A("")
    A("> 由 `scripts/run_icml_experiment.py --plan` 生成。**本轮没有执行训练**："
      "本地 2 vCPU / 无 GPU / 无 torch。480 TFLOPS 与 MFU=0.4 是**假设值**，"
      "真机须先 `--dry-run` 实测吞吐回填 `--mfu`，再定最终步数。")
    A("")
    A("## 1. 预算实数（同源公式复算）")
    A("")
    A("| 项 | 值 |")
    A("|---|---|")
    A(f"| 配方 | `{CONFIG}`（mixer `{p['mixer']}`，唯一主名 sgc） |")
    A(f"| 总参数 / 非嵌入 | {p['total']/1e6:.2f}M / {p['non_embed']/1e6:.2f}M |")
    A(f"| 形状 | d={p['dim']}, 层={p['layers']}, M={p['bases']}, V={p['vocab']}, seq={f['seq_len']} |")
    A(f"| 每 token 训练 FLOPs | {f['total']:.4e} |")
    A(f"| 10h 单卡可喂 token | **{b['trainable_tokens']/1e9:.3f}B** |")
    A(f"| 20× 需求 | **{b['chinchilla_tokens']/1e9:.3f}B** |")
    A(f"| 覆盖率 / 判定 | {b['coverage']*100:.1f}% / **{'不欠训 ✅' if b['sufficient'] else '欠训 ❌'}** |")
    A(f"| 预算步数 | {b['steps_at_budget']:.0f}（global_batch_tokens={b['global_batch_tokens']}） |")
    A("")
    A("## 2. 严格串联的三阶段命令")
    A("")
    A("顺序 **sgc → transformer → mamba2**，任一非 0 立即停止并登记。"
      "同语料、同 token 预算、同 seeds、同 warmup/weight_decay/lr_floor、"
      "`--param-align` 对齐非嵌入参数预算。")
    A("")
    for s in ss:
        A(f"### 阶段 {s['stage']} · {s['arm']} —— {s['role']}")
        A("")
        A("```bash")
        A(" ".join(shlex.quote(x) for x in s["cmd"]))
        A("```")
        A("")
    A("`equal_budget` 每次调用内部同时跑 sc 臂与一个 baseline 臂（配对对照）；"
      "主 sgc 预训练产出 ckpt 与收敛证据。**两种证据口径不同，不得冲抵**："
      "三臂配对结论取 harness 报告，收敛/ckpt 结论取训练日志。")
    A("")
    A("## 3. 预注册验收闸门（跑完才判）")
    A("")
    A("| # | 判据 | 状态 |")
    A("|---|---|---|")
    for g, c in GATES:
        A(f"| {g} | {c} | NOT_EXECUTED |")
    A("")
    A("## 4. 标准 benchmark 接入顺序")
    A("")
    A("真训完成后：`--config` 指定权重 → held-out/标准集 → "
      "`benchmarks/results/<date>.json`（必标权重来源、训练预算、tokenizer、"
      "解码参数、seed）→ 与机制对照/条件计算算力台分开报。清单：" +
      "、".join(BENCHMARKS) + "。")
    A("")
    A("## 5. 独特能力线（算力侧可证，能力侧不夸大）")
    A("")
    for c in out["unique_capabilities"]:
        A(f"- {c}")
    A("")
    A("## 6. 边界")
    A("")
    A("- **本轮不训练**；`--execute` 只在具备 torch/GPU/DCU 的真机有效，"
      "本地 `--check` 只做静态自证。")
    A("- MFU=0.4 / 480 TFLOPS 是假设；多卡效率、hipFFT 适配、激活重计算"
      "都会改变覆盖结论，真机必须回填实测吞吐。")
    A("- 350m/1b/3b 真训读数、标准 benchmark、GPU 实跑分仍空白；"
      "§9 不撤销；tiny 真训、机制对照、条件计算算力台各自成立、不得互相冲抵。")
    A("- **JEPA 理念轴不进主表**：`docs/JEPA_IDEA_INTEGRATION.md` §5 的"
      "「潜空间预测未来表征作为自监督预训练目标」是可选后续轴，"
      "目前只有机制性质自证（台 A–D / 四条可证命题），"
      "**要真训才算数**；不写进任何主表结论、不替代质量证据、不与本表冲抵。")
    A("- 工程断言（门禁）完成度 ≠ 整体生产可用度 100%。")
    A("")
    PROTOCOL_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"written {PROTOCOL_JSON.relative_to(ROOT)} {PROTOCOL_MD.relative_to(ROOT)}")
    print(f"static checks {sum(c['ok'] for c in checks)}/{len(checks)} PASS")
    return out


def execute():
    checks, (cfg, p, f, b, ss) = static_check(verbose=True)
    if not all(c["ok"] for c in checks):
        raise SystemExit("static check failed; refusing to execute")
    rec = dict(protocol="200M/10h 串联真训执行留痕",
               started=time.strftime("%Y-%m-%d %H:%M:%S"),
               config=CONFIG, assumptions=dict(mfu=MFU, tflops=TFLOPS, hours=HOURS),
               stages=[])
    for s in ss:
        t0 = time.perf_counter()
        print(f"=== stage {s['stage']} {s['arm']}: {' '.join(shlex.quote(x) for x in s['cmd'])}", flush=True)
        r = subprocess.run(s["cmd"], cwd=ROOT)
        e = dict(stage=s["stage"], arm=s["arm"],
                 cmd=" ".join(shlex.quote(x) for x in s["cmd"]),
                 returncode=r.returncode, seconds=round(time.perf_counter() - t0, 1),
                 out=f"{OUT_ROOT}/{s['arm']}.json")
        rec["stages"].append(e)
        EXECUTION_JSON.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        if r.returncode != 0:
            rec["stopped_early"] = True
            EXECUTION_JSON.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            raise SystemExit(f"stage {s['stage']} failed rc={r.returncode}; stopped (no skipping)")
    rec["completed"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec["stopped_early"] = False
    EXECUTION_JSON.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("execution log", EXECUTION_JSON)


def report():
    L = []; A = L.append
    A("# 200M / 10h 实验结论（回填后才成立）")
    A("")
    ex = json.loads(EXECUTION_JSON.read_text(encoding="utf-8")) if EXECUTION_JSON.exists() else None
    if not ex:
        A("**状态：NOT_EXECUTED。** `docs/ICML_EXECUTION.json` 不存在；"
          "本环境无 GPU/torch，未执行任何训练，不产出任何质量数字。")
        A("")
        A("真机执行：`python scripts/run_icml_experiment.py --execute`，"
          "完成后再跑 `--report` 生成本文件。")
    else:
        A(f"执行留痕：{len(ex['stages'])} 阶段，"
          f"stopped_early={ex.get('stopped_early')}。")
        A("")
        A("| 阶段 | 臂 | 返回码 | 耗时(s) | 产物 |")
        A("|---|---|---|---|---|")
        for s in ex["stages"]:
            A(f"| {s['stage']} | {s['arm']} | {s['returncode']} | {s['seconds']} | `{s['out']}` |")
        A("")
        A("闸门判定需人工/脚本回填 harness 报告（配对 CI、Parity Gate、"
          "benchmark 分数）；缺项一律写 NOT_EXECUTED，不挑档、不冲抵。")
    for g, c in GATES:
        A(f"- {g}: NOT_EXECUTED —— {c}")
    A("")
    A("§9 不撤销；机制对照台、tiny 真训台、条件计算算力台各自成立、不得互相冲抵。")
    A("")
    FINDINGS_MD.write_text("\n".join(L), encoding="utf-8")
    print("written", FINDINGS_MD)


def main():
    global MFU
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--check", action="store_true")
    g.add_argument("--execute", action="store_true")
    g.add_argument("--report", action="store_true")
    ap.add_argument("--mfu", type=float, default=MFU,
                    help="实测吞吐回填 MFU（供 --plan 复算）")
    a = ap.parse_args()
    if a.mfu != MFU:
        MFU = a.mfu
    if a.check:
        checks, _ = static_check()
        n = sum(c["ok"] for c in checks)
        print(f"ICML static check {n}/{len(checks)} PASS")
        raise SystemExit(0 if n == len(checks) else 1)
    if a.plan: write_plan()
    elif a.execute: execute()
    elif a.report: report()


if __name__ == "__main__":
    main()
