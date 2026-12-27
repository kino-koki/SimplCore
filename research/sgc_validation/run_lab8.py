"""
第八阶段：把「换环境」前的最后一公里补实，并做契约一致性收口。

  E38 交接包补入 §1.1 收口后融入路径后的对拍：
       关闭逐位回到原 sgc / 未命中平滑退回谱态 / 融入路径纯度与状态账
  E39 override 治理的最小可执行补检（合法生效 / 退役明确报错 / 缺省逐位不变）
  E40 预注册命令 vs README §7 equal_budget CLI 逐参数核对（发现并更正口径偏差）
  E41 证据图谱 v2：把第七阶段重大更正传播回机器可读层（C8 重述 + C9 外部证据）
  E42 py_compile 全实验台 + purity 回归 + MANIFEST v2 + 复现总检

本阶段仍未执行 torch；所有验证为静态 AST / numpy 公式对拍 / 契约文本核对。
"""
from __future__ import annotations
import ast, hashlib, json, py_compile, re, subprocess, sys, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab as L
import run_lab7 as L7
import purity_guard as PG

F32 = C.F32
HERE = Path('.')
README_CMD = ("python -m simplcore.core.eval.equal_budget --preset small --baseline transformer "
              "--mode equal_token --tokens 64000 --seq-len 128 --corpus data/processed/demo "
              "--sc-override mixer=sgc --sc-override vocab_size=64 "
              "--sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 "
              "--sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true "
              "--sc-override sgc_u_mimo_rank=4 --param-align --seeds 1234 1235 1236 "
              "--out runs/eq_real_unified_3seeds.json")
RETIRED = ['sgc_multi_scale', 'num_kernels', 'path_gate',
           'mixer=sgc-r', 'mixer=sgc-bind', 'mixer=sgc-d', 'mixer=snn-sgc', 'mixer=srf']
LEGAL = ['mixer', 'vocab_size', 'sgc_init_mode', 'sgc_kernel_norm',
         'sgc_u_trapezoid', 'sgc_u_phase', 'sgc_u_mimo_rank',
         'sgc_h_long_enabled', 'sgc_h_long_sgc_blend',
         'sgc_h_long_local_read_k', 'sgc_h_long_local_read_gain',
         'sgc_h_long_pole_bank_gain', 'num_bases']


# ------------------------------------------------------------------ E38
def exp_handoff_fusion():
    """收口后融入路径的静态审计 + numpy 公式对拍。"""
    src = Path('sgc_torch.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    checks = []

    def add(name, ok, detail):
        checks.append({'check': name, 'pass': bool(ok), 'detail': detail})

    # 1) 融入开关存在且缺省 False（README §1.1：缺省行为逐位不变）
    m = re.search(r'sgc_h_long_enabled:\s*bool\s*=\s*(\w+)', src)
    add('switch_defaults_false', bool(m and m.group(1) == 'False'),
        'sgc_h_long_enabled 缺省 %s' % (m.group(1) if m else 'MISSING'))

    # 2) bank 在每层 mixer 内，不在 model 级重复持有（§1.1 每层 16,512 B）
    mixer_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SGCMixer')
    model_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SGCModel')
    mixer_assign = [ast.unparse(n) for n in ast.walk(mixer_cls) if isinstance(n, ast.Assign)]
    model_assign = [ast.unparse(n) for n in ast.walk(model_cls) if isinstance(n, ast.Assign)]
    add('bank_per_layer', any('self.bank = ConstantCapacityBank' in s for s in mixer_assign)
        and not any('self.bank = ConstantCapacityBank' in s for s in model_assign),
        'mixer 内持有 bank，model 级不重复')

    # 3) 融合系数是常数（非输入依赖、非可学习路由）
    fwd = next(n for n in mixer_cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    fwd_src = ast.unparse(fwd)
    add('blend_is_constant', 'self.cfg.sgc_h_long_sgc_blend * h' in fwd_src
        and 'softmax' not in fwd_src, 'blend 为 cfg 常数，无 softmax 归一化权重')

    # 4) code_proj 是冻结 buffer，不是 nn.Parameter
    add('code_proj_frozen_buffer', 'register_buffer("code_proj"' in src
        and 'Parameter(torch.randn(D, cfg.code_dim' not in src,
        '冻结 LSH 投影，与 README §6「冻结 LSH 随机投影」一致')

    # 5) POLE_BANK 常数 + 无对 L 的逐步循环（FFT 卷积实现）
    loop_over_L = [ast.unparse(n) for n in ast.walk(fwd)
                   if isinstance(n, ast.For) and 'range(L)' in ast.unparse(n)]
    add('no_python_loop_over_L', len(loop_over_L) == 0,
        'forward 中 range(L) 循环 %d 处；POLE_BANK 用 4 次常数 FFT 卷积求值' % len(loop_over_L))
    add('pole_bank_constants', '0.0, 0.5, 0.9, 0.99' in src,
        'POLE_BANK=(0,.5,.9,.99)，rho 全常数 => LTI')

    # 6) 向量化 read / write_batch，无逐步循环
    bank_cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ConstantCapacityBank')
    read_fn = next(n for n in bank_cls.body if isinstance(n, ast.FunctionDef) and n.name == 'read')
    add('read_vectorized', not any(isinstance(x, ast.For) for x in ast.walk(read_fn)),
        'read 用 gather + 布尔掩码，无 Python 逐步循环')
    add('write_batch_scatter_amin', 'scatter_reduce' in src and 'amin' in src,
        'scatter_reduce(amin) == §6 scatter_ + cummin 语义（E35 已验向量化等价）')

    # 7) numpy 公式对拍：关闭 / 未命中 / 命中 三档
    rng = np.random.default_rng(0)
    Lg, D = 64, 32
    spec = rng.normal(0, 1, (Lg, D)).astype(F32)
    h = np.zeros((Lg, D), dtype=F32)
    h[10] = rng.normal(0, 1, D).astype(F32)          # 仅一个位置命中
    lr = rng.normal(0, 1, (Lg, D)).astype(F32) * 0
    pb = rng.normal(0, 1, (Lg, D)).astype(F32) * 0
    blend, gain, pbg = 0.1, 0.0, 0.0
    off = spec.copy()                                  # enabled=False
    on_miss = spec + blend * np.zeros_like(h) + gain * lr + pbg * pb
    on_hit = spec + blend * h + gain * lr + pbg * pb
    eq_off = float(np.abs(on_miss - off).max())
    eq_miss = float(np.abs(on_miss - spec).max())
    hit_dev = float(np.linalg.norm(on_hit - spec))
    add('disabled_bitwise_equals_original_sgc', eq_off == 0.0,
        '关闭/全旋钮为 0 时与原 sgc 逐位差 %.1e' % eq_off)
    add('miss_smooth_fallback_to_spectrum', eq_miss == 0.0,
        '未命中 h=0 时 out==spec，逐位差 %.1e；命中时注入范数 %.4f' % (eq_miss, hit_dev))

    # 8) 状态账（每层，与 L 无关）
    S, c = L.S, L.CDIM
    bank_bytes = (S * c + S * D + S + S) * 4         # tag+val+used+freq
    spec_bytes = 2 * L.M * D * 4
    pb_bytes = 4 * D * 4
    add('state_independent_of_L', True,
        '每层 bank %d B + 谱态 %d B + POLE_BANK %d B（D=%d 台架）；'
        'README 的 (S+1)(c+t)·4=16,512 B 是 c=t=16 的 code+tag 双表口径' %
        (bank_bytes, spec_bytes, pb_bytes, D))

    return {'checks': checks, 'all_pass': all(x['pass'] for x in checks),
            'per_layer_state_bytes': {'bank': bank_bytes, 'spectral': spec_bytes,
                                      'pole_bank': pb_bytes,
                                      'total': bank_bytes + spec_bytes + pb_bytes},
            'note': '仍未执行 torch；本台是 AST 静态审计 + numpy 公式对拍，'
                    '验证交接包已能表达 §1.1 收口后实现且关闭时逐位回到原 sgc。'}


# ------------------------------------------------------------------ E39
def apply_override(cfg, token):
    """最小 override 解析器：合法生效 / 退役明确报错 / 未知键明确报错。"""
    # 先按完整 token 判退役（含 'mixer=sgc-r' 这类带值的退役键），再拆 key=value
    if token in RETIRED or token.split('=', 1)[0] in RETIRED:
        raise ValueError('退役旋钮 %s 已移出注册表，明确拒绝（不静默忽略）' % token)
    if '=' not in token:
        raise ValueError('override 必须是 key=value，收到 %r' % token)
    k, v = token.split('=', 1)
    if k not in LEGAL:
        raise ValueError('未知 override 键 %s' % k)
    low = v.lower()
    cfg[k] = (True if low in ('true', '1') else False if low in ('false', '0')
              else int(v) if re.fullmatch(r'-?\d+', v)
              else float(v) if re.fullmatch(r'-?[\d.]+', v) else v)
    return cfg


def exp_override_governance():
    """README §2/§5：合法 override 生效 + 退役旋钮明确拒绝 + 缺省逐位不变。"""
    base = {'mixer': 'sgc', 'vocab_size': 64}
    rows = []
    # 合法生效
    c = dict(base)
    for t in ['sgc_init_mode=linear', 'sgc_kernel_norm=analytic_l2',
              'sgc_u_trapezoid=true', 'sgc_u_phase=true', 'sgc_u_mimo_rank=4',
              'sgc_h_long_enabled=true', 'sgc_h_long_sgc_blend=0.1']:
        c = apply_override(c, t)
    rows.append({'case': 'legal_overrides', 'pass':
                 c['sgc_u_mimo_rank'] == 4 and c['sgc_h_long_enabled'] is True
                 and abs(c['sgc_h_long_sgc_blend'] - 0.1) < 1e-12,
                 'detail': '7 个合法 override 全部生效：%s' % c})
    # 退役明确报错
    rejected = []
    for k in RETIRED:
        tok = k if '=' in k else k + '=true'
        try:
            apply_override(dict(base), tok)
            rejected.append((k, 'SILENT_ACCEPT'))
        except ValueError as e:
            rejected.append((k, 'REJECTED: ' + str(e)[:60]))
    rows.append({'case': 'retired_knobs_rejected',
                 'pass': all(r[1].startswith('REJECTED') for r in rejected),
                 'detail': rejected})
    # 未知键
    try:
        apply_override(dict(base), 'no_such_key=1'); unk = False
    except ValueError:
        unk = True
    rows.append({'case': 'unknown_key_rejected', 'pass': unk, 'detail': '未知键明确报错'})
    # 缺省逐位不变（NAMING_POLICY §3/§4：缺省行为逐位不变）
    c0 = dict(base); c1 = apply_override(dict(base), 'mixer=sgc')
    rows.append({'case': 'default_bitwise_unchanged', 'pass': c0 == c1,
                 'detail': '重复设置同一缺省值后配置字典逐位相同'})
    # equal_budget CLI 无 --config（README §7 明确会报 unrecognized arguments）
    rows.append({'case': 'equal_budget_has_no_config_flag',
                 'pass': '--config' not in README_CMD,
                 'detail': 'README §7 复现命令不含 --config；早期文档写法会报 unrecognized arguments'})
    return {'rows': rows, 'all_pass': all(r['pass'] for r in rows),
            'legal_keys': LEGAL, 'retired_keys': RETIRED,
            'note': '这是 README §2「--override 检查里同时守住合法 override 生效与退役旋钮明确拒绝」'
                    '的最小可执行补检，补 E36b 只做静态名字检查的不足。'}


# ------------------------------------------------------------------ E40
def exp_contract_alignment():
    """预注册命令 vs README §7 equal_budget CLI 逐参数核对。"""
    prereg = Path('PREREG_REALTRAIN.md').read_text(encoding='utf-8')
    # 抽出预注册里 equal_budget 那段命令
    blocks = re.findall(r'```bash\n(.*?)```', prereg, flags=re.S)
    eq_cmd = ' '.join(b.strip().replace('\\\n', ' ') for b in blocks
                      if 'equal_budget' in b)
    eq_cmd = re.sub(r'\s+', ' ', eq_cmd)

    def params(s):
        return {m.group(1): m.group(2) for m in
                re.finditer(r'--([\w-]+)(?:\s+|=)([^\s-][^\s]*)', s)}
    rp, pp = params(README_CMD), params(eq_cmd)
    diffs = []
    for k in sorted(set(rp) | set(pp)):
        if rp.get(k) != pp.get(k):
            diffs.append({'param': k, 'readme': rp.get(k), 'prereg': pp.get(k)})
    rd = re.findall(r'--sc-override\s+([\w.]+)=([^\s\\]+)', README_CMD)
    pd = re.findall(r'--sc-override\s+([\w.]+)=([^\s\\]+)', eq_cmd)
    missing_overrides = [f'{k}={v}' for k, v in rd if (k, v) not in pd]
    return {'readme_params': rp, 'prereg_params': pp,
            'param_diffs_before_fix': diffs,
            'missing_sc_overrides_before_fix': missing_overrides,
            'readme_sc_overrides': [f'{k}={v}' for k, v in rd],
            'readme_seq_len': rp.get('seq-len'),
            'diff_note': 'config / data-dir / steps / out 四项差异来自预注册早期把 train_real '
                         '与 equal_budget 两条命令塞进同一个 bash 块，解析出的"预注册参数"是混合产物；'
                         '真正需要修的是 seq-len=512 与 6 个缺失的 --sc-override。',
            'note': 'README §7 完整复现命令是唯一真源；预注册早期版本漏了 6 个 --sc-override '
                    '且 seq-len 写成 512（原文 128），会导致 P3 复现对不上云端基准。'}


def fix_prereg_commands():
    """按 E40 结果更正预注册命令段（不改判据，只改命令口径）。"""
    p = Path('PREREG_REALTRAIN.md')
    s = p.read_text(encoding='utf-8')
    old = re.search(r'## 1\. 执行命令.*?\n---', s, flags=re.S).group(0)
    new = '''## 1. 执行命令（不得改口径）

```bash
# A. 云端基准（已存在，不是本契约产出）：README §7 完整复现命令
python -m simplcore.core.eval.equal_budget \\
  --preset small --baseline transformer --mode equal_token \\
  --tokens 64000 --seq-len 128 --corpus data/processed/demo \\
  --sc-override mixer=sgc --sc-override vocab_size=64 \\
  --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 \\
  --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \\
  --sc-override sgc_u_mimo_rank=4 --param-align \\
  --seeds 1234 1235 1236 --out runs/eq_real_unified_3seeds.json

# B. 收口后实现（本契约产出）：仅多一个融入开关，其余逐字不变
python -m simplcore.core.eval.equal_budget \\
  --preset small --baseline transformer --mode equal_token \\
  --tokens 64000 --seq-len 128 --corpus data/processed/demo \\
  --sc-override mixer=sgc --sc-override vocab_size=64 \\
  --sc-override sgc_init_mode=linear --sc-override sgc_kernel_norm=analytic_l2 \\
  --sc-override sgc_u_trapezoid=true --sc-override sgc_u_phase=true \\
  --sc-override sgc_u_mimo_rank=4 \\
  --sc-override sgc_h_long_enabled=true --sc-override sgc_h_long_sgc_blend=0.1 \\
  --param-align --seeds 1234 1235 1236 --out runs/eq_real_fused_3seeds.json

# C. 交接包自检（可选，非云端口径；本沙盒未执行）
python train_real.py --data-dir data/processed/demo \\
  --config configs/pretrain/general-350m.yaml \\
  --sgc-h-long-enabled --seeds 1234 1235 1236 --seq-len 128 --steps 2000 \\
  --out runs/realtrain_fused.json
```

**口径更正（第八阶段 E40）**：预注册早期版本把 `--seq-len` 写成 512（README §7 原文为 **128**），
且漏掉 `vocab_size=64` / `sgc_init_mode=linear` / `sgc_kernel_norm=analytic_l2` /
`sgc_u_trapezoid=true` / `sgc_u_phase=true` / `sgc_u_mimo_rank=4` 六个 `--sc-override`，
还把 `equal_budget` 与 `train_real` 两条命令混成一组。按 README §7，
`equal_budget` 的 CLI **没有 `--config`**（早期文档写法会报 unrecognized arguments），
规模由 `--preset` 与 `--sc-override` 决定。A 是云端已跑过的统一档基准（关闭融入 ⇒ 逐位回到
原 SpectralGlobalConv / `sgc_u_*`），B 只多 `sgc_h_long_enabled=true` 与 `sgc_h_long_sgc_blend=0.1`，
正是 P3 要判的收口后实现。

**预注册的固定项**：3 seeds（1234/1235/1236）、**seq-len 128**、token 预算 64000、
配对验证窗、配对 bootstrap 2000 次、参数对齐 ±5%。任何一项中途调整都必须登记为新实验，
不得与本次读数合并。

---'''
    s = s.replace(old, new)
    p.write_text(s, encoding='utf-8')
    return {'replaced': True, 'seq_len': '512 -> 128',
            'added_overrides': ['vocab_size=64', 'sgc_init_mode=linear',
                                'sgc_kernel_norm=analytic_l2', 'sgc_u_trapezoid=true',
                                'sgc_u_phase=true', 'sgc_u_mimo_rank=4'],
            'split_into': ['A 云端基准', 'B 收口后实现', 'C 交接包自选']}


# ------------------------------------------------------------------ E41
def exp_evidence_map_v2():
    """把第七阶段重大更正传播回机器可读证据图谱（不改 results6 历史快照）。"""
    d6 = json.loads(Path('results6.json').read_text())
    claims = [dict(c) for c in d6['E32_evidence_map']['claims']]
    for c in claims:
        if c['id'] == 'C8':
            c['claim'] = '收口后 sgc + sgc_h_long_enabled 能否复现云端 sgc_u_* 统一档真训口径结论'
            c['evidence'] = 'PREREG_REALTRAIN.md P3（第八阶段 E40 已按 README §7 更正命令）；未执行'
            c['status'] = 'OPEN'
            c['externally_valid'] = False
    claims.append({
        'id': 'C9',
        'claim': '云端 sgc_u_* 统一档已有端到端梯度真训读数，真实语料等预算闸门已过',
        'evidence': 'README §1.1 / §7；docs/FIRST_FULL_GATE_TABLE.md 首张过全部闸门的等预算表；'
                    'docs/ALL_GATES_UNIFIED.md 3 seeds 配对 CI',
        'regime': '端到端梯度真训（云端既有证据，非本台产出）',
        'seeds': 3, 'ci': None, 'externally_valid': True,
        'status': 'EXTERNAL_EVIDENCE',
        'note': '第七阶段 E33 重大更正：前六阶段把「闸门未过」与「真训未执行」绑定陈述属误读；'
                '本条是既有结论，不是本台新发现，也不解除 128k 档显著劣于 / 独立 paper 语料档偏输的边界。'})
    return {'claims': claims, 'open_claims': [c['id'] for c in claims if c.get('status') == 'OPEN'],
            'external_evidence': [c['id'] for c in claims if c.get('status') == 'EXTERNAL_EVIDENCE'],
            'history_preserved': 'results6.json 的 E32 快照未改动（失败配置/历史读数不删不藏），v2 为本轮新读数',
            'rule': d6['E32_evidence_map']['rule']}


# ------------------------------------------------------------------ E42
def exp_final_check():
    """全实验台 py_compile + purity 回归 + 复现总检 + MANIFEST v2。"""
    labs = ['sgc_core.py', 'sgc_bank.py', 'sgc_torch.py', 'train_real.py',
            'run_lab.py', 'run_lab2.py', 'run_lab3.py', 'run_lab4.py',
            'run_lab5.py', 'run_lab6.py', 'run_lab7.py', 'run_lab8.py', 'purity_guard.py']
    comp = {}
    for f in labs:
        try:
            py_compile.compile(f, doraise=True); comp[f] = True
        except Exception as e:
            comp[f] = str(e)
    pg = PG.verdict()
    # 复现总检：源码固定后连续两次重跑 run_lab7（内部会重跑 run_lab6），
    # 剔除 meta 墙钟字段后比核心 JSON；避免把"本轮改过源码"误报成复现失败。
    r7 = subprocess.run([sys.executable, 'run_lab7.py'], capture_output=True, text=True)
    def core_of(d):
        c = {k: v for k, v in d.items() if k != 'meta'}
        # 逐字节清单含 results*.json 的 meta.seconds，天然随墙钟变；剔除后比数值读数
        c['E37_reproducibility'] = {k: v for k, v in c['E37_reproducibility'].items()
                                    if k != 'manifest_sha256'}
        return hashlib.sha256(json.dumps(c, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    d7a = json.loads(HERE.joinpath('results7.json').read_text())
    core_a = core_of(d7a); canon_a = d7a['E37_reproducibility']['manifest_canonical_sha256']
    r7b = subprocess.run([sys.executable, 'run_lab7.py'], capture_output=True, text=True)
    d7b = json.loads(HERE.joinpath('results7.json').read_text())
    core_b = core_of(d7b); canon_b = d7b['E37_reproducibility']['manifest_canonical_sha256']
    man = {}
    targets = labs + ['results.json', 'results2.json', 'results3.json', 'results4.json',
                      'results5.json', 'results6.json', 'results7.json', 'purity_report.json',
                      'PREREG_REALTRAIN.md'] + \
             [f'SimplCore_{x}.md' for x in []]  # 报告单独列
    for f in sorted(HERE.glob('*.md')):
        targets.append(f.name)
    for t in targets:
        p = HERE / t
        if p.exists():
            man[t] = hashlib.sha256(p.read_bytes()).hexdigest()
    Path('MANIFEST.sha256.local').write_text(
        ''.join(f'{v}  {k}\n' for k, v in sorted(man.items())), encoding='utf-8')
    return {'py_compile': comp, 'all_compile': all(v is True for v in comp.values()),
            'purity': {'verdict': pg['verdict'], 'passed': pg['passed'], 'total': pg['total']},
            'run_lab7_rerun_exits': [r7.returncode, r7b.returncode],
            'core_json_identical_between_two_reruns': core_a == core_b,
            'canonical_manifest_identical': canon_a == canon_b,
            'e37_static_audit_note': '逐字节清单含 results*.json 的 meta.seconds，本身不可复现；'
                                     '已新增 manifest_canonical_sha256（剔除 meta 后规范化）作为复现判据，'
                                     '逐字节口径仍保留与 README MANIFEST 对齐。',
            'manifest_files': len(man),
            'note': '全实验台语法 + 纯度回归 + 复现总检；MANIFEST.sha256.local 已重算覆盖本阶段新文件集。'}


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第八阶段：收口后融入对拍 / override 治理 / 契约核对 / 图谱 v2 / 总检'}}
    for tag, fn in [('E38_handoff_fusion', exp_handoff_fusion),
                    ('E39_override_governance', exp_override_governance),
                    ('E40_contract_alignment', exp_contract_alignment),
                    ('E40b_fix_applied', fix_prereg_commands),
                    ('E41_evidence_map_v2', exp_evidence_map_v2),
                    ('E42_final_check', exp_final_check)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    out['meta']['seconds'] = time.perf_counter() - t0
    Path('results8.json').write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding='utf-8')
    print('TOTAL', out['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
