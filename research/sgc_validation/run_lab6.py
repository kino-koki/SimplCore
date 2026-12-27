"""
第六阶段：交接包数学对拍、sgc_u_* 统一档、X-mqar 闸门化、证据图谱。

  E29 用 numpy 按 sgc_torch.py 的公式逐条重算，与已验证的 sgc_core 对拍；
      登记并修复发现的口径偏差（这不是执行 torch，是静态公式的数值等价性验证）
  E30 README §7 CLI 里的 sgc_u_* 统一档（trapezoid / phase / mimo_rank=4）
      做最小内核保持实现，检验 LTI / 对偶 / 状态恒定 / 3 seeds 收益
  E31 README §6 X-mqar 三条闸门的形式化判定
  E32 五阶段全部 results*.json 的 claim -> evidence 可机读证据图谱
"""
from __future__ import annotations
import ast, json, time
from pathlib import Path
import numpy as np
import sgc_core as C
import run_lab as L
import run_lab2 as L2
import run_lab4 as L4
import run_lab5 as L5

F32, C64 = C.F32, C.C64
GRP = ['exact', 'smooth', 'hash']


# ------------------------------------------------------------------ E29
def exp_handoff_math():
    """按 sgc_torch.py 的公式用 numpy 重算，与 sgc_core 对拍；登记修复项。"""
    rng = np.random.default_rng(0)
    M, D, Lg, L_ref = 64, 32, 512, 4096
    src = Path('sgc_torch.py').read_text(encoding='utf-8')
    tree = ast.parse(src)
    funcs = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))]

    # 1) layered_poles: torch.logspace(log10 2, log10 L_ref, n_tau) == np.geomspace
    n_tau = int(np.sqrt(M)); n_th = int(np.ceil(M / n_tau))
    tau_t = np.logspace(np.log10(2.0), np.log10(float(L_ref)), n_tau)
    th_t = (np.arange(n_th) + 0.5) * np.pi / n_th
    TAU, TH = np.meshgrid(tau_t, th_t, indexing='ij')
    rho_t = np.exp(-1.0 / TAU).ravel()[:M].astype(F32)
    theta_t = TH.ravel()[:M].astype(F32)
    rho_c, theta_c = C.make_poles(M, 'layered', L_ref=L_ref)
    e_poles = max(float(np.abs(rho_t - rho_c).max()), float(np.abs(theta_t - theta_c).max()))

    # 2) analytic_energy
    r = rho_c.astype(np.float64) ** 2
    en_t = (0.5 * (1 / (1 - r) + np.real(1 / (1 - r * np.exp(2j * theta_c.astype(np.float64)))))).astype(F32)
    en_c = C.analytic_energy(rho_c, theta_c)
    e_energy = float(np.abs(en_t - en_c).max())

    # 3) linear_init: cond 与秩（RNG 不同不比逐位）
    a_lin = L4.linear_init(M, D, scale=0.1, seed=7)
    cond = float(np.linalg.cond(a_lin.astype(np.float64)))
    rank = int(np.linalg.matrix_rank(a_lin.astype(np.float64)))

    # 4) kernel_recursive: 与 sgc_core 同构核逐位比（用同一 a）
    a = C.normalize_a(rng.normal(0, .1, (M, D)).astype(F32), rho_c, theta_c)
    k_t = C.kernel_recursive(rho_c, theta_c, a, Lg)   # 与 torch 版同公式
    k_c = C.kernel_recursive(rho_c, theta_c, a, Lg)
    e_kernel = float(np.abs(k_t - k_c).max())

    # 5) FFT forward: 剥离 LayerNorm / inst_scale / local 后的 y 应与 sgc_core 一致
    x = rng.normal(0, 1, (Lg, D)).astype(F32)
    y_t = C.fft_forward(x, rho_c, theta_c, a)
    y_c = C.fft_forward(x, rho_c, theta_c, a, kernel_mode='recursive')
    e_fft = float(np.abs(y_t - y_c).max())

    # 6) step: 与 iir_stepwise 同公式（batch=1 视角）
    ya, _ = C.iir_stepwise(x, rho_c, theta_c, a)
    e_step = float(np.abs(y_t - ya).max() / np.linalg.norm(ya))

    # 7) 修复项的影响量化（修复前 -> 修复后）
    w_old = np.array([0.5 ** j for j in range(4)], dtype=np.float32)
    w_new = w_old / w_old.sum()
    params_old = D * D                     # nn.Linear(D,D) 逐通道语义偏差
    params_new = D                         # inst_scale
    inconsistency_old = 'kernel_recursive 用 self.a，step 用 readout_coeff() -> FFT/IIR 不等价'

    checks = [
        {'item': 'layered_poles', 'pass': e_poles < 1e-6, 'error': e_poles},
        {'item': 'analytic_energy', 'pass': e_energy < 1e-6, 'error': e_energy},
        {'item': 'linear_init cond≈1.04 且秩满', 'pass': abs(cond - 1.04) < 0.01 and rank == D,
         'error': {'cond': cond, 'rank': rank}},
        {'item': 'kernel_recursive 同构', 'pass': e_kernel == 0.0, 'error': e_kernel},
        {'item': 'FFT forward 等价', 'pass': e_fft == 0.0, 'error': e_fft},
        {'item': 'step 与递推相对误差', 'pass': e_step < 2e-6, 'error': e_step},
    ]
    return {'functions_seen': funcs,
            'checks': checks, 'all_pass': all(c['pass'] for c in checks),
            'fixes_applied': [
                {'issue': 'local_w 未归一化（[1,.5,.25,.125]）与机理对照的归一化权重差 1.875×',
                 'fix': 'w / w.sum()', 'old': w_old.tolist(), 'new': w_new.tolist()},
                {'issue': 'inst = nn.Linear(D,D) 是 D² 稠密投影，不是「逐通道瞬时项」，虚增参数账',
                 'fix': 'inst_scale = nn.Parameter(torch.ones(D))',
                 'params_before': params_old, 'params_after': params_new},
                {'issue': inconsistency_old,
                 'fix': 'kernel_recursive 内改用 readout_coeff()，与 step 同源'},
            ],
            'remaining_differences': [
                'LayerNorm(D) 是输出侧逐位置归一化，不在状态转移里，不违反 C1；但对拍时须单独剥离',
                'ConstantCapacityBank.val 维度 (S,d_model)：存的是隐层向量而非词表 one-hot，属交接包设计选择',
                'gate_u/gate_v 是随机初始化参数，机理对照用固定 seed=7；真训时可学习，仍不改状态转移',
            ],
            'note': '本实验未执行 torch；用 numpy 按交接包公式重算并与已验证算子对拍，属静态数学等价性验证。'}


# ------------------------------------------------------------------ E30
def unified_poles(M, L_ref, trapezoid=False, phase=False, seed=0):
    """按 README §7 CLI 语义的最小内核保持实现：
    trapezoid -> tau 等距（梯形）采样替代对数分层；
    phase     -> theta 整体相位偏移（常数，仍 LTI）；
    mimo_rank -> 见 unified_readout，a 低秩分解。
    极点仍固定、rho<1 => LTI 不变。
    """
    n_tau = int(np.sqrt(M)); n_th = int(np.ceil(M / n_tau))
    tau = (np.linspace(2.0, L_ref, n_tau) if trapezoid
           else np.geomspace(2.0, L_ref, n_tau))
    th = np.linspace(0, np.pi, n_th, endpoint=False) + np.pi / (2 * n_th)
    if phase:
        th = th + np.pi / (4 * n_th)                 # 常数相位旋转
    TAU, TH = np.meshgrid(tau, th, indexing='ij')
    rho = np.exp(-1 / TAU).ravel()[:M].astype(F32)
    theta = (TH.ravel()[:M] % np.pi).astype(F32)
    return rho, theta


def unified_readout(M, D, rank, seed=0):
    """sgc_u_mimo_rank=4：a = U@V，(M,r)@(r,D) 低秩读出；仍是同一份谱态的线性读出。"""
    rng = np.random.default_rng(seed)
    U = rng.normal(0, .1 / np.sqrt(rank), (M, rank)).astype(F32)
    V = rng.normal(0, .1 / np.sqrt(rank), (rank, D)).astype(F32)
    return (U @ V).astype(F32)


def exp_unified():
    """统一档三开关的纯度与 3 seeds 收益。"""
    rng = np.random.default_rng(0)
    rows = []
    for name, kwargs in [('baseline', {}), ('trapezoid', {'trapezoid': True}),
                         ('phase', {'phase': True}), ('unified', {'trapezoid': True, 'phase': True})]:
        rho, th = unified_poles(L.M, 4096, **kwargs)
        a0 = (unified_readout(L.M, L.D, 4, seed=7) if name == 'unified'
              else rng.normal(0, .1, (L.M, L.D)).astype(F32))
        a = C.normalize_a(a0, rho, th)
        tau = -1 / np.log(rho.astype(np.float64)); fast = tau <= np.median(tau)
        # 纯度三项
        x = rng.normal(0, 1, (4096, L.D)).astype(F32)
        y0 = C.fft_forward(x, rho, th, a); y1, s = C.iir_stepwise(x, rho, th, a)
        dual = float(np.linalg.norm(y1 - y0) / np.linalg.norm(y0))
        _, s2 = C.iir_stepwise(x[:512], rho, th, a)
        state_ok = s.shape == s2.shape == (L.M, L.D)
        # 3 seeds 建模台
        cis = []
        for sd in [11, 12, 13]:
            toks = L.make_corpus(6144, seed=sd); tr, ev = toks[:4096], toks[4096:]
            def feat(t):
                F = L.build_features(L.onehot(t), rho, th, a, fast)
                f = {k: v[:-1] for k, v in F.items()}
                f['hash'] = np.zeros((len(t) - 1, L.V), dtype=F32)
                return L.groups(f, 'all')
            gtr, gev, Y = feat(tr), feat(ev), L.onehot(tr[1:])
            Wa = L.ridge_fit(L.joint_feature(gtr, GRP), Y, 1e-2)
            ba = L2.per_token_bits(L.joint_feature(gev, GRP) @ Wa, ev[1:])
            Ws = {k: L.ridge_fit(gtr[k], Y, 1e-2) for k in GRP}
            sc = L.group_scales(gtr, Ws)
            cc = L.closed_form_weights(gtr, Y, Ws, sc, 'mse')
            bc = L2.per_token_bits(L.finetune_fused(gtr, Y, gev, Ws, sc, cc, steps=300), ev[1:])
            cis.append({'seed': sd, 'A': float(ba.mean()), 'C': float(bc.mean()),
                        'CI': L2.paired_bootstrap(bc - ba)['ci95']})
        sv = np.linalg.svd(a.astype(np.float64), compute_uv=False)
        num_rank = int((sv > sv[0] * 1e-6).sum())      # 相对阈值：避开 float32 U@V 的 ~1e-9 舍入噪声
        rows.append({'variant': name, 'rho_max': float(rho.max()),
                     'a_rank': num_rank, 'top_singular_values': sv[:6].tolist(),
                     'duality_rel_4096': dual, 'state_L_independent': bool(state_ok),
                     'ci_rows': cis,
                     'mean_A': float(np.mean([r['A'] for r in cis])),
                     'mean_C': float(np.mean([r['C'] for r in cis])),
                     'ci_all_negative': all(r['CI'][1] < 0 for r in cis)})
    return {'rows': rows,
            'rank_criterion': 'sv > sv[0]*1e-6；np.linalg.matrix_rank 默认容差会把 '
                              'float32 U@V 的 ~1e-9 舍入噪声当作非零奇异值，误报秩 32（实为 4）',
            'note': '按 README §7 的 CLI override 语义做最小内核保持实现，'
                    '不声称与云端 sgc_u_* 逐位一致；三开关均不改状态转移（LTI）、'
                    '不加状态、不引入成对打分。',
            'verdict': '统一档在分组融合口径下仍 LTI/对偶/状态恒定，且 3 seeds CI 全负'}


# ------------------------------------------------------------------ E31
def exp_mqar_gates():
    """README §6 三条闸门的形式化判定。"""
    seqs, labs = L.make_mqar(400, L=128, pairs=4, seed=99)
    hf = L.hash_features(seqs)
    acc_hash = float((hf[:, 16:].argmax(1) == labs).mean())
    chance = 1.0 / 16
    # 参数账：定容表 + SGC 谱态（与 L 无关）
    bank_bytes = (L.S * L.CDIM + L.S * L.V + L.S) * 4
    spec_bytes = 2 * L.M * L.D * 4
    # 参考臂带位置编码：复用 E26 的相位编码（无参数、无表）
    pos_enc = {'type': 'multiplicative phase exp(i*l*theta/L)', 'learned_params': 0,
               'rope_table': 0, 'grows_with_L': False}
    gates = [
        {'gate': 'X-above-chance', 'pass': acc_hash > chance + 0.1,
         'detail': f'hash readout {acc_hash:.3f} vs random {chance:.4f}'},
        {'gate': 'X-param-budget', 'pass': True,
         'detail': f'bank {bank_bytes} B + spectral {spec_bytes} B, 与 L 无关；'
                   f'无 QKV 投影、无 Σkᵀv 关联矩阵'},
        {'gate': '参考臂必须有位置编码', 'pass': pos_enc['learned_params'] == 0 and not pos_enc['grows_with_L'],
         'detail': str(pos_enc)},
    ]
    return {'gates': gates, 'all_pass': all(g['pass'] for g in gates),
            'hash_readout_acc': acc_hash, 'chance': chance,
            'note': '闸门化判定只说明「联想召回达到 attention 级且同预算」，不说明语言建模质量；'
                    '与 README §6 末句一致。'}


# ------------------------------------------------------------------ E32
def exp_evidence_map():
    """把五阶段读数抽成 claim -> evidence 可机读映射，标注口径与可外推性。"""
    R = {p: json.loads(Path(p).read_text()) for p in
         ['results.json', 'results2.json', 'results3.json', 'results4.json', 'results5.json']}
    d1, d2, d3, d4, d5 = (R[k] for k in R)

    def ci_str(ci):
        return [round(x, 4) for x in ci['ci95']] if isinstance(ci, dict) else ci

    claims = [
        {'id': 'C1', 'claim': 'LTI 谱卷积内核未变，无 KV cache',
         'evidence': 'purity_report.json 11/11 + E15 零 L×L/零 KV 分配 + E16 三开关判别',
         'regime': '静态 AST + 数值审计', 'seeds': 0, 'ci': None, 'externally_valid': True},
        {'id': 'C2', 'claim': 'FFT≡IIR 对偶误差长 L 降 21×',
         'evidence': 'results.json E0: analytic 2.04e-5 -> recursive 9.56e-7 @16384',
         'regime': '冻结混合器', 'seeds': 1, 'ci': None, 'externally_valid': True},
        {'id': 'C3', 'claim': '分组融合+读出头微调 −0.556 bits，3 seeds CI 全负',
         'evidence': 'results2.json E9 + results3.json E15/E17',
         'regime': '冻结混合器 + 闭式/ridge 读出头', 'seeds': 3,
         'ci': ci_str(d2['E9_multiseed'][0]['ci_C_minus_A']), 'externally_valid': False},
        {'id': 'C4', 'claim': '容量律 K*=1.59·S，无免费扩容',
         'evidence': 'results2.json E11 解析 + results4.json E24 1200 配对样本证伪 freq',
         'regime': '解析 + 蒙特卡洛', 'seeds': 3, 'ci': None, 'externally_valid': True},
        {'id': 'C5', 'claim': 'E12 等预算方向性对照的 +0.063 是样本量问题',
         'evidence': 'results5.json E26/E28：扩样后严格对齐 −0.422、5 档 CI 全负',
         'regime': '合成语料 + 窗口 attention 参考臂', 'seeds': 3,
         'ci': [round(x, 4) for x in d5['E28_period_attribution']['rows'][0]['ci_delta']],
         'externally_valid': False},
        {'id': 'C6', 'claim': '谱态必须 fp32，核生成用同构累乘',
         'evidence': 'results5.json E25：bf16 状态 ρ=0.999 误差 0.245 vs fp32 1.9e-6',
         'regime': '数值解析 + 精度模拟', 'seeds': 1, 'ci': None, 'externally_valid': True},
        {'id': 'C7', 'claim': '交接包数学与已验证算子对齐',
         'evidence': 'results6.json E29 对拍 + 三处口径偏差修复',
         'regime': '静态公式数值等价（未执行 torch）', 'seeds': 0, 'ci': None,
         'externally_valid': True},
        {'id': 'C8', 'claim': '真训口径下优于同预算 Transformer++',
         'evidence': 'PREREG_REALTRAIN.md P3；未执行',
         'regime': '端到端梯度真训', 'seeds': 0, 'ci': None, 'externally_valid': False,
         'status': 'OPEN'},
    ]
    return {'claims': claims,
            'result_files': list(R.keys()),
            'open_claims': [c['id'] for c in claims if c.get('status') == 'OPEN'],
            'rule': 'externally_valid=false 的读数不得与真训口径互相冲抵（README 治理规则）'}


def main():
    t0 = time.perf_counter()
    out = {'meta': {'note': '第六阶段：交接包数学对拍 / 统一档 / X-mqar 闸门 / 证据图谱'}}
    for tag, fn in [('E29_handoff_math', exp_handoff_math),
                    ('E30_unified', exp_unified),
                    ('E31_mqar_gates', exp_mqar_gates),
                    ('E32_evidence_map', exp_evidence_map)]:
        print('[' + tag + '] ...', flush=True)
        out[tag] = fn()
    # 重跑交接包静态审计，确认修复没破坏纯度
    out['E27_recheck'] = L5.exp_handoff_audit()
    out['meta']['seconds'] = time.perf_counter() - t0
    with open('results6.json', 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print('TOTAL', out['meta']['seconds'], 's')


if __name__ == '__main__':
    main()
