#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SimplCore 检索旁路：状态账 / 信息论合法性 / 可证伪判据复算。
纯标准库。不产生任何「已超越」主张，只给预算与判据。

核心：v5 引理 A 禁止的是【无损记忆全序列】；检索任务只需按失真 ε
保留 K 个关键关联（K≪L），所需记忆 ~ K·log2(L)，与 L 仅对数相关。
有界旁路 B≥K 即可，不必 Ω(L)，且不违反引理 A。
"""
import math, json

# ---------- 仓库已知量 ----------
SGC_STATE_B   = 36868            # README: 常驻状态恒定
ATTN_1M_KV_B  = 120*1024**3     # README 对照口径: 1M KV ~120 GiB
PROBE = {'SGC':0.398,'local_conv':0.427,'attention':1.000,'chance':0.125}

# ---------- 旁路规格（可调，与 Qwen3-1.7B 接口对齐） ----------
d_slot        = 128             # head_dim=128（须显式读 config，见兼容层）
bytes_per_el  = 2               # bf16
slot_B        = 2*d_slot*bytes_per_el   # key+value = 512 B
B_OPTIONS     = [256, 512, 2048, 4096]
L_OPTIONS     = [8192, 32768, 131072]  # 8K / 32K / 128K
K_OPTIONS     = [1, 4, 16]             # 任务需保留的关键关联数

out = {'known':{'SGC_state_B':SGC_STATE_B,'attention_1M_KV_B':ATTN_1M_KV_B,
                'probe_2layer':PROBE,'slot_B':slot_B,'d_slot':d_slot},
       'note':'HOLA(arXiv 2607.02303) 340M/15Btok 的 PPL 22.92 vs Transformer++ 26.88 '
              '是【外部可行性锚点】，不是本仓库结果，禁止写入申请表作为已达成指标。'}

# ---------- 1. 状态账：O(1) → O(B)，但仍与 L 无关 ----------
state = []
for B in B_OPTIONS:
    sidecar = B*slot_B
    total   = SGC_STATE_B + sidecar
    state.append({'B_slots':B,'sidecar_B':sidecar,'total_B':total,
                  'total_KiB':total/1024,
                  'vs_1M_KV_ratio':ATTN_1M_KV_B/total,
                  'vs_pure_SGC_growth':total/SGC_STATE_B})
out['state_ledger'] = {
 'rows':state,
 'verdict':'B 固定 ⇒ 常驻状态仍与序列长度 L 无关（对 L 是 O(1)），'
           '但不再是 36,868 B。申请表必须改写为「核心状态 36,868 B 恒定 + '
           '有界旁路 B×512 B」，禁止再写绝对「无 KV 缓存 / 无外部记忆」。',
 'B_recommended':512,
 'total_at_B512_KiB':[r for r in state if r['B_slots']==512][0]['total_KiB']}

# ---------- 2. 信息论合法性：推论 Ω-2（任务条件化检索） ----------
# 引理 A: ΔI_erase ≥ D·h − N·b，禁止 H(X|θ)=0 的无损记忆。
# 率失真放松: 只要求保留 K 个「关键关联」，允许对其余 L−K 个 token 有损。
# 1-of-L 索引信息 = log2(L) bit/关联；每个关联还需 v = 2·d·16 bit 的 key+value。
v_bits = 2*d_slot*16           # bf16 key+value = 4096 bit
info = []
for L in L_OPTIONS:
    for K in K_OPTIONS:
        idx = K*math.log2(L)
        payload = K*v_bits
        R_eps = idx + payload
        need_slots = K                     # B ≥ K 即可
        info.append({'L':L,'K':K,'index_bits':idx,'payload_bits':payload,
                     'R_eps_bit':R_eps,
                     'R_eps_KiB':R_eps/8/1024,
                     'B_min_slots':need_slots,
                     'B512_sufficient':need_slots<=512,
                     'scaling_in_L':'log2(L)'})
out['Omega2_task_conditioned'] = {
 'statement':'引理 A 禁止 H(X|θ)=0（无损记忆全序列）；'
             '若定义任务失真 ε 只要求保留 K 个关键关联（K≪L），'
             '则 I_mem ≥ R(ε) ≈ K·log2(L) + K·v，与 L 仅【对数】相关。'
             '有界旁路 B≥K 即可，不必 Ω(L)，不违反引理 A。',
 'rows':info,
 'v_bits_per_assoc':v_bits,
 'why_beats_naive_Omega_L':'仓库 SNR≈√(S/L) 与「需 Ω(L) 状态」是对【任意序列无损指向】的界；'
   'needle/MQAR 类任务的失真函数只对 K 个关联计损，率失真 R(ε) 远小于 H(X)。',
 'honest_scope':'「超越 attention」的合法含义 = 同等算力/显存预算 + 长度外推下的比较；'
   '不是表达力层级的超越（后者被 Ye et al. arXiv 2602.01763 严格禁止：'
   '0 层 full 严格弱于有 full，有 full 严格弱于纯 full）。'}

# ---------- 3. 可证伪判据 ----------
def two_prop_n(p0, delta, alpha=0.05, power=0.80):
    """两独立比例检验近似样本量（每臂）。"""
    z_a, z_b = 1.959963985, 0.841621234
    p1 = p0+delta
    pbar = (p0+p1)/2
    n = 2*(z_a+z_b)**2*pbar*(1-pbar)/(delta**2)
    return math.ceil(n)
rows=[]
for p0 in [0.80,0.90,0.95]:
    for delta in [0.02,0.05,0.10]:
        rows.append({'baseline_acc':p0,'target_delta':delta,
                     'n_per_arm':two_prop_n(p0,delta)})
out['falsification_protocol'] = {
 'design':'冻结语料 / 参数偏差 ≤5% / 同 token 预算 / ≥5 seeds / '
          '配对 bootstrap CI（复用 core/eval/equal_budget.py）',
 'baselines':['同参 full softmax attention','Mamba2','Gated DeltaNet (或 KDA)'],
 'tasks':['MQAR','Needle-in-a-Haystack @8K/32K/128K（训练 2K–8K，测 16× 外推）',
          'FDA / SWDE / SQuAD 精确提取','逐字长串复制','Wikitext PPL'],
 'accept_criteria':[
   '32K needle ≥ full-attention 均值 − 1σ（配对 CI 下界）',
   '128K 外推衰减小于 full attention（长度鲁棒性）',
   'PPL 不劣于 full attention +2%',
   'delta_sidecar 显著 > 0（旁路真的参与前向，非 teacher 独撑）',
   'B=512 时总常驻状态 ≤ 300 KiB，且对 L 恒定'],
 'reject_criteria':[
   '只在短序列赢、128K 掉点',
   'delta_sidecar ≈ 0（等价于没换 mixer）',
   '去掉 RMSNorm-γ 锐化后收益消失 → 说明只是平均不是检索',
   '去掉 surprise 淘汰改 recency 后无差异 → 写入策略无贡献'],
 'ablations':['去 sidecar（纯 SGC）','去 surprise 淘汰（改 recency）',
              '去 RMSNorm-γ 锐化（复用 L2 归一化 q/k）','门控 g_t 固定 0.5'],
 'sample_size_two_prop':rows,
 'note':'配对设计实际所需 n 通常小于上表独立两比例近似；上表仅作量级规划。'}

# ---------- 4. 规模阶梯（迁移支线不作精度证据） ----------
out['scale_ladder']=[
 {'stage':'S0 已有','scale':'202,036 参数 / 2 核 CPU','purpose':'机制可实现 + gradcheck','claims_allowed':'可训练性'},
 {'stage':'S1 检索 A/B【推荐先做】','scale':'340M from-scratch / 15B tok',
  'purpose':'对齐 HOLA 外部锚点，冻结语料跑 §3 全套判据',
  'claims_allowed':'检索精度比较（归因干净）','why':'迁移模型能力来自 teacher，不能证架构'},
 {'stage':'S2 迁移兼容 demo','scale':'Qwen3-1.7B → SimplCore',
  'purpose':'接口兼容 + 数值等价 + delta_sidecar 防假迁移','claims_allowed':'兼容性/可训练性，不作精度证据'},
 {'stage':'S3','scale':'1B×24h 对照 Mamba2 / 单张 目标加速设备','purpose':'不占申请额度','claims_allowed':'同预算对照'},
 {'stage':'S4 主预算','scale':'7B from-scratch / 141.4B tok / 8×H800 ≈38 天',
  'purpose':'规模泛化 + 长序列 + 多卡扩展效率','claims_allowed':'需多 seed 配对 CI'}]

json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'sidecar_budget_results.json'),'w'),indent=1,ensure_ascii=False)

# ---------- 打印 ----------
print('========== 旁路状态账 ==========')
print(f'SGC 核心 {SGC_STATE_B:,} B | slot {slot_B} B | 1M KV {ATTN_1M_KV_B:,} B')
for r in state:
    print(f'  B={r["B_slots"]:>4}: sidecar {r["sidecar_B"]:>9,} B | 合计 '
          f'{r["total_KiB"]:>8.1f} KiB | 仍为 1M-KV 的 1/{r["vs_1M_KV_ratio"]:,.0f}')
print(f'\n→ 推荐 B=512，合计 {[r for r in state if r["B_slots"]==512][0]["total_KiB"]:.1f} KiB，'
      f'对 L 仍恒定，但【必须改口径】')
print('\n========== 推论 Ω-2（任务条件化检索） ==========')
for L in L_OPTIONS:
    row=[r for r in info if r['L']==L and r['K']==1][0]
    print(f'  L={L:>6}: K=1 需 R(ε)={row["R_eps_bit"]:>8.0f} bit '
          f'({row["R_eps_KiB"]:.2f} KiB), 索引仅 {row["index_bits"]:.1f} bit = log2(L)')
print('  ⇒ B≥K 即可，不必 Ω(L)；与引理 A 不冲突')
print('\n========== 判据样本量（独立两比例近似） ==========')
for r in rows[:6]:
    print(f'  p0={r["baseline_acc"]:.2f} δ=+{r["target_delta"]:.2f} → n≈{r["n_per_arm"]:,}/臂')
print('\n========== 2 层探针（仓库自述，未改善） ==========')
for k,v in PROBE.items(): print(f'  {k:<12} {v:.3f}')
