#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「冲线」复算：T9 反传范式依赖的训练系数下界 + 物理载体阶梯。
纯标准库。v2 的 6ND 被称为硬墙是【在全局链式反传前提下】成立；
本脚本证明放宽该前提后下界降为 4ND，并给出可证伪的质量代价。
"""
import math, json

# ---------- 硬件 ----------
P_BF16, P_FP8 = 989e12, 1979e12
K, TDP = 8, 700.0
P_WALL = K*TDP
MFU, U = 0.45, 1.0   # 工程可达档

# ---------- 7B ----------
V, ratio, M, k = 32000, 4.0, 128, 4
d, L = 3584, 36
hh = int(ratio*d)
per = 2*d*d + d*d + M*d + 2*M + d + d*k + 1 + 3*d*hh + 2*d
N = V*d + L*per + d
N_ne = N - V*d
def c_simpl(seq=4096):
    sgc = 2*d*M + 10*d*math.log2(2*seq) + 6*d + 22*d
    return 6*N_ne + 3*L*sgc
c = c_simpl()
D = 20*N
C6 = c*D            # v2 口径：c/(6N)=0.9876，不用 6*N*D 以保持一致

out = {'config':{'N':N,'N_nonemb':N_ne,'L_layers':L,'c_per_token':c,
                 'D_chinchilla':D,'C_6ND':C6}}

# ================= T9 : 系数下界 =================
# 逐项 FLOPs/token（N_l 求和 = N）
#  全局链式 BP:       fwd 2N + dgrad 2N + wgrad 2N = 6N
#  FF 双前向对比:     2次fwd 4N + wgrad 2N      = 6N  (不省算力)
#  单次前向局部目标:   fwd 2N + wgrad 2N         = 4N  ← 冲线点
#  局部+稀疏更新 n:    fwd 2N + wgrad 2n         = 2N+2n
#  绝对下界(全参每token一次乘加+一次更新):        = 4N
variants = [
 ('T1  全局链式反传 BP (v1 硬墙前提)',        6.0, '当前','是'),
 ('FF  双前向正负对比 (Hinton)',              6.0, '省显存不省算力','是'),
 ('T9  单次前向局部监督 (LBP/SLL/DGL)',       4.0, '冲线：dgrad 项消失','是'),
 ('局部 + 稀疏更新 n≪N (PEFT类)',              2.0, '≈2N，但非全参 from-scratch','否'),
 ('全 activation checkpointing (误开)',        8.0, '反而 +33%','是'),
]
def hours(C, P=P_FP8, eta=MFU, u=U): return C/(K*P*eta*u)/3600
out['T9_variants']=[]
for name,coef,note,full in variants:
    Cx = C6*(coef/6.0)   # 相对 v2 参考口径缩放，保证 6N 档=230.9h
    out['T9_variants'].append({'variant':name,'coef_times_N':coef,
        'C':Cx,'hours_L5':hours(Cx),'gpu_hours':hours(Cx)*K,
        'note':note,'full_param_from_scratch':full,
        'saving_vs_6ND':1-Cx/C6})

# 硬件下限也随系数变
out['hardware_floor']=[{'coef':q,'hours':hours(C6*(q/6.0),P_FP8,1.0,1.0),
                        'gpu_hours':hours(C6*(q/6.0),P_FP8,1.0,1.0)*K}
                       for q in (6,4,2)]

# ================= 条件乘积（严标：非可达收益） =================
# 三个乘数都只在各自前提成立时才可用，禁止当经验倍率连乘
m_moe = 0.277            # MoE 激活比 0.15，改 N_eff
m_fano_state = 33.3e9/D  # Fano/MDL 样本下界（状态口径 16bit/param）
m_fano_emp   = 7.5e9/D   # 实证记忆口径 3.6bit/param
m_coef = 4/6             # T9
base = hours(C6*(4/6.0))   # 4ND 工程档（v2 口径）
out['conditional_products']={
 'warning':'以下为【条件乘积】不是已验证收益；每项需单独实测，禁止连乘报预算',
 'base_4ND_L5_hours':base,
 'x_MoE_r0.15':base*m_moe,
 'x_MoE_x_Fano_state':base*m_moe*m_fano_state,
 'x_MoE_x_Fano_empirical':base*m_moe*m_fano_emp,
 'multipliers':{'m_coef_6to4':m_coef,'m_MoE':m_moe,
                'm_Fano_state':m_fano_state,'m_Fano_emp':m_fano_emp}}

# ================= 显存：局部目标的另一笔红利 =================
# BP 需存全部 L 层激活；局部目标只需本层
act_per_layer = 4096*d*2            # bf16, seq 4096
out['memory']={
 'BP_activations_bytes':act_per_layer*L,
 'local_objective_activations_bytes':act_per_layer,
 'reduction_factor':L,
 'note':'SLL 实测：BP 显存随深度线性，局部学习恒定；LBP 报告相对 CNN-BP 省 48%'}

# ================= 物理载体阶梯（能耗） =================
# v2: 实际 914h × 8 × 700W
E_actual = 913.7*3600*P_WALL
E_landauer = 1.055e-9
# 存内计算：全口径 1–10 pJ/op vs GPU 10–100 pJ/op → 诚实 1–2 个数量级
# 可逆计算：Vaire Ice River 实测回收因子 1.77 / 1.41；路线图 4000× / 10–15y
out['carrier_ladder']=[
 {'carrier':'数字 CMOS (现状 8×H800)','efficiency_gain':1,'E_J':E_actual},
 {'carrier':'模拟存内计算 全口径 (含ADC/DAC)','efficiency_gain':10,
  'E_J':E_actual/10,'source':'1–10 pJ/op vs GPU 10–100 pJ/op；NSFC 实测 7.58–9.65 pJ/bit'},
 {'carrier':'模拟存内计算 阵列口径 (宣传值)','efficiency_gain':1000,
  'E_J':E_actual/1000,'source':'0.01 pJ/op 阵列；不可当系统能效'},
 {'carrier':'绝热可逆 CMOS 路线图','efficiency_gain':4000,
  'E_J':E_actual/4000,'source':'Vaire 路线图 4000× / 10–15 年；Ice River 实测回收因子 1.77/1.41'},
 {'carrier':'L1 Landauer 擦除界','efficiency_gain':E_actual/E_landauer,
  'E_J':E_landauer,'source':'物理下界，需逻辑可逆 + 准静态驱动'},
]
out['carrier_gap']={'E_actual_J':E_actual,'E_landauer_J':E_landauer,
                    'ratio':E_actual/E_landauer}

# ================= 可证伪预测：locality 的质量代价 =================
# Cornell arXiv 2609.33240: FFA 表示核随深度指数收缩到秩一，容量不随深度增长；
# BP 链式信号保留每层多样性。→ 预测 ppl gap 随 L 单调增
out['falsifiable_prediction']={
 'claim':'局部目标 (4ND) 的 held-out ppl 与 BP 的差距随层数 L 单调增大',
 'reason':'层间表示分布漂移导致 error floor +  pairwise kernel 秩一塌缩',
 'test':'L ∈ {4, 8, 18, 36} 各跑 4ND 与 BP，同参数同 token，配对 CI',
 'accept_if':'L=36 时 ppl 差 ≤5% 且 32K 外推不掉点',
 'reject_if':'gap 随 L 单调显著增大 → 4ND 只适用浅层/端侧',
 'extra_risk':'SGC 是跨序列 FFT 全局算子，长程结构逐层累积，对层间无梯度耦合可能比 Transformer 更敏感'}

json.dump(out,open('breakthrough_results.json','w'),indent=1,ensure_ascii=False)

# ---------------- 打印 ----------------
print(f'N={N/1e9:.4f}B  L={L}  D={D/1e9:.1f}B  C6={C6:.3e} FLOPs')
print('\n=== T9 系数下界（工程档 FP8/MFU.45/u1）===')
for v in out['T9_variants']:
    print(f'  {v["variant"]:<40} {v["coef_times_N"]:>3.0f}N  '
          f'{v["hours_L5"]:7.1f} h  {v["gpu_hours"]:7.0f} GPU·h  '
          f'省 {v["saving_vs_6ND"]*100:5.1f}%  | {v["note"]}')
print('\n=== 硬件下限随系数 ===')
for x in out['hardware_floor']:
    print(f'  {x["coef"]}N → {x["hours"]:.1f} h / {x["gpu_hours"]:.0f} GPU·h')
print(f'\n=== 条件乘积（严禁当预算）===')
cp=out['conditional_products']
print(f'  4ND 基线 {cp["base_4ND_L5_hours"]:.1f} h')
print(f'  ×MoE(.277)           {cp["x_MoE_r0.15"]:.1f} h')
print(f'  ×MoE×Fano状态(.235)  {cp["x_MoE_x_Fano_state"]:.2f} h')
print(f'  ×MoE×Fano实证(.053)  {cp["x_MoE_x_Fano_empirical"]:.2f} h')
print(f'\n=== 显存 ===')
print(f'  BP {out["memory"]["BP_activations_bytes"]/1e9:.2f} GB → 局部 '
      f'{out["memory"]["local_objective_activations_bytes"]/1e9:.3f} GB，省 {L}×')
print(f'\n=== 物理载体 ===')
for x in out['carrier_ladder']:
    print(f'  {x["carrier"]:<32} {x["efficiency_gain"]:>12.3g}×  E={x["E_J"]:.3e} J')
print(f'  现实/L1 = {out["carrier_gap"]["ratio"]:.3e}×')
