#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SimplCore 训练成本「物理极限阶梯」L0–L7 完整复算（纯标准库）。

v2 相对 v1 的三处实质修正：
  (1) Landauer 用错：v1 假设「每 FLOP ≥1 bit 不可逆」，得 17 J；
      正确下界只惩罚【净擦除的信息量】（Bennett 1982 可逆计算可绕过 FLOP 本身）。
  (2) 新增信息论层：权重容量 vs 语料信息量 → 过训练是信息瓶颈下的必然。
  (3) 新增量子速度层（Margolus-Levitin / Bremermann / Lloyd）并证明其不约束。
"""
import math, json

# ============================ 物理常量 ============================
kB   = 1.380649e-23          # J/K
T    = 300.0                 # K
kTln2= kB*T*math.log(2)      # J/bit
hbar = 1.054571817e-34       # J·s
c_light = 2.99792458e8     # m/s（勿用 c：后面 c 表示每 token FLOPs）
hP   = 6.62607015e-34        # J·s
ML_per_J = 2/(math.pi*hbar)  # op/(s·J), Margolus-Levitin
Bremermann = c_light*c_light/hP          # bit/(s·kg)


# ============================ 硬件 ============================
P_BF16, P_FP8, P_FP32 = 989e12, 1979e12, 67e12
BW_HBM, BW_NVL, HBM, TDP, K = 3.35e12, 400e9, 80e9, 700.0, 8
P_WALL = K*TDP               # 8 卡满载 5600 W
RIDGE  = P_BF16/BW_HBM

# ============================ 7B 配置（仓库解析公式） ============================
V, ratio, M, k = 32000, 4.0, 128, 4
d, L = 3584, 36
hh = int(ratio*d)
per = 2*d*d + d*d + M*d + 2*M + d + d*k + 1 + 3*d*hh + 2*d
N   = V*d + L*per + d
N_ne= N - V*d
def c_simpl(seq=4096):
    sgc = 2*d*M + 10*d*math.log2(2*seq) + 6*d + 22*d
    return 6*N_ne + 3*L*sgc
c = c_simpl()
D = 20*N                  # Chinchilla
C = c*D

out = {'config':{'N':N,'N_nonemb':N_ne,'d':d,'L':L,'M':M,'V':V,
                 'c_flops_per_token':c,'D_chinchilla':D,'C_FLOPs':C},
       'constants':{'kTln2_J_per_bit':kTln2,'hbar':hbar,
                    'ML_ops_per_s_per_J':ML_per_J,
                    'Bremermann_bit_per_s_per_kg':Bremermann}}

# ==================== L0 量子 / 宇宙极限 ====================
# Margolus-Levitin: ops/s <= 2E/(pi*hbar); E = 平均能量 above ground
# 以 8 卡 5600 W 作为可用平均能量的保守上界
ops_max_ML   = ML_per_J*P_WALL
t_ML         = C/ops_max_ML                       # 量子速度给出的最短时间
E_min_ML_1s  = C/(ML_per_J*1.0)                   # 若要求 1 秒跑完所需最小能量
# Lloyd 1kg 终极笔记本: E=mc^2
E_1kg = c_light*c_light
ops_1kg = ML_per_J*E_1kg
bits_1kg_Lloyd = ops_1kg                          # 数量级
out['L0_quantum']={
  'ML_ops_per_s_at_5600W':ops_max_ML,
  't_min_Margolus_Levitin_s':t_ML,
  'E_min_for_1s_J':E_min_ML_1s,
  'Lloyd_1kg_ops_per_s':ops_1kg,
  'Bremermann_bit_per_s_per_kg':Bremermann,
  'verdict':'不约束：t_ML 比工程极限小 ~19 个数量级'}

# ==================== L1 热力学（Landauer，v2 修正） ====================
# 语料熵率：英文 0.6–1.1 bit/char, ~4 char/token -> 2.4–4.4 bit/token
h_rates = {'low':2.4,'mid':3.4,'high':4.4}
b_weight = 16          # bf16 权重状态 bit/param
cap_emp  = 3.6         # 实证记忆容量 bit/param (GPT-style)
I_w_state = N*b_weight
I_w_emp   = N*cap_emp
L1={}
for name,h in h_rates.items():
    I_in = D*h
    erased = max(0.0, I_in - I_w_state)
    E = erased*kTln2
    t = E/P_WALL
    L1[name]={'h_bit_per_token':h,'I_in_bit':I_in,'I_w_state_bit':I_w_state,
              'erased_bit':erased,'E_landauer_J':E,'t_at_5600W_s':t}
# v1 错误口径：每 FLOP 1 bit
E_v1 = C*kTln2
out['L1_thermo']={
  'scenarios':L1,
  'I_w_empirical_3.6bit_per_param':I_w_emp,
  'v1_wrong_E_J':E_v1,
  'v2_corrected_E_J_mid':L1['mid']['E_landauer_J'],
  'correction_factor':E_v1/L1['mid']['E_landauer_J'],
  'note':'Bennett 1982: 逻辑可逆计算不在 FLOP 处耗能，只惩罚净擦除/初始化/输出'}

# ==================== L2 信息论容量 ====================
# 无损记忆上界：D_max = N*b / h ；实证容量口径 D_max_emp = N*3.6/h
D_max_state = {n:I_w_state/h for n,h in h_rates.items()}
D_max_emp   = {n:I_w_emp/h   for n,h in h_rates.items()}
out['L2_information']={
  'log2_V':math.log2(V),
  'bits_per_param_state':b_weight,
  'bits_per_param_empirical':cap_emp,
  'memorizable_bit_per_token_at_20tok_param':cap_emp/20,
  'D_max_lossless_state':D_max_state,
  'D_max_lossless_empirical':D_max_emp,
  'D_chinchilla':D,
  'overtrain_ratio_state_mid':D/D_max_state['mid'],
  'overtrain_ratio_empirical_mid':D/D_max_emp['mid'],
  'verdict':'D >> D_max ⇒ 训练必为有损压缩/泛化，不是记忆；过训练是信息瓶颈下的必然'}

# ==================== L3 算法复杂度 ====================
out['L3_algorithmic']={'C_6ND':6*N*D,'C_actual':C,'c_over_6N':c/(6*N),
    'C_8ND_with_full_checkpointing':8*N*D,
    'verdict':'一阶梯度+全参稠密下不可降；全 checkpointing 反而升到 8ND'}

# ==================== L4–L7 卡时阶梯 ====================
def hours(P,eta,u,scale=1.0): return C*scale/(K*P*eta*u)/3600
ladder=[
 ('L7 当前基线 (BF16/MFU.35/u.65)', P_BF16,0.35,0.65,1.0),
 ('L6 条件计算 MoE r=0.15 (改 N)', P_FP8,0.45,1.0,0.277),
 ('L5 工程可达下界 (FP8/MFU.45/u1)', P_FP8,0.45,1.0,1.0),
 ('L4 硬件理论下限 (FP8/MFU=1/u1)', P_FP8,1.00,1.0,1.0),
 ('L3 算术下界 6ND (C 固定)',        P_FP8,1.00,1.0,1.0),
]
out['L4_L7_ladder']=[{'level':n,'hours':hours(P,e,u,s),
                      'gpu_hours':hours(P,e,u,s)*K,
                      'days':hours(P,e,u,s)/24}
                     for n,P,e,u,s in ladder]

# ==================== 逐项损耗账本 ====================
# 严格链路：L4(硬件下限) → L7(当前基线) 只有三项，连乘必须自洽
core_items=[
 ('精度 BF16→FP8 稠密',        P_FP8/P_BF16, '可：需 FP32 master + 细粒度量化（T3）', 'Tensor Core 峰值 989→1979 TFLOPS'),
 ('MFU 1.00→0.35',             1/0.35,       '部分：roofline / 非矩阵乘算子 / 通信暴露', 'T5 + T7；Llama3 405B 实测 38–43%'),
 ('排期 u 1.00→0.65',          1/0.65,       '可：断点/评测/数据管线不阻塞', '工程，非物理'),
]
prod=1.0
for _,f,_,_ in core_items: prod*=f
L4=hours(P_FP8,1.0,1.0); L7=hours(P_BF16,0.35,0.65)
# 单列：处理不当会「额外叠加」的惩罚项，不参与 L4→L7 连乘
risk_items=[
 ('fp32 FFT 常数税',           1.057,'部分：IIR 递推状态须 fp32（scaling.py 注释）','T5；mixer 占 0.38% FLOPs 却吃 5.4% 时间'),
 ('通信暴露 (B_global 不足)',   1.11,'可隐藏不可消除','T7：0.062 s/step 下界'),
 ('误开全 checkpointing',       8/6, '不要开','T1：6ND→8ND，反而 +33%'),
 ('6ND 参数项',                 1.00,'不可归零（除非 MoE 改 N_eff）','T1 硬墙'),
]
out['loss_ledger']={
  'core_chain':[{'item':n,'factor':round(f,4),'zeroable':z,'reason':r} for n,f,z,r in core_items],
  'product_L4_to_L7':prod,
  'L4_h':L4,'L4_times_product':L4*prod,'L7_h':L7,
  'identity_check_pass':abs(L4*prod-L7)<1e-6,
  'risk_items_not_in_chain':[{'item':n,'factor':round(f,4),'zeroable':z,'reason':r}
                             for n,f,z,r in risk_items]}
out['loss_ledger_check']={'L4_h':L4,'L4_times_product':L4*prod,'L7_h':L7}

# ==================== 散热 / 光速（工程物理） ====================
out['engineering_physics']={
  'power_W_8cards':P_WALL,
  'heat_flux_W_per_cm2_single_die':TDP/8.14,   # H100 die ~814 mm^2 = 8.14 cm^2
  'light_cross_1m_s':1/c_light,
  'nvlink_comm_latency_floor_s':(2*(K-1)/K*N*2)/BW_NVL,
  'verdict':'功率密度与热阻才是 700W/卡 的物理来源；光速延迟不是瓶颈，带宽才是'}

json.dump(out,open('limits_ladder_results.json','w'),indent=1,ensure_ascii=False)

# ============================ 打印 ============================
print(f'N={N/1e9:.4f}B  c={c/1e9:.3f} GFLOP/tok  D={D/1e9:.1f}B  C={C:.3e} FLOPs')
print(f'kTln2={kTln2:.4e} J/bit | ML={ML_per_J:.3e} op/(s·J) | Bremermann={Bremermann:.3e} bit/(s·kg)')
print(f'\nL0 量子: 8卡 5600W → ops_max={ops_max_ML:.3e}/s, t_ML={t_ML:.3e}s (不约束)')
print(f'         Lloyd 1kg = {ops_1kg:.3e} ops/s')
print(f'\nL1 Landauer 修正:')
for n,v in L1.items():
    print(f'  h={v["h_bit_per_token"]} bit/tok: I_in={v["I_in_bit"]:.3e} bit, '
          f'擦除={v["erased_bit"]:.3e} bit, E={v["E_landauer_J"]:.3e} J, t={v["t_at_5600W_s"]:.3e}s')
print(f'  v1 错误值 {E_v1:.2f} J → 修正倍数 {E_v1/L1["mid"]["E_landauer_J"]:.2e}×')
print(f'\nL2 信息论: 每 token 可记忆 {cap_emp/20:.3f} bit (vs 语料固有 2.4–4.4 bit)')
print(f'  D_max(状态口径,h=3.4)={D_max_state["mid"]/1e9:.1f}B, 实际 D={D/1e9:.1f}B, '
      f'过训练比={D/D_max_state["mid"]:.2f}×')
print(f'  D_max(实证3.6bit/param)={D_max_emp["mid"]/1e9:.1f}B, 过训练比={D/D_max_emp["mid"]:.1f}×')
print(f'\nL3: C_6ND={6*N*D:.3e}, c/(6N)={c/(6*N):.4f}, 全ckpt→{8*N*D:.3e}')
print(f'\n阶梯:')
for x in out['L4_L7_ladder']:
    print(f'  {x["level"]:<40} {x["hours"]:8.1f} h = {x["gpu_hours"]:8.0f} GPU·h')
print(f'\n损耗连乘 L4→L7 = {prod:.3f}× (恒等核验 {L4*prod:.1f}h vs L7 {L7:.1f}h, PASS={out["loss_ledger"]["identity_check_pass"]})')
print(f'单卡热流密度 ≈ {TDP/8.14:.1f} W/cm²；通信下界 {out["engineering_physics"]["nvlink_comm_latency_floor_s"]:.4f}s/step')
