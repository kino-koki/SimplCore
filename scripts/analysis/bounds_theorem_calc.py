#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SimplCore 训练成本物理/数学下界：全部数值可复算，不依赖 torch。

口径逐项对应仓库：
  scaling.py::train_flops_per_token  -> c
  config.py::analytic_params         -> N
  campaign.py::effective_flops       -> u, MFU
  RETRIEVAL_BOUND.md                 -> SNR
"""
import math, json

# ---------- 硬件：NVIDIA H800 SXM 官方规格 ----------
P_BF16   = 989e12      # BF16/FP16 稠密峰值 FLOP/s（1979 是 2:1 稀疏口径）
P_FP8    = 1979e12     # FP8 稠密峰值（稀疏口径 3958 不可用）
P_FP32   = 67e12       # FP32
BW_HBM   = 3.35e12     # HBM3 带宽 B/s
BW_NVL   = 400e9       # NVLink（H100 900，H800 被削）
HBM      = 80e9        # 单卡 80 GB
TDP      = 700.0       # 单卡 W
K        = 8
RIDGE    = P_BF16/BW_HBM
kTln2    = 1.380649e-23*300*math.log(2)   # Landauer @300K, J/bit

# ---------- 7B 配置（仓库 config.py 解析公式，d=3584 L=36 M=128） ----------
V, ratio, M, k = 32000, 4.0, 128, 4
d, L = 3584, 36
h = int(ratio*d)
per = 2*d*d + d*d + M*d + 2*M + d + d*k + 1 + 3*d*h + 2*d
N = V*d + L*per + d
N_ne = N - V*d
def c_simpl(seq=4096):
    sgc = 2*d*M + 10*d*math.log2(2*seq) + 6*d + 22*d
    return 6*N_ne + 3*L*sgc
c = c_simpl()

out = {'N':N,'N_nonemb':N_ne,'d':d,'L':L,'c_flops_per_token':c}

# ---------- T1: 6ND 计算下界 ----------
D = 20*N
C = c*D
C_6ND = 6*N*D
out['T1'] = {'D_chinchilla':D,'C':C,'C_6ND':C_6ND,'ratio_c_over_6N':c/(6*N),
             'note':'c/(6N)≈1: 本架构每 token 成本与标准稠密模型同阶'}

# ---------- T2: 幂律 + 6ND 下的解析最优 ----------
def chinchilla_analytic(C, E,A,B,alpha,beta, coeff=6.0):
    # L=E+A N^-a + B D^-b, D=C/(coeff*N)
    Nstar = (alpha*A/(beta*B))**(1/(alpha+beta)) * (C/coeff)**(beta/(alpha+beta))
    Dstar = C/(coeff*Nstar)
    return Nstar, Dstar, Dstar/Nstar
fits = {
 'Chinchilla原拟合 (Hoffmann)': (1.69,406.4,410.7,0.34,0.28),
 'Besiroglu修正 (2024)':      (1.8172,482.01,2085.43,0.3478,0.3658),
}
out['T2']={}
for name,(E,A,B,a,b) in fits.items():
    Ns,Ds,r = chinchilla_analytic(C,E,A,B,a,b)
    expo=(a-b)/(a+b)
    out['T2'][name]={'N_star':Ns,'D_star':Ds,'D_over_N':r,
                     'exponent_D_over_N_vs_C':expo,
                     'L_star':E+A/Ns**a+B/Ds**b}

# ---------- T3: 低精度不可训练下界 ----------
# 权重 b 位均匀量化到 [-1,1], 步长 Δ=2^{1-b}; Δ/2=2^{-b}
# 若 η·max|g| < 2^{-b} 则所有更新被舍入为 0
out['T3']={}
for eta in (1e-3,3e-4,1e-4):
    for gmax in (0.1,1.0,10.0):
        bmin=math.log2(1/(eta*gmax)) if eta*gmax>0 else float('inf')
        out['T3'][f'eta={eta},gmax={gmax}']={'b_min_bits':bmin,
            'dead_update_if_b_below':bmin}

# ---------- T4: O(1) 状态精确检索不可能 ----------
S_layer = 2*M*d                       # 单层状态浮点
S_full  = S_layer*L
out['T4']={'S_layer':S_layer,'S_full_36layers':S_full,
           'SNR_1M_single':math.sqrt(S_layer/1e6),
           'SNR_1M_full':math.sqrt(S_full/1e6),
           'S_required_for_SNR1_at_L1M':1e6,
           'conclusion':'S≥L=Ω(L) 与 O(1) 状态矛盾'}

# ---------- T5: Roofline / 算术强度 ----------
# 长度 n 的实 FFT: ~5 n log2 n FLOPs, 读写 ~n 个复数(8B) -> I≈0.625 log2 n
def fft_intensity(n): return 5*math.log2(n)/8
out['T5']={'ridge_FLOP_per_byte':RIDGE,
           'fft_intensity':{n:fft_intensity(n) for n in (2048,8192,32768,131072)},
           'bandwidth_bound':all(fft_intensity(n)<RIDGE for n in (2048,8192,32768,131072)),
           'mixer_time_share_fp32':(c-6*N_ne)/P_FP32/((6*N_ne)/P_BF16+(c-6*N_ne)/P_FP32)}

# ---------- T6: Landauer 与实际能耗 ----------
E_landauer = C*kTln2                  # 每 FLOP 至少 1 bit 不可逆（最松下界）
t_bf16 = C/(K*P_BF16*0.35*0.65)/3600
E_actual = t_bf16*3600*K*TDP
out['T6']={'kTln2_J_per_bit':kTln2,
           'E_landauer_J':E_landauer,
           't_bf16_hours':t_bf16,
           'E_actual_J':E_actual,
           'ratio':E_actual/E_landauer,
           'landauer_time_at_8x700W_s':E_landauer/(K*TDP)}

# ---------- T7: 通信下界 ----------
bytes_2psi = 2*(K-1)/K * N * 2       # bf16, DDP/ZeRO-1/2 ring 下界
bytes_3psi = 3*(K-1)/K * N * 2       # FSDP/ZeRO-3
T_comm = bytes_2psi/BW_NVL
tok_s = K*P_BF16*0.35/c
out['T7']={'bytes_2psi':bytes_2psi,'bytes_3psi':bytes_3psi,
           'T_comm_s':T_comm,'tokens_per_sec_cluster':tok_s,
           'B_min_global_batch':{eps:tok_s*T_comm*(1-eps)/eps for eps in (0.05,0.1,0.2)}}

# ---------- 工程可达下界 ----------
cases=[]
for label,P,eta,u,scale in [
  ('当前基线 BF16/MFU.35/u.65',P_BF16,0.35,0.65,1.0),
  ('FP8 稠密',P_FP8,0.35,0.65,1.0),
  ('FP8+MFU.45',P_FP8,0.45,0.65,1.0),
  ('FP8+MFU.45+u=1',P_FP8,0.45,1.0,1.0),
  ('FP8+MFU.45+u1+Muon2x(等效C减半)',P_FP8,0.45,1.0,0.5),
  ('纯硬件理想 MFU=1,u=1 (不可达下限)',P_FP8,1.0,1.0,1.0),
]:
    t=C*scale/(K*P*eta*u)/3600
    cases.append({'case':label,'hours':t,'gpu_hours':t*K,'days':t/24})
out['lower_bounds']=cases

# ---------- MoE 条件计算：唯一能改 6ND 的杠杆 ----------
out['MoE']={}
for r in (1.0,0.5,0.25,0.15,0.10):
    # FFN 占非嵌入参数 ~85%; 共享部分 15% 全激活
    frac = 0.15 + 0.85*r
    Cn = C*frac
    t = Cn/(K*P_FP8*0.45)/3600
    out['MoE'][f'activated_ratio={r}']={'C_over_C0':frac,'C':Cn,
                                        'hours_FP8_MFU045':t}

# ---------- DeepSeek-V3 反推 MFU 交叉核验 ----------
gpu_h_per_T = 180e3
C_v3 = 6*37e9*1e12
P_eff = gpu_h_per_T*3600*P_BF16
out['DeepSeekV3_crosscheck']={'C_per_1T_token_FLOPs':C_v3,
    'H800_GPU_hours_per_1T':gpu_h_per_T,
    'MFU_vs_BF16_dense':C_v3/P_eff,
    'MFU_vs_FP8_dense':C_v3/(gpu_h_per_T*3600*P_FP8),
    'D_over_N_activated':14.8e12/37e9}

json.dump(out,open('bounds_results.json','w'),indent=1,ensure_ascii=False)

# ---------- 打印 ----------
print(f'N={N/1e9:.4f}B  c={c/1e9:.3f} GFLOP/tok  D*={D/1e9:.1f}B  C={C:.3e} FLOPs')
print(f'T1  c/(6N)={c/(6*N):.4f}   C_6ND/C={C_6ND/C:.4f}')
print('\nT2 解析最优:')
for k,v in out['T2'].items():
    print(f'  {k}: N*={v["N_star"]/1e9:.2f}B D*={v["D_star"]/1e9:.1f}B D/N={v["D_over_N"]:.1f} 指数={v["exponent_D_over_N_vs_C"]:+.4f}')
print('\nT3 最低位宽 b_min:')
for k,v in list(out['T3'].items())[:4]: print(f'  {k}: {v["b_min_bits"]:.2f} bit')
print(f'\nT4 单层状态 {S_layer/1e3:.0f}K floats, SNR@1M={math.sqrt(S_layer/1e6):.3f}; 全{L}层 SNR={math.sqrt(S_full/1e6):.2f}')
print(f'T5 ridge={RIDGE:.1f} FLOP/B, FFT I@8192={fft_intensity(8192):.2f} -> 带宽受限; mixer 时间占比={out["T5"]["mixer_time_share_fp32"]*100:.1f}%')
print(f'T6 Landauer={E_landauer:.2f} J, 实际={E_actual:.3e} J, 差 {E_actual/E_landauer:.2e}×; Landauer 时间={E_landauer/(K*TDP):.4f}s')
print(f'T7 通信下界 {bytes_2psi/1e9:.1f} GB -> {T_comm:.3f}s/step; B_min(ε=0.1)={out["T7"]["B_min_global_batch"][0.1]:.0f} tok')
print('\n工程可达下界:')
for x in cases: print(f'  {x["case"]:<44} {x["hours"]:7.1f} h = {x["gpu_hours"]:7.0f} GPU·h')
print('\nMoE 激活比 → 卡时:')
for k,v in out['MoE'].items(): print(f'  {k}: C/C0={v["C_over_C0"]:.3f}, {v["hours_FP8_MFU045"]:.1f} h')
print(f'\nDeepSeek-V3 反推: MFU(BF16口径)={out["DeepSeekV3_crosscheck"]["MFU_vs_BF16_dense"]*100:.1f}%, (FP8口径)={out["DeepSeekV3_crosscheck"]["MFU_vs_FP8_dense"]*100:.1f}%, D/N_act={out["DeepSeekV3_crosscheck"]["D_over_N_activated"]:.0f}')
