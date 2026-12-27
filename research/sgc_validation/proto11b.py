"""原型 T2：章节化长序列（章节数随 L 增长），不依赖 hash 旁路。"""
import time
import numpy as np
import sgc_core as C, run_lab as LAB, run_lab11 as Q

V, M, D = 32, 64, 32
NV = V - 4                     # 观测域 4..31
SEEDS = [1234, 1235, 1236]
CHAPTER, QGAP, NOISE = 512, 64, 0.75
LMAX = 65536
BASE = np.random.default_rng(999).dirichlet(np.ones(NV) * .35, 4).astype(np.float64)


def task(L, seed):
    rng = np.random.default_rng(seed)
    nchap = int(np.ceil(L / CHAPTER))
    cs = rng.integers(4, size=nchap)
    ctrl = np.repeat(cs, CHAPTER)[:L]
    obs = np.zeros(L, np.int64)
    for i, c in enumerate(cs):
        st = i * CHAPTER
        if st >= L: break
        obs[st] = c
        sl = slice(st + 1, min(st + CHAPTER, L))
        n = sl.stop - sl.start
        if n <= 0: continue
        u = rng.random(n)
        v = rng.choice(NV, n)
        p = np.zeros((n, NV))
        p[:] = BASE[c]
        # 噪声位用均匀分布
        v2 = np.where(u < NOISE, rng.integers(NV, size=n), v)
        obs[sl] = 4 + v2
    q = np.arange(0, L, QGAP, dtype=np.int64)
    return LAB.onehot(obs), q, ctrl[q]


def oh4(y):
    z = np.zeros((len(y), 4)); z[np.arange(len(y)), y] = 1.; return z


def sgc_feats(x, q, kc):
    y = Q.fft_cached(x, kc, 'all'); yf = Q.fft_cached(x, kc, 'fast')
    ys = Q.fft_cached(x, kc, 'slow')
    pb, loc = Q.fft_pole_bank(x), LAB.local_conv(x)
    return np.concatenate([y[q], yf[q], ys[q], pb[q], loc[q], x[q]], 1)


def mamba_feats(x, q, Cm, Wd, bias):
    y = Q.selective_forward(x, Cm, Wd, bias)
    pb, loc = Q.fft_pole_bank(x), LAB.local_conv(x)
    return np.concatenate([y[q], pb[q], loc[q], x[q]], 1)


def fit(F, Y, lam=0.1):
    F = np.asarray(F, np.float64); Y = np.asarray(Y, np.float64)
    return np.linalg.solve(F.T @ F + lam * np.eye(F.shape[1]), F.T @ Y).astype(np.float32)


def em(F, W, lab):
    return float(((F @ W).argmax(1) == lab).mean())


def main():
    t0 = time.perf_counter()
    arms = Q.build_arms()
    rho, th = Q.poles_for(262144)
    tau = -1 / np.log(rho.astype(np.float64)); fast = tau <= np.median(tau)
    a = C.normalize_a(arms['a0'], rho, th)
    kc = Q.sgc_kernels(rho, th, a, fast, LMAX)
    print('kernels', round(time.perf_counter() - t0, 1), flush=True)
    Fs, Fm, Y = [], [], []
    for sd in SEEDS:
        for j in range(32):
            x, q, lab = task(512, sd * 1000 + j)
            Fs.append(sgc_feats(x, q, kc))
            Fm.append(mamba_feats(x, q, arms['Cmat'], arms['Wdelta'], arms['bias']))
            Y.append(oh4(lab))
    Fs, Fm, Y = np.concatenate(Fs), np.concatenate(Fm), np.concatenate(Y)
    Ws, Wm = fit(Fs, Y), fit(Fm, Y)
    print('train sgc=%.3f mamba=%.3f  %.1fs' %
          (em(Fs, Ws, Y.argmax(1)), em(Fm, Wm, Y.argmax(1)),
           time.perf_counter() - t0), flush=True)
    for Lg in [512, 4096, 16384, 65536]:
        es, em_ = [], []
        for sd in SEEDS:
            for j in range(2):
                x, q, lab = task(Lg, 90000 + sd * 100 + j)
                es.append(em(sgc_feats(x, q, kc), Ws, lab))
                em_.append(em(mamba_feats(x, q, arms['Cmat'],
                                         arms['Wdelta'], arms['bias']), Wm, lab))
        print('L=%-6d sgc=%.3f mamba=%.3f  %.1fs' %
              (Lg, np.mean(es), np.mean(em_), time.perf_counter() - t0), flush=True)


if __name__ == '__main__':
    main()
