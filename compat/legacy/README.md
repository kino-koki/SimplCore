# ⚠️ 作废：v7 初版兼容层

`attention_compatible_mixer.py` **不要使用**。两处接口错误：

1. 把 backbone 调用写成 `backbone(q, k, v, causal=True)`，但仓库
   `simplcore/core/arch/bsgc.py::BindingSpectralConv.forward(self, x)`
   **只接受单张量 `x [B,L,dim]`**（自包含 mixer，内部自带 addr 投影与定容槽）。
2. 未做 `Hq·D → hidden_size` 形状桥，直接在 `[B,H,S,D]` 上跑 backbone。

**唯一入口**：`compat/attention_compatible_mixer_v2.py`。
修正说明见 `docs/retrieval/COMPAT_V2_NOTE.md`。

本文件仅保留供溯源，不进任何运行时路径，不被测试引用。
