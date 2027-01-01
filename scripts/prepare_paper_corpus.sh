#!/usr/bin/env bash
# 生成 rob_paper 档所用的独立语料目录（只挑 3 个文件，保证与
# runs/rob_paper.json 的 fingerprint 逐位可复现）。
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/raw_paper
for f in paper_main.txt paper_appendix.txt simplcore.txt; do
    cp "paper/artifacts/$f" "data/raw_paper/$f"
done
# 不含 paper_fulltext.txt：那份是前几份的合并稿，会改变字符词表与 split。
python scripts/pack_text_corpus.py --src data/raw_paper \
    --out data/processed/paper --seq-len 128 --val-frac 0.04 \
    --test-frac 0.02 --seed 1234
