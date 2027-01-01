# -*- coding: utf-8 -*-
"""构造一份**多语种自然语言文本**目录，供 pack_text_corpus.py 打包。

诚实标注
--------
- zh / en 两段来自**仓库内已有真实文本**：`data/identity/*.jsonl` 的对话内容
  与 `paper/artifacts/*.txt`（不足时用 `corpus.txt` 补）。
- 其余语种（ja / es / fr / de / ru）是**本脚本内嵌的通用陈述句样本**，
  为覆盖不同形态复杂度（黏着 / 屈折 / 孤立）而构造，**不是** UD 树库、
  不是公开采集语料、也不是 synthetic 任务数据（没有 key→value / needle 结构）。
- 目的只有一个：把等预算对照从「单语 Shakespeare」扩到多语种 char 词表口径，
  呼应多语言公平性讨论。它**不取代** `docs/REAL_CORPUS_PREREG.md` 的主对照，
  任何结论都必须同时报单语档与多语档，不得挑一张。

复现：
    python scripts/build_multilingual_corpus.py --out data/multilingual_raw
    python scripts/pack_text_corpus.py --src data/multilingual_raw \\
        --out data/processed/multi --seq-len 128 --val-frac 0.04 \\
        --test-frac 0.02 --vocab-size 96 --seed 1234
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 通用陈述句样本：按语种分组，覆盖黏着语(ja)、屈折语(es/fr/de/ru)、孤立语(zh)。
_SAMPLES = {
    "ja": [
        "朝の光が窓から差し込んで、部屋の中が静かに明るくなった。",
        "彼女は本を読みながら、湯の沸く音を待っていた。",
        "駅までの道は長いが、歩けば十分に着く距離だ。",
        "雨が降ったあと、街の空気は澄んで冷たくなった。",
        "古い時計が壁で正確に時を刻み続けている。",
        "子どもたちは公園で走り回り、夕方まで遊んでいた。",
        "店の主人は毎朝同じ時間に戸を開ける。",
        "手紙の文字は小さかったが、意味ははっきりしていた。",
        "山の向こうに雲が集まり、風の向きが変わった。",
        "夜になってから、ようやく仕事が終わった。",
    ],
    "es": [
        "La luz de la mañana entraba por la ventana y la habitación se iluminó despacio.",
        "Ella leía un libro mientras esperaba el sonido del agua hirviendo.",
        "El camino hasta la estación es largo, pero se llega caminando sin prisa.",
        "Después de la lluvia, el aire de la ciudad quedó limpio y frío.",
        "El reloj antiguo marcaba las horas con precisión desde la pared.",
        "Los niños corrían por el parque y jugaron hasta el atardecer.",
        "El dueño de la tienda abre la puerta a la misma hora cada mañana.",
        "La letra de la carta era pequeña, pero el sentido estaba claro.",
        "Las nubes se reunieron detrás de la montaña y cambió la dirección del viento.",
        "Ya de noche, por fin terminó el trabajo.",
    ],
    "fr": [
        "La lumière du matin entrait par la fenêtre et la pièce s'éclaira doucement.",
        "Elle lisait un livre en attendant le bruit de l'eau qui bout.",
        "Le chemin jusqu'à la gare est long, mais on y arrive en marchant sans hâte.",
        "Après la pluie, l'air de la ville est devenu clair et froid.",
        "La vieille horloge marquait les heures avec précision sur le mur.",
        "Les enfants couraient dans le parc et jouaient jusqu'au soir.",
        "Le propriétaire de la boutique ouvre la porte à la même heure chaque matin.",
        "L'écriture de la lettre était petite, mais le sens était net.",
        "Les nuages se sont rassemblés derrière la montagne et le vent a tourné.",
        "La nuit venue, le travail s'est enfin terminé.",
    ],
    "de": [
        "Das Morgenlicht fiel durch das Fenster und der Raum wurde langsam hell.",
        "Sie las ein Buch und wartete auf das Geräusch des kochenden Wassers.",
        "Der Weg zum Bahnhof ist lang, aber man erreicht ihn in Ruhe zu Fuß.",
        "Nach dem Regen wurde die Luft der Stadt klar und kalt.",
        "Die alte Uhr schlug die Stunden genau an der Wand.",
        "Die Kinder liefen im Park herum und spielten bis zum Abend.",
        "Der Ladenbesitzer öffnet die Tür jeden Morgen zur gleichen Zeit.",
        "Die Schrift des Briefes war klein, aber der Sinn war deutlich.",
        "Die Wolken sammelten sich hinter dem Berg und der Wind drehte sich.",
        "Erst in der Nacht war die Arbeit endlich beendet.",
    ],
    "ru": [
        "Утренний свет падал в окно, и комната slowly светлела.",
        "Она читала книгу, ожидая звука кипящей воды.",
        "Дорога до станции длинная, но пешком можно дойти без спешки.",
        "После дождя воздух города стал чистым и холодным.",
        "Старые часы на стене точно отсчитывали часы.",
        "Дети бегали в парке и играли до вечера.",
        "Хозяин лавки открывает дверь в одно и то же время каждое утро.",
        "Буквы письма были мелкими, но смысл был ясен.",
        "Облака собрались за горой, и направление ветра изменилось.",
        "Только ночью работа наконец закончилась.",
    ],
}
# 修掉 ru 第一句里混入的英文词（保持语种纯净）
_SAMPLES["ru"][0] = "Утренний свет падал в окно, и комната постепенно светлела."


def _identity_texts() -> list[str]:
    out: list[str] = []
    for p in sorted((ROOT / "data/identity").glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            for m in o.get("messages", []):
                t = (m.get("content") or "").strip()
                if len(t) >= 12:
                    out.append(t)
    return out


def _english_texts() -> list[str]:
    chunks: list[str] = []
    p = ROOT / "paper/artifacts/paper_main.txt"
    raw = p.read_text(encoding="utf-8", errors="replace")
    chunks += [c.strip() for c in raw.split("\n\n") if len(c.strip()) > 80]
    if len(chunks) < 200:
        raw2 = (ROOT / "corpus.txt").read_text(encoding="utf-8", errors="replace")
        chunks += [c.strip() for c in raw2.split("\n\n") if len(c.strip()) > 80]
    return chunks


def _doc(lines: list[str], per_doc: int = 8) -> list[str]:
    """把句子拼成足够长的文档，避免被 pack 的 min_chars 清洗掉。"""
    docs = []
    for i in range(0, len(lines), per_doc):
        block = "\n".join(lines[i:i + per_doc])
        # 每个语种重复若干轮，保证 train/val/test 都有该语种分布
        docs.append(block)
    return docs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/multilingual_raw")
    ap.add_argument("--repeats", type=int, default=12,
                    help="每个语种重复轮数（决定文档数与语料长度）")
    a = ap.parse_args()
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    zh = _identity_texts()
    en = _english_texts()
    print(f"抽取：zh={len(zh)} 段, en={len(en)} 段")

    for lang in ("zh", "en", "ja", "es", "fr", "de", "ru"):
        if lang == "zh":
            lines = zh
        elif lang == "en":
            lines = en
        else:
            lines = _SAMPLES[lang] * a.repeats
        docs = _doc(lines) * (a.repeats if lang in ("ja", "es", "fr", "de", "ru") else 1)
        # 中文/英文段落数本来就多，重复 3 轮让各语种体量接近
        if lang in ("zh", "en"):
            docs = docs * 3
        (out / f"{lang}.txt").write_text("\n\n".join(docs), encoding="utf-8")
        print(f"  {lang}: {len(docs)} 文档, {sum(len(d) for d in docs)} 字符")

    (out / "README.txt").write_text(
        "多语种自然语言样本目录（由 scripts/build_multilingual_corpus.py 生成）。\n"
        "zh/en 来自仓库内已有文本；其余为内嵌通用陈述句样本，非 UD 树库。\n"
        "没有 key→value / needle / 合成任务结构。详见脚本 docstring。\n",
        encoding="utf-8")
    print(f"输出：{out}")


if __name__ == "__main__":
    main()
