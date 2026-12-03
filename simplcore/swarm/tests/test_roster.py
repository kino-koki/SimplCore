# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""登记表的守护测试：模态不许缺、显存账不许算错、替换不许删档."""
from simplcore.swarm.roster import (ROSTER, REPLACEMENTS, check_coverage,
                                    required_modalities, total_resident_gb)


def test_required_modalities_all_present():
    c = check_coverage()
    assert c["ok"], c["missing"]                       # 视频理解/视频生成/图片/文本推理
    for m, keys in required_modalities().items():
        assert keys, m


def test_every_expert_is_accounted():
    for e in ROSTER:
        assert e.status in ("measured", "converted", "planned"), e.key
        # 参数量未公开的（LTX-2.5）允许 0，但不能假装知道
        assert e.gb() > 0 or e.params_b == 0, e.key
        assert e.modality in ("text-reasoning", "text-general", "vlm",
                              "video-understanding", "video-generation",
                              "image-generation", "omni"), e.modality


def test_replacements_keep_fallback_and_reason():
    assert REPLACEMENTS, "替换记录不能是空的"
    for r in REPLACEMENTS:
        assert r["why"], r
        if "27b" in r["drop"]:
            assert r["keep_as_fallback"], "被换掉的 27B 位必须留成 fallback"


def test_resident_sum_matches_known_scale():
    # 实测口径：单台 SGC 驻留 54.73 GB，换人时只装一台。这里核两件事：
    # 单台不许超过 60 GB（否则单卡放不下），三台全驻留也要明显低于
    # 注意力三模型并发的 193.9 GB。
    sgc = [e for e in ROSTER if e.backend == "sgc"]
    assert max(e.gb() for e in sgc) <= 60, max(e.gb() for e in sgc)
    assert total_resident_gb([e.key for e in sgc]) < 193.9
