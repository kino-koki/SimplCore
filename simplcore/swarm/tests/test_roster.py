# Copyright 2026 (C) 六安市青奈科技有限责任公司
# -*- coding: utf-8 -*-
"""登记表的守护测试：模态不许缺、显存账不许算错、替换不许删档."""
from simplcore.swarm.roster import (ROSTER, REPLACEMENTS, by_modality,
                                    check_coverage, required_modalities,
                                    total_resident_gb)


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
        assert e.modality in ("router", "text-reasoning", "text-general", "vlm",
                              "video-understanding", "video-generation",
                              "image-generation", "omni"), e.modality


def test_replacements_are_recorded_and_applied():
    """替换必须"有理由、真生效"：说换了谁，队里就不能还留着旧人."""
    assert REPLACEMENTS, "替换记录不能是空的"
    keys = {e.key for e in ROSTER}
    for r in REPLACEMENTS:
        assert r["why"] and r["drop"] and r["use"], r
    # 用户 2026-12-03 的指定：32B 下线，DaisyRose-27B 上位
    assert "qwen3-32b" not in keys
    assert "daisyrose-27b" in keys
    # 前端路由统一走 Overall-8B；视频生成主选 Pika H3 Flex
    assert [e.key for e in ROSTER if e.modality == "router"] == ["overall-8b"]
    assert by_modality("video-generation")[0].key == "wan22-a14b"      # 用户二次改
    # 2026-12-03 二次指定：人物生成主选 Z-Image-Turbo，U1.6 退为第二台
    assert by_modality("image-generation")[0].key == "z-image-turbo"
    assert "sensenova-u1_6" in [e.key for e in by_modality("image-generation")]
    assert "pika-h3-flex" not in keys


def test_resident_sum_matches_known_scale():
    # 实测口径：单台 SGC 驻留 54.73 GB，换人时只装一台。这里核两件事：
    # 单台不许超过 60 GB（否则单卡放不下），三台全驻留也要明显低于
    # 注意力三模型并发的 193.9 GB。
    sgc = [e for e in ROSTER if e.backend == "sgc"]
    assert max(e.gb() for e in sgc) <= 60, max(e.gb() for e in sgc)
    assert total_resident_gb([e.key for e in sgc]) < 193.9
