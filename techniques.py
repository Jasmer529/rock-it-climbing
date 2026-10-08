"""A small, extensible vocabulary for human-confirmed climbing labels."""

from __future__ import annotations

import json
import re
import unicodedata
import uuid
from pathlib import Path


CUSTOM_FILE = Path(__file__).resolve().parent / "data" / "technique_catalog_custom.json"
REI_SOURCE = "https://www.rei.com/learn/expert-advice/climbing-techniques.html"
JSTAGE_SOURCE = "https://www.jstage.jst.go.jp/article/sit/2025/0/2025_A-2-2/_pdf/-char/ja"

# These are suggested terms, not model predictions or an exhaustive taxonomy.
PRESETS = [
    ("heel_hook", "Heel hook", "脚跟勾点", "用脚跟勾住岩点形成支撑或牵拉", JSTAGE_SOURCE),
    ("toe_hook", "Toe hook", "脚尖勾点", "用脚尖或脚背勾住岩点", JSTAGE_SOURCE),
    ("dyno", "Dyno", "动态跳跃", "爆发移动并接住目标岩点", JSTAGE_SOURCE),
    ("dead_point", "Dead point", "死点", "利用动量到达目标点的动态动作", JSTAGE_SOURCE),
    ("flag", "Flag", "旗式", "伸出非主要支撑脚维持平衡", REI_SOURCE),
    ("drop_knee", "Drop knee", "垂膝", "转髋使支撑侧膝盖向内下沉", REI_SOURCE),
    ("gaston", "Gaston", "反手外推", "手向外推压侧向岩点", REI_SOURCE),
    ("back_step", "Back step", "外侧踩点", "转髋并用攀岩鞋外侧踩点", REI_SOURCE),
    ("stemming", "Stemming", "对撑", "在相对表面之间施加反向压力", REI_SOURCE),
    ("smearing", "Smearing", "摩擦踩点", "用鞋底摩擦岩面而非明确脚点", REI_SOURCE),
    ("side_pull", "Side pull", "侧拉", "横向拉住侧向岩点", REI_SOURCE),
    ("undercling", "Undercling", "反手上拉", "从岩点下方朝上发力", REI_SOURCE),
    ("palming", "Palming", "掌撑", "用张开的手掌推压岩面", REI_SOURCE),
]


def list_techniques() -> list[dict]:
    items = [dict(id=key, name=name, zh=zh, description=description, source_url=url, origin="curated")
             for key, name, zh, description, url in PRESETS]
    if CUSTOM_FILE.is_file():
        custom = json.loads(CUSTOM_FILE.read_text(encoding="utf-8"))
        if isinstance(custom, list):
            items.extend(custom)
    return items


def add_technique(name: str, description: str = "") -> dict:
    if not isinstance(name, str):
        raise ValueError("动作名称必须是文字")
    name = unicodedata.normalize("NFKC", name).strip()
    if not 2 <= len(name) <= 32 or not re.fullmatch(r"[\w\u4e00-\u9fff][\w\u4e00-\u9fff \-·/]{1,31}", name, re.UNICODE):
        raise ValueError("动作名称限 2–32 字，可用中英文、数字、空格、连字符")
    if not isinstance(description, str) or len(description) > 120 or any(ord(char) < 32 for char in description):
        raise ValueError("动作说明最多 120 字，不能包含控制字符")
    for item in list_techniques():
        if name.casefold() in {item["name"].casefold(), item.get("zh", "").casefold()}:
            return item
    item = {"id": "custom_" + uuid.uuid4().hex[:12], "name": name, "zh": "", "description": description.strip() or "由用户添加，需人工确认动作定义", "source_url": "", "origin": "human_added"}
    CUSTOM_FILE.parent.mkdir(parents=True, exist_ok=True)
    custom = json.loads(CUSTOM_FILE.read_text(encoding="utf-8")) if CUSTOM_FILE.is_file() else []
    custom.append(item)
    CUSTOM_FILE.write_text(json.dumps(custom, ensure_ascii=False, indent=2), encoding="utf-8")
    return item
