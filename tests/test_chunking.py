import json
import shutil
from pathlib import Path

from ocr_chunking import POLICY_VERSION, chunk_result, normalize_dir
from ocr_chunking import normalize as n

FIXTURE = Path(__file__).resolve().parents[1] / "examples/expected/mineru_vi_test_content_list.json"


def _result_dir(tmp_path: Path) -> Path:
    result = tmp_path / "job"
    result.mkdir()
    shutil.copyfile(FIXTURE, result / "content_list.json")
    return result


def test_clean_text_normalizes_tone_placement_and_spacing():
    assert n.clean_text("hoà  bình , khoẻ") == "hòa bình, khỏe"
    assert n.clean_text("quý hoàng") == "quý hoàng"


def test_chunk_result_covers_every_text_block(tmp_path):
    result = _result_dir(tmp_path)
    value = chunk_result(result)
    assert value["policy"] == POLICY_VERSION
    assert value["units"] and value["tokens"]["max"] <= value["maxTokens"]
    text = " ".join(u["text"] for u in value["units"])
    for item in json.loads(FIXTURE.read_text(encoding="utf-8")):
        if item["type"] == "text":
            assert n.clean_text(item["text"]) in text
    assert sorted(p.name for p in result.iterdir()) == ["content_list.json"]  # chỉ đọc


def test_normalize_dir_writes_units_and_report(tmp_path):
    report = normalize_dir(_result_dir(tmp_path), tmp_path / "out")
    out = tmp_path / "out" / report["doc"]
    units = [json.loads(line) for line in (out / "units.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(units) == report["units"] > 0
    assert (out / "document.normalized.md").read_text(encoding="utf-8").strip()
