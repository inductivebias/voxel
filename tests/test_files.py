from pathlib import Path

from vxl._utils.files import write_whole


def test_write_whole_gives_the_file_the_permissions_of_any_new_file_beside_it(tmp_path: Path) -> None:
    ordinary = tmp_path / "ordinary.json"
    ordinary.write_text("{}", encoding="utf-8")

    write_whole(tmp_path / "tform" / "record.json", '{"image_id": "img-1"}\n')

    record = tmp_path / "tform" / "record.json"
    assert record.read_text(encoding="utf-8") == '{"image_id": "img-1"}\n'
    assert record.stat().st_mode == ordinary.stat().st_mode, "a record must be as readable as the dataset it is in"
    assert [entry.name for entry in record.parent.iterdir()] == ["record.json"], "no temporary file is left behind"
