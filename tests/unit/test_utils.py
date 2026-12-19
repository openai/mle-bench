from mlebench.utils import read_jsonl


def test_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"id": 1}\n\n   \n{"id": 2}\n\n')

    assert read_jsonl(str(path)) == [{"id": 1}, {"id": 2}]
    assert read_jsonl(str(path), skip_commented_out_lines=True) == [{"id": 1}, {"id": 2}]


def test_read_jsonl_still_rejects_comments_by_default(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('# a comment\n{"id": 1}\n')

    try:
        read_jsonl(str(path))
    except ValueError:
        pass
    else:
        raise AssertionError("comment lines should only be skipped when requested")

    assert read_jsonl(str(path), skip_commented_out_lines=True) == [{"id": 1}]
