import sys; sys.path.insert(0, __file__.rsplit("/", 1)[0])
from extract import extract_sql

def test_last_fence():
    r = "think\n```sql\nSELECT 1\n```\nfix\n```sql\nSELECT 2\n```"
    assert extract_sql(r) == ("SELECT 2", "ok_fence")

def test_no_fence():
    assert extract_sql("SELECT 3")[1] == "ok_nofence"

def test_truncated_unclosed():
    r = "step\n```sql\nSELECT 4 FROM"
    assert extract_sql(r, "length") == ("", "truncated")

def test_empty():
    assert extract_sql("  ")[1] == "empty"

def test_fenced_with_reasoning():
    assert extract_sql("because x\n```sql\n-- c\nSELECT a\nFROM t\n```")[0].endswith("FROM t")

def test_unclosed_but_stop():
    assert extract_sql("```sql\nSELECT 5", "stop")[1] == "ok_nofence"
