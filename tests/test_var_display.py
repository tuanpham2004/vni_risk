import pandas as pd

from src.risk import var_table_for_display


def test_var_confidence_display_is_percent_but_source_is_unchanged():
    original = pd.DataFrame({"Model": ["GARCH", "GARCH"], "Confidence": [0.95, 0.99]})
    display = var_table_for_display(original)

    assert display["Confidence"].tolist() == ["95%", "99%"]
    assert original["Confidence"].tolist() == [0.95, 0.99]
