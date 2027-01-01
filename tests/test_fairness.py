import pandas as pd

from src.fairness import age_group, group_metrics


def test_age_group_bien():
    assert list(age_group(pd.Series([29, 30, 45, 46]))) == ["<30", "30-45", "30-45", ">45"]


def test_group_metrics_tinh_tay():
    t = group_metrics([1, 1, 0, 0, 1, 0], [.9, .1, .8, .2, .7, .1], 0.5, list("aaaabb")).set_index("group")
    assert t.loc["a", "recall"] == 0.5 and t.loc["a", "fpr"] == 0.5
    assert t.loc["b", "recall"] == 1.0 and t.loc["b", "fpr"] == 0.0
