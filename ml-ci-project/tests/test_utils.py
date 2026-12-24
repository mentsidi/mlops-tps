import pandas as pd
from src.utils import remove_missing_rows


def test_remove_missing_rows():
    df = pd.DataFrame({"x": [1, None, 3]})

    result = remove_missing_rows(df)

    assert len(result) == 2
    assert result["x"].isna().sum() == 0