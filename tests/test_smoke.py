"""
RainInAustralia 冒烟测试（无需 pytest，依赖 streamlit.testing 自带能力）。

运行:  python tests/test_smoke.py
覆盖:  1) 管线正确性（切分、列对齐、无 NaN）
       2) 全部 7 个页面真实渲染无异常（含阶段 5 模型训练与阶段 7 SHAP，耗时约 1-3 分钟）
"""

import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

# 无论从哪个目录执行，都让项目根目录可导入
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def test_pipeline():
    from utils import preprocess_data, engineer_features, get_pipeline_artifacts

    df = pd.read_csv(os.path.join(PROJECT_ROOT, "weatherAUS.csv"))
    df["Date"] = pd.to_datetime(df["Date"])

    # 1. Test Step 3 Preprocessing in isolation
    prep = preprocess_data(df, train_ratio=0.7, val_ratio=0.15)
    si = prep["split_info"]
    assert si["n_train"] + si["n_val"] + si["n_test"] == si["total"], "split sizes do not sum to total"
    assert int(prep["train_df"].isna().sum().sum()) == 0, "preprocessed train_df contains NaN"
    assert int(prep["val_df"].isna().sum().sum()) == 0, "preprocessed val_df contains NaN"
    assert int(prep["test_df"].isna().sum().sum()) == 0, "preprocessed test_df contains NaN"

    # 2. Test Step 4 Feature Engineering chained from Preprocessing
    fe = engineer_features(prep)
    for col in ["Month_Sin", "Month_Cos", "Temp_Range", "Humidity_Diff", "Pressure_Diff"]:
        assert col in fe["engineered_features"], f"missing engineered feature: {col}"
    assert list(fe["X_val"].columns) == list(fe["X_train"].columns), "val columns != train columns"
    assert list(fe["X_test"].columns) == list(fe["X_train"].columns), "test columns != train columns"
    for k in ("X_train", "X_val", "X_test"):
        assert int(fe[k].isna().sum().sum()) == 0, f"{k} contains NaN"

    # 3. Test backward-compatibility get_pipeline_artifacts
    a = get_pipeline_artifacts(df, train_ratio=0.7, val_ratio=0.15)
    assert list(a["X_train"].columns) == list(fe["X_train"].columns)
    assert a["prep_artifacts"] is not None
    assert a["fe_artifacts"] is not None

    print(f"pipeline OK: Preprocessing -> Feature Engineering -> Models: "
          f"{si['n_train']:,} / {si['n_val']:,} / {si['n_test']:,} rows, "
          f"{len(fe['feature_names'])} features, no NaN, columns aligned")



def test_app():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(os.path.join(PROJECT_ROOT, "dashboard.py"), default_timeout=300)
    at.run()  # initial render (stage 1 + data-status dialog)

    pages = [
        "1. Data Understanding",
        "2. EDA",
        "3. Data Preprocessing",
        "4. Feature Engineering",
        "5. Baseline Models",
        "6. Model Optimization",
        "7. Model Interpretation",
    ]
    for page in pages:
        at.sidebar.radio[0].set_value(page)
        at.run()
        errs = [str(e.value) for e in at.exception]
        assert not errs, f"{page} raised:\n" + "\n".join(errs)
        print(f"{page}: OK")


if __name__ == "__main__":
    failed = []
    for name, fn in (("pipeline", test_pipeline), ("app", test_app)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            failed.append(f"{name}: {e}")
            print(f"{name}: FAIL -> {e}")

    if failed:
        print("\nSMOKE FAILED:")
        for f in failed:
            print(" -", f)
        sys.exit(1)
    print("\nALL SMOKE TESTS PASSED")
