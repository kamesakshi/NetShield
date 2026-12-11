"""Tests: the Streamlit app. Streamlit's AppTest runs each page script headlessly (no browser)."""
import pytest
from streamlit.testing.v1 import AppTest

from src.config import MODEL_PATH, RESULTS_PATH, ROOT_DIR

TIMEOUT = 90
PAGES = ["0_Security_Dashboard", "1_Traffic_Analysis", "2_Intrusion_Detection",
         "3_Model_Performance", "4_Attack_Analysis", "5_Scan_History"]

needs_model = pytest.mark.skipif(not (MODEL_PATH.exists() and RESULTS_PATH.exists()),
                                 reason="train first: python -m src.train_model")


def page(name):
    return AppTest.from_file(str(ROOT_DIR / "pages" / f"{name}.py"), default_timeout=TIMEOUT)


def test_entry_point_starts():
    at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=TIMEOUT).run()
    assert not at.exception


@needs_model
@pytest.mark.parametrize("name", PAGES)
def test_every_page_renders_without_data(name):
    at = page(name).run()
    assert not at.exception, [e.value for e in at.exception]


@needs_model
def test_full_demo_flow(sample_df):
    # 1. data is loaded (Traffic Analysis page does this on upload)
    at = page("1_Traffic_Analysis")
    at.session_state["dataset"] = sample_df
    at.session_state["dataset_name"] = "sample_traffic.csv"
    at.run()
    assert not at.exception

    # 2. run both detectors on the loaded data
    det = page("2_Intrusion_Detection")
    det.session_state["dataset"] = sample_df
    det.session_state["dataset_name"] = "sample_traffic.csv"
    det.run()
    run_button = next(b for b in det.button if "Run rule-based" in b.label)
    run_button.click().run()
    assert not det.exception, [e.value for e in det.exception]
    results = det.session_state["analysis"]["results"]
    assert len(results) == len(sample_df)
    assert (results["final_result"] == "Attack").sum() > 0            # alerts exist
    assert "live_metrics" in det.session_state["analysis"]            # comparison vs labels

    # 3. save to history
    save_button = next(b for b in det.button if "Save this analysis" in b.label)
    save_button.click().run()
    assert det.session_state["analysis"]["saved_run"] is not None

    # 4. the other pages now have data to show
    for name in ["0_Security_Dashboard", "3_Model_Performance", "4_Attack_Analysis", "5_Scan_History"]:
        other = page(name)
        other.session_state["analysis"] = det.session_state["analysis"]
        other.run()
        assert not other.exception, (name, [e.value for e in other.exception])


@needs_model
def test_invalid_record_selection_shows_error(sample_df):
    det = page("2_Intrusion_Detection")
    det.session_state["dataset"] = sample_df
    det.session_state["dataset_name"] = "sample_traffic.csv"
    det.run()
    det.radio[0].set_value("Specific record numbers").run()
    det.text_input[0].set_value("5, 99999").run()
    assert any("Invalid selection" in e.value for e in det.error)
