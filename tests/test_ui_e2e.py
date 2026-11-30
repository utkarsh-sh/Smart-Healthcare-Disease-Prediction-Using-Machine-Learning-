"""Browser end-to-end tests: the real UI, driven by headless Chromium (Playwright).

These tests exist because two UI defects ("null" printed in labels and in the result panel) were invisible to
the API tests and were only caught by looking at a screenshot. They are skipped automatically when Playwright
or its Chromium build is not installed (`pip install playwright && playwright install chromium`).
"""
import http.client
import os
import socket
import subprocess
import sys
import time

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from src import config


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def base_url(tmp_path_factory):
    port = free_port()
    db = tmp_path_factory.mktemp("ui_db") / "ui.db"
    code = ("from app.api import create_app; "
            f"create_app({{'DB_PATH': r'{db}'}}).run(host='127.0.0.1', port={port}, threaded=True)")
    proc = subprocess.Popen([sys.executable, "-c", code], cwd=config.ROOT,
                            env=dict(os.environ, PYTHONPATH=str(config.ROOT), PYTHONWARNINGS="ignore"),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                c.request("GET", "/api/health")
                if c.getresponse().status == 200:
                    break
            except OSError:
                time.sleep(0.15)
        else:
            pytest.fail("server did not start")
        yield f"http://127.0.0.1:{port}/"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as pw:
        try:
            b = pw.chromium.launch()
        except Exception as exc:                       # browser binary missing
            pytest.skip(f"Chromium not available: {exc}")
        yield b
        b.close()


@pytest.fixture()
def page(browser, base_url):
    p = browser.new_page(viewport={"width": 1366, "height": 900})
    p.goto(base_url)
    p.wait_for_selector("#module-list button")
    yield p
    p.close()


def predict_example(page, key, which="#btn-pos"):
    page.click(f'#module-list button[data-key="{key}"]')
    page.click(which)
    page.click("#btn-predict")
    page.wait_for_selector(".risk-number")


def test_modules_are_listed_in_registry_order(page):
    names = page.locator("#module-list strong").all_inner_texts()
    assert names == ["Diabetes", "Heart Disease", "Breast Cancer"]


@pytest.mark.parametrize("key", ["diabetes", "heart", "breast"])
def test_prediction_renders_without_stray_null_text(page, key):
    predict_example(page, key)
    assert page.locator(".risk-number").inner_text().endswith("%")
    assert page.locator(".risk-label").inner_text()
    assert page.locator(".factor").count() == 3
    for region in ("#fields", "#result", "#module-intro"):
        text = page.locator(region).inner_text().split()
        assert "null" not in text and "undefined" not in text, f"stray text in {region}"


def test_typical_positive_scores_higher_than_typical_negative_in_the_ui(page):
    predict_example(page, "heart", "#btn-pos")
    high = int(page.locator(".risk-number").inner_text().rstrip("%"))
    predict_example(page, "heart", "#btn-neg")
    low = int(page.locator(".risk-number").inner_text().rstrip("%"))
    assert high > low


def test_invalid_input_shows_field_errors_and_no_result(page):
    page.click('#module-list button[data-key="diabetes"]')
    page.click("#btn-pos")
    page.fill("#f-Glucose", "9999")
    page.fill("#f-Age", "")
    page.click("#btn-predict")
    page.wait_for_selector(".field.invalid")
    assert page.locator(".field.invalid").count() == 2
    assert "Must be between" in page.locator("#f-Glucose-err").inner_text()
    assert "Required" in page.locator("#f-Age-err").inner_text()
    assert page.locator(".risk-number").count() == 0


def test_blank_optional_field_produces_warning_and_prediction(page):
    page.click('#module-list button[data-key="diabetes"]')
    page.click("#btn-pos")
    page.fill("#f-Insulin", "")
    page.click("#btn-predict")
    page.wait_for_selector(".warn")
    assert "insulin" in page.locator(".warn").inner_text().lower()
    assert page.locator(".risk-number").count() == 1


def test_history_table_shows_the_prediction(page):
    predict_example(page, "breast")
    page.click("#btn-history")
    page.wait_for_selector("#history-body tr")
    assert "Breast Cancer" in page.locator("#history-body").inner_text()


def test_mobile_layout_has_no_horizontal_overflow(browser, base_url):
    p = browser.new_page(viewport={"width": 390, "height": 844})
    p.goto(base_url)
    p.wait_for_selector("#module-list button")
    p.click("#btn-pos")
    p.click("#btn-predict")
    p.wait_for_selector(".risk-number")
    assert p.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    p.close()



def test_threshold_simulator_is_interactive(page):
    predict_example(page, "diabetes")
    page.locator(".threshold-lab summary").click()

    slider = page.locator("#experimental-threshold")

    slider.evaluate(
        "(e) => { e.value = 0; e.dispatchEvent(new Event('input', {bubbles:true})); }"
    )
    assert "Would be flagged" in page.locator(
        ".simulation-output"
    ).inner_text()

    slider.evaluate(
        "(e) => { e.value = 100; e.dispatchEvent(new Event('input', {bubbles:true})); }"
    )
    assert "Would not be flagged" in page.locator(
        ".simulation-output"
    ).inner_text()


def test_classification_and_screening_are_separate(page):
    predict_example(page, "diabetes")

    text = page.locator(".decision-grid").inner_text()

    assert "MODEL CLASSIFICATION" in text
    assert "OFFICIAL SCREENING" in text
    assert "Negative class" in text
    assert "Flagged for follow-up" in text


def test_explanation_guide_is_available(page):
    predict_example(page, "heart")

    page.locator(".interpretation-guide summary").click()

    assert "not causal effects" in page.locator(
        ".interpretation-guide"
    ).inner_text()


def test_editing_input_clears_previous_result(page):
    predict_example(page, "diabetes")

    assert page.locator(".risk-number").count() == 1

    page.fill("#f-Age", "35")

    assert page.locator(".risk-number").count() == 0



def test_assessment_report_opens(page):
    predict_example(page, "diabetes")

    with page.expect_popup() as popup_info:
        page.click("#btn-report")

    report = popup_info.value
    report.wait_for_selector("h1")

    text = report.locator("body").inner_text()

    assert "Diabetes Assessment Report" in text
    assert "49.4%" in text
    assert "Submitted measurements" in text
    assert "Individual model explanations" in text
    assert "Flagged for follow-up" in text
    assert "not a medical diagnosis" in text

    report.close()


def test_history_disease_filter(page):
    predict_example(page, "breast")
    page.click("#btn-history")
    page.wait_for_selector("#history-body tr")

    page.select_option("#history-disease", "breast")

    rows = page.locator("#history-body tr")

    assert rows.count() > 0

    for row in rows.all():
        assert row.locator("td").nth(1).inner_text() == "Breast Cancer"


def test_history_statistics_are_consistent(page):
    predict_example(page, "heart")
    page.click("#btn-history")
    page.wait_for_selector("#history-body tr")

    count = int(page.locator("#stat-count").inner_text())
    flagged = int(page.locator("#stat-flagged").inner_text())
    clear = int(page.locator("#stat-clear").inner_text())

    assert count > 0
    assert count <= 10
    assert flagged + clear == count


def test_filtered_history_csv_download(page):
    import csv

    predict_example(page, "heart")
    page.click("#btn-history")
    page.wait_for_selector("#history-body tr")

    page.select_option("#history-disease", "heart")

    with page.expect_download() as download_info:
        page.click("#btn-export-csv")

    download = download_info.value

    assert download.suggested_filename.endswith(".csv")

    with open(download.path(), encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows
    assert all(row["Disease"] == "Heart Disease" for row in rows)



def test_research_dashboard_loads(page):
    page.wait_for_selector("#research-content", state="visible")

    assert page.locator("#research-model").inner_text() == (
        "Soft-Voting Ensemble"
    )

    assert page.locator("#research-metrics article").count() == 8
    assert page.locator("#research-train").inner_text() == "614"
    assert page.locator("#research-test").inner_text() == "154"


def test_research_disease_switching(page):
    page.wait_for_selector("#research-content", state="visible")

    page.select_option("#research-disease", "breast")

    assert page.locator("#research-model").inner_text() == "SVM (RBF)"
    assert page.locator("#research-train").inner_text() == "455"

    assert "97.4%" in page.locator(
        "#research-metrics"
    ).inner_text()

    page.select_option("#research-disease", "heart")

    assert page.locator("#research-test").inner_text() == "61"


def test_research_screening_tradeoff(page):
    page.wait_for_selector("#research-content", state="visible")

    page.select_option("#research-disease", "diabetes")

    text = page.locator("#research-screening").inner_text()

    assert "48.1%" in text
    assert "88.9%" in text
    assert "81.0%" in text
    assert "60.0%" in text

    assert page.locator("#research-roc svg polyline").count() == 1
    assert page.locator(".confusion-grid > div").count() == 4


def test_research_figures_are_available(page):
    page.wait_for_selector("#research-content", state="visible")

    page.locator(".research-gallery-container summary").click()

    figures = page.locator(".research-figure img")

    assert figures.count() == 7

    for figure in figures.all():
        image_url = figure.evaluate("(img) => img.src")
        response = page.request.get(image_url)
        assert response.status == 200
