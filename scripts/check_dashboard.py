"""Run with the Phase 3 service listening on port 8010 and Chromium installed."""

from pathlib import Path
from shutil import which
from playwright.sync_api import sync_playwright

with sync_playwright() as pw:
    browser = pw.chromium.launch(executable_path=which("chromium"))
    page = browser.new_page()
    errors = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    for url in ("http://127.0.0.1:8010", "offline"):
        if url == "offline":
            page = browser.new_page()
            page.context.set_offline(True)
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.set_content(Path("results/phase3/dashboard.html").read_text())
        else:
            page.goto(url)
        page.click("#play")
        page.select_option("#trace", "azure_app4")
        assert not page.locator("#ratio, #saved").count()
        page.click('[data-go="pipeline"]')
        page.select_option("#quantile", "95")
        for key in ("overview", "resources", "forecast", "performance", "logs", "models", "bench"):
            page.click(f'nav [data-go="{key}"]')
        assert "600.5" in page.locator("#view").inner_text()
        page.click('nav [data-go="research"]')
        page.frame_locator("#lab").locator("#nav button").first.wait_for()
        page = page.locator("#lab").element_handle().content_frame()
        assert page.locator("nav button").count() == 17
        page.select_option("#trace", "azure_app4")
        page.click("#theme")
        page.click("#play")
        page.wait_for_function(
            "Number(document.querySelector('#seek').value)>180", timeout=5000
        )
        for button in page.locator("nav button").all():
            button.click()
            assert page.locator("h1").inner_text() == button.inner_text()
            assert page.locator("#view").inner_text()
        page.select_option('[aria-label="Forecast lead"]', "30")
        assert page.locator("#view table").count() == 2
        page.get_by_text("Model Transfer", exact=True).first.click()
        for setting in ("within", "zero-shot", "few-shot", "held-out"):
            page.select_option('[aria-label="Protocol"]', setting)
            page.select_option('[aria-label="Inspect"]', "MLP")
            assert page.locator("#view svg").count() == 2
        assert not errors, errors
        print(url, "passed")
    browser.close()
