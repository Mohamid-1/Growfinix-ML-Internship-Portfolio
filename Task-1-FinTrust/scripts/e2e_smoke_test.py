"""End-to-end UI smoke test: score a record and request a SHAP explanation."""
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("/home/user/FinTrust/docs/screenshots")
BASE = "http://127.0.0.1:5173"
errors: list[str] = []

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_context(viewport={"width": 1440, "height": 1100}).new_page()
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))

    page.goto(BASE + "/risk", wait_until="networkidle", timeout=60000)
    time.sleep(2)

    # Load a pseudonymous record
    sample_btn = page.get_by_role("button", name="REC-001")
    sample_btn.wait_for(timeout=20000)
    sample_btn.click()
    time.sleep(1)
    page.get_by_role("button", name="Estimate default probability").click()
    time.sleep(3)

    body = page.inner_text("body").lower()
    assert "estimated default probability" in body, "prediction result missing"
    page.screenshot(path=str(OUT / "risk-assessment-result.png"), full_page=True)
    print("scored a record OK")

    # Explain
    page.get_by_role("button", name="Explain this estimate (SHAP)").click()
    time.sleep(5)
    page.screenshot(path=str(OUT / "risk-assessment-explanation.png"), full_page=True)
    body2 = page.inner_text("body").lower()
    assert "why this estimate?" in body2, "SHAP explanation panel missing"
    print("SHAP explanation rendered OK")

    # Threshold page with cost interaction
    page.goto(BASE + "/threshold", wait_until="networkidle", timeout=60000)
    time.sleep(3)
    before = page.inner_text("body")
    page.get_by_label("Cost of a false negative").fill("15")
    time.sleep(1.5)
    after = page.inner_text("body")
    assert before != after, "cost slider did not change the analysis"
    page.screenshot(path=str(OUT / "threshold-calibration-interactive.png"), full_page=True)
    print("cost slider interaction OK")

    # Dataset studio -> generate demo
    page.goto(BASE + "/dataset", wait_until="networkidle", timeout=60000)
    time.sleep(2)
    page.screenshot(path=str(OUT / "dataset-studio.png"), full_page=True)

    # Explainability page now with beeswarm image
    page.goto(BASE + "/explainability", wait_until="networkidle", timeout=90000)
    time.sleep(6)
    img_ok = page.evaluate("""() => {
        const img = document.querySelector('img[alt*="beeswarm"]');
        return img ? (img.complete && img.naturalWidth > 0) : false;
    }""")
    print("beeswarm image loaded:", img_ok)
    page.screenshot(path=str(OUT / "explainability.png"), full_page=True)

    browser.close()

print("\n--- errors ---")
real = [e for e in errors if "favicon" not in e.lower()]
for e in real:
    print(e)
print("count:", len(real))
