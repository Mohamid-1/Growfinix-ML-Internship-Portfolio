"""Capture genuine screenshots of the running FinTrust dashboard via Playwright."""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("/home/user/FinTrust/docs/screenshots")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "http://127.0.0.1:5173"

PAGES = [
    ("overview", "/", 3500),
    ("dataset-studio", "/dataset", 2500),
    ("feature-lab", "/features", 1500),
    ("model-training", "/training", 2000),
    ("model-comparison", "/comparison", 3500),
    ("risk-assessment", "/risk", 2500),
    ("explainability", "/explainability", 5000),
    ("threshold-calibration", "/threshold", 3500),
    ("responsible-ai", "/responsible", 1200),
    ("documentation", "/about", 1800),
]

errors: list[str] = []

with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    page = ctx.new_page()
    page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))

    for name, path, wait in PAGES:
        page.goto(BASE + path, wait_until="networkidle", timeout=60000)
        time.sleep(wait / 1000)
        page.screenshot(path=str(OUT / f"{name}.png"), full_page=True)
        print(f"captured {name}")

    # Mobile viewport check
    mob = browser.new_context(viewport={"width": 390, "height": 844}, device_scale_factor=1)
    mp = mob.new_page()
    mp.goto(BASE + "/", wait_until="networkidle", timeout=60000)
    time.sleep(2)
    mp.screenshot(path=str(OUT / "mobile-overview.png"), full_page=True)
    print("captured mobile-overview")
    browser.close()

print("\n--- console/page errors ---")
if errors:
    for e in errors:
        print(e)
    sys.exit(1)
print("none")
