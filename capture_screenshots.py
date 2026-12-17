"""Automated live verification & screenshot capture of the RoALT-style UI.

Starts `python app.py 8509`, verifies zero JS/API errors, captures crisp 2x Retina
screenshots across all primary views via Playwright + system Google Chrome, then
shuts down cleanly.
"""

from __future__ import annotations

import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parent
SCREENSHOT_DIR = PROJECT_ROOT / "outputs" / "screenshots"
PORT = 8509
BASE_URL = f"http://127.0.0.1:{PORT}"


def wait_for_server(url: str, timeout: float = 30.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.35)
    raise RuntimeError(f"Server did not become ready at {url} within {timeout}s")


def main() -> None:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(PROJECT_ROOT / "app.py"), str(PORT)]
    print(f"Starting SPR·Rec (RoALT UI) server on {BASE_URL} ...")
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    console_errors: list[str] = []
    page_errors: list[str] = []

    try:
        wait_for_server(f"{BASE_URL}/api/bootstrap", timeout=35.0)
        print("Server ready! Launching Chrome for verification & screenshots...")

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            context = browser.new_context(
                viewport={"width": 1440, "height": 900},
                device_scale_factor=2,
            )
            page = context.new_page()
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)))

            # 1. Recommend view — Active User #1
            page.goto(f"{BASE_URL}/?uid=1&view=recommend", wait_until="domcontentloaded")
            page.wait_for_selector(".rec-row", timeout=15000)
            time.sleep(0.9)
            out1 = SCREENSHOT_DIR / "01_ui_rekomendasi_user1.png"
            page.screenshot(path=str(out1), full_page=False)
            print(f"  Captured -> {out1.name}")

            # 2. Recommend view — Active User #414
            page.goto(f"{BASE_URL}/?uid=414&view=recommend", wait_until="domcontentloaded")
            page.wait_for_selector(".rec-row", timeout=15000)
            time.sleep(0.9)
            out2 = SCREENSHOT_DIR / "02_ui_rekomendasi_user414.png"
            page.screenshot(path=str(out2), full_page=False)
            print(f"  Captured -> {out2.name}")

            # 3. Evaluation view — 5-Fold Cross-Validation Hub
            page.click('.island-item[data-view="evaluation"]')
            page.wait_for_selector("#evalStatCards .stat-card", timeout=10000)
            time.sleep(0.7)
            out3 = SCREENSHOT_DIR / "03_ui_tab_evaluasi.png"
            page.screenshot(path=str(out3), full_page=False)
            print(f"  Captured -> {out3.name}")

            # 4. Clusters view — Interactive 8x8 Co-Cluster Affinity Matrix
            page.click('.island-item[data-view="clusters"]')
            page.wait_for_selector(".hm-cell", timeout=10000)
            time.sleep(0.7)
            out4 = SCREENSHOT_DIR / "04_ui_tab_eda_cocluster.png"
            page.screenshot(path=str(out4), full_page=False)
            print(f"  Captured -> {out4.name}")

            # 5. Users view — RoALT accounts-style 610 Active User Directory
            page.click('.island-item[data-view="users"]')
            page.wait_for_selector("#usersTableBody tr", timeout=10000)
            time.sleep(0.7)
            out5 = SCREENSHOT_DIR / "05_ui_users_directory.png"
            page.screenshot(path=str(out5), full_page=False)
            print(f"  Captured -> {out5.name}")

            browser.close()

        if console_errors or page_errors:
            print("WARNING: Browser errors detected:", console_errors, page_errors)
        else:
            print("Verified: ZERO console errors and ZERO page errors!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        print("Server stopped cleanly.")


if __name__ == "__main__":
    main()
