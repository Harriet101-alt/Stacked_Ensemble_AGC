"""Visit the Streamlit Community Cloud app so it does not go to sleep.

Community Cloud puts apps to sleep after 12 hours without traffic. This opens the
app in a headless browser and, if it is asleep, clicks the wake-up button.
"""
import re
import sys

from playwright.sync_api import sync_playwright

URL = sys.argv[1]
WAKE_BUTTON = re.compile(r"get this app back up", re.I)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(URL, wait_until="domcontentloaded", timeout=120_000)
    page.wait_for_timeout(10_000)
    button = page.get_by_role("button", name=WAKE_BUTTON)
    if button.count():
        print("App was asleep: clicking the wake-up button")
        button.first.click()
        page.wait_for_timeout(120_000)  # give the app time to start
        print("Still asleep" if page.get_by_role("button", name=WAKE_BUTTON).count() else "App woken")
    else:
        print("App is awake")
    browser.close()
