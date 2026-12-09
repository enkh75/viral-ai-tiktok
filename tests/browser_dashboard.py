"""Browser-level theme and responsive layout checks against a running dashboard."""
import argparse
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from dashboard.content import PAGES, TITLE


def run(port, chrome, output):
    with sync_playwright() as api:
        browser = api.chromium.launch(executable_path=chrome, headless=True)
        ctx = browser.new_context(color_scheme="light", viewport={"width": 1440, "height": 1050})
        page = ctx.new_page()
        url = f"http://127.0.0.1:{port}"
        page.goto(url)
        expect(page.get_by_role("heading", name=TITLE)).to_be_visible(timeout=30000)
        expect(page.get_by_text("Даулетбек Энхара және Дәуренқызы Ақбота", exact=False)).to_be_visible()
        expect(page.get_by_text("VIRAL-160K жарияланымы", exact=True)).to_be_visible()
        menu_button = page.get_by_role("button", name="Main menu")
        menu = page.get_by_role("menu", name="Main menu")
        menu_button.click()
        expect(menu.get_by_role("menuitemradio", name="System")).to_have_attribute("aria-checked", "true")
        page.keyboard.press("Escape")

        route = page.get_by_test_id("stSidebar")
        for name in PAGES:
            route.get_by_text(name, exact=True).click()
            heading = {"Басты бет": TITLE, "Датасет": "VIRAL-160K"}.get(name, name)
            expect(page.get_by_role("heading", name=heading, exact=True, level=1)).to_be_visible(timeout=20000)
            expect(page.get_by_role("button", name="Stop", exact=True)).to_have_count(0, timeout=20000)
            expect(page.get_by_test_id("stException")).to_have_count(0)

        def choose(option):
            menu_button.click()
            menu.get_by_role("menuitemradio", name=option).click()
            if menu.is_visible():
                page.keyboard.press("Escape")

        def background():
            return page.get_by_test_id("stApp").evaluate("(e) => getComputedStyle(e).backgroundColor")

        choose("Light")
        light_bg = background()
        route.get_by_text("Болжам жасау", exact=True).click()
        expect(page.get_by_role("button", name="Болжамды есептеу")).to_be_visible()
        field = page.get_by_role("textbox", name="Бейне сипаттамасы")
        field.fill("Сәлем! #TikTok")
        page.get_by_role("button", name="Болжамды есептеу").click()
        expect(page.get_by_text("Болжанған класс", exact=False)).to_be_visible()
        light_input = field.evaluate("(e) => getComputedStyle(e.closest('[data-testid=stTextAreaRootElement]')).backgroundColor")
        choose("Dark")
        dark_bg = background()
        dark_input = field.evaluate("(e) => getComputedStyle(e.closest('[data-testid=stTextAreaRootElement]')).backgroundColor")
        assert light_bg != dark_bg and light_input != dark_input, (light_bg, dark_bg, light_input, dark_input)
        choose("System")
        page.emulate_media(color_scheme="dark")
        expect(page.get_by_test_id("stApp")).to_have_css("background-color", dark_bg)
        page.emulate_media(color_scheme="light")
        expect(page.get_by_test_id("stApp")).to_have_css("background-color", light_bg)

        name = "Модельдерді салыстыру"
        route.get_by_text(name, exact=True).click()
        expect(page.get_by_role("heading", name=name, exact=True)).to_be_visible()
        expect(page.get_by_test_id("stDataFrame").first).to_be_visible()
        expect(page.get_by_test_id("stVegaLiteChart").first).to_be_visible()
        table = page.get_by_test_id("stDataFrame").first.locator("canvas").first
        chart = page.get_by_test_id("stVegaLiteChart").first.locator("canvas,svg").first
        expect(table).to_be_visible()
        expect(chart).to_be_visible()
        light_canvas = (table.screenshot(), chart.screenshot())
        choose("Dark")
        expect(page.get_by_test_id("stApp")).to_have_css("background-color", dark_bg)
        dark_canvas = (table.screenshot(), chart.screenshot())
        assert all(a != b for a, b in zip(light_canvas, dark_canvas))
        choose("Light")
        if output:
            output.mkdir(parents=True, exist_ok=True)
            route.get_by_text("Басты бет", exact=True).click()
            expect(page.get_by_role("heading", name=TITLE)).to_be_visible()
            page.screenshot(path=output / "dashboard-light.png", full_page=True)
            choose("Dark")
            page.screenshot(path=output / "dashboard-dark.png", full_page=True)
        mobile = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True,
                                     device_scale_factor=2, color_scheme="light").new_page()
        mobile.goto(url)
        expect(mobile.get_by_role("heading", name=TITLE)).to_be_visible(timeout=30000)
        assert mobile.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        if output:
            mobile.screenshot(path=output / "dashboard-mobile.png", full_page=True)
        browser.close()
        print("11 pages, prediction, native System/Dark/Light and mobile layout: passed")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--port", type=int, default=8512)
    options.add_argument("--chrome", required=True)
    options.add_argument("--output", type=Path)
    args = options.parse_args()
    run(args.port, args.chrome, args.output)
