"""Optional mobile UI test. Requires Chrome, playwright and FastAPI's test client."""
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit


@unittest.skipUnless(find_spec("playwright") and (find_spec("httpx2") or find_spec("httpx")),
                     "Install playwright and httpx2 for the browser test")
class SingerListTests(unittest.TestCase):
    def test_changing_lists_refreshes_visible_singers(self):
        from fastapi.testclient import TestClient
        from playwright.sync_api import expect, sync_playwright

        from app import catalog, server

        with tempfile.TemporaryDirectory() as tmp, patch.object(catalog, "DB_PATH", Path(tmp) / "catalog.sqlite3"):
            english = catalog.create_list("English")
            catalog.add_local_to_list(english["id"], "Alice")
            client = TestClient(server.app)
            self.addCleanup(client.close)

            # Send the page's real query strings through FastAPI's parameter validation.
            def serve(route):
                url = urlsplit(route.request.url)
                if url.path not in ("/", "/api/lists", "/api/singers", "/api/singers/status"):
                    return route.abort()
                result = client.get(url.path + "?" + url.query)
                route.fulfill(status=result.status_code, content_type=result.headers["content-type"], body=result.content)

            with sync_playwright() as pw:
                browser = pw.chromium.launch(channel="chrome")
                page = browser.new_page(viewport={"width": 390, "height": 844}, is_mobile=True)
                page.route("**/*", serve)
                page.add_init_script("""localStorage.setItem('karaoke.name', '"Test"')""")
                page.goto("http://testserver/?remote")
                page.locator("#bottomNav [data-view=add]").click()
                singers = page.locator("#sgList")
                # A local singer without listener counts appears only in the custom list.
                expect(singers).to_contain_text("No singers yet")
                page.locator("#sgMenuBtn").click()
                selector = page.locator("#sgListSel")
                selector.select_option(str(english["id"]))
                expect(singers.locator(".nm")).to_have_text("Alice")
                selector.select_option("")
                expect(singers).to_contain_text("No singers yet")
                browser.close()
