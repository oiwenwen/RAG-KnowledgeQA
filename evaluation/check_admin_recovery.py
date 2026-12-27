"""Optional browser acceptance for failed uploads and log exports, using disposable data."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class LocalProvider:
    def __init__(self):
        self.calls = 0

    def embed_documents(self, texts):
        self.calls += 1
        return [[1.0, 0.0] for _ in texts]


def check_upload(page, db, provider):
    admin = page.locator("#admin")
    files = admin.locator("input[type=file][multiple]")
    files.set_input_files({"name": "broken.docx", "mimeType": "application/octet-stream", "buffer": b"broken"})
    expect(admin.get_by_text("broken.docx", exact=True)).to_be_visible()
    submit = admin.get_by_role("button", name="解析并入库")
    submit.click()
    expect(admin.get_by_text("无法解析 DOCX")).to_be_visible(timeout=20000)
    assert not db.documents() and provider.calls == 0
    admin.get_by_role("button", name="清除", exact=True).first.click()
    files.set_input_files({"name": "valid.txt", "mimeType": "text/plain", "buffer": "有效资料。".encode()})
    expect(admin.get_by_text("valid.txt", exact=True)).to_be_visible()
    submit.click()
    expect(admin.get_by_text("已加入「valid.txt」")).to_be_visible(timeout=60000)
    assert [doc["filename"] for doc in db.documents()] == ["valid.txt"] and provider.calls == 1
    print("PASS: malformed upload rejected locally, valid upload succeeded without reload")


def download_questions(page, link):
    with page.expect_download(timeout=15000) as event:
        link.click()
    rows = event.value.path().read_text(encoding="utf-8").splitlines()
    return [json.loads(row)["question"] for row in rows]


def check_export(page, db):
    admin = page.locator("#admin")
    admin.get_by_role("tab", name="问答日志").click()
    submit = admin.get_by_role("button", name="导出最近 10000 条日志")
    link = admin.locator('a[href*="question_logs_export.jsonl"]').filter(visible=True)
    db.log_question(db.users()[0]["id"], "test", "首次导出", "样例", 10, [])
    submit.click()
    expect(link).to_have_count(1, timeout=15000)
    original_href = link.get_attribute("href")
    assert download_questions(page, link) == ["首次导出"]
    target = db.path.parent / "question_logs_export.jsonl"
    original = target.read_bytes()
    db.log_question(db.users()[0]["id"], "test", "重试导出", "样例", 20, [])
    for failure, hint in (
        (PermissionError("fixture only"), "无法更新导出文件"),
        (OSError(28, "fixture only"), "请检查磁盘剩余空间"),
        (sqlite3.OperationalError("fixture only"), "暂时无法读取问答日志"),
    ):
        with patch.object(db, "export_logs", side_effect=failure):
            submit.click()
            expect(admin.get_by_text(hint)).to_be_visible(timeout=15000)
        assert target.read_bytes() == original
        expect(link).to_have_count(0)
    submit.click()
    expect(link).to_have_count(1, timeout=15000)
    expect(link).not_to_have_attribute("href", original_href)
    expect(admin.get_by_text("本次导出失败")).to_have_count(0)
    assert download_questions(page, link) == ["重试导出", "首次导出"]
    print("PASS: export error visible, stale link removed, prior file intact, retry downloaded new rows")


def sign_in(page, username, password):
    page.get_by_placeholder("请输入用户名").fill(username)
    page.get_by_placeholder("请输入密码").fill(password)
    page.get_by_role("button", name="登录", exact=True).click()
    admin = page.locator("#admin")
    expect(admin).to_be_visible()
    if not admin.get_by_role("tab", name="问答日志").is_visible():
        page.get_by_text("管理员控制台", exact=True).click()


def run(root, channel):
    os.environ.update(RAG_DATA_DIR=str(root / "data"), GRADIO_TEMP_DIR=str(root / "gradio"),
                      GRADIO_ANALYTICS_ENABLED="False", GRADIO_SHARE="False", NO_PROXY="*")
    with redirect_stdout(StringIO()):
        import app

    db = app.service.db
    assert db.path.parent == (root / "data").resolve()
    provider = LocalProvider()
    app.service._provider = provider
    username, password = app.first_admin
    try:
        _, url, _ = app.demo.launch(server_name="127.0.0.1", share=False, prevent_thread_lock=True,
                                   theme=app.THEME, css=app.WORKSPACE_CSS, footer_links=[], quiet=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=channel, headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 950}, locale="zh-CN")
            page.set_default_timeout(12000)
            page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url)
                       else route.abort())
            page.goto(url)
            sign_in(page, username, password)
            check_upload(page, db, provider)
            check_export(page, db)
            admin = page.locator("#admin")
            users = admin.get_by_role("tab", name="用户管理")
            users.click()
            draft = admin.get_by_role("textbox", name="用户名", exact=True)
            draft.fill("unsubmitted-draft")
            role = admin.get_by_role("combobox", name="角色", exact=True)
            role.click()
            admin.get_by_role("option", name="管理员", exact=True).click()
            expect(role).to_have_value("管理员")
            page.get_by_role("button", name="退出登录").click()
            sign_in(page, username, password)
            admin.get_by_role("tab", name="问答日志").click()
            expect(admin.get_by_role("button", name="导出最近 10000 条日志")).to_be_visible()
            expect(admin.locator('a[href*="question_logs_export.jsonl"]')).to_have_count(0)
            print("PASS: logging back in does not resurrect a previous download")
            admin.get_by_role("tab", name="文档管理").click()
            expect(admin.get_by_role("button", name="解析并入库")).to_be_visible()
            expect(admin.get_by_role("row", name="valid.txt").filter(has=page.locator("a[download]"))).to_have_count(0)
            expect(admin.get_by_text("已加入「valid.txt」")).to_have_count(0)
            expect(admin.get_by_role("row", name="valid.txt")).to_have_count(1)
            assert [doc["filename"] for doc in db.documents()] == ["valid.txt"]
            print("PASS: login starts with a clean upload form while indexed documents remain")
            users.click()
            expect(draft).to_have_value("")
            expect(role).to_have_value("普通用户")
            print("PASS: unsubmitted account name and role reset on logout")
            browser.close()
    finally:
        app.demo.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", choices=["chrome", "msedge", "chromium"], default="chrome")
    with TemporaryDirectory(prefix="rag-browser-") as tmp:
        run(Path(tmp), parser.parse_args().channel)
