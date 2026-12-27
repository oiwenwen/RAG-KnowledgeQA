"""Check saved sessions in an isolated browser using only simulated local data."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from playwright.sync_api import expect, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def seed(db):
    db.create_user("reader", "reader-test-password", "user")
    uid = db.authenticate("reader", "reader-test-password")["id"]
    for key, topic in (("one", "交通费"), ("two", "发票")):
        db.log_question(uid, key, "其他城市住宿报销上限是多少？", "每晚 500 元 [1]。", 5, [],
                        sources=[{"filename": "住宿制度.md", "content": "其他城市每晚报销上限 500 元。",
                                  "citation": 1}])
        db.log_question(uid, key, f"{topic}怎么处理？", f"请核对{topic}规定。", 5, [])
    db.log_question(uid, "three", "年假怎么申请？", "提前申请。", 5, [])


def check(page, service):
    page.get_by_placeholder("请输入用户名").fill("reader")
    page.get_by_placeholder("请输入密码").fill("reader-test-password")
    page.get_by_role("button", name="登录", exact=True).click()
    page.get_by_text("我的会话", exact=True).click()
    choices = page.locator("#session-choice label")
    expect(choices).to_have_count(3)
    labels = choices.all_inner_texts()
    assert len(set(labels)) == 3 and "发票" in labels[1] and "交通费" in labels[2]
    search = page.get_by_placeholder("搜索历史提问")
    search.fill("交通费")
    expect(choices).to_have_count(1)
    choices.last.click()
    expect(page.locator("#chat")).to_contain_text("核对交通费规定")
    search.fill("不存在的提问")
    expect(page.get_by_text("没有匹配的会话")).to_be_visible()
    expect(page.locator("#chat")).to_contain_text("核对交通费规定")
    page.locator("#library").get_by_role("button", name="清除").click()
    expect(choices).to_have_count(3)
    expect(choices.last.locator("input")).to_be_checked()
    print("PASS: distinct titles, follow-up search, empty results and clear with selection preserved")
    composer = page.locator("#composer textarea")
    composer.fill("交通费草稿")
    choices.first.click()
    expect(page.locator("#chat")).to_contain_text("提前申请")
    expect(composer).to_have_value("")
    composer.fill("年假草稿")
    choices.last.click()
    expect(composer).to_have_value("交通费草稿")
    new = page.get_by_role("button", name="＋ 新建会话")
    new.click()
    expect(composer).to_have_value("")
    composer.fill("新问题草稿")
    choices.first.click()
    expect(composer).to_have_value("年假草稿")
    expect(new).to_contain_text("有草稿")
    new.click()
    expect(composer).to_have_value("新问题草稿")
    print("PASS: two conversations and a new chat preserve independent drafts")
    with patch.object(service, "answer", side_effect=RuntimeError("模拟超时")):
        page.get_by_role("button", name="发送", exact=True).click()
        expect(page.locator("#stats")).to_contain_text("已保留问题")
    expect(composer).to_have_value("新问题草稿")
    page.get_by_role("button", name="发送", exact=True).click()
    expect(page.locator("#stats")).to_contain_text("本次耗时")
    expect(composer).to_have_value("")
    expect(choices).to_have_count(4)
    choices.last.click()
    expect(composer).to_have_value("交通费草稿")
    choices.first.click()
    expect(composer).to_have_value("")
    print("PASS: failed send retains text, successful retry consumes the draft")
    page.get_by_role("button", name="退出登录").click()
    page.get_by_placeholder("请输入用户名").fill("reader")
    page.get_by_placeholder("请输入密码").fill("reader-test-password")
    page.get_by_role("button", name="登录", exact=True).click()
    if not page.get_by_placeholder("搜索历史提问").is_visible():
        page.get_by_text("我的会话", exact=True).click()
    expect(choices).to_have_count(4)
    choices.last.click()
    expect(page.locator("#chat")).to_contain_text("核对交通费规定")
    expect(composer).to_have_value("")
    print("PASS: logout discards draft text but keeps submitted history")
    check_failed_followup(page, service)


def check_failed_followup(page, service):
    page.get_by_text("选择回答轮次", exact=True).first.click()
    options = page.locator("#evidence-choice label")
    options.first.click()
    source = page.locator("#evidence-list")
    expect(source).to_contain_text("住宿制度.md")
    source.get_by_text("查看完整片段").click()
    composer = page.locator("#composer textarea")
    composer.fill("这个上限更新了吗？")
    with patch.object(service, "answer", side_effect=RuntimeError("模拟超时")):
        page.get_by_role("button", name="发送", exact=True).click()
        expect(page.locator("#stats")).to_contain_text("已保留问题")
    expect(composer).to_have_value("这个上限更新了吗？")
    expect(options.first.locator("input")).to_be_checked()
    expect(source).to_contain_text("住宿制度.md")
    expect(source.locator("details[open]")).to_have_count(1)
    print("PASS: failed follow-up keeps the chosen earlier citation and expanded passage")
    db = service.db
    admin = next(user for user in db.users() if user["role"] == "admin")
    provider = Mock()
    provider.embed_documents.return_value = [[1.0, 0.0]]
    provider.embed_query.return_value = [1.0, 0.0]
    provider.generate.side_effect = [
        ('{"action":"search","text":"其他城市住宿报销上限"}', {}),
        ("每晚 520 元 [1]。", {}),
    ]
    service._provider = provider
    path = db.path.parent / "新版住宿制度.txt"
    path.write_text("其他城市每晚报销上限 520 元。", encoding="utf-8")
    service.add_document(path, admin["id"])
    page.get_by_role("button", name="发送", exact=True).click()
    expect(source).to_contain_text("新版住宿制度.txt", timeout=15000)
    expect(options.last.locator("input")).to_be_checked()
    expect(source).not_to_contain_text("住宿制度.md")
    options.first.click()
    expect(source).to_contain_text("住宿制度.md")
    print("PASS: successful retry selects new evidence, original snapshot remains available")


def check_draft_scopes(page, service):
    db = service.db
    admin = next(user for user in db.users() if user["role"] == "admin")
    provider = Mock()
    provider.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    service._provider = provider
    for name in ("发票制度", "年假制度"):
        path = db.path.parent / f"{name}.txt"
        path.write_text(f"{name}的模拟条款。", encoding="utf-8")
        service.add_document(path, admin["id"])
    new = page.get_by_role("button", name="＋ 新建会话")
    new.click()
    composer = page.locator("#composer textarea")
    choices = page.locator("#session-choice label")
    docs = page.locator("#library-list label")
    invoice = docs.filter(has_text="发票制度")
    leave = docs.filter(has_text="年假制度")
    invoice.click()
    composer.fill("发票草稿")
    choices.last.click()
    expect(composer).to_have_value("")
    expect(invoice.locator("input")).not_to_be_checked()
    leave.click()
    composer.fill("年假草稿")
    new.click()
    expect(composer).to_have_value("发票草稿")
    expect(invoice.locator("input")).to_be_checked()
    expect(leave.locator("input")).not_to_be_checked()
    choices.last.click()
    expect(composer).to_have_value("年假草稿")
    expect(leave.locator("input")).to_be_checked()
    expect(invoice.locator("input")).not_to_be_checked()
    print("PASS: new and historical drafts restore independent document scopes")

    invoice_id = next(doc["id"] for doc in db.documents() if doc["filename"] == "发票制度.txt")
    service.delete_document(invoice_id)
    new.click()
    expect(composer).to_have_value("发票草稿")
    expect(docs.filter(has_text="已删除").locator("input")).to_be_checked()
    page.get_by_role("button", name="发送", exact=True).click()
    expect(page.locator("#stats")).to_contain_text("所选资料已删除", timeout=15000)
    expect(composer).to_have_value("发票草稿")
    provider.embed_query.assert_not_called()
    provider.generate.assert_not_called()
    print("PASS: deleted selection blocks submission without broadening scope")


def run(root, channel):
    os.environ.update(RAG_DATA_DIR=str(root / "data"), GRADIO_TEMP_DIR=str(root / "gradio"),
                      GRADIO_ANALYTICS_ENABLED="False", GRADIO_SHARE="False", NO_PROXY="*")
    with redirect_stdout(StringIO()):
        import app
    assert app.service.db.path.parent == (root / "data").resolve()
    seed(app.service.db)
    try:
        _, url, _ = app.demo.launch(server_name="127.0.0.1", share=False, prevent_thread_lock=True,
                                   theme=app.THEME, css=app.WORKSPACE_CSS, footer_links=[], quiet=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(channel=channel, headless=True)
            page = browser.new_page(viewport={"width": 1366, "height": 850}, locale="zh-CN")
            page.set_default_timeout(8000)
            page.route("**/*", lambda route: route.continue_() if route.request.url.startswith(url)
                       else route.abort())
            page.goto(url)
            check(page, app.service)
            check_draft_scopes(page, app.service)
            browser.close()
    finally:
        app.demo.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--channel", choices=["chrome", "msedge"], default="chrome")
    with TemporaryDirectory(prefix="rag-history-") as tmp:
        run(Path(tmp), parser.parse_args().channel)
