from __future__ import annotations

import json
import re
import secrets
import sqlite3
import uuid
from collections import Counter
from datetime import datetime
from html import escape
from pathlib import Path

import gradio as gr

from rag_system.analytics import OUTCOMES, dashboard
from rag_system.backup import BackupDirectoryError
from rag_system.dashboard import render_dashboard
from rag_system.retrieval import tokenize
from rag_system.service import KnowledgeService
from rag_system.versions import locate_sentence, number_changes, sentences

try:
    service = KnowledgeService()
except BackupDirectoryError as exc:
    if __name__ == "__main__":
        raise SystemExit(str(exc)) from None
    raise

first_admin = service.db.ensure_initial_admin()
if first_admin:
    print("\n首次启动管理员账号")
    print(f"用户名：{first_admin[0]}")
    print(f"初始密码：{first_admin[1]}")
    print("请立即登录并妥善保存密码；初始密码仅显示本次。\n")


def current_user(user: dict | None, *, admin: bool = False) -> dict:
    if not user:
        raise gr.Error("请先登录。")
    row = service.db.user_login_state(user["id"])
    if not row or not row["active"]:
        raise gr.Error("账号已停用，请联系管理员。")
    if row["login_version"] != user.get("login_version"):
        raise gr.Error("登录状态已失效，请退出后重新登录。")
    if admin and row["role"] != "admin":
        raise gr.Error("此操作仅限管理员。")
    return user


def login(username: str, password: str):
    user = service.db.authenticate(username or "", password or "")
    if not user:
        raise gr.Error("用户名或密码不正确。")
    return (user, gr.update(visible=False), gr.update(visible=True),
            gr.update(visible=user["role"] == "admin"),
            f"{markdown_text(user['username'])} · {'管理员' if user['role'] == 'admin' else '普通用户'}",
            [], "")


def logout():
    # Map each component to its reset value so adding a field cannot shift other outputs.
    return {
        user_state: None, login_group: gr.update(visible=True), workspace: gr.update(visible=False),
        admin_panel: gr.update(visible=False, open=False), login_status: "尚未登录", password: "",
        chatbot: [], answer_stats: "", references: EMPTY_EVIDENCE, question: "",
        session_state: uuid.uuid4().hex, evidence_history: [], session_search: "", session_hint: "",
        draft_state: {}, clear_btn: "＋ 新建会话",
        evidence_choice: gr.update(choices=[], value=None), session_choice: gr.update(choices=[], value=None),
        search_query: "", search_scope: gr.update(choices=[("全部资料", "")], value=""), search_results: "",
        library_list: gr.update(choices=[], value=[]),
        upload: None, admin_message: "", delete_choice: gr.update(choices=[], value=None),
        document_table: "", preview_state: None, revision_view: "", replacement: None,
        new_username: "", new_role: "普通用户", new_password: "", reset_password_input: "",
        account_to_manage: gr.update(choices=[], value=None), user_message: "", user_table: "",
        release_table: [], metrics_view: "", period: "近 7 天", log_table: "", export_status: "",
        export_file: gr.update(value=None, visible=False),
    }


def markdown_text(text: str) -> str:
    return re.sub(r"([\\`*_\[\]~|])", r"\\\1", escape(text))


def evidence_sentence(content: str, answer: str, question: str) -> tuple[str, list[str]]:
    candidates = sentences(content)
    if not candidates:
        return content, []

    def compact(value):
        return re.sub(r"\s+", "", value).casefold()

    terms = re.findall(r"\d+(?:\.\d+)?\s*(?:元|天|小时|分钟|个月|学时|MB|GB|%)|[A-Za-z][A-Za-z0-9-]{2,}", answer)
    terms = list(dict.fromkeys(compact(term) for term in terms))
    query_terms = set(tokenize(question))
    best = max(candidates, key=lambda sentence: (
        sum(term in compact(sentence) for term in terms),
        len(query_terms.intersection(tokenize(sentence))),
    ))
    return best, terms


def highlight_sentence(best: str, terms: list[str]) -> str:
    matches = []
    for term in terms:
        pattern = r"\s*".join(re.escape(char) for char in term)
        if term[0].isdigit():
            pattern = r"(?<![\d.])" + pattern
        matches.extend(match.group() for match in re.finditer(pattern, best, re.I))
    if matches:
        pattern = "|".join(re.escape(match) for match in sorted(set(matches), key=len, reverse=True))
        pieces = re.split(f"({pattern})", best)
        highlighted = "".join(f"**{markdown_text(piece)}**" if i % 2 else markdown_text(piece)
                              for i, piece in enumerate(pieces))
    else:
        highlighted = f"**{markdown_text(best)}**"
    return highlighted


def highlight_evidence(content: str, answer: str, question: str) -> str:
    best, terms = evidence_sentence(content, answer, question)
    if not best:
        return ""
    highlighted = highlight_sentence(best, terms)
    before, _, after = content.partition(best)
    return markdown_text(before) + highlighted + markdown_text(after)


def version_note(source, sentence, active):
    digest = source.get("sha256")
    if not digest:
        return "版本状态未知", ""
    doc_id = source.get("document_id")
    if not doc_id:
        if any(doc["sha256"] == digest for doc in active.values()):
            return "当前资料", ""
        doc_id = service.db.previous_document_id(digest)
    current = active.get(doc_id)
    if not current:
        return "历史快照 · 无法定位现行资料", ""
    if current["sha256"] == digest:
        return "当前资料", ""
    chunks = service.db.document_text(doc_id, current["sha256"])
    matched = locate_sentence(sentence, chunks)
    label = f"**现行版本**　{markdown_text(current['filename'])} `{current['sha256'][:12]}`"
    if matched is None:
        note = "未能唯一匹配这条原文，请在现行资料中重新核对。"
    else:
        text, page = matched
        if page:
            label += f" · 第 {page} 页"
        changes = number_changes(sentence, text)
        if not changes:
            note = "现行版本仍包含这句话。"
        else:
            summary = "、".join(f"{old} → {new}" for old, new in changes)
            note = f"数字变化　**{summary}**\n\n> {markdown_text(text)}"
    return "历史快照", f"\n\n{label}\n\n{note}"


def render_sources(sources: list[dict] | None, answer: str, question: str) -> str:
    if sources is None:
        return "此回答产生于引用快照功能上线前，未保存当时的原文。"
    if not sources:
        return "暂无引用来源。"
    active = {doc["id"]: doc for doc in service.db.documents()}
    lines = []
    cited = set(re.findall(r"\[(\d+)\]", answer))
    for i, source in enumerate(sources, 1):
        i = source.get("citation", i)
        if str(i) not in cited:
            continue
        page = f" · 第 {source['page_number']} 页" if source.get("page_number") else ""
        # Snapshots through 0.6 stored the raw cosine in rerank_score.
        score = source.get("cosine_score", source.get("rerank_score"))
        metric = f"语义相似度 {score:.3f}" if score is not None else ""
        if source.get("matched_codes"):
            metric += " · 编号匹配 " + "、".join(markdown_text(code) for code in source["matched_codes"])
        if source.get("supplement_for_clause"):
            metric += " · 分句补充依据"
        sentence, terms = evidence_sentence(source["content"], answer, question)
        quote = f"> {highlight_sentence(sentence, terms)}"
        full_text = escape(source["content"]).replace("\n", "<br>")
        quote += f"\n\n<details><summary>查看完整片段</summary><div>{full_text}</div></details>"
        version = f" · 版本 `{source['sha256'][:12]}`" if source.get("sha256") else ""
        status, comparison = version_note(source, sentence, active)
        lines.append(f"**[{i}] {markdown_text(source['filename'])}{page}**\n\n"
                     f"{status}{version}\n\n{quote}{comparison}\n\n{metric}")
    return "\n\n".join(lines)


def ask(question: str, user: dict, session_id: str):
    current_user(user)
    if not (question or "").strip():
        return gr.skip(), gr.skip(), "请输入问题。", gr.skip(), gr.skip(), gr.skip()
    history, evidence_history = conversation_view(user["id"], session_id)
    return answer_turn(question, user, session_id, history, evidence_history)


def answer_turn(question, user, session_id, history, evidence_history, selected=None):
    history = list(history)
    history.append({"role": "user", "content": question.strip()})
    try:
        trace = {}
        answer, sources, usage, elapsed = service.answer(
            question.strip(), user, session_id, history[:-1], document_ids=selected or None, trace=trace
        )
    except Exception as exc:
        raise gr.Error(f"问答失败：{exc}") from exc
    history.append({"role": "assistant", "content": answer})
    stats = f"本次耗时：{elapsed} ms"
    if usage:
        stats += f" · Token：输入 {usage.get('input_tokens', 0)} / 输出 {usage.get('output_tokens', 0)}"
    turns = [*evidence_history, (question.strip(), answer, sources, trace["scope"])]
    evidence = select_evidence(len(turns) - 1, turns, user)
    choices = [(f"{i + 1}. {turn[0][:56]}", i) for i, turn in enumerate(turns)]
    return history, evidence, stats, turns, gr.update(choices=choices, value=len(turns) - 1), session_choices(user, session_id)


def session_choices(user, selected=None, keyword=""):
    current_user(user)
    rows = service.db.sessions(user["id"], (keyword or "").strip())
    titles = [session_title(row["question"]) for row in rows]
    counts = Counter(titles)
    labels = []
    year = datetime.now().year
    for title, row in zip(titles, rows):
        if counts[title] > 1 and row["turns"] > 1:
            title += " · " + session_title(row["last_question"])
        moment = datetime.fromisoformat(row["created_at"]).astimezone()
        stamp = moment.strftime("%m-%d %H:%M" if moment.year == year else "%Y-%m-%d")
        labels.append(f"{title}\n{stamp} · {row['turns']} 问")
    # Disambiguate even identical conversations from the same minute before filtering.
    duplicates = Counter(labels)
    seen = Counter()
    choices = []
    for label, row in zip(labels, rows):
        seen[label] += 1
        if duplicates[label] > 1:
            label += f" · {seen[label]}"
        if row["matches"]:
            choices.append((label, row["session_id"]))
    value = selected if any(key == selected for _, key in choices) else None
    return gr.update(choices=choices, value=value)


def filter_sessions(user, selected, keyword):
    if not user:
        return gr.skip(), gr.skip()
    update = session_choices(user, selected, keyword)
    hint = "" if update["choices"] else ("没有匹配的会话" if (keyword or "").strip() else "提问后会话会保存在这里")
    return update, gr.update(value=hint, visible=bool(hint))


def session_title(question):
    title = re.sub(r"^(?:你好[，,！!\s]*|请问[，,\s]*|我想知道[，,\s]*|帮我查一下[，,\s]*)+", "", " ".join(question.split()))
    title = re.sub(r"(?:是)?(?:多少|什么|几天)[？?。]*$", "", title).rstrip("？?。")
    title = title or " ".join(question.split())
    return title[:20] + ("…" if len(title) > 20 else "")


def conversation_view(user_id, session_id):
    history, turns = [], []
    for row in service.db.conversation(user_id, session_id):
        question, answer = row["question"], row["answer"]
        history.extend([{"role": "user", "content": question}, {"role": "assistant", "content": answer}])
        sources = None if row["snapshot"] is None else json.loads(row["snapshot"])
        turns.append((question, answer, sources, json.loads(row["scope"] or "[]")))
    return history, turns


def open_session(selected, user, draft_scope=None):
    current_user(user)
    history, turns = conversation_view(user["id"], selected)
    if not turns:
        raise gr.Error("无法打开该会话。")
    choices = [(f"{i + 1}. {turn[0][:56]}", i) for i, turn in enumerate(turns)]
    evidence = select_evidence(len(turns) - 1, turns, user)
    # An explicit empty list means the draft uses all documents.
    ids = draft_scope if draft_scope is not None else [doc["document_id"] for doc in turns[-1][3]]
    return history, evidence, "", turns, gr.update(choices=choices, value=len(turns)-1), selected, library(user, ids)


def select_evidence(index, turns, user):
    current_user(user)
    if isinstance(index, int) and 0 <= index < len(turns):
        question, answer, sources, scope = turns[index]
        evidence = render_sources(sources, answer, question)
        if scope:
            names = "、".join(f"{markdown_text(d['filename'])} `{d['sha256'][:8]}`" for d in scope)
            return f"**当时限定的资料**　{names}\n\n{evidence}"
        return evidence
    return "回答来源将在此展示。"


def switch_session(user, active, turns, text, drafts, document_ids, selected=None):
    # Only inactive chats need storage. None represents the unsubmitted new chat.
    current_user(user)
    saved = drafts.copy()
    previous = active if turns else None
    if text and text.strip():
        saved[previous] = (text, list(document_ids or []))
    else:
        saved.pop(previous, None)
    restored, draft_scope = saved.pop(selected, ("", None))
    if selected is None:
        view = ([], EMPTY_EVIDENCE, "", [], gr.update(choices=[], value=None),
                uuid.uuid4().hex, library(user, draft_scope))
        filters = (session_choices(user), "", gr.update(visible=False, value=""))
    else:
        view = open_session(selected, user, draft_scope)
        filters = (gr.skip(), gr.skip(), gr.skip())
    label = "＋ 新建会话 · 有草稿" if None in saved else "＋ 新建会话"
    return *view, restored, saved, label, *filters


def release_rows(user: dict):
    current_user(user, admin=True)
    rows = []
    for release in service.db.knowledge_releases():
        previous = json.loads(release["previous_document"])
        manifest = json.loads(release["manifest"])
        published = next((doc for doc in manifest if doc["id"] == previous["id"]), {})
        rows.append([
            release["id"], release["published_at"], release["username"],
            previous["filename"], published.get("filename", "—"),
            previous["sha256"][:12], published.get("sha256", "—")[:12],
            release["system_version"],
        ])
    return rows


def refresh_documents(user: dict):
    current_user(user, admin=True)
    docs = service.db.documents()
    choices = [(f"{d['filename']} · {d['chunk_count']} 块 · {d['created_at'][:10]}", d["id"]) for d in docs]
    table = "\n".join(
        f"| {d['filename']} | {d['chunk_count']} | {d['uploaded_by'] or '—'} | {d['created_at'][:19]} |"
        for d in docs
    )
    md = "| 文档 | 文本块 | 上传者 | 入库时间 |\n|---|---:|---|---|\n" + table if docs else "知识库尚无文档。"
    return gr.update(choices=choices, value=None), md


def upload_documents(files, user: dict):
    current_user(user, admin=True)
    if not files:
        raise gr.Error("请先选择文件。")
    messages = []
    for item in files:
        path = getattr(item, "name", None) or getattr(item, "path", None) or str(item)
        try:
            messages.append(service.add_document(path, user["id"]))
        except Exception as exc:
            messages.append(f"处理失败：{Path(path).name} — {exc}")
    choices, table = refresh_documents(user)
    return "\n".join(messages), choices, table


def delete_document(doc_id: str, user: dict):
    current_user(user, admin=True)
    if not doc_id:
        raise gr.Error("请选择要删除的文档。")
    result = service.delete_document(doc_id)
    choices, table = refresh_documents(user)
    return result, choices, table


def preview_replacement(doc_id, file, user):
    current_user(user, admin=True)
    if not doc_id or not file:
        raise gr.Error("请选择要替换的文档并上传新版文件。")
    try:
        preview, diff = service.preview_replacement(doc_id, file)
    except Exception as exc:
        raise gr.Error(f"无法预览：{exc}") from exc
    heading = (f"<strong>{escape(preview['previous'])} → {escape(preview['filename'])}</strong>"
               f"<p>旧版减少 {diff['removed']} 句 · 新版增加 {diff['added']} 句</p>")
    if preview.get("duplicate_filename"):
        duplicate = escape(preview["duplicate_filename"])
        heading += (f"<p><strong>文件已入库</strong>　与现有文档「{duplicate}」内容完全相同。"
                    "可以查看差异，无法重复发布。</p>")
    rows = []
    for before, after in diff["examples"]:
        changes = number_changes(before, after)
        if changes:
            summary = "、".join(f"{old} → {new}" for old, new in changes)
            rows.append(f"<p><strong>数字变化　{summary}</strong></p>")
        rows.append(f'<div class="revision-row"><div><b>原文</b>{escape(before) or "—"}</div>'
                    f'<div><b>新版</b>{escape(after) or "—"}</div></div>')
    hint = ("按提取的正文分句，修改计为一删一增。最多显示前 20 处，每侧 800 字。"
            if rows else "提取的正文未发现差异，请核对文件格式或版式。")
    return preview, heading + f"<p>{hint}</p>" + "".join(rows)


def replace_document(doc_id, file, user, preview=None):
    current_user(user, admin=True)
    if not doc_id or not file:
        raise gr.Error("请选择要替换的文档并上传新版文件。")
    try:
        release = service.replace_document(doc_id, file, user["id"], preview=preview)
    except Exception as exc:
        raise gr.Error(f"发布失败，未切换文档：{exc}") from exc
    choices, table = refresh_documents(user)
    return f"新版已发布（发布编号 #{release}）。", choices, table, None


def add_user(username: str, password: str, role: str, user: dict):
    current_user(user, admin=True)
    try:
        service.db.create_user(username or "", password or "", "admin" if role == "管理员" else "user")
    except Exception as exc:
        raise gr.Error(f"创建用户失败：{exc}") from exc
    return "用户已创建。", *refresh_users(user), "", ""


def refresh_users(user: dict, selected=None):
    current_user(user, admin=True)
    users = service.db.users()
    choices = [(f"{account['username']} · {'启用' if account['active'] else '停用'}", account["id"])
               for account in users if account["role"] == "user"]
    selected = selected if any(user_id == selected for _, user_id in choices) else None
    return users_markdown(users), gr.update(choices=choices, value=selected)


def manage_user_status(user_id: int | None, user: dict, *, active: bool):
    current_user(user, admin=True)
    if user_id is None:
        raise gr.Error("请先选择普通用户。")
    try:
        changed = service.db.set_user_active(user_id, active)
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    state = "启用" if active else "停用"
    message = f"账号已{state}。" if changed else f"账号已经是{state}状态。"
    return message, *refresh_users(user, user_id)


def disable_user(user_id: int | None, user: dict):
    return manage_user_status(user_id, user, active=False)


def enable_user(user_id: int | None, user: dict):
    return manage_user_status(user_id, user, active=True)


def reset_user_password(user_id: int | None, password: str, user: dict):
    current_user(user, admin=True)
    if user_id is None:
        raise gr.Error("请先选择普通用户。")
    try:
        service.db.reset_user_password(user_id, password or "")
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return "密码已重置，请通知用户使用新密码重新登录。账号启停状态不变。", ""


def users_markdown(users: list[dict]) -> str:
    rows = "\n".join(
        f"| {u['username']} | {'管理员' if u['role'] == 'admin' else '普通用户'} | {'启用' if u['active'] else '停用'} | {u['created_at'][:19]} |"
        for u in users
    )
    return "| 用户名 | 角色 | 状态 | 创建时间 |\n|---|---|---|---|\n" + rows


def refresh_dashboard(user: dict, period: str) -> str:
    current_user(user, admin=True)
    days = {"近 7 天": 7, "近 30 天": 30}.get(period)
    if not days:
        raise gr.Error("请选择统计周期。")
    return render_dashboard(dashboard(service.db, days))


def logs_markdown(user: dict) -> str:
    current_user(user, admin=True)
    logs = service.db.recent_logs(100)
    if not logs:
        return "暂无问答日志。"
    def cell(value):
        return markdown_text(" ".join(value.split()))

    rows = "\n".join(
        f"| {row['created_at'][:19]} | {cell(row['username'] or '—')} | {cell(row['question'])} | "
        f"{OUTCOMES.get(row['outcome'], '历史记录')} | {row['latency_ms']} ms |"
        for row in logs
    )
    return "| 时间（UTC） | 用户 | 问题 | 结果 | 耗时 |\n|---|---|---|---|---:|\n" + rows


def seed_demo(user: dict):
    current_user(user, admin=True)
    result = service.seed_demo_documents(user["id"])
    choices, table = refresh_documents(user)
    return result, choices, table


def export_logs(user: dict):
    current_user(user, admin=True)
    try:
        path = service.db.export_logs()
    except PermissionError:
        reason = "无法更新导出文件，请关闭占用文件的程序并检查目录写入权限。"
    except OSError:
        reason = "请检查磁盘剩余空间和目录写入权限。"
    except sqlite3.Error:
        reason = "暂时无法读取问答日志，请稍后重试。"
    else:
        return "", gr.update(value=str(path), visible=True)
    # Raising gr.Error would leave the previous download behind the error overlay.
    return f"**本次导出失败**　{reason}", gr.update(value=None, visible=False)


def library(user, selected=None):
    current_user(user)
    docs = service.db.documents()
    selected = selected or []
    choices = [(f"{doc['filename']} · {doc['sha256'][:8]}", doc["id"]) for doc in docs]
    available = {doc["id"] for doc in docs}
    # Keep stale selections visible until the reader explicitly removes them.
    choices.extend(("已删除 · 请取消勾选", key) for key in selected if key not in available)
    return gr.update(choices=choices, value=selected, visible=bool(choices))


def scope_label(selected):
    return f"仅查询勾选的 {len(selected)} 份资料" if selected else "查询全部资料 · 勾选可限定范围"


def search_document_choices(user: dict, selected: str = ""):
    current_user(user)
    documents = service.db.documents()
    choices = [("全部资料", "")] + [
        (f"{doc['filename']} · {doc['sha256'][:8]}", doc["id"]) for doc in documents
    ]
    return gr.update(choices=choices, value=selected if selected in {key for _, key in choices} else "")


def find_document_passages(query: str, selected: str | None, user: dict) -> str:
    current_user(user)
    query = (query or "").strip()
    if len(query) > 300:
        raise gr.Error("关键词最多 300 个字符。")
    if not tokenize(query):
        return "请输入要查找的关键词，例如「住宿报销」或「试用期」。"
    results = service.search_documents(query, selected or None)
    if not results:
        return "当前范围未找到匹配片段。可更换关键词或刷新资料范围。"
    passages = []
    for source in results:
        filename = markdown_text(source["filename"])
        location = f"第 {source['ordinal'] + 1} 个片段"
        if source["page_number"] is not None:
            location = f"第 {source['page_number']} 页 · {location}"
        excerpt = highlight_evidence(source["content"], "", query)
        quote = "\n".join("> " + line for line in excerpt.splitlines())
        passages.append(f"**{filename}** · {location} · 版本 `{source['sha256'][:8]}`\n\n{quote}")
    return "\n\n---\n\n".join(passages)


def submit_question(question, user, session_id, selected):
    current_user(user)
    if not (question or "").strip():
        raise gr.Error("请输入问题。")
    history, turns = conversation_view(user["id"], session_id)
    pending = [*history, {"role": "user", "content": question.strip()}]
    # Keep the selected snapshot and its expanded details until a new turn succeeds.
    progress = "正在检索资料并生成回答…"
    if turns:
        progress += "　引用区仍显示之前选中的回答。"
    yield (pending, gr.skip() if turns else "正在核对资料…", progress, gr.skip(),
           gr.update(interactive=False), gr.skip(), gr.update(value="", interactive=False),
           gr.update(interactive=False), gr.skip(), gr.skip())
    try:
        result = answer_turn(question, user, session_id, history, turns, selected)
    except gr.Error as exc:
        error = markdown_text(str(exc.args[0]))
        yield (history, gr.skip() if turns else EMPTY_EVIDENCE,
               f"{error}。已保留问题，可重新发送。", gr.skip(),
               gr.update(interactive=True), gr.skip(), gr.update(value=question, interactive=True),
               gr.update(interactive=True), gr.skip(), gr.skip())
        return
    yield (*result[:4], dict(result[4], interactive=True), result[5],
           gr.update(interactive=True), gr.update(interactive=True), "", "")


WORKSPACE_CSS = Path(__file__).with_name("workspace.css").read_text(encoding="utf-8")
THEME = gr.themes.Soft(primary_hue="teal", neutral_hue="slate",
                       font=["Microsoft YaHei UI", "PingFang SC", "sans-serif"])
EMPTY_EVIDENCE = "回答生成后，在这里核对引用的原文和版本。"
NOTICE = "资料和索引存放在本机。问答会将问题和相关片段发送至 DashScope，入库时也会调用云端模型。请勿上传敏感资料。"
BRAND = '<div class="brand"><i aria-hidden="true"></i>企业知识库</div>'


with gr.Blocks(title="企业知识库") as demo:
    user_state = gr.State(None)
    evidence_history = gr.State([])
    session_state = gr.State(lambda: uuid.uuid4().hex)
    draft_state = gr.State({})

    with gr.Row(elem_id="login-card") as login_group:
        with gr.Column(elem_id="cover", min_width=0):
            gr.HTML(BRAND + """
                <div class="papers" aria-hidden="true"><i></i><i></i><i></i></div>
                <h2>从资料中找到答案</h2>
                <p>提问、查找原文，随时回看每条回答的依据。</p>
            """)
        with gr.Column(elem_id="credentials", min_width=0):
            gr.Markdown("## 登录工作区")
            username = gr.Textbox(label="用户名", placeholder="请输入用户名")
            password = gr.Textbox(label="密码", type="password", placeholder="请输入密码")
            login_btn = gr.Button("登录", variant="primary")
            gr.Markdown(NOTICE, elem_classes="notice")

    with gr.Column(visible=False, elem_id="workspace") as workspace:
        with gr.Row(elem_id="topbar"):
            gr.HTML(BRAND)
            login_status = gr.Markdown(elem_id="account")
            logout_btn = gr.Button("退出登录", scale=0, min_width=84, size="sm")
        with gr.Tab("对话问答"):
            with gr.Row(elem_id="workspace-grid"):
                with gr.Column(scale=3, min_width=0, elem_id="library"):
                    clear_btn = gr.Button("＋ 新建会话")
                    with gr.Accordion("我的会话", open=False):
                        with gr.Row(elem_id="session-filter"):
                            session_search = gr.Textbox(placeholder="搜索历史提问", label="搜索历史提问",
                                                        container=False, min_width=0, interactive=True, max_lines=1)
                            reset_filter = gr.Button("清除", scale=0, min_width=44, size="sm")
                        session_hint = gr.Markdown(visible=False)
                        session_choice = gr.Radio(label="选择会话", show_label=False,
                                                  choices=[], elem_id="session-choice")
                    gr.Markdown("### 问答范围")
                    scope_status = gr.Markdown(scope_label([]), elem_id="scope-status")
                    library_list = gr.CheckboxGroup(label="问答资料", show_label=False, choices=[],
                                                    interactive=True, elem_id="library-list")
                    reset_scope = gr.Button("恢复全部资料", size="sm")
                    library_refresh = gr.Button("刷新资料", size="sm")
                with gr.Column(scale=7, min_width=0, elem_id="dialog"):
                    chatbot = gr.Chatbot(label="对话", show_label=False, buttons=["copy"], elem_id="chat",
                                         height="clamp(300px, 100dvh - 360px, 820px)",
                                         placeholder="### 想了解什么？\n\n围绕知识库资料提问，回答会附上原文依据。")
                    with gr.Row(elem_id="composer"):
                        question = gr.Textbox(label="问题", show_label=False, container=False, scale=5,
                                              min_width=0, placeholder="输入问题，按 Enter 发送", lines=1, max_lines=4)
                        ask_btn = gr.Button("发送", variant="primary", scale=0, min_width=72)
                    answer_stats = gr.Markdown(elem_id="stats")
                with gr.Column(scale=4, min_width=0, elem_id="sources"):
                    gr.Markdown("### 引用原文")
                    with gr.Accordion("选择回答轮次", open=False):
                        evidence_choice = gr.Radio(label="选择回答轮次", show_label=False,
                                                   choices=[], elem_id="evidence-choice")
                    references = gr.Markdown(EMPTY_EVIDENCE, elem_id="evidence-list")
        with gr.Tab("查找原文") as search_tab:
            with gr.Column(elem_id="lookup"):
                gr.Markdown("### 在本机查找原文")
                with gr.Row():
                    search_query = gr.Textbox(label="关键词", placeholder="例如：住宿报销、试用期", scale=2)
                    search_scope = gr.Dropdown(label="资料范围", choices=[("全部资料", "")], value="")
                with gr.Row():
                    search_btn = gr.Button("查找原文", variant="primary")
                    refresh_search_btn = gr.Button("刷新资料范围")
                search_results = gr.Markdown(elem_id="search-results")
        gr.Markdown(NOTICE, elem_classes="notice")

    with gr.Accordion("管理员控制台", visible=False, open=False, elem_id="admin") as admin_panel:
        with gr.Tab("文档管理"):
            upload = gr.File(label="添加资料", file_count="multiple", file_types=[".txt", ".md", ".pdf", ".docx"])
            with gr.Row():
                upload_btn = gr.Button("解析并入库", variant="primary")
                seed_btn = gr.Button("导入模拟企业示例资料")
                refresh_btn = gr.Button("刷新列表")
            admin_message = gr.Markdown()
            document_table = gr.Markdown("知识库尚无文档。")
            with gr.Row():
                with gr.Accordion("选择文档", open=False):
                    delete_choice = gr.Radio(label="选择文档", show_label=False,
                                             choices=[], elem_id="document-choice")
                delete_btn = gr.Button("删除文档", variant="stop")
            replacement = gr.File(label="所选文档的新版文件", type="filepath",
                                  file_types=[".txt", ".md", ".pdf", ".docx"])
            preview_state = gr.State(None)
            with gr.Row():
                preview_btn = gr.Button("预览正文变更")
                replace_btn = gr.Button("替换所选文档并发布")
            revision_view = gr.HTML(elem_id="revision-view")
        with gr.Tab("用户管理") as users_tab:
            with gr.Row():
                new_username = gr.Textbox(label="用户名")
                new_password = gr.Textbox(label="初始密码（至少 10 位）", type="password")
                new_role = gr.Dropdown(label="角色", choices=["普通用户", "管理员"], value="普通用户")
            create_user_btn = gr.Button("创建用户")
            gr.Markdown("#### 管理已有普通账号\n停用或重置密码会使旧登录失效，但不会删除会话和引用。")
            account_to_manage = gr.Dropdown(label="普通用户", choices=[])
            with gr.Row():
                disable_user_btn = gr.Button("停用账号", variant="stop")
                enable_user_btn = gr.Button("恢复账号")
                refresh_users_btn = gr.Button("刷新账号列表")
            with gr.Row():
                reset_password_input = gr.Textbox(label="新密码（至少 10 位）", type="password")
                reset_password_btn = gr.Button("重置所选账号密码")
            user_message = gr.Markdown()
            user_table = gr.Markdown()
        with gr.Tab("发布记录") as release_tab:
            gr.Markdown("最近 100 次文档替换发布（只读，时间为 UTC）。")
            release_refresh = gr.Button("刷新发布记录")
            release_table = gr.Dataframe(
                headers=["编号", "发布时间", "操作人", "替换前", "替换后", "旧版指纹", "新版指纹", "系统版本"],
                interactive=False,
            )
        with gr.Tab("数据看板") as dashboard_tab:
            with gr.Row(elem_id="qa-tools"):
                gr.HTML('<div class="qa-heading">知识库运行概览</div>')
                period = gr.Radio(["近 7 天", "近 30 天"], value="近 7 天", show_label=False,
                                  container=False, elem_id="qa-period", scale=0, min_width=180)
                refresh_metrics = gr.Button("刷新看板", size="sm", scale=0, min_width=96)
            metrics_view = gr.HTML(elem_id="qa-metrics")
        with gr.Tab("问答日志") as logs_tab:
            log_refresh = gr.Button("刷新日志")
            log_table = gr.Markdown()
            export_btn = gr.Button("导出最近 10000 条日志")
            export_status = gr.Markdown()
            export_file = gr.File(label="导出文件", interactive=False, visible=False)

    login_event = gr.on([login_btn.click, password.submit], login, [username, password],
                    [user_state, login_group, workspace, admin_panel, login_status, chatbot, answer_stats]).success(
        library, user_state, library_list
    )
    session_inputs = [user_state, session_state, session_search]
    session_outputs = [session_choice, session_hint]
    login_event.success(filter_sessions, session_inputs, session_outputs)
    session_search.change(filter_sessions, session_inputs, session_outputs,
                         trigger_mode="always_last", show_progress="hidden", concurrency_id="chat-actions")
    reset_filter.click(lambda: "", outputs=session_search, queue=False, show_progress="hidden")
    library_refresh.click(library, [user_state, library_list], library_list, concurrency_id="chat-actions")
    reset_scope.click(library, user_state, library_list, concurrency_id="chat-actions")
    library_list.change(scope_label, library_list, scope_status, show_progress="hidden")
    logout_btn.click(logout, outputs=list(logout()), concurrency_id="chat-actions")
    search_inputs = [search_query, search_scope, user_state]
    search_btn.click(find_document_passages, search_inputs, search_results, concurrency_id="chat-actions")
    search_query.submit(find_document_passages, search_inputs, search_results, concurrency_id="chat-actions")
    search_tab.select(search_document_choices, [user_state, search_scope], search_scope,
                      concurrency_id="chat-actions")
    refresh_search_btn.click(search_document_choices, [user_state, search_scope], search_scope,
                             concurrency_id="chat-actions").success(lambda: "", outputs=search_results)
    search_scope.input(lambda: "", outputs=search_results, concurrency_id="chat-actions")
    ask_inputs = [question, user_state, session_state, library_list]
    ask_outputs = [chatbot, references, answer_stats, evidence_history, evidence_choice]
    gr.on([ask_btn.click, question.submit], submit_question, ask_inputs,
          [*ask_outputs, session_choice, question, ask_btn, session_search, session_hint], show_progress="hidden",
          concurrency_id="chat-actions", trigger_mode="once")
    evidence_choice.input(select_evidence, [evidence_choice, evidence_history, user_state], references,
                          concurrency_id="chat-actions")
    switch_inputs = [user_state, session_state, evidence_history, question, draft_state, library_list]
    switch_outputs = [*ask_outputs, session_state, library_list, question, draft_state, clear_btn,
                      session_choice, session_search, session_hint]
    clear_btn.click(switch_session, switch_inputs, switch_outputs, concurrency_id="chat-actions")
    session_choice.input(switch_session, [*switch_inputs, session_choice], switch_outputs,
                         concurrency_id="chat-actions")
    admin_panel.expand(refresh_documents, user_state, [delete_choice, document_table])
    preview_outputs = [preview_state, revision_view]
    gr.on([delete_choice.change, replacement.change], lambda: (None, ""), outputs=preview_outputs,
          concurrency_id="revisions", show_progress="hidden")
    preview_btn.click(preview_replacement, [delete_choice, replacement, user_state], preview_outputs,
                      concurrency_id="revisions")
    document_outputs = [admin_message, delete_choice, document_table]
    document_changes = [
        upload_btn.click(upload_documents, [upload, user_state], document_outputs),
        seed_btn.click(seed_demo, [user_state], document_outputs),
        delete_btn.click(delete_document, [delete_choice, user_state], document_outputs),
        replace_btn.click(replace_document, [delete_choice, replacement, user_state, preview_state],
                          [*document_outputs, replacement], concurrency_id="revisions"),
    ]
    for event in document_changes:
        event.success(library, [user_state, library_list], library_list, concurrency_id="chat-actions")
    refresh_btn.click(refresh_documents, [user_state], [delete_choice, document_table])
    create_user_btn.click(add_user, [new_username, new_password, new_role, user_state],
                          [user_message, user_table, account_to_manage, new_username, new_password])
    users_tab.select(refresh_users, user_state, [user_table, account_to_manage])
    refresh_users_btn.click(refresh_users, [user_state, account_to_manage], [user_table, account_to_manage])
    account_inputs = [account_to_manage, user_state]
    account_outputs = [user_message, user_table, account_to_manage]
    disable_user_btn.click(disable_user, account_inputs, account_outputs)
    enable_user_btn.click(enable_user, account_inputs, account_outputs)
    reset_password_btn.click(reset_user_password, [account_to_manage, reset_password_input, user_state],
                             [user_message, reset_password_input])
    gr.on([dashboard_tab.select, period.input, refresh_metrics.click], refresh_dashboard,
          [user_state, period], metrics_view, concurrency_id="chat-actions", trigger_mode="always_last",
          show_progress="minimal")
    gr.on([logs_tab.select, log_refresh.click], logs_markdown, user_state, log_table,
          concurrency_id="chat-actions")
    release_tab.select(release_rows, user_state, release_table)
    release_refresh.click(release_rows, user_state, release_table)
    export_btn.click(export_logs, user_state, [export_status, export_file], concurrency_id="chat-actions")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--reset-admin-password"]:
        from rag_system.auth import hash_password
        new_secret = secrets.token_urlsafe(15)
        salt, digest = hash_password(new_secret)
        with service.db.connect() as conn:
            conn.execute("UPDATE users SET password_salt=?, password_hash=?, login_version=login_version+1 "
                         "WHERE username='admin' AND role='admin'",
                         (salt, digest))
        print(f"admin 新密码：{new_secret}")
    else:
        from rag_system.startup import local_startup

        with local_startup():
            demo.launch(inbrowser=True, server_name="127.0.0.1", theme=THEME, css=WORKSPACE_CSS,
                        footer_links=[], prevent_thread_lock=True)
        if demo.is_running:
            demo.block_thread()

