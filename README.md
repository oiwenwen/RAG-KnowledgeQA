# 📚 本地化知识库智能问答系统（RAG）

## 企业知识库演示版

使用 Python 3.11，运行 `python -m pip install -r requirements.txt` 安装依赖。将 `.env.example` 复制为 `.env`，填入 DashScope API Key。Windows 下双击项目目录中的 `启动网页.bat`，也可运行 `python app.py`。首次运行在终端显示随机管理员密码。默认仅监听本机 `127.0.0.1`。

两种启动方式都会在 Gradio 自检期间临时将本机回环地址加入代理例外，启动结束后恢复原设置。若仍遇到 `startup-events` 返回 502，请检查代理软件或浏览器是否允许直连 `127.0.0.1`。浏览器和系统代理设置不会被应用修改。

如需找回管理员访问权限，关闭应用后运行 `python app.py --reset-admin-password`，在终端查看新密码。

管理员可导入模拟资料、上传或删除文档、安全替换并查看发布记录、管理账号及导出问答日志。普通用户可提问、打开历史会话并核对回答当时的引用。SQLite 保存账号、文档元数据、文本块、向量、会话及引用快照，原文件默认位于 `data/documents`。模型 API 会接收文档片段、问题和上下文，演示请使用公开或模拟资料。

### 找回历史会话

展开「我的会话」，可按任意一轮的提问文字筛选，清除搜索后恢复列表。搜索只查当前账号的提问，不会查询回答或调用模型。会话按最近提问排序，显示本机时间和提问次数。首问标题重复时会补充末次追问，仍同名的条目再加序号。

在同一页面来回切换会话，输入框会恢复各自未发送的文字。若未发出首问就切到历史会话，可点击「新建会话 · 有草稿」找回。草稿只暂存在本机 Gradio 会话内存中，不写入问答日志。退出登录、刷新或关闭页面后请勿依赖草稿恢复。安装可选的 Playwright 后运行 `python -X utf8 evaluation/check_reader_history.py` 可用模拟账号复测。

追问期间，右侧仍显示先前选中回答的引用。若发送失败，展开的原文和输入的问题都会保留。收到新回答后，引用区才会切换到最新一轮。

### 指定资料提问

在「对话问答」的「问答范围」中勾选一份或多份资料。留空、点击「恢复全部资料」或新建空白会话会使用整个知识库。若切回带草稿的会话，系统会恢复写草稿时勾选的资料。文件名旁的短指纹可帮助区分同名资料。选择只影响本轮及后续提问，右侧可逐轮查看当时限定的版本与实际引用。

重新打开没有草稿的会话时会恢复最后一轮的文档选择。管理员安全替换文档后，继续提问使用该文档的现行版本。原文快照保留当时的内容。若所选文档已删除，刷新资料并取消失效选项后再提问。要分别查询两版条款，可将两个版本作为独立文件入库并分别勾选。

### 对比文档版本

管理员在「文档管理」中选择现有文档，上传新版，点击「预览正文变更」。本机按原文分句对比，左右展示删除与新增内容。确认后可点击「替换所选文档并发布」。预览与发布分开执行，预览期间无需调用百炼。若更换选择或上传文件，请重新预览。

如果新版与库中另一份现行文件的字节完全相同，预览会提示已入库的文件名，仍可查看正文差异。发布时会重新检查，发现重复即停止，不再请求嵌入服务。仅改文件名无法消除重复。内容相近或重新导出后字节不同的文件不会被这项检查拦截。

发布后重新打开之前的会话，或重新选择对应回答。在「引用原文」中可以核对当时的条款，以及现行版本中措辞相同的句子。数字变化会单独列出。条款改写或多条相似时，界面提示重新核对。历史回答及其原始引用仍按回答时的版本显示。

### 查找原文

在「查找原文」标签页输入关键词，例如「住宿报销」。可在全部资料或指定文档内查找。结果会突出相关原句，并显示文件名、片段编号、版本指纹和可用的 PDF 页码。此入口在本机搜索已入库资料，断网时也可用。

启动后首次检索会加载索引。添加、替换或删除资料成功后，下次检索将加载新的版本。文档入库使用云端嵌入服务，支持 TXT、Markdown、PDF 和 DOCX。纯文本支持 UTF-8、带标记的 UTF-16 和 GB18030。DOCX 按正文顺序读取段落和表格。

上传、对比或替换时遇到文件解析错误，可用 Word 或 WPS 重新另存为 DOCX，或从原文件重新导出 PDF。修改扩展名不会转换文件格式。需密码的 PDF 请先取得获准使用的无密码副本，纯扫描件需先做 OCR。解析失败时不会发起嵌入请求。

### 账号管理与验收

- 在管理员控制台的「用户管理」中选择普通账号，可停用、恢复或设置至少 10 个字符的新密码。该界面不修改管理员账号。
- 在两个独立浏览器会话中登录管理员和普通用户。保持普通用户页面不刷新，停用后再次提交问题或打开历史会话，应收到停用提示。恢复后，原登录状态仍不可用；退出并重新登录后，可看到原有会话和引用。
- 重置启用账号的密码后，旧登录状态与旧密码均不可用；用新密码登录后会话和引用不变。重置停用账号的密码不会自动恢复该账号。
- 退出登录时会清空上传选择、版本预览和未提交的账号表单。重新登录后，创建账号的角色默认为普通用户。已入库的文档和历史会话会保留。
- 运行 `python -X utf8 evaluation/check_account_management.py` 可离线检查同一套回调和 SQLite 数据迁移。测试使用独立临时目录，不修改现有账号和知识库。
- 可选浏览器验收需要本机 Chrome 和 Python Playwright（本次使用 1.64.1）。安装 `python -m pip install playwright` 后运行 `python -X utf8 evaluation/check_admin_recovery.py`，使用 Edge 时追加 `--channel msedge`。脚本启动临时 Gradio 服务和无头浏览器，验证损坏文件提示、重新上传、模拟导出失败及重试后的实际下载内容。临时账号、文档和日志独立于日常库，嵌入使用本地替身。

### 管理员数据看板

管理员登录后展开「管理员控制台」，选择「数据看板」。可切换近 7 天或近 30 天，点击「刷新看板」重新读取本机 SQLite。账号、文档和片段数展示当前库存，累计提问包含全部历史。其余指标按本机自然日统计，含今天。看板不调用模型，也不会导入测试数据。

- 提问趋势同时展示每日提问和拒答。活跃账号按提问账号去重。响应耗时只统计已写入问答日志的请求，P95 表示约 95% 的请求耗时不超过该值。
- 拒答率的分母是当期全部提问。未检出资料、明确依据不足和引用校验拦截计为拒答。澄清与带引用的部分答复单列。旧日志只识别整段固定拒答语，解释性拒答可能漏计。带引用占比以有快照记录的提问为分母，非空快照为分子，不能据此判断回答正确性。
- 「潜在知识缺口」展示全库范围内至少两次拒答的相同问题或共享词项，排除已知的引用校验失败。展开可看原问题和检查建议。词项分组可能误合并或漏分，先核对检索范围、资料及实际条款，再决定是否补充。
- 「问答日志」提供最近 100 条明细，时间为 UTC。新版 JSONL 导出包含结果字段 `outcome`。升级时自动新增可空字段，保留原账号、对话、资料及引用，无需重新入库。
- 管理员可按新到旧导出最近 10,000 条日志。导出内容包含用户名、提问及完整回答，请妥善保管。新文件写完后才替换数据目录中的 `question_logs_export.jsonl`。若磁盘空间不足或文件被占用，请先排除故障再导出，旧文件仍是上一次成功导出的内容。

### 备份与恢复

先关闭应用，再在项目目录运行以下 PowerShell 命令。备份和恢复的目标目录都必须尚不存在：

```powershell
python -m rag_system.backup backup .\backups\demo-backup
python -m rag_system.backup restore .\backups\demo-backup .\restores\demo-check
$env:RAG_DATA_DIR = (Resolve-Path .\restores\demo-check).Path
python app.py
```

- 备份包含 SQLite 中的账号、会话、引用、索引和发布记录，以及当前和发布记录引用的原始文档。备份目录可整体移动，但不要直接用应用打开备份目录；先恢复到新目录。
- 数据目录中的 `backup.json` 是备份标记。误将 `RAG_DATA_DIR` 指向带有该标记的目录时，应用会在打开数据库前停止。请按上面的命令恢复后再启动，保留备份标记。
- 恢复会校验数据库和文档指纹，重写原件路径，不会覆盖运行库。请保留原本的模型配置（尤其是嵌入模型）；备份不含 `.env`、密钥或单独导出的日志。数据库本身仍包含历史问答和密码哈希，应妥善保管，勿上传 GitHub。
- 验收恢复库时，用原账号登录，核对新问答、历史引用和发布记录。关闭恢复版应用后，在该终端还原原本的 `RAG_DATA_DIR`（原先未设置时执行 `Remove-Item Env:RAG_DATA_DIR`），再启动日常使用的库。
- 运行 `python -X utf8 evaluation/check_backup_restore.py` 可复现隔离验收，无需百炼。

### 复现评测

内置 55 题使用仓库里的模拟资料。以下命令使用固定语料，线上运行在独立临时库建索引。

```powershell
python -X utf8 evaluation/run_evaluation.py --demo-corpus --modes bm25 --output data/evaluation/demo-bm25.json
python -X utf8 evaluation/run_evaluation.py --demo-corpus --generate --output data/evaluation/demo-cloud.json
```

第一条命令只做离线 BM25 检索。第二条需要配置百炼，比较向量、BM25、混合检索、余弦重排、混合重排及分句补充六种策略，并统计答复关键词、拒答及引用。报告记录题集和资料指纹、模型配置、证据覆盖及耗时。引用证据覆盖按实际引用的片段是否包含标注条款计算，结论与条款的支持关系仍需人工核对。直接运行 `python evaluation/run_evaluation.py` 可评测当前知识库。

独立检索评测可使用 RGB 作者发布的中文 `zh_refine.json`。下载文件到本项目的 `data/rgb-zh-refine.json` 后运行以下命令。数据许可为 CC BY-NC-SA 4.0。 [RGB 数据与许可](https://github.com/chen700564/RGB) · [论文](https://doi.org/10.1609/AAAI.V38I16.29728)

```powershell
python -X utf8 evaluation/run_rgb_retrieval.py data/rgb-zh-refine.json --output data/evaluation/rgb-bm25.json
```

脚本对每题自带的相关与不相关段落做排序，统计 Top-1、Top-5 命中率及证据召回率。报告采用固定候选池，不能用于推断全库检索或正式 RGB 生成成绩。

### 扩展企业资料对照实验

原 55 题和三份演示资料保持独立。扩展评测额外加载 [53 份模拟企业资料](evaluation/enterprise/documents)，包括仓储组 30 题、研发园组 30 题、跨文件挑战组 12 题与原有 55 题。普通界面的导入按钮仍只导入三份演示资料。运行下方第一条命令即可一次比较全部 127 题。也可将 `all` 换成 `dev`、`heldout`、`challenge` 或 `original` 单独检查一组。

```powershell
python -X utf8 evaluation/run_evaluation.py --enterprise all --cache-embeddings --output data/evaluation/enterprise.json
python -X utf8 evaluation/run_rgb_retrieval.py data/rgb-zh-refine.json --compare-sample 30 --output data/evaluation/rgb30.json
python -X utf8 evaluation/run_rgb_retrieval.py data/rgb-zh-refine.json --compare-sample 30 --sample-offset 30 --output data/evaluation/rgb30-next.json
```

- 三条命令仅测检索。第一条删除 `--cache-embeddings` 并加 `--modes bm25` 可离线运行。若要验证当前默认问答链路，将 `--cache-embeddings` 换为 `--generate`，会使用临时库并实际调用百炼嵌入和生成服务。生成只测当前应用策略，每题生成一次。
- 带缓存或 RGB 抽样的命令首次会将对应问题及正文发送给百炼做嵌入，请仅使用公开或模拟数据。向量缓存位于 `data/evaluation/embeddings.sqlite3`，按端点、模型名与文本区分。模型同名升级时如需重新测量，先将缓存文件改名。缓存运行仅比较本地检索耗时。
- RGB 对照按题号字符串的 SHA-256 升序取前 N 题，每题保持其原有候选池。原有离线命令不请求模型。指标口径与实测记录见 [扩展评测说明](evaluation/enterprise/README.md)。

另有 [10 道复合问题回归题](evaluation/enterprise/verification.jsonl)，不计入上面的 127 题。下列命令分别复测 12 道跨文件挑战题和这 10 道新题。两种检索策略共用一批向量，生成只运行当前配置的策略，每题一次。运行前请配置百炼。

```powershell
python -X utf8 evaluation/run_evaluation.py --enterprise challenge --generate --modes hybrid_rerank clause_coverage --output data/evaluation/challenge.json
python -X utf8 evaluation/run_evaluation.py --expanded-corpus --questions evaluation/enterprise/verification.jsonl --generate --modes hybrid_rerank clause_coverage --output data/evaluation/verification.json
```

### 问答重排序与回退

0.9.0 默认使用 `HYBRID_RERANKER=coverage`。连续问几个问题时，建议用问号或分号隔开。若检索范围内的片段多于返回上限，系统可把整题和最多四个分句放在同一次嵌入请求中，核对各小问是否有依据。符合补充条件的资料会在引用中标注“分句补充依据”。原始相似度、匹配编号和历史引用仍可查看。分句会增加嵌入文本量，正常情况下不增加生成请求次数。

若 `.env` 已设置 `HYBRID_RERANKER=balanced`，仍沿用 0.8.0 的混合重排。改为 `coverage` 或删除该项后重启即可启用新版。设为 `cosine` 可对照早期的余弦重排。切换策略无需重新入库。

每次关键改动、排错及实测数据见 [研发记录](evaluation/development-log.md)。

<details>
<summary>历史归档：原预览版文档（不适用于上面的 app.py）</summary>

> **当前为预览版**：核心链路（文档解析 → 混合检索 → 重排序 → 引用溯源 → 流式问答）已完整实现并可运行，界面与功能仍在持续迭代中。

基于**检索增强生成（RAG, Retrieval-Augmented Generation）**技术：上传 TXT / PDF / Word 文档即可构建本地知识库，并通过网页进行**带来源溯源的多轮智能问答**。所有回答严格基于用户提供的文档内容，有效避免大模型凭空编造（幻觉）。

## ✨ 核心特性

- **多格式文档解析**：支持 TXT / PDF / DOCX，支持多文档批量上传
- **混合检索**：向量检索（FAISS 语义匹配）+ 关键词检索（BM25），兼顾语义理解与精确命中
- **查询改写**：结合多轮对话历史，自动补全指代与省略，把追问改写为语义完整的独立检索句
- **重排序（Rerank）**：候选片段先经 `gte-rerank-v2` 重排模型精排取 Top-K；重排服务不可用时降级为 embedding 余弦相似度 + 阈值过滤，保证问答不中断
- **增量入库**：再次上传文档时只对新增段落做向量化，重复段落自动跳过（暂不支持删除单篇）
- **来源溯源**：回答中用 `[编号]` 标注来源，界面同步展示引用原文
- **流式输出**：大模型回答逐字流式返回，体验更流畅
- **检索过程可视化**：完整展示查询改写、候选段落匹配度排序等检索链路
- **Token 统计**：实时显示每次问答的 Token 消耗

## 🧱 技术栈

| 模块 | 技术选型 |
| --- | --- |
| 大模型 | 通义千问 Qwen-Plus（阿里云 DashScope；qwen-turbo 已于 2026-10-10 下架） |
| Embedding 模型 | text-embedding-v2（DashScope） |
| 向量数据库 | FAISS |
| 关键词检索 | BM25（rank-bm25） |
| 应用编排 | LangChain |
| Web 界面 | Gradio |
| 文档解析 | pypdf、python-docx |

## 🏗️ 系统流程

```
文档加载 → 文本分块(RecursiveCharacterTextSplitter) → 向量化入库(FAISS)
   → 用户提问(结合对话历史改写) → 向量 + BM25 混合检索
   → 相似度重排序 / 阈值过滤 → 拼接上下文 Prompt
   → 大模型流式生成 → 带来源引用的回答
```

## 📁 项目结构

```
.
├── demo.py                  # 命令行版：完整 RAG 基础流程演示
├── web_app（预览版）.py      # Web 版：Gradio 界面 + 混合检索 + 多轮问答
├── requirements.txt         # 依赖清单
├── .env.example             # 环境变量示例（复制为 .env 后填入 API Key）
├── test.txt / test.docx     # 测试文档示例
└── README.md
```

> `faiss_index/`、`temp_faiss_index/`、`chunks.pkl` 为程序运行时自动生成的产物，已通过 `.gitignore` 忽略。

## 🚀 快速开始

### 1. 环境准备

要求 Python 3.9+。

```bash
# （可选）创建并激活虚拟环境
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
# source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置 API Key

在项目根目录复制 `.env.example` 并重命名为 `.env`，填入你自己的 DashScope API Key：

```
DASHSCOPE_API_KEY=sk-你的密钥
```

> Key 可在阿里云 DashScope 控制台申请：https://dashscope.console.aliyun.com/

### 3. 运行

**Web 版（推荐）**

```bash
python "web_app（预览版）.py"
```

启动后浏览器会自动打开页面：**上传文档 → 等待知识库构建完成 → 开始提问**。

**命令行演示版**

```bash
python demo.py
```

## ⚙️ 可调参数（位于 web_app 配置区）

- `MAX_HISTORY_ROUND`：参与查询改写的历史对话轮数
- `SIMILARITY_THRESHOLD`：重排序相似度阈值，低于该值的片段会被过滤
- 分块参数：`chunk_size=500`、`chunk_overlap=50`
- 检索数量：向量/BM25 各取 Top3，重排后最终取 Top4

## 🔒 安全说明

- API Key 通过本地 `.env` 文件管理，`.env` 已被 `.gitignore` 忽略，不会进入版本库；
- 向量索引、分块缓存等运行产物同样不上传，克隆后按文档运行即可自动生成。

## ⚠️ 当前限制（预览版）

- 向量索引采用 **FAISS + 本地文件（pickle）** 的单机方案，不支持多实例横向扩展
- 文档为**上传后整体构建**，文件较多或篇幅较大时构建耗时较长，暂无进度反馈
- 依赖阿里云 DashScope 的**在线**大模型与 Embedding 接口，离线环境不可用
- 暂无用户体系与权限控制，界面按**单用户本地使用**设计
- 暂不支持**删除单篇文档**（增量仅支持追加）

## 🧪 测试

```bash
pip install -r requirements.txt
pytest -q
```

覆盖文本分词（含 BM25 对 `RAG` 这类英文缩写的切分回归）、文档加载、以及索引路径与 PDF 空页面的回归用例。
`.github/workflows/test.yml` 在每次 push 时自动跑。

## 🗺️ 后续计划

- [ ] 用户体系与问答历史持久化（数据库存储多会话）
- [ ] 支持**删除单篇文档**（目前增量只支持追加）
- [ ] 文档解析增加进度提示与失败重试
- [ ] 检索效果自动化评测脚本（召回命中率 / 引用准确率）
- [ ] 支持切换本地 Embedding 与本地大模型，实现离线可用
- [ ] 补充界面截图与使用演示

</details>

## 📄 许可

[MIT](LICENSE)
