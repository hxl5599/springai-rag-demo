# springai-demo · 第一个 AI 应用（Spring Boot + Spring AI）

> 定位：从一次大模型调用，到聊天（SSE + 多轮记忆），再到 RAG（切片 + 检索 + 生成）。

## 一、启动前必须做的事（只需一次）

### 1. 设置 API Key 环境变量

`application.properties` 里写的是 `${DEEPSEEK_API_KEY}`，即**代码里没有 key，key 从环境变量读**。

打开 cmd，执行（把 `sk-xxxx` 换成你自己的 key）：

```
setx DEEPSEEK_API_KEY "sk-xxxx"
```

**执行完必须重开 IDEA**，否则读不到新变量。

> 为什么用 setx 而不是写进配置文件：配置文件和代码一起传 GitHub 时，key 会跟着泄露。环境变量永远不会进代码库。

### 2. 确认 JDK 是 17

IDEA 里 `文件 → 项目结构 → SDK` 选 `17`（本机路径 `E:\学习软件\java`）。

## 二、两种跑法

| 方式 | 花费 | 前提 | 启动参数 |
|---|---|---|---|
| **DeepSeek 云端** | 约 0.001 元/次 | 配了 API Key、有余额 | 不加参数（默认） |
| **本地 Ollama** | **0 元** | 本机 Ollama 已启动、有 qwen3:4b | `--spring.profiles.active=ollama` |

IDEA 里点绿色三角前，在「运行配置」的 **VM 选项 / 程序实参** 里填：`--spring.profiles.active=ollama`

## 三、验证

启动后浏览器访问：

```
http://localhost:8080/ai/chat?q=你好，用一句话介绍你自己      # 聊天
http://localhost:8080/ai/embed/demo                        # embedding 模型验收
http://localhost:8080/ai/rag/ask?q=退款多久能到账            # RAG 闭环
```

三个都能返回正常结果 = **跑通**。

> `/ai/rag/ask` 在本地 4B 模型上要 60–100 秒，不是卡住。

## 四、代码结构

```
src/main/java/com/hxl/springaidemo/
├── SpringaiDemoApplication.java   ← 启动类（Initializr 生成）
├── ChatController.java            ← 聊天：/ai/chat、/ai/chat/stream、多轮记忆
├── EmbeddingService.java          ← 向量化唯一入口：embed / batchEmbed / cosine
├── EmbeddingController.java       ← 看向量：/ai/embed、/ai/similarity、碰撞探针
├── RagController.java             ← RAG：读知识库、切片、检索、问答闭环
└── EvalController.java            ← 评估：25 条标注题、recall@k、阈值扫描
src/main/resources/
├── kb.txt                         ← 知识库，42 条，[Knn] 编号
├── application.properties         ← 默认配置（走 DeepSeek 云端）
└── application-ollama.properties  ← 本地 Ollama 配置（走本地模型）
```

检索的唯一实现是 `RagController.retrieve()`。`/ai/rag/search` 和 `EvalController`
都调它——**评估必须跑线上同一份检索代码**，另写一份测的就不是用户实际体验的东西。

`ChatController` 核心只有 3 行：

```java
chatClient.prompt().user(q).call().content();
```

`ChatClient` 是 Spring AI 的核心对象，`spring-ai-starter-model-deepseek` 会自动把它配好交给你。**换模型只改配置，不改这行代码** —— 这就是用框架而不是自己拼 HTTP 请求的价值。

## 五、RAG 部分（2026-11-26 加入）

### 接口清单

| 接口 | 作用 |
|---|---|
| `GET /ai/embed?text=` | 单句向量：维度、前 5 个数、模长 |
| `GET /ai/similarity?a=&b=` | 两句的余弦相似度 |
| `GET /ai/embed/demo` | 四组对照验收（顺序 + 区分度） |
| `GET /ai/embed/collision?a=&b=` | **碰撞探针**：换模型后必跑 |
| `GET /ai/rag/chunks` | 看切片结果 |
| `GET /ai/rag/search?q=&topK=` | 语义检索，返回 topK 与是否命中 |
| `GET /ai/rag/ask?q=&topK=` | 完整闭环：检索 + prompt + 生成 + 引用 |
| `GET /ai/eval/cases` | 列出评估集（25 条，含 5 条无答案） |
| `GET /ai/eval/run?topK=5&limit=0` | 跑评估：recall@1/3/5、MRR、拒答准确率、逐条明细 |
| `GET /ai/eval/sweep` | 阈值扫描：7 档阈值下的漏答 / 答对 / 误答对照 |

### 当前模型：`qwen3-embedding:0.6b`（1024 维）

配置项在 `application-ollama.properties` 的 `ai.embed.model`。

**不要换回 `nomic-embed-text`。** 实测它对中文会静默失效 —— 「发票怎么开」和「快递到哪了」输出逐位相同的向量，余弦相似度 1.0，且不报任何错。原因是它的 tokenizer 是英文词表，同长度的纯中文句子被编码成同一串 UNK。

排查经过与对照数据见 `F:\AI学习归档\2026-11-26\说明.md`。

### 关键参数

| 参数 | 值 | 位置 |
|---|---|---|
| 切片最大长度 | 300 字 | `RagController.MAX_LEN` |
| 切片重叠 | 50 字 | `RagController.OVERLAP` |
| 检索命中阈值 | 0.40 | `RagController.HIT_THRESHOLD` |
| 判据噪声阈值 | 0.02 | `EmbeddingController.NOISE` |

阈值 0.40 的来历：实测 qwen3-embedding 的无关句得分稳定落在 0.275–0.346，命中正确时在 0.60–0.70。0.40 卡在两者之间，留了余量。

### 评估结果（2026-11-28，42 条知识 / 25 题）

```
recall@1 = 0.80    recall@3 = 0.95    recall@5 = 1.00
MRR = 0.879        拒答准确率 = 0.40
```

三个已知问题，按严重程度：

1. **拒答准确率只有 0.40** —— 5 条知识库外的问题有 3 条被放行。最严重的一条「会员积分怎么获取」top1 = 0.646，比好几条真命中还高（「客服几点下班」真命中才 0.571）。**这意味着不存在一个阈值能同时放行前者、拦住后者。**
2. **同主题词扎堆导致区分度崩塌** —— 退货/发票/保修各 3 条，组内分差只有 0.01–0.03，排名接近随机。4 条没排第 1 的题全在这里。
3. 相似度分数不能当质量指标 —— 11-26 已实测：`maxLen` 从 300 调到 80，分数升了，答案反而变窄。

阈值扫描结论（`/ai/eval/sweep`）：**0.40 → 0.50 是纯赚**，误答从 3/5 降到 1/5，漏答仍为 0/20，答对数不变（16/20）。再往上到 0.60 就要付出 3 条真问题被误杀的代价，且挡不住那 1 条 0.646 的假答案。

完整数据与诊断见 `F:\AI学习归档\2026-11-28\说明.md`。

### 知识库

`src/main/resources/kb.txt`，42 条，每条以 `[Knn]` 编号开头。改知识直接改这个文件，不用重新编译。

编号是评估标注的锚点：标注写「答案在 K17」，不写「答案在第 23 个切片」——切片 id 会随 `maxLen` 变，编号不会。

## 六、踩过的坑（已修，别重复踩）

| 坑 | 现象 | 原因与解决 |
|---|---|---|
| Spring Boot 版本号 | `Non-resolvable parent POM: 4.1.2.RELEASE` | Initializr 生成的版本号带 `.RELEASE` 后缀，Maven 中央仓库里实际是 `4.1.2`。pom.xml 已改为 `4.1.2` |
| 端口被占用 | 启动报 `Port 60713 was already in use` | 只有我的运行环境会注入 `SERVER__PORT` 变量，你自己在 IDEA 里跑不会遇到；真遇到就在 `application.properties` 里改 `server.port` |
| 本地调用超时 | 第一次请求要 40 秒左右 | 4B 模型在 8G 内存机器上跑就是这个速度，属正常。等模型加载过一次后会快一些 |
| 批量向量化报 `ReadTimeoutException` | `/ai/rag/chunks` 直接 500 | RestClient 默认走 Reactor Netty，读超时扛不住本地 CPU 算 8 片文本。已换 `SimpleClientHttpRequestFactory` 并给 5 分钟读超时 |
| embedding 模型对中文失效 | 两句无关的话相似度 1.0，且不报错 | `nomic-embed-text` 是英文词表。换 `qwen3-embedding:0.6b`，换完先跑 `/ai/embed/collision` 确认不碰撞 |
| 验收判据假阳性 | 「无关」比「相关」分高，`是否通过` 仍为 true | 旧判据只比了第 1 名和第 3 名（`near > far`），漏掉中间项。已改为完整顺序 + 区分度双条件 |

## 七、下一步

1. **接 pgvector**：把内存里的 `List<float[]>` 换成真表（现在重启就重建索引，且检索是全表遍历，1 万片时会慢到不能用）
2. **rerank**：阈值曲线已证明调参到顶了，剩下那 1 条 0.646 的假答案只能靠交叉编码器重排解决
3. **混合检索**：向量 + BM25，「保修没有发票」这类双关键词问题 BM25 会精确匹配
4. 文档上传：PDF / Word 解析 → 切片 → 入库（现在知识库是 `kb.txt`）
5. 前端展示引用片段，让 RAG 在界面上可见
