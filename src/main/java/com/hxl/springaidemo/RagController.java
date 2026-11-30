package com.hxl.springaidemo;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.core.io.ClassPathResource;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.Set;


/**
 * RAG 的第二块地基：切片 + 内存检索器。
 *
 * 没有数据库、没有向量库，就是把「文档 → 切片 → 算向量 → 存内存 → 按余弦排序」
 * 这条链路完整跑一遍。pgvector 之后要做的，只是把内存里的 List 换成一张表，
 * 把「遍历算余弦」换成「索引近似最近邻」。逻辑一行都没变。
 *
 * ─────────────────────────────────────────────────────────
 * 为什么必须切片，不能把整篇文档丢进去算一个向量？
 *
 *   ① 一个向量只能表达一个「主题重心」。一篇 3000 字的售后文档里同时讲了退货、
 *      发票、物流、会员，压成一个向量后，这个向量的方向是这些主题的"平均值"，
 *      跟任何一个具体问题都不够近。检索出来的是"整体最像"，不是"这一段最像"。
 *
 *   ② 上下文窗口有限。就算检索对了，把 3000 字全塞进 prompt，既慢又贵，
 *      而且模型容易在无关段落里"串味"。
 *
 *   ③ 引用回链需要粒度。用户想知道「依据是哪一段」，只有切了片才能给出具体位置。
 *
 * ─────────────────────────────────────────────────────────
 * 切多大、重叠多少？
 *
 *   这里用 300 字 / 50 字重叠，是经验起点，不是定理。判断标准只有一个：
 *   **切完之后每一片读起来是否还是一个完整的意思。**
 *
 *   - 太小（如 50 字）：一句话被切成两半，"7 天内可退"和"条件是未拆封"分到两片，
 *     检索到前半片却答不出完整规则。
 *   - 太大（如 1000 字）：又回到"主题被平均"的问题。
 *   - 重叠的作用：防止关键句正好落在切口上被劈开。代价是存储和计算量增加。
 *
 *   医疗、法律这类条款文档，重叠要给得多（100 字以上）；闲聊类语料可以给少。
 */
@RestController
@RequestMapping("/ai/rag")
public class RagController {

    /** 每片最大字符数（硬上限，任何一片都不会超过它 —— 见 split() 的不变量说明） */
    private static final int MAX_LEN = 300;
    /** 相邻片之间的重叠字符数 */
    // ───────────────── BM25 混合检索参数 ─────────────────

    /** BM25 词频饱和参数：控制「同一个词出现多次」的边际收益何时停止增长，常用 1.2~2.0 */
    private static final double BM25_K1 = 1.5;
    /** BM25 长度归一化参数：0 = 不按长度打折，1 = 完全等比打折，常用 0.75 */
    private static final double BM25_B = 0.75;
    /** 融合权重：向量负责「意图对不对」，BM25 负责「细节对不对」 */
    private static final double W_VECTOR = 0.7;
    private static final double W_BM25 = 0.3;

    /**
     * 停用词表 —— 不加这张表，BM25 会被虚词带偏。
     * 实测反例（2026-11-29）：问「退货需要什么条件」，正确答案 K01 得 1.560，
     * 而 K12（讲纸质发票邮寄）得 3.046 排到第 1。原因只有一个：K12 句子里有「需要」，
     * 而「需要」在 42 条里只出现 2 次（df=2），idf 被算成 2.84，一个虚词冒充了专业术语。
     * 这叫「小语料 idf 方差」：语料上万条时 df 的估计会平抑，42 条时不会。
     */
    private static final Set<String> STOPWORDS = Set.of(
            "需要", "什么", "怎么", "可以", "如何", "哪些", "是否", "多少",
            "一下", "这个", "那个", "的话", "我们", "你们", "请问", "有没"
    );

    private static final int OVERLAP = 50;
    /** 余弦低于这个值就认为「没检索到」，不要硬塞给模型 */
    private static final double HIT_THRESHOLD = 0.50;
//    这个值能够使得正确回答全部包含并且包含的错误回答最少

    /** 重排窗口：只给融合后的前 10 条打分。答案全在 top10 里，再大只是给 4B 添乱 */
    private static final int RERANK_WINDOW = 10;

    private final EmbeddingService service;
    private final ChatClient chatClient;
    private final RerankService reranker;

    /** 切片结果 + 对应向量，第一次查询时算一次，之后复用（相当于最小号的"向量库"） */
    private List<Chunk> chunks;
    private List<float[]> vectors;
    /** 倒排索引：词 → (切片下标 → 该词在这片出现的次数)。这是 BM25 能只扫相关文档的原因 */
    private Map<String, Map<Integer, Integer>> inverted;
    /** 每片的 bigram 个数，用于长度归一化 */
    private int[] docLens;
    /** 平均 bigram 个数，长度归一化的分母 */
    private double avgLen;


    public record Chunk(int id, String text, int chars) {}

    /**
     * 一条检索结果。
     *
     * 为什么保留两个分数：
     *   score  = 融合分（0~1），只用于排序
     *   cosine = 原始余弦，只用于「该不该拒答」的阈值判断
     *
     * 因为阈值的语义是「库里有没有相关内容」，这是个语义问题，BM25 答不了。
     * 实测反例：「会员积分怎么获取」BM25 给 K27 最高分 5.185，但那条讲的是「积分怎么用」。
     * 用融合分判拒答，会让这类「关键词对上但意图不对」的条目把拒答拦下来，放出假答案。
     */
    public record Hit(int chunkId, String text, double score, double cosine) {}


    /**
     * 知识库原文，从 classpath 下的 kb.txt 读，不再硬编码在 Java 字符串里。
     *
     * 为什么要改：硬编码的时代，每改一行知识都要重新编译。真实项目里知识库是运营
     * 在后台维护的，改完就生效，不该经过一次构建。这一步改了之后，pgvector 那一步
     * 只是把「读文件」换成「读数据库」，接口层完全不用动。
     *
     * 每条知识以 [Knn] 开头，这个编号是评估环节的锚点 —— 标注时只需要记「答案在 K17」，
     * 不用记「答案在第 23 个切片」，因为切片 id 会随 maxLen 变化，编号不会。
     */
    private final String doc;

    public RagController(EmbeddingService service, ChatClient.Builder builder,
                         RerankService reranker) throws IOException {
        this.service = service;
        this.chatClient = builder.build();
        this.reranker = reranker;
        this.doc = new ClassPathResource("kb.txt").getContentAsString(StandardCharsets.UTF_8);
    }

    /** 懒加载：第一次访问时才切片和算向量，避免启动变慢 */
    private synchronized void ensureIndexed() {
        if (chunks != null) return;

        List<String> pieces = split(doc, MAX_LEN, OVERLAP);
        List<Chunk> cs = new ArrayList<>();
        for (int i = 0; i < pieces.size(); i++) {
            cs.add(new Chunk(i, pieces.get(i), pieces.get(i).length()));
        }
        // 一次批量请求算完所有向量，不是循环调单条 —— 这是 Ollama 支持的批量接口
        List<float[]> vs = service.batchEmbed(pieces);

        this.chunks = cs;
        this.vectors = vs;
        buildIndex(cs);          // 新增：同时建关键词索引
    }
    /** 建倒排索引：一次遍历，记住每个词出现在哪些片、各出现几次 */
    private void buildIndex(List<Chunk> cs) {
        Map<String, Map<Integer, Integer>> inv = new HashMap<>();
        int[] lens = new int[cs.size()];
        int total = 0;

        for (int i = 0; i < cs.size(); i++) {
            List<String> gs = grams(cs.get(i).text());
            lens[i] = gs.size();
            total += gs.size();

            Map<String, Integer> tf = new HashMap<>();
            for (String g : gs) tf.merge(g, 1, Integer::sum);
            for (Map.Entry<String, Integer> e : tf.entrySet()) {
                inv.computeIfAbsent(e.getKey(), k -> new HashMap<>()).put(i, e.getValue());
            }
        }

        this.inverted = inv;
        this.docLens = lens;
        this.avgLen = cs.isEmpty() ? 1 : (double) total / cs.size();
    }

    /**
     * 中文按 2 字滑窗切成 bigram，不用 jieba / HanLP。
     * 两个理由：① 你是 ./mvnw -o 离线编译，新依赖拉不下来；
     * ② bigram 不需要词典，切错了顶多多出几个 df=0 的噪声词，而 df=0 的词在打分时会被自动跳过。
     *    代价是会切出「修没」「有发」这种无意义片段 —— 它们不影响结果，但会占内存。
     */
    static List<String> grams(String s) {
        String clean = s.replaceAll("[^\\u4e00-\\u9fa5A-Za-z0-9]", "");
        List<String> out = new ArrayList<>();
        for (int i = 0; i + 1 < clean.length(); i++) {
            out.add(clean.substring(i, i + 2));
        }
        return out;
    }

    /**
     * 纯函数：给每一片算 BM25 分，返回与 chunks 等长的数组。
     * score(q,d) = Σ idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))
     * idf(t)     = ln(1 + (N − df + 0.5) / (df + 0.5))
     * 注意循环只遍历 posting（含该词的文档），不是遍历全库 —— 这就是倒排索引的价值。
     */
    static double[] bm25(String q, Map<String, Map<Integer, Integer>> inv, int[] lens,
                         double avgLen, int n, Set<String> stop) {
        double[] out = new double[n];

        for (String t : new LinkedHashSet<>(grams(q))) {      // 去重：同一个词只贡献一次
            if (stop.contains(t)) continue;                    // 停用词直接跳过
            Map<Integer, Integer> posting = inv.get(t);
            if (posting == null) continue;                      // df=0，全库都不含，跳过

            int df = posting.size();
            double idf = Math.log(1 + (n - df + 0.5) / (df + 0.5));

            for (Map.Entry<Integer, Integer> e : posting.entrySet()) {
                int idx = e.getKey();
                int tf = e.getValue();
                out[idx] += idf * tf * (BM25_K1 + 1)
                        / (tf + BM25_K1 * (1 - BM25_B + BM25_B * lens[idx] / avgLen));
            }
        }
        return out;
    }

    /**
     * 最小-最大归一化，把一批分数压到 [0,1]。
     * 为什么必须做：余弦全在 0.50~0.69，BM25 在 0~6.65。直接相加等于把 BM25 放大十倍，
     * 0.7×0.5489 + 0.3×5.338 = 1.986，权重完全失效。
     */
    static double[] minMax(double[] v) {
        double lo = Double.MAX_VALUE, hi = -Double.MAX_VALUE;
        for (double x : v) {
            if (x < lo) lo = x;
            if (x > hi) hi = x;
        }
        double[] out = new double[v.length];
        if (hi - lo < 1e-12) return out;                        // 全相等，全给 0，避免除零
        for (int i = 0; i < v.length; i++) out[i] = (v[i] - lo) / (hi - lo);
        return out;
    }


    /**
     * 切片：先按空行分段，段太长再按句切开，累积到 maxLen 成一片，相邻片带重叠。
     * ─────────────────────────────────────────────────────────
     * 不变量：**任何一片的字符数都不超过 maxLen**。
     * 这条必须是硬保证，不是「通常不会超」。2026-11-26 实验二把 maxLen 从 300 调到 80，
     * 立刻切出一片 83 字的（id 3），超了上限 —— 因为它原本是「软」的：
     *   旧逻辑：先 append 这一句，**下一轮**才发现放不下。于是
     *   尾巴(40 字) + 这一句(43 字) = 83 字，直接落盘。
     * 根因是 overlap 吃掉了 maxLen 的预算：
     *   maxLen=80 / overlap=50 → 只剩 30 字给正文，而中文一句常超过 30 字，溢出是必然。
     *   maxLen=300 / overlap=50 → 剩 250 字，一句 40 字，怎么都装得下，所以看不出来。
     * 修法两条：
     *   ① overlap 最多占 maxLen 的 1/4（LlamaIndex 默认 chunk_overlap 也在这个量级）
     *   ② 尾巴 + 这一句仍放不下时，放弃尾巴 —— 完整性优先于重叠
     * ─────────────────────────────────────────────────────────
     * 为什么不直接用 substring 按固定长度硬切？
     *   硬切会把「7 天内」和「可以退」劈到两片里，检索到哪一片都答不完整。
     *   按句子边界切，至少保证每片里的句子是完整的。
     */
    static List<String> split(String text, int maxLen, int overlap) {
        if (maxLen < 10) throw new IllegalArgumentException("maxLen 太小，切出来没有意义：" + maxLen);

        // overlap 是「上一片的尾巴」，它占的空间本片就装不下正文了，所以必须设上限
        int ov = Math.max(0, Math.min(overlap, maxLen / 4));

        // ① 先按段落分（空行是一个自然的语义边界）
        String[] paragraphs = text.strip().split("\\n\\s*\\n");
        List<String> out = new ArrayList<>();

        for (String p : paragraphs) {
            String para = p.replaceAll("\\s*\\n\\s*", "").strip();
            if (para.isEmpty()) continue;

            if (para.length() <= maxLen) {
                out.add(para);
                continue;
            }

            // ② 段落超长：按句子切开（中文句末标点 + 英文句点）
            StringBuilder buf = new StringBuilder();

            for (String s : para.split("(?<=[。！？；.!?])")) {
                if (s.isEmpty()) continue;

                // 单句自己就超上限：再怎么攒也放不下，只能先在标点处软切
                if (s.length() > maxLen) {
                    if (buf.length() > 0) {
                        out.add(buf.toString().strip());
                        buf.setLength(0);
                    }
                    out.addAll(forceSplit(s, maxLen));
                    continue;
                }

                // 这句放不进当前片 → 先交片，再带尾巴重开
                if (buf.length() > 0 && buf.length() + s.length() > maxLen) {
                    String piece = buf.toString().strip();
                    out.add(piece);
                    buf.setLength(0);

                    String t = tail(piece, ov);
                    // 尾巴 + 这句仍放不下 → 放弃尾巴。宁可少一层重叠，也不能超上限
                    if (t.length() + s.length() <= maxLen) buf.append(t);
                }
                buf.append(s);
            }
            if (buf.toString().strip().length() > 0) {
                out.add(buf.toString().strip());
            }
        }
        return out;
    }

    /**
     * 超长单句的唯一出路：优先在逗号这类句中停顿处断，连分句都超才按长度硬切。
     * 只在「一句就比 maxLen 还长」时才会走到这里。
     */
    private static List<String> forceSplit(String s, int maxLen) {
        List<String> out = new ArrayList<>();
        StringBuilder buf = new StringBuilder();

        for (String part : s.split("(?<=[，,、：:；;])")) {
            if (part.length() > maxLen) {                 // 连一个分句都超，硬切
                if (buf.length() > 0) {
                    out.add(buf.toString().strip());
                    buf.setLength(0);
                }
                for (int i = 0; i < part.length(); i += maxLen) {
                    out.add(part.substring(i, Math.min(i + maxLen, part.length())).strip());
                }
                continue;
            }
            if (buf.length() > 0 && buf.length() + part.length() > maxLen) {
                out.add(buf.toString().strip());
                buf.setLength(0);
            }
            buf.append(part);
        }
        if (buf.length() > 0) out.add(buf.toString().strip());
        return out;
    }

    /** 取尾部 n 个字符作为下一片的开头，避免句子被切断后语义丢失 */
    private static String tail(String s, int n) {
        if (n <= 0) return "";
        if (s.length() <= n) return s;
        String t = s.substring(s.length() - n);
        // 尽量从标点之后开始，否则下一片的开头会是「，」或「。」这种裸标点。
        // 优先句号（句子边界更自然），没有再退到逗号、顿号、分号。
        for (char sep : new char[]{'。', '，', '、', '；'}) {
            int idx = t.indexOf(sep);
            if (idx >= 0 && idx < t.length() - 1) return t.substring(idx + 1);
        }
        return t;
    }

    /** 看切片结果 —— 切片做错了，后面全错，所以这一步值得肉眼过一遍 */
    @GetMapping("/chunks")
    public Map<String, Object> chunks() {
        ensureIndexed();
        List<Map<String, Object>> rows = new ArrayList<>();
        for (Chunk c : chunks) {
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("id", c.id());
            r.put("字数", c.chars());
            r.put("内容", c.text());
            rows.add(r);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("模型", service.model());
        out.put("原文长度", doc.length());
        out.put("切片数", chunks.size());
        out.put("参数", "maxLen=" + MAX_LEN + ", overlap=" + OVERLAP);
        out.put("切片", rows);
        return out;
    }

    /** 切片数，供评估模块报告规模 */
    public int chunkCount() {
        ensureIndexed();
        return chunks.size();
    }

    /** 命中阈值，供评估模块判断「该不该拒答」 */
    public double hitThreshold() {
        return HIT_THRESHOLD;
    }

    /**
     * 候选里最高的余弦值 —— 拒答判断专用。
     *
     * 为什么不直接用 hits.get(0).cosine()：hits 是按**融合分**排的，第 1 名的余弦不一定最高。
     * 实测（2026-11-29，q=保修没有发票怎么办）：第 1 名 K41 余弦 0.549，第 2 名 K39 却是 0.585。
     * 拿 0.549 去跟 0.50 比，判断的是「BM25 拉上来的那条像不像」，而不是「库里到底有没有相关内容」。
     * 融合只该改变**排序**，不该改变「有没有命中」这个语义判断。
     */
    public static double maxCosine(List<Hit> hits) {
        double m = 0;
        for (Hit h : hits) {
            if (h.cosine() > m) m = h.cosine();
        }
        return m;
    }
    /**
     * 只看 BM25 通道的打分 —— 用于单独验收这一步，不掺向量的结果。
     * 判据：q=保修没有发票怎么办 时，K41 应当进前 2（融合前，向量给它是第 4）。
     */
    @GetMapping("/bm25")
    public Map<String, Object> bm25Only(@RequestParam String q,
                                        @RequestParam(defaultValue = "5") int topK) {
        ensureIndexed();

        double[] bm = bm25(q, inverted, docLens, avgLen, chunks.size(), STOPWORDS);
        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < bm.length; i++) order.add(i);
        order.sort((a, b) -> Double.compare(bm[b], bm[a]));

        List<Map<String, Object>> rows = new ArrayList<>();
        for (int k = 0; k < Math.min(topK, order.size()); k++) {
            int idx = order.get(k);
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("排名", k + 1);
            r.put("切片id", chunks.get(idx).id());
            r.put("BM25分", Math.round(bm[idx] * 1000) / 1000.0);
            r.put("内容", chunks.get(idx).text());
            rows.add(r);
        }

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("问题", q);
        out.put("切词", grams(q));
        out.put("去停用词后", grams(q).stream().distinct()
                .filter(t -> !STOPWORDS.contains(t)).toList());
        out.put("平均长度", Math.round(avgLen * 10) / 10.0);
        out.put("结果", rows);
        return out;
    }

    /**
     * 检索的唯一实现。`/search` 接口和评估模块都走这里。
     *
     * 为什么抽出来：评估要复现的必须是**线上同一套检索逻辑**。如果评估里另写一份遍历，
     * 测出来的就不是用户实际体验到的结果 —— 那是最常见的「评估通过、线上照样翻车」。
     */
    public List<Hit> retrieve(String q, int topK) {
        ensureIndexed();

        // ── 通道一：向量（意图相近）
        float[] qv = service.embed(q);
        double[] cos = new double[vectors.size()];
        for (int i = 0; i < vectors.size(); i++) {
            cos[i] = EmbeddingService.cosine(qv, vectors.get(i));
        }

        // ── 通道二：BM25（词面重合）
        double[] bm = bm25(q, inverted, docLens, avgLen, chunks.size(), STOPWORDS);

        // ── 归一化后加权融合。两路量纲不同，必须先压到 [0,1]
        double[] nc = minMax(cos);
        double[] nb = minMax(bm);
        double[] fused = new double[cos.length];
        for (int i = 0; i < fused.length; i++) {
            fused[i] = W_VECTOR * nc[i] + W_BM25 * nb[i];
        }

        List<Integer> order = new ArrayList<>();
        for (int i = 0; i < fused.length; i++) order.add(i);
        order.sort((a, b) -> Double.compare(fused[b], fused[a]));

        List<Hit> hits = new ArrayList<>();
        for (int k = 0; k < Math.min(topK, order.size()); k++) {
            int idx = order.get(k);
            hits.add(new Hit(chunks.get(idx).id(), chunks.get(idx).text(),
                    fused[idx], cos[idx]));
        }
        return hits;
    }

    /**
     * 只看重排这一层：融合 topN + LLM 分并排显示，不返回最终答案。
     * 单独开一个口子，是为了在没有接入 retrieve() 之前就能判断「重排器判得准不准」。
     *
     * 判据：q=保修没有发票怎么办 时 K41 的 LLM 分应 ≥8，而 K12/K13（发票抬头、纸质发票）≤4。
     */
    @GetMapping("/rerank")
    public Map<String, Object> rerankOnly(@RequestParam String q,
                                          @RequestParam(defaultValue = "10") int window) {
        ensureIndexed();
        List<Hit> base = retrieve(q, Math.min(window, RERANK_WINDOW));
        List<String> texts = new ArrayList<>();
        for (Hit h : base) texts.add(h.text());

        RerankService.Result rs = reranker.score(q, texts);

        List<Map<String, Object>> rows = new ArrayList<>();
        for (int i = 0; i < base.size(); i++) {
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("融合名次", i + 1);
            r.put("切片id", base.get(i).chunkId());
            r.put("融合分", Math.round(base.get(i).score() * 1000) / 1000.0);
            r.put("余弦", Math.round(base.get(i).cosine() * 1000) / 1000.0);
            r.put("LLM分", rs.scores().get(i + 1));
            r.put("内容", base.get(i).text());
            rows.add(r);
        }

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("问题", q);
        out.put("要求条数", rs.requested());
        out.put("解析成功", rs.parsed());
        out.put("耗时ms", rs.millis());
        out.put("原始输出前200字", rs.rawHead());
        out.put("候选", rows);
        return out;
    }


    /**
     * 检索：把问题变成向量，跟每一片比余弦，取最像的 topK。
     *
     * 这就是 RAG 里「R」（Retrieval）的全部内容。真实系统里，
     * 「跟每一片比余弦」会被换成向量库的 ANN 索引，但语义完全一样：
     * 找方向最接近的几片。
     */
    @GetMapping("/search")
    public Map<String, Object> search(@RequestParam String q,
                                      @RequestParam(defaultValue = "3") int topK) {
        List<Hit> hits = retrieve(q, topK);

        List<Map<String, Object>> rows = new ArrayList<>();
        for (int i = 0; i < hits.size(); i++) {
            Hit h = hits.get(i);
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("排名", i + 1);
            r.put("切片id", h.chunkId());
            r.put("相似度", Math.round(h.cosine() * 1000) / 1000.0);
            r.put("融合分", Math.round(h.score() * 1000) / 1000.0);
            r.put("内容", h.text());
            rows.add(r);
        }

        double top1 = maxCosine(hits);

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("问题", q);
        out.put("模型", service.model());
        out.put("命中阈值", HIT_THRESHOLD);
        out.put("最高分", Math.round(top1 * 1000) / 1000.0);
        out.put("是否命中", top1 >= HIT_THRESHOLD);
        out.put("提示", top1 >= HIT_THRESHOLD
                ? "命中，可以把这几片拼进 prompt 让模型回答"
                : "没命中：知识库里没有相关内容。此时硬塞给模型只会让它编，应当直接答「不清楚」");
        out.put("结果", rows);
        return out;
    }

    /**
     * 完整的 RAG 闭环：检索 → 拼 prompt → 生成。
     * 这一步才是 RAG 的「G」。前面 search 只是语义搜索，值不了多少钱；
     * 值钱的是把检索到的几片作为**唯一事实来源**交给模型，让它不许自由发挥。
     * ─────────────────────────────────────────────────────────
     * prompt 里有三条约束，每一条都对应一类真实故障：
     *   ① 「只根据资料回答」—— 不加这句，模型会用自己的预训练知识答，
     *      那 RAG 就白做了（用户问的是你公司政策，不是通用常识）。
     *   ② 「资料中没有就说没查到」—— 不加这句，模型会硬编一个看起来合理的答案。
     *      这是 RAG 最危险的地方：答案读起来通顺，但完全是假的。
     *   ③ 「不要补全没说过的细节」—— 限制它把「1 到 3 个工作日」扩写成
     *      「大约一周内」，这类「善意扩写」在客服场景是事故。
     *   阈值那一步（top1 < HIT_THRESHOLD 直接返回没查到）比 prompt 更可靠：
     *   与其求模型别编，不如根本不给它编的机会。
     */
    @GetMapping("/ask")
    public Map<String, Object> ask(@RequestParam String q,
                                   @RequestParam(defaultValue = "3") int topK) {
        List<Hit> hits = retrieve(q, topK);          // 和 /search、评估走同一套逻辑

        // 阈值判的是余弦，不是融合分 —— 理由见 Hit 的注释
        double top1 = maxCosine(hits);


        Map<String, Object> out = new LinkedHashMap<>();
        out.put("问题", q);
        out.put("模型", service.model());

        // 拦截：检索不到就不要让模型开口。这一步比任何 prompt 约束都管用。
        if (top1 < HIT_THRESHOLD) {
            out.put("最高分", Math.round(top1 * 1000) / 1000.0);
            out.put("是否命中", false);
            out.put("回答", "这个问题在知识库里没有找到相关内容，我不做猜测。");
            out.put("检索结果", List.of());
            return out;
        }

        StringBuilder ctx = new StringBuilder();
        List<Map<String, Object>> refs = new ArrayList<>();
        long t0 = System.currentTimeMillis();

        for (int i = 0; i < hits.size(); i++) {
            Hit h = hits.get(i);
            ctx.append("[").append(i + 1).append("] ").append(h.text()).append("\n\n");

            Map<String, Object> ref = new LinkedHashMap<>();
            ref.put("编号", i + 1);
            ref.put("切片id", h.chunkId());
            ref.put("相似度", Math.round(h.cosine() * 1000) / 1000.0);
            ref.put("融合分", Math.round(h.score() * 1000) / 1000.0);
            refs.add(ref);
        }


        String prompt = """
                你是客服助手。只能根据下面提供的资料回答用户问题。
                规则：
                1. 资料里没有的信息，直接说「资料中没有提到」，不要用常识补充。
                2. 不要补全或改写资料里的数字、时限、条件。
                3. 回答简洁，不超过三句话。

                资料：
                %s
                用户问题：%s
                """.formatted(ctx.toString(), q);

        String answer = chatClient.prompt().user(prompt).call().content();
        long cost = System.currentTimeMillis() - t0;

        out.put("最高分", Math.round(top1 * 1000) / 1000.0);
        out.put("是否命中", true);
        out.put("回答", answer);
        out.put("引用", refs);
        out.put("耗时毫秒", cost);
        return out;
    }
}
