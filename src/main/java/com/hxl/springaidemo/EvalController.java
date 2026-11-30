package com.hxl.springaidemo;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * RAG 检索质量的评估。
 *
 * ─────────────────────────────────────────────────────────
 * 为什么必须有这个东西？
 *
 *   2026-11-26 实验二发现：把 maxLen 从 300 调到 80，相似度分数反而从 0.696
 *   升到 0.701，但答案丢了关键的一句。也就是说 ——
 *
 *      **相似度分数高 ≠ 检索质量好。**
 *
 *   余弦分数只是「这个向量和问题向量方向有多接近」，它不知道答案是否完整，
 *   也不知道 top-3 里是不是有三片在讲同一件事。靠肉眼看分数调参数，等于盲调。
 *
 *   唯一的办法是：先人工标注「每个问题的答案在哪一条」，再让机器去检索，
 *   数一数答对的比率。这个比率才是能优化的目标，也是能写进简历的数字。
 * ─────────────────────────────────────────────────────────
 * 标注为什么标 [Knn] 而不标「切片 id」？
 *
 *   切片 id 会随 maxLen 变化。maxLen=300 时第 3 片是退款，maxLen=150 时
 *   第 7 片才是退款。如果标注里写死切片 id，改一次参数所有标注全废。
 *
 *   [Knn] 是知识条目本身的编号，写在 kb.txt 里，跟怎么切片无关。这才是稳定的锚点。
 * ─────────────────────────────────────────────────────────
 */
@RestController
@RequestMapping("/ai/eval")
public class EvalController {

    /** 一条标注：问题 + 答案所在的知识编号（允许多个，因为答案可能跨两条） */
    public record Case(String q, List<String> expect) {}

    /**
     * 评估集。
     *
     * 分三档难度，不要只写「退款多久到账」这种跟原文几乎一样的问法 ——
     * 那测出来必然 100%，只会给你虚假的安全感。真实用户不会照着文档提问。
     *
     *   ① 直接问（1-5）：用词与原文高度重合
     *   ② 口语改写（6-15）：换说法、换语序
     *   ③ 间接推理（16-20）：问题里不出现原文关键词
     *   ④ 无答案（21-25）：知识库里根本没有，expect 留空。这组测的是「该拒答时会不会乱答」
     *
     * 第 ④ 组最容易被忽略，但它决定了线上会不会出事故 —— 只测有答案的题，
     * 相当于考试只考你会做的部分，永远不知道下限在哪。
     */
    private static final List<Case> CASES = List.of(
            // ① 直接问
            new Case("退款多久能到账", List.of("K06", "K07")),
            new Case("发票怎么开", List.of("K10", "K11")),
            new Case("会员怎么升级", List.of("K19", "K20")),
            new Case("优惠券能叠加吗", List.of("K23")),
            new Case("手机保修多久", List.of("K40")),

            // ② 口语改写
            new Case("我买的东西能退吗", List.of("K01")),
            new Case("生鲜能退吗", List.of("K02")),
            new Case("退货要自己出运费吗", List.of("K03", "K04")),
            new Case("大概几天能收到货", List.of("K14", "K15")),
            new Case("客服几点下班", List.of("K35")),
            new Case("花呗能分几期", List.of("K29")),
            new Case("换货要钱吗", List.of("K05")),
            new Case("积分能和券一起用吗", List.of("K27")),
            new Case("订单没付款会怎样", List.of("K31")),
            new Case("能货到付款吗", List.of("K28")),

            // ③ 间接推理：问题里几乎没有原文关键词
            new Case("发票抬头写错了怎么办", List.of("K13")),
            new Case("物流不更新了怎么办", List.of("K17")),
            new Case("会员掉了会马上失去权益吗", List.of("K22")),
            new Case("保修没有发票怎么办", List.of("K41")),
            new Case("我买了台冰箱，压缩机坏了能保修几年", List.of("K39")),

            // ④ 无答案：expect 为空，正确行为是「被阈值拦住，不调模型」
            new Case("你们公司股票代码是多少", List.of()),
            new Case("双十一有什么促销活动", List.of()),
            new Case("推荐一款适合跑步的鞋", List.of()),
            new Case("你们总部在哪个城市", List.of()),
            new Case("会员积分怎么获取", List.of()),
            // expect 只能填 [Knn] 编号，不能填答案原文 —— tagsOf() 只认 K 数字。
            // 填原文的后果：该题永远匹配不上，recall 被白白拉低。
            new Case("会员开通需要什么", List.of()),     // kb.txt 只讲分档(K19)与门槛(K20)，没讲开通材料
            new Case("会员有什么权益", List.of("K21")),
            new Case("中午吃什么", List.of()),
            new Case("早餐吃什么", List.of()),
            new Case("晚餐吃什么", List.of())
    );

    private final RagController rag;
    private final EmbeddingService embedding;

    public EvalController(RagController rag, EmbeddingService embedding) {
        this.rag = rag;
        this.embedding = embedding;
    }

    /**
     * 阈值扫描：同一批检索结果，换不同阈值看会怎样。
     *
     * ─────────────────────────────────────────────────────────
     * 为什么要有这个？
     *
     *   阈值不是一个「设多少都行」的参数，它在两个错误之间做权衡：
     *     调高 → 挡住更多无答案问题（少编），但也把边界上的真问题挡掉（漏答）
     *     调低 → 真问题都能答，但知识库外的问题也会被硬塞给模型（乱答）
     *
     *   只看单个阈值下的表现，你永远不知道自己错过了什么。扫一遍才知道
     *   拐点在哪 —— 也就是「既不太漏、也不太乱」的那个区间。
     *
     *   这也是面试里「你怎么定阈值」的标准回答：不靠感觉，扫一遍看曲线，
     *   然后按业务更怕哪种错误来选。
     * ─────────────────────────────────────────────────────────
     */
    @GetMapping("/sweep")
    public Map<String, Object> sweep() {

        // 先跑一遍，拿到每条题的 top1 分数和「是否排第 1 且正确」
        List<double[]> positives = new ArrayList<>();   // [top1分, 是否答对(1/0)]
        List<Double> negatives = new ArrayList<>();     // 无答案题的 top1 分

        for (Case c : CASES) {
            List<RagController.Hit> hits = rag.retrieve(c.q(), 5);
            // 阈值扫的是余弦。融合分最低也有 0.7，拿它比 0.50 会让所有无答案题都被放行
            double t1 = topCosines(hits)[0];

            if (c.expect().isEmpty()) {
                negatives.add(t1);
            } else {
                boolean right = !hits.isEmpty() && matches(hits.get(0).text(), c.expect());
                positives.add(new double[]{t1, right ? 1 : 0});
            }
        }

        double[] thresholds = {0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65};
        List<Map<String, Object>> rows = new ArrayList<>();

        for (double t : thresholds) {
            int accepted = 0, correct = 0, leaked = 0;

            for (double[] p : positives) {
                if (p[0] >= t) {                       // 分数够 → 放行给模型
                    accepted++;
                    if (p[1] == 1) correct++;          // 而且确实排第 1，才算答对
                }
            }
            for (double s : negatives) {
                if (s >= t) leaked++;                  // 无答案题被放行 = 会让模型编
            }

            Map<String, Object> r = new LinkedHashMap<>();
            r.put("阈值", t);
            r.put("漏答(有答案却被拒)", (positives.size() - accepted) + " / " + positives.size());
            r.put("答对(放行且排第1)", correct + " / " + positives.size());
            r.put("误答(无答案被放行)", leaked + " / " + negatives.size());
            r.put("精确率", accepted == 0 ? 0 : round((double) correct / accepted));
            rows.add(r);
        }

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("当前阈值", rag.hitThreshold());
        out.put("有答案题数", positives.size());
        out.put("无答案题数", negatives.size());
        out.put("怎么看这张表", Map.of(
                "漏答", "用户问了知识库里有的事，系统却答「不知道」—— 体验差但不危险",
                "误答", "用户问了知识库外的事，系统却当真回答 —— 会编，这是事故",
                "精确率", "放行的题里，有多少是真的排第 1 —— 越接近 1 越可靠",
                "怎么选", "先找到误答降到可接受的那一档，再看漏答能不能忍；两个都不理想就说明该换方案（rerank / 混合检索），而不是继续调阈值"
        ));
        out.put("扫描结果", rows);
        return out;
    }

    /** 单独看评估集，方便你对照着改 */
    @GetMapping("/cases")
    public Map<String, Object> cases() {
        List<Map<String, Object>> rows = new ArrayList<>();
        for (int i = 0; i < CASES.size(); i++) {
            Map<String, Object> r = new LinkedHashMap<>();
            r.put("序号", i + 1);
            r.put("问题", CASES.get(i).q());
            r.put("答案所在", CASES.get(i).expect());
            rows.add(r);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("评估集大小", CASES.size());
        out.put("说明", "改评估集就改 EvalController.CASES，加一条就多测一条");
        out.put("评估集", rows);
        return out;
    }

    /**
     * 跑完整评估。
     *
     * @param topK 检索取几片（默认 5，够算 recall@1/3/5）
     * @param limit 只跑前 N 条（调试用，0 表示全跑）
     */
    @GetMapping("/run")
    public Map<String, Object> run(@RequestParam(defaultValue = "5") int topK,
                                   @RequestParam(defaultValue = "0") int limit) {

        int total = limit > 0 ? Math.min(limit, CASES.size()) : CASES.size();
        double threshold = rag.hitThreshold();

        int posTotal = 0, negTotal = 0;
        int hit1 = 0, hit3 = 0, hit5 = 0;
        int refused = 0;
        int hitCount = 0;
        double mrrSum = 0;
        double top1ScoreSum = 0;
        double marginSum = 0;
        List<Map<String, Object>> details = new ArrayList<>();

        for (int i = 0; i < total; i++) {
            Case c = CASES.get(i);
            List<RagController.Hit> hits = rag.retrieve(c.q(), Math.max(topK, 5));

            // t1/t2 取候选里最高的两个余弦，不是融合排序的前两名（理由见 topCosines）
            double[] tc = topCosines(hits);
            double t1 = tc[0];
            double t2 = tc[1];
            top1ScoreSum += t1;
            marginSum += (t1 - t2);

            Map<String, Object> row = new LinkedHashMap<>();
            row.put("序号", i + 1);
            row.put("问题", c.q());

            if (c.expect().isEmpty()) {
                // ── 无答案题：正确行为是拒答（分数低于阈值，模型根本不被调用）
                negTotal++;
                boolean isRefused = t1 < threshold;
                if (isRefused) refused++;

                row.put("类型", "无答案");
                row.put("期望行为", "拒答（分数 < " + threshold + "）");
                row.put("实际", isRefused ? "正确拒答" : "误答 —— 会被塞给模型，可能编");
                row.put("top1分", round(t1));
                row.put("top1内容", hits.isEmpty() ? "" : snippet(hits.get(0).text()));
            } else {
                // ── 有答案题：看正确答案排在第几名
                posTotal++;
                int firstHitRank = 0;
                List<String> got = new ArrayList<>();
                for (int rank = 0; rank < hits.size(); rank++) {
                    boolean hit = false;
                    for (String tag : tagsOf(hits.get(rank).text())) {
                        if (c.expect().contains(tag)) {
                            hit = true;
                            if (!got.contains(tag)) got.add(tag);
                        }
                    }
                    if (hit && firstHitRank == 0) firstHitRank = rank + 1;
                }

                if (firstHitRank == 1) { hit1++; hit3++; hit5++; }
                else if (firstHitRank == 2 || firstHitRank == 3) { hit3++; hit5++; }
                else if (firstHitRank == 4 || firstHitRank == 5) { hit5++; }

                if (firstHitRank > 0) {
                    mrrSum += 1.0 / firstHitRank;
                    hitCount++;
                }

                row.put("类型", "有答案");
                row.put("答案所在", c.expect());
                row.put("命中编号", got);
                row.put("首次命中排名", firstHitRank == 0 ? "未命中" : firstHitRank);
                row.put("top1分", round(t1));
                row.put("top1-top2", round(t1 - t2));
                row.put("top1内容", hits.isEmpty() ? "" : snippet(hits.get(0).text()));
            }
            details.add(row);
        }

        Map<String, Object> metrics = new LinkedHashMap<>();
        metrics.put("recall@1", pct(hit1, posTotal));
        metrics.put("recall@3", pct(hit3, posTotal));
        metrics.put("recall@5", pct(hit5, posTotal));
        // MRR 分母必须是「有答案题数」，不能是「命中数」——
        // 用命中数当分母，漏检的题会被直接踢出统计，加越多难题 MRR 反而越高。
        metrics.put("MRR", round(posTotal == 0 ? 0 : mrrSum / posTotal));
        metrics.put("拒答准确率", pct(refused, negTotal));
        metrics.put("平均top1分", round(top1ScoreSum / total));
        metrics.put("平均领先幅度", round(marginSum / total));

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("模型", embedding.model());
        out.put("切片数", rag.chunkCount());
        out.put("命中阈值", threshold);
        out.put("题数", Map.of("有答案", posTotal, "无答案", negTotal));
        out.put("指标", metrics);

        Map<String, Object> meaning = new LinkedHashMap<>();
        meaning.put("recall@1", "正确答案排在第 1 名的题目占比 —— 用户直接拿到答案的比例");
        meaning.put("recall@3", "正确答案出现在前 3 名里的题目占比 —— topK=3 时的实际可用率");
        meaning.put("recall@5", "前 5 名里出现的占比");
        meaning.put("MRR", "第一个正确答案排名的倒数平均 —— 越接近 1 说明正确答案越靠前");
        meaning.put("拒答准确率", "知识库里没有的问题，被阈值正确拦下的比例 —— 这条低了就会出事故");
        meaning.put("平均领先幅度", "top1 与 top2 的分数差平均 —— 越小说明检索结果越模糊，可能是内容重复或多条都沾边");
        out.put("指标含义", meaning);
        out.put("明细", details);
        return out;
    }

    /**
     * 从切片文本里取出**所有** [Knn] 编号。
     *
     * 为什么必须取全部而不是只取第一个：切片可能跨多条知识（把 maxLen 调小、或
     * 知识条目本身很长时就会发生）。只取第一个的话，「答案在 K41」而某片里
     * 恰好是 `[K40] ... [K41] ...`，就会被判成未命中 —— 评估结果会凭空变差，
     * 而这种失真最难发现，因为它看起来只是「检索效果不好」。
     */
    private static List<String> tagsOf(String text) {
        List<String> out = new ArrayList<>();
        int from = 0;
        while (from < text.length()) {
            int start = text.indexOf("[K", from);
            if (start < 0) break;
            int end = text.indexOf(']', start);
            if (end < 0) break;
            String tag = text.substring(start + 1, end);
            if (tag.matches("K\\d+") && !out.contains(tag)) out.add(tag);
            from = end + 1;
        }
        return out;
    }

    /**
     * 取候选里最高的两个余弦：{最大值, 次大值}。
     *
     * 为什么不用 hits.get(0).cosine()：hits 是按**融合分**排的，第 1 名的余弦不一定最高。
     * 2026-11-29 实测（q=保修没有发票怎么办）：第 1 名 K41 余弦 0.549，第 2 名 K39 却是 0.585。
     * 阈值扫描和拒答准确率判的是「库里有没有相关内容」，必须用余弦，且必须取最大值 ——
     * 否则融合只改了排序，却把「命中判断」一并搬到了另一套量纲上。
     */
    private static double[] topCosines(List<RagController.Hit> hits) {
        double a = 0, b = 0;
        for (RagController.Hit h : hits) {
            double c = h.cosine();
            if (c > a) { b = a; a = c; }
            else if (c > b) { b = c; }
        }
        return new double[]{a, b};
    }

    /** 这一片里有没有期望的编号 */
    private static boolean matches(String text, List<String> expect) {
        for (String tag : tagsOf(text)) {
            if (expect.contains(tag)) return true;
        }
        return false;
    }

    private static String snippet(String s) {
        String t = s.replaceAll("\\s+", " ");
        return t.length() <= 40 ? t : t.substring(0, 40) + "…";
    }

    private static double pct(int hit, int total) {
        return total == 0 ? 0 : round((double) hit / total);
    }

    private static double round(double v) {
        return Math.round(v * 1000) / 1000.0;
    }
}
