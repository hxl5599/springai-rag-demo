package com.hxl.springaidemo;

import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * RAG 的第一块地基：Embedding（把文字变成一串数字）
 *
 * ─────────────────────────────────────────────────────────
 * 一句话：计算机不认识「怎么退款」，但认识 [0.12, -0.03, 0.88, ...]。
 * Embedding 模型的作用就是做这个翻译，并且让**意思相近的句子**翻译出来的向量也靠得近。
 *
 * RAG 的整个检索环节就建立在这件事上：
 *   文档切片 → 每片算一个向量存起来 → 用户提问时把问题也算成向量
 *   → 在库里找"方向最接近"的那几片 → 把这几片塞进 prompt → 模型基于它们回答
 *
 * ─────────────────────────────────────────────────────────
 * 关于模型选择（2026-11-26 实测的重要教训）：
 *
 *   nomic-embed-text（274 MB，768 维）不能用于中文。
 *   「发票怎么开」和「快递到哪了」这两句完全不同的话，它输出**逐位相同**的向量，
 *   余弦相似度 = 1.0。原因是它的 tokenizer 是英文词表，这两句中文被编码成了
 *   完全相同的 token 序列（都是 5 个中文字，且这些字都不在词表里）。
 *   用这种模型做检索，等于在问「这两句话是不是一样」时永远得到「是」。
 *
 *   qwen3-embedding:0.6b（639 MB，1024 维）同一组测试 4/4 通过，
 *   且「无关项」得分稳定落在 0.27–0.35，有可靠的语义下限。
 *
 *   所以模型通过 /ai/embed/collision 这道探针之前，不要往下做检索。
 */
@RestController
@RequestMapping("/ai")
public class EmbeddingController {

    /** 「相关」和「无关」的分数差小于这个值，就认为区分度不够，不可信 */
    private static final double NOISE = 0.02;

    private final EmbeddingService service;

    public EmbeddingController(EmbeddingService service) {
        this.service = service;
    }

    /** 看一眼向量长什么样：维度 + 前 5 个数 + 模长 */
    @GetMapping("/embed")
    public Map<String, Object> embed(@RequestParam String text) {
        float[] v = service.embed(text);
        double norm = 0;
        for (float x : v) norm += (double) x * x;

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("text", text);
        out.put("model", service.model());
        out.put("dim", v.length);
        out.put("preview", Arrays.copyOf(v, Math.min(5, v.length)));
        out.put("norm", Math.round(Math.sqrt(norm) * 10000) / 10000.0);
        return out;
    }

    /** 两句话有多像 */
    @GetMapping("/similarity")
    public Map<String, Object> similarity(@RequestParam String a, @RequestParam String b) {
        double score = EmbeddingService.cosine(service.embed(a), service.embed(b));

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("a", a);
        out.put("b", b);
        out.put("model", service.model());
        out.put("similarity", round(score));
        return out;
    }

    /**
     * 四组对照 —— 验收一个 embedding 模型能不能用。
     *
     * 判据必须同时满足两条：
     *   ① 顺序：近义 > 相关但不同 > 无关
     *   ② 区分度：相关 − 无关 > NOISE
     *
     * 只查顺序会漏掉一种隐性失败：分数顺序碰巧对，但三项挤在 0.01 的区间里，
     * 那种情况检索排出来的顺序完全由噪声决定。
     */
    @GetMapping("/embed/demo")
    public Map<String, Object> demo() {
        // 每组：{基准句}, {近义, 相关但不同, 无关}
        String[][][] groups = {
                {{"怎么退款"}, {"如何申请退货", "订单多久发货", "今天深圳下雨"}},
                {{"发票怎么开"}, {"如何申请开发票", "快递到哪了", "我想吃火锅"}},
                {{"Java 怎么读文件"}, {"Java 如何读取文件内容", "Python 怎么写循环", "今天天气不错"}},
                {{"员工请假要几天批"}, {"请假流程需要谁审批", "工资什么时候发", "楼下咖啡店几点开门"}}
        };

        List<Map<String, Object>> rows = new ArrayList<>();
        int pass = 0;

        for (String[][] g : groups) {
            String base = g[0][0];
            float[] baseVec = service.embed(base);
            double[] s = new double[3];
            String[] labels = {"近义", "相关但不同", "无关"};

            for (int i = 0; i < 3; i++) {
                s[i] = EmbeddingService.cosine(baseVec, service.embed(g[1][i]));
            }

            boolean orderOk = s[0] > s[1] && s[1] > s[2];
            boolean marginOk = (s[1] - s[2]) > NOISE;
            boolean ok = orderOk && marginOk;
            if (ok) pass++;

            Map<String, Object> row = new LinkedHashMap<>();
            row.put("基准", base);
            for (int i = 0; i < 3; i++) {
                row.put(labels[i], g[1][i] + " = " + round(s[i]));
            }
            row.put("顺序正确", orderOk);
            row.put("区分度足够", marginOk);
            row.put("相关项比无关项高", round(s[1] - s[2]));
            row.put("结论", ok ? "通过" : (orderOk ? "顺序对但区分度不足" : "失败"));
            rows.add(row);
        }

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("模型", service.model());
        out.put("通过组数", pass + " / " + groups.length);
        out.put("判据", "每组需 近义>相关>无关 且 相关-无关 > " + NOISE);
        out.put("结果", rows);
        out.put("是否通过", pass == groups.length);
        return out;
    }

    /**
     * 碰撞探针：两句**语义完全不同**的话，如果向量逐位相同，说明这个模型的
     * tokenizer 把中文编码成了同一串 token —— 检索会彻底失效。
     *
     * 换任何 embedding 模型，先跑这个，不碰撞再往下做。
     */
    @GetMapping("/embed/collision")
    public Map<String, Object> collision(
            @RequestParam(defaultValue = "发票怎么开") String a,
            @RequestParam(defaultValue = "快递到哪了") String b) {

        float[] va = service.embed(a);
        float[] vb = service.embed(b);
        boolean identical = Arrays.equals(va, vb);

        Map<String, Object> out = new LinkedHashMap<>();
        out.put("模型", service.model());
        out.put("a", a);
        out.put("b", b);
        out.put("逐位相同", identical);
        out.put("相似度", round(EmbeddingService.cosine(va, vb)));
        out.put("结论", identical
                ? "碰撞：这个模型无法区分这两句，中文检索不可用"
                : "正常：两句被编码为不同向量");
        return out;
    }

    private static double round(double v) {
        return Math.round(v * 1000) / 1000.0;
    }
}
