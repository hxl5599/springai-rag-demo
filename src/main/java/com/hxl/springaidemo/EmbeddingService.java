package com.hxl.springaidemo;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.MediaType;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

import java.util.List;
import java.util.Map;

/**
 * 把文字变成向量的唯一入口。
 *
 * 为什么单独抽成 Service：
 *   EmbeddingController（看向量长什么样）和 RagController（拿向量做检索）
 *   都要算向量。如果各写一份 RestClient 调用，换模型时就要改两处 ——
 *   迟早会漏掉一处，然后出现「同一个问题在 A 接口对、B 接口不对」这种最难查的 bug。
 *
 * 这个类里只有 sendEmbed 一处跟「Ollama 的 HTTP 协议」绑死。
 * 以后换 Spring AI 的 EmbeddingModel、换 OpenAI、换本地 ONNX 模型，只改这一个方法。
 */
@Service
public class EmbeddingService {

    /**
     * 超时必须显式放长。
     *
     * 踩过的坑：默认的 Reactor Netty 客户端读超时只有几十秒，而本地 CPU 跑
     * qwen3-embedding 处理 8 片 300 字文本要十几秒到一分钟。第一次调 /ai/rag/chunks
     * 直接抛 io.netty.handler.timeout.ReadTimeoutException。
     *
     * 换 SimpleClientHttpRequestFactory（底层是 HttpURLConnection）并给 5 分钟读超时：
     * 本地小模型慢是常态，这不是性能问题，是超时参数没设对。
     */
    private final RestClient http = RestClient.builder()
            .baseUrl("http://localhost:11434")
            .requestFactory(timeoutFactory())
            .build();

    private static SimpleClientHttpRequestFactory timeoutFactory() {
        SimpleClientHttpRequestFactory f = new SimpleClientHttpRequestFactory();
        f.setConnectTimeout(10_000);
        f.setReadTimeout(300_000);
        return f;
    }

    private final String model;

    public EmbeddingService(@Value("${ai.embed.model:nomic-embed-text}") String model) {
        this.model = model;
    }

    public String model() {
        return model;
    }

    /** Ollama /api/embed 的返回体：input 传数组就返回一批向量 */
    record EmbedApiResponse(List<float[]> embeddings) {}

    /**
     * 单条文本 → 向量。
     *
     * 注意：Ollama 的 embedding 接口支持一次传一批（input 是数组），
     * 做批量入库时一定要用 batchEmbed，不要循环调这个 —— 32 次 HTTP 往返
     * 和 1 次的开销差一个数量级，切 200 片文档时非常明显。
     */
    @SuppressWarnings("unchecked")
    public float[] embed(String text) {
        List<float[]> list = batchEmbed(List.of(text));
        return list.get(0);
    }

    /** 一批文本 → 一批向量（一次 HTTP 请求） */
    public List<float[]> batchEmbed(List<String> texts) {
        if (texts == null || texts.isEmpty()) {
            throw new IllegalArgumentException("待向量化的文本为空");
        }
        EmbedApiResponse res;
        try {
            res = http.post()
                    .uri("/api/embed")
                    .contentType(MediaType.APPLICATION_JSON)
                    .body(Map.of("model", model, "input", texts))
                    .retrieve()
                    .body(EmbedApiResponse.class);
        } catch (RestClientException e) {
            // 最常见的原因就两个：模型没下完，或 Ollama 没在跑
            throw new IllegalStateException(
                    "调 Ollama 失败（" + e.getMessage() + "）。先确认：① ollama list 里有 " + model
                            + " ② 托盘有羊驼图标", e);
        }
        if (res == null || res.embeddings() == null || res.embeddings().isEmpty()) {
            throw new IllegalStateException("Ollama 没有返回向量，检查模型是否已下载");
        }
        return res.embeddings();
    }

    /**
     * 余弦相似度：两个向量夹角的余弦值，范围 -1 到 1。
     *
     * 为什么用余弦而不是欧氏距离？
     *   余弦只看**方向**，不看长度。而文本向量的长度常常受「句子长短」影响，
     *   方向才真正代表「意思」。所以文本相似度几乎都用余弦。
     *
     * 注意 (double) 转换 —— 两个 float 相乘结果还是 float，
     * 1024 项累加下来误差会被放大。转成 double 再累加是必须的。
     */
    public static double cosine(float[] a, float[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException("维度不一致：" + a.length + " vs " + b.length
                    + "（说明用了两个不同的 embedding 模型，向量不能混着算）");
        }
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
            na += (double) a[i] * a[i];
            nb += (double) b[i] * b[i];
        }
        if (na == 0 || nb == 0) return 0;
        return dot / (Math.sqrt(na) * Math.sqrt(nb));
    }
}
