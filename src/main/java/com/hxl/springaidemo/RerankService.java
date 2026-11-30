package com.hxl.springaidemo;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.stereotype.Service;

import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 用 LLM 给候选切片打「能不能回答这个问题」的分（LLM-as-judge 式重排）。
 * 为什么输出格式用「编号|分数」而不是 JSON：
 *   实测 4B 模型输出 JSON 时括号、引号、字段名都容易跑偏，一条坏格式就整份报废。
 *   一行一个「1|7」没有嵌套、没有转义，容错率高一个量级。
 *   格式越简单，小模型越不容易出错 —— 这是选格式的第一原则，不是审美。
 */
@Service
public class RerankService {

    /** 严格行格式：1|7 */
    private static final Pattern LINE = Pattern.compile("^\\s*(\\d+)\\s*[|｜]\\s*(\\d+(?:\\.\\d+)?)\\s*$");
    /** 宽松兜底：容忍「1：7」「1| 7分」这类跑偏 */
    private static final Pattern LOOSE = Pattern.compile("(\\d+)\\s*[|｜:：]\\s*(\\d+(?:\\.\\d+)?)");

    private final ChatClient chatClient;

    public RerankService(ChatClient.Builder builder) {
        this.chatClient = builder.build();
    }

    /**
     * @param scores    编号(1 起) → 分数(0~10)。模型漏判的条目不会出现在这里
     * @param requested 送进去的条数
     * @param parsed    成功解析出的条数，用来判断这次重排可不可信
     */
    public record Result(Map<Integer, Double> scores, int requested, int parsed,
                         long millis, String rawHead) {}

    public Result score(String question, List<String> docs) {
        long t0 = System.currentTimeMillis();

        StringBuilder list = new StringBuilder();
        for (int i = 0; i < docs.size(); i++) {
            list.append(i + 1).append(". ")
                .append(docs.get(i).replaceAll("\\s+", " "))
                .append("\n");
        }

        String prompt = """
                你是检索结果评审。判断每条资料能否直接回答用户的问题。
                打分 0 到 10：
                  10 = 这条资料直接给出了答案
                  5  = 只沾边，还要再找别的
                  0  = 完全无关，或者讲的是另一件事
                只输出下面这种格式，一条一行，不要任何解释、不要多余文字：
                1|7
                2|0

                用户问题：%s

                资料：
                %s
                """.formatted(question, list);

        String raw = chatClient.prompt().user(prompt).call().content();
        Map<Integer, Double> out = new LinkedHashMap<>();

        if (raw != null) {
            for (String line : raw.split("\\R")) {
                Matcher m = LINE.matcher(line);
                if (m.matches()) put(out, m.group(1), m.group(2), docs.size());
            }
            if (out.isEmpty()) {          // 整段没一行合规，再用宽松匹配抢一遍
                Matcher m = LOOSE.matcher(raw);
                while (m.find()) put(out, m.group(1), m.group(2), docs.size());
            }
        }

        String head = raw == null ? "" : raw.replaceAll("\\s+", " ");
        if (head.length() > 200) head = head.substring(0, 200) + "…";
        return new Result(out, docs.size(), out.size(), System.currentTimeMillis() - t0, head);
    }

    private static void put(Map<Integer, Double> out, String id, String score, int n) {
        int i = Integer.parseInt(id);
        if (i < 1 || i > n) return;       // 模型编出来的编号直接丢
        double v = Math.min(10, Math.max(0, Double.parseDouble(score)));   // 夹到 0~10
        out.putIfAbsent(i, v);
    }
}
