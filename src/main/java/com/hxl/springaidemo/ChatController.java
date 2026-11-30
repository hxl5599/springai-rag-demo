package com.hxl.springaidemo;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.client.advisor.MessageChatMemoryAdvisor;
import org.springframework.ai.chat.memory.ChatMemory;
import org.springframework.ai.chat.memory.MessageWindowChatMemory;
import org.springframework.ai.chat.messages.Message;
import org.springframework.http.MediaType;
import org.springframework.http.codec.ServerSentEvent;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import reactor.core.publisher.Flux;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * 四个接口对照学习：
 *
 * 1) /ai/chat        —— 一次性返回（call），要等模型全部写完才给你，慢但简单
 * 2) /ai/chat/stream —— 流式返回（stream），模型吐一个字就转发一个字，就是 ChatGPT 的打字机效果
 * 3) 本类的 stream 还额外发「状态事件」，这就是商业产品里「AI 正在思考…」的来源
 * 4) 多轮记忆        —— 靠 MessageChatMemoryAdvisor，模型能记住上一句聊了什么
 *
 * 关键点一：SSE 不只是能发文本，它支持**命名事件**（event: 字段）。
 * 关键点二：记忆不写在你的业务代码里，而是挂在 Advisor 上，请求前拼历史、请求后存历史。
 */
@RestController
@RequestMapping("/ai")
public class ChatController {

    private final ChatClient chatClient;

    /**
     * 会话记忆（内存版）。
     *
     * 为什么用 MessageWindowChatMemory？
     *   「窗口」= 只保留最近 N 条消息。上下文窗口有限、按 token 计费，
     *   不能把几百轮对话全塞回去，否则迟早爆掉，还会变慢变贵。
     *   maxMessages=20 → 大约记住最近 10 轮问答。
     *
     * ⚠️ 默认用 InMemoryChatMemoryRepository，存在 JVM 内存里：
     *   重启后端 = 记忆全丢；多实例部署也无法共享。
     *   生产环境换成 JDBC / Redis 实现即可，**业务代码一行都不用改**。
     */
    private final ChatMemory chatMemory = MessageWindowChatMemory.builder()
            .maxMessages(20)
            .build();

    public ChatController(ChatClient.Builder builder) {
        // defaultAdvisors：给这个 ChatClient 挂一个「记忆管家」。
        // 它在请求前把历史消息拼进 prompt，请求后把这一轮问答存起来 —— 业务代码不用管。
        this.chatClient = builder
                .defaultAdvisors(MessageChatMemoryAdvisor.builder(chatMemory).build())
                .build();
    }

    /** 老接口：等全部生成完，一次性返回 */
    @GetMapping("/chat")
    public String chat(@RequestParam(defaultValue = "你好，用一句话介绍你自己") String q,
                       @RequestParam(defaultValue = "default") String conversationId) {
        return chatClient.prompt()
                .user(q)
                .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, conversationId))
                .call()
                .content();
    }

    /**
     * 流式接口（带阶段事件 + 多轮记忆）。
     *
     * 返回 Flux<ServerSentEvent<String>> 而不是 Flux<String>，
     * 因为每一段数据现在都要带一个「事件名」：
     *
     *   event:status  data:connected   ← 已连上模型，但还没吐字（前端显示"正在思考"）
     *   （无事件名）   data:你好        ← 正文（前端开始打字机）
     *   event:done    data:end         ← 正常结束（前端据此区分"正常结束"和"网络断了"）
     */
    @GetMapping(value = "/chat/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
    public Flux<ServerSentEvent<String>> chatStream(
            @RequestParam(defaultValue = "你好，用一句话介绍你自己") String q,
            @RequestParam(defaultValue = "default") String conversationId) {

        Flux<ServerSentEvent<String>> status = Flux.just(
                ServerSentEvent.builder("connected").event("status").build()
        );

        Flux<ServerSentEvent<String>> content = chatClient.prompt()
                .user(q)
                // 关键：告诉记忆管家"这属于哪个会话"。
                // 同一个 conversationId 的对话互相记得；不同 id 完全隔离。
                .advisors(a -> a.param(ChatMemory.CONVERSATION_ID, conversationId))
                .stream()
                .content()
                .map(chunk -> ServerSentEvent.builder(chunk).build());

        Flux<ServerSentEvent<String>> done = Flux.just(
                ServerSentEvent.builder("end").event("done").build()
        );

        return Flux.concat(status, content, done);
    }

    /**
     * 查看某个会话当前的记忆内容 —— 给学习用的"透视窗口"。
     * 浏览器直接访问 /ai/chat/memory?conversationId=xxx 就能看见模型到底记住了什么。
     */
    @GetMapping("/chat/memory")
    public List<Map<String, String>> memory(@RequestParam(defaultValue = "default") String conversationId) {
        List<Map<String, String>> out = new ArrayList<>();
        for (Message m : chatMemory.get(conversationId)) {
            out.add(Map.of("role", String.valueOf(m.getMessageType()), "text", String.valueOf(m.getText())));
        }
        return out;
    }

    /**
     * 清空某个会话的记忆 = 前端点「新对话」时调这个。
     * 不清理会怎样？内存只增不减，跑一天下来就是内存泄漏 —— 真实项目必须考虑这点。
     */
    @PostMapping("/chat/reset")
    public Map<String, Object> reset(@RequestParam(defaultValue = "default") String conversationId) {
        chatMemory.clear(conversationId);
        return Map.of("conversationId", conversationId, "remaining", chatMemory.get(conversationId).size());
    }
}
