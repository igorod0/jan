import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

/// Manages loading and running inference with MLX models
actor ModelRunner {
    private var model: ModelContext?
    /// True when the loaded model's chat template injects `<think>` into the
    /// assistant turn opening (Qwen3-family, etc.). In that case the streamed
    /// output begins inside the reasoning block — only `</think>` is emitted —
    /// and the streaming splitter must start in reasoning mode.
    private(set) var injectsThinkingOpener: Bool = false

    /// Copies of already-read prompts, so a follow-up only reads what is new.
    private let checkpoints = PromptCheckpointStore(
        budgetBytes: PromptCheckpointStore.defaultBudgetBytes())
    /// Where the instructions end, per distinct set of instructions and tools.
    private var instructionLengths: [String: Int] = [:]

    func currentInjectsThinkingOpener() -> Bool { injectsThinkingOpener }

    /// Load a model from the given path
    /// Supports both local directories and HuggingFace model IDs
    func load(modelPath: String) async throws {
        log("[mlx] Loading model from: \(modelPath)")

        let modelURL = URL(fileURLWithPath: modelPath)
        let fileManager = FileManager.default

        var isDirectory: ObjCBool = false
        let pathExists = fileManager.fileExists(atPath: modelPath, isDirectory: &isDirectory)

        var modelDir: URL?

        if pathExists && isDirectory.boolValue {
            let configURL = modelURL.appendingPathComponent("config.json")
            if fileManager.fileExists(atPath: configURL.path) {
                modelDir = modelURL
                log("[mlx] Using local model directory: \(modelURL.path)")
            } else {
                // Try parent directory
                let parentDir = modelURL.deletingLastPathComponent()
                let parentConfigURL = parentDir.appendingPathComponent("config.json")
                if fileManager.fileExists(atPath: parentConfigURL.path) {
                    modelDir = parentDir
                    log("[mlx] Using parent directory: \(parentDir.path)")
                }
            }
        } else if pathExists {
            // Single file - use parent directory
            modelDir = modelURL.deletingLastPathComponent()
            log("[mlx] Using parent directory: \(modelDir!.path)")
        }

        if let dir = modelDir {
            self.checkpoints.removeAll()
            self.instructionLengths = [:]
            self.model = try await loadModel(
                from: dir,
                using: SwiftTransformersTokenizerLoader()
            )
            self.injectsThinkingOpener = Self.detectInjectsThinkingOpener(in: dir)
            log("[mlx] injectsThinkingOpener=\(injectsThinkingOpener)")
        }
    }

    /// Inspect the model folder to see if the chat template injects a `<think>`
    /// opener into the assistant turn. Heuristic — looks for the literal
    /// `<think>` substring across the conventional template locations:
    ///   - `chat_template.jinja` (newer split-file convention, Qwen3-VL etc.)
    ///   - `chat_template.json`  ({ "chat_template": ... } wrapper)
    ///   - `tokenizer_config.json` → `chat_template` (older inline convention)
    private nonisolated static func detectInjectsThinkingOpener(in modelDir: URL) -> Bool {
        // 1. Standalone Jinja file.
        let jinjaURL = modelDir.appendingPathComponent("chat_template.jinja")
        if let body = try? String(contentsOf: jinjaURL, encoding: .utf8),
           body.contains("<think>") {
            return true
        }

        // 2. JSON-wrapped template file.
        let jsonURL = modelDir.appendingPathComponent("chat_template.json")
        if let data = try? Data(contentsOf: jsonURL),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           templateValueContainsThink(json["chat_template"]) {
            return true
        }

        // 3. Inline in tokenizer_config.json.
        let configURL = modelDir.appendingPathComponent("tokenizer_config.json")
        if let data = try? Data(contentsOf: configURL),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           templateValueContainsThink(json["chat_template"]) {
            return true
        }

        return false
    }

    /// `chat_template` can be a string or an array of { name, template } entries.
    private nonisolated static func templateValueContainsThink(_ value: Any?) -> Bool {
        if let body = value as? String {
            return body.contains("<think>")
        }
        if let entries = value as? [[String: Any]] {
            for entry in entries {
                if let body = entry["template"] as? String, body.contains("<think>") {
                    return true
                }
            }
        }
        return false
    }

    /// Parse ChatMessages into system instructions, conversation history, and the current user message
    private func buildChat(from messages: [ChatMessage]) -> (instructions: String?, history: [Chat.Message], current: Chat.Message?) {
        let chatMessages = messages.map { toChatMessage($0) }
        let instructions = chatMessages.first(where: { $0.role == .system })?.content
        let nonSystem = chatMessages.filter { $0.role != .system }
        let history = nonSystem.dropLast()
        let current = nonSystem.last
        return (instructions, Array(history), current)
    }

    /// Convert a single ChatMessage to Chat.Message
    private func toChatMessage(_ message: ChatMessage) -> Chat.Message {
        let role: Chat.Message.Role =
        switch message.role {
        case "assistant":
                .assistant
        case "user":
                .user
        case "system":
                .system
        case "tool":
                .tool
        default:
                .user
        }

        // Get image URLs from both explicit images field and content array format
        var imageUrls = message.content.imageUrls
        if let legacyImages = message.images {
            imageUrls.append(contentsOf: legacyImages)
        }

        let images: [UserInput.Image] = imageUrls.compactMap { urlString in
            // Handle file:// URLs
            let cleanUrl = urlString.replacingOccurrences(of: "file://", with: "")
            guard let url = URL(string: urlString) ?? URL(string: cleanUrl) else {
                log("[mlx] Warning: Invalid image URL: \(urlString)")
                return nil
            }
            return .url(url)
        }

        let videos: [UserInput.Video] = (message.videos ?? []).compactMap { urlString in
            guard let url = URL(string: urlString) else {
                log("[mlx] Warning: Invalid video URL: \(urlString)")
                return nil
            }
            return .url(url)
        }

        if !images.isEmpty {
            log("[mlx] Message has \(images.count) image(s)")
        }
        if !videos.isEmpty {
            log("[mlx] Message has \(videos.count) video(s)")
        }

        return Chat.Message(
            role: role, content: message.content.textContent, images: images, videos: videos)
    }

    /// Build GenerateParameters from individual parameters
    private nonisolated func buildGenerateParameters(
        temperature: Float,
        topP: Float,
        maxTokens: Int? = nil,
        repetitionPenalty: Float
    ) -> GenerateParameters {
        GenerateParameters(
            maxTokens: maxTokens,
            temperature: temperature,
            topP: topP,
            repetitionPenalty: repetitionPenalty,
        )
    }

    /// Generate a chat completion (non-streaming)
    func generate(
        messages: [ChatMessage],
        temperature: Float = 0.7,
        topP: Float = 1.0,
        maxTokens: Int? = nil,
        repetitionPenalty: Float = 1.0,
        stop: [String] = [],
        tools: [AnyCodable]? = nil
    ) async throws -> (String, [ToolCallInfo], UsageInfo) {

        guard let model = self.model else {
            log("[mlx] Error: generate() called but no model is loaded")
            throw MLXServerError.modelNotLoaded
        }

        log("[mlx] Generate: \(messages.count) messages, temp=\(temperature), topP=\(topP), maxTokens=\(maxTokens ?? -1)")

        let (instructions, history, currentMessage) = buildChat(from: messages)

        let generateParameters = buildGenerateParameters(
            temperature: temperature, topP: topP,
            maxTokens: maxTokens, repetitionPenalty: repetitionPenalty
        )

        let toolSpecs = self.buildToolSpecs(from: tools)

        var output = ""
        var completionTokenCount = 0
        var collectedToolCalls: [ToolCallInfo] = []
        var completionInfo: GenerateCompletionInfo?

        do {
            let (events, _) = try await self.events(
                model: model, instructions: instructions, history: history,
                current: currentMessage, parameters: generateParameters, tools: toolSpecs)
            for try await item in events {
                try Task.checkCancellation()

                switch item {
                case .chunk(let chunk):
                    output += chunk
                    completionTokenCount += 1

                case .info(let info):
                    completionInfo = info
                    log("[mlx] Generation info: \(info.promptTokenCount) processed prompt tokens, \(info.generationTokenCount) generated tokens")
                    log("[mlx] Prompt: \(String(format: "%.1f", info.promptTokensPerSecond)) tokens/sec")
                    log("[mlx] Generation: \(String(format: "%.1f", info.tokensPerSecond)) tokens/sec")

                case .toolCall(let toolCall):
                    let argsData = try JSONSerialization.data(
                        withJSONObject: toolCall.function.arguments.mapValues { $0.anyValue },
                        options: [.sortedKeys]
                    )
                    let argsString = String(data: argsData, encoding: .utf8) ?? "{}"
                    let info = ToolCallInfo(
                        id: generateToolCallId(),
                        type: "function",
                        function: FunctionCall(
                            name: toolCall.function.name,
                            arguments: argsString
                        )
                    )
                    collectedToolCalls.append(info)
                    log("[mlx] Tool call: \(toolCall.function.name)(\(argsString))")
                }
            }
        } catch is CancellationError {
            log("[mlx] Generation cancelled by client")
            throw CancellationError()
        } catch {
            log("[mlx] Error during generation: \(error.localizedDescription)")
            throw error
        }

        let usage: UsageInfo
        if let info = completionInfo {
            usage = UsageInfo(
                prompt_tokens: info.promptTokenCount,
                completion_tokens: info.generationTokenCount,
                total_tokens: info.promptTokenCount + info.generationTokenCount
            )
        } else {
            usage = UsageInfo(
                prompt_tokens: completionTokenCount,
                completion_tokens: completionTokenCount,
                total_tokens: completionTokenCount + completionTokenCount
            )
        }

        log("[mlx] Generate complete: \(output.count) chars, \(collectedToolCalls.count) tool call(s)")
        return (output, collectedToolCalls, usage)
    }

    /// Generate a streaming chat completion
    func generateStream(
        messages: [ChatMessage],
        temperature: Float = 0.7,
        topP: Float = 1.0,
        maxTokens: Int? = nil,
        repetitionPenalty: Float = 1.0,
        stop: [String] = [], // Skipped for now, later should pass thru model load where container preparation - context.configuration.extraEOSTokens
        tools: [AnyCodable]? = nil
    ) -> AsyncThrowingStream<StreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                guard let model = model else {
                    log("[mlx] Error: generate() called but no model is loaded")
                    throw MLXServerError.modelNotLoaded
                }

                log("[mlx] Generate: \(messages.count) messages, temp=\(temperature), topP=\(topP), maxTokens=\(maxTokens ?? -1)")
                let (instructions, history, currentMessage) = buildChat(from: messages)

                let generateParameters = self.buildGenerateParameters(
                    temperature: temperature, topP: topP,
                    maxTokens: maxTokens, repetitionPenalty: repetitionPenalty
                )

                let toolSpecs = self.buildToolSpecs(from: tools)

                var completionTokenCount = 0
                var hasToolCalls = false
                do {
                    let (events, reused) = try await self.events(
                        model: model, instructions: instructions, history: history,
                        current: currentMessage, parameters: generateParameters, tools: toolSpecs)
                    for try await item in events {

                        if Task.isCancelled {
                            log("[mlx] Stream generation cancelled by client")
                            break
                        }

                        switch item {
                        case .chunk(let chunk):
                            completionTokenCount += 1

                            continuation.yield(.chunk(chunk))

                        case .info(let info):
                            log("[mlx] Stream generation info: \(info.promptTokenCount) processed prompt tokens, \(info.generationTokenCount) generated tokens")
                            // Speed of what was actually read, not of what was reused.
                            let readCount = info.promptTokenCount - reused
                            let readPerSecond = info.promptTime > 0 ? Double(readCount) / info.promptTime : 0
                            log("[mlx] Prompt: \(String(format: "%.1f", readPerSecond)) tokens/sec")
                            log("[mlx] Generation: \(String(format: "%.1f", info.tokensPerSecond)) tokens/sec")

                            let usage = UsageInfo(
                                prompt_tokens: info.promptTokenCount,
                                completion_tokens: info.generationTokenCount,
                                total_tokens: info.promptTokenCount + info.generationTokenCount
                            )
                            let timings = TimingsInfo(
                                prompt_n: readCount,
                                cache_n: reused,
                                predicted_n: info.generationTokenCount,
                                predicted_per_second: info.tokensPerSecond,
                                prompt_per_second: readPerSecond
                            )
                            continuation.yield(.done(usage: usage, timings: timings, hasToolCalls: hasToolCalls))

                        case .toolCall(let toolCall):
                            hasToolCalls = true
                            let argsData = try JSONSerialization.data(
                                withJSONObject: toolCall.function.arguments.mapValues { $0.anyValue },
                                options: [.sortedKeys]
                            )
                            let argsString = String(data: argsData, encoding: .utf8) ?? "{}"
                            let info = ToolCallInfo(
                                id: generateToolCallId(),
                                type: "function",
                                function: FunctionCall(
                                    name: toolCall.function.name,
                                    arguments: argsString
                                )
                            )
                            log("[mlx] Stream tool call: \(toolCall.function.name)(\(argsString))")
                            continuation.yield(.toolCall(info))
                        }
                    }
                    continuation.finish()
                } catch {
                    if Task.isCancelled {
                        log("[mlx] Stream generation cancelled by client")
                        continuation.finish()
                    } else {
                        log("[mlx] Error during stream generation: \(error.localizedDescription)")
                        continuation.finish(throwing: error)
                    }
                }
            }

            // Cancel the generation task when the stream consumer stops (client disconnect)
            continuation.onTermination = { @Sendable _ in
                task.cancel()
            }
        }
    }

    // MARK: - Prompt reuse

    /// Tokens read per step. Small steps keep memory flat (Qwen 3.5 otherwise
    /// predicts a word for every prompt position at once, gigabytes on a long
    /// chat) and let a cancelled request stop early.
    private static let readStep = 512
    /// Copies shorter than this are not worth keeping.
    private static let minCheckpointLength = 256
    private static let minCheckpointGap = 256

    /// Start generating, continuing from an earlier prompt where possible.
    /// Also returns how many prompt tokens were reused.
    private func events(
        model: ModelContext, instructions: String?, history: [Chat.Message],
        current: Chat.Message?, parameters: GenerateParameters, tools: [ToolSpec]?
    ) async throws -> (AsyncThrowingStream<Generation, Error>, reused: Int) {
        let turn = history + (current.map { [$0] } ?? [])

        // Images and videos are merged into the prompt as a whole, so those
        // chats keep the library's own path.
        let hasMedia = turn.contains { !$0.images.isEmpty || !$0.videos.isEmpty }
        if hasMedia || current == nil {
            let session = ChatSession(
                model, instructions: instructions, history: history,
                generateParameters: parameters, tools: tools)
            let events = session.streamDetails(
                to: current?.content ?? "", images: current?.images ?? [], videos: [])
            return (events, 0)
        }

        func render(_ messages: [Chat.Message]) async throws -> [Int] {
            let system = instructions.map { [Chat.Message.system($0)] } ?? []
            let input = try await model.processor.prepare(
                input: UserInput(
                    chat: system + messages,
                    processing: .init(resize: CGSize(width: 512, height: 512)),
                    tools: tools))
            return input.text.tokens.reshaped(-1).asArray(Int.self)
        }

        let planningStarted = Date.timeIntervalSinceReferenceDate
        // The newest message is always sent as the user's, as `ChatSession` does,
        // so the model sees the same prompt with and without reuse.
        let tokens = try await render(history + [.user(current?.content ?? "")])
        guard !tokens.isEmpty else { throw MLXServerError.invalidRequest("The prompt is empty") }

        let base = checkpoints.longestMatch(for: tokens)
        var position = base?.tokens.count ?? 0
        var state = base?.state
        let cache = base.map { $0.cache.map { $0.copy() } }
            ?? model.model.newCache(parameters: parameters)
        let reused = position

        var stops: [Int] = []
        var pinned: Int?
        if checkpoints.isEnabled, tokens.count >= Self.minCheckpointLength {
            pinned = await instructionLength(
                in: tokens, instructions: instructions, tools: tools, render: render)
            stops = PromptPlan.stops(
                candidates: await sharedLengths(of: tokens, turn: turn, render: render),
                pinned: pinned, start: position, count: tokens.count,
                minLength: Self.minCheckpointLength, minGap: Self.minCheckpointGap)
        }

        let started = Date.timeIntervalSinceReferenceDate
        func read(upTo end: Int) async throws {
            while position < end {
                try Task.checkCancellation()
                let next = min(position + Self.readStep, end)
                let chunk = MLXArray(Array(tokens[position ..< next])).expandedDimensions(axis: 0)
                state = model.model(LMInput.Text(tokens: chunk), cache: cache, state: state).state
                eval(cache)
                position = next
                // Let other requests reach the runner while a long prompt is read.
                await Task.yield()
            }
        }

        for stop in stops {
            try await read(upTo: stop)
            guard let copy = PromptCheckpointStore.snapshot(cache) else { break }
            checkpoints.store(
                PromptCheckpoint(
                    tokens: Array(tokens[..<stop]), cache: copy, state: state,
                    isPinned: stop == pinned, bytes: PromptCheckpointStore.byteCount(copy)))
        }
        // The last step predicts the first word; keep it short.
        if tokens.count - position > 32 { try await read(upTo: tokens.count - 1) }
        try Task.checkCancellation()
        let tail = MLXArray(Array(tokens[position...])).expandedDimensions(axis: 0)
        let lastOutput = model.model(LMInput.Text(tokens: tail), cache: cache, state: state)
        eval(lastOutput.logits)

        let iterator = ResumedTokenIterator(
            model: model.model, cache: cache, promptTokens: tokens, lastOutput: lastOutput,
            parameters: parameters,
            promptPrefillTime: Date.timeIntervalSinceReferenceDate - started)
        let planning = String(format: "%.2f", started - planningStarted)
        log("[mlx] Prompt reuse (planned in \(planning)s): \(reused) of \(tokens.count) tokens, \(checkpoints.entries.count) saved (\(checkpoints.totalBytes / (1024 * 1024))MB)")

        let (generated, task) = generateTask(
            promptTokenCount: tokens.count, modelConfiguration: model.configuration,
            tokenizer: model.tokenizer, iterator: iterator, tools: tools)
        let stream = AsyncThrowingStream<Generation, Error> { continuation in
            let forward = Task {
                for await item in generated { continuation.yield(item) }
                await task.value
                continuation.finish()
            }
            continuation.onTermination = { @Sendable reason in
                if case .cancelled = reason {
                    task.cancel()
                    forward.cancel()
                }
            }
        }
        return (stream, reused)
    }

    /// Where the instructions and tool descriptions end, found by rendering two
    /// throwaway chats that differ only in the first message.
    private func instructionLength(
        in tokens: [Int], instructions: String?, tools: [ToolSpec]?,
        render: ([Chat.Message]) async throws -> [Int]
    ) async -> Int? {
        guard instructions != nil || tools != nil else { return nil }
        var hasher = Hasher()
        hasher.combine(instructions)
        for tool in tools ?? [] {
            hasher.combine((try? JSONSerialization.data(withJSONObject: tool, options: [.sortedKeys])) ?? Data())
        }
        let key = String(hasher.finalize())

        if instructionLengths[key] == nil {
            guard let a = try? await render([.user("\u{a4}")]),
                let b = try? await render([.user("\u{a7}")])
            else { return nil }
            if instructionLengths.count > 32 { instructionLengths = [:] }
            instructionLengths[key] = min(
                PromptPlan.commonPrefix(a, b), PromptPlan.commonPrefix(a, tokens))
        }
        return instructionLengths[key]
    }

    /// Lengths of `tokens` that likely follow-up requests will share. Chat
    /// templates rewrite earlier turns (Qwen drops old thinking blocks), so ask
    /// the template itself by rendering what could come next.
    private func sharedLengths(
        of tokens: [Int], turn: [Chat.Message], render: ([Chat.Message]) async throws -> [Int]
    ) async -> [Int] {
        // The user sends another message.
        var variants = [turn + [.assistant("\u{a4}"), .user("\u{a4}")]]
        if turn.last?.role == .tool {
            // The model goes on after a tool result.
            variants.append(turn + [.assistant("\u{a4}")])
        }
        if let lastUser = turn.lastIndex(where: { $0.role == .user }), lastUser > 0 {
            // The last question is edited, or was sent with one-off context.
            variants.append(Array(turn[..<lastUser]) + [.user("\u{a4}")])
        }
        var lengths: [Int] = []
        for variant in variants {
            guard let other = try? await render(variant) else { continue }
            lengths.append(PromptPlan.commonPrefix(tokens, other))
        }
        return lengths
    }

    /// Convert AnyCodable tools array to ToolSpec format
    private func buildToolSpecs(from tools: [AnyCodable]?) -> [[String: any Sendable]]? {
        guard let tools = tools, !tools.isEmpty else { return nil }
        let specs = tools.map { tool in
            tool.toSendable() as! [String: any Sendable]
        }
        log("[mlx] Tools provided: \(specs.count)")
        return specs
    }
}
/// Events emitted during streaming generation
enum StreamEvent {
    /// A text chunk
    case chunk(String)
    /// A tool call from the model
    case toolCall(ToolCallInfo)
    /// Generation complete with usage and timing info
    case done(usage: UsageInfo, timings: TimingsInfo?, hasToolCalls: Bool)
}

enum MLXServerError: Error, LocalizedError {
    case modelNotLoaded
    case invalidRequest(String)

    var errorDescription: String? {
        switch self {
        case .modelNotLoaded:
            return "No model is currently loaded"
        case .invalidRequest(let msg):
            return "Invalid request: \(msg)"
        }
    }
}

