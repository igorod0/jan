import Foundation
import MLX
import MLXLMCommon

/// Reuses work between requests that start with the same text.
///
/// Chat requests resend the whole conversation every turn, so without this the
/// model re-reads everything it has already read. Simply rewinding the KV cache
/// to the shared part is not possible for many models: Qwen 3.5 mixes in
/// recurrent layers and Gemma 4 uses sliding windows, and neither can be
/// trimmed. So while a prompt is read, copies of the cache are kept at points
/// the next request is likely to share, and a later request continues from the
/// longest copy whose tokens match its own exactly.

// MARK: - Planning (no model needed)

enum PromptPlan {
    /// Number of leading tokens two prompts have in common.
    static func commonPrefix(_ a: [Int], _ b: [Int]) -> Int {
        let limit = min(a.count, b.count)
        var i = 0
        while i < limit, a[i] == b[i] { i += 1 }
        return i
    }

    /// Positions at which to keep a copy while reading `start ..< count`.
    ///
    /// The last candidate always wins, since it saves the most. Earlier ones
    /// are kept only when they are at least `minGap` tokens before the next
    /// kept one. `pinned` (the end of the instructions) is kept regardless,
    /// because it is what new chats share.
    static func stops(
        candidates: [Int], pinned: Int?, start: Int, count: Int, minLength: Int, minGap: Int
    ) -> [Int] {
        // At least one token must be left to read, to predict the first word. A
        // follow-up can share the whole prompt, so step back rather than drop it.
        let usable = Set(candidates.map { min($0, count - 1) })
            .filter { $0 > start && $0 >= minLength }
        var kept: [Int] = []
        for position in usable.sorted(by: >) {
            if let next = kept.last, next - position < minGap { continue }
            kept.append(position)
        }
        if let pinned, pinned > start, pinned < count, pinned >= minLength, !kept.contains(pinned) {
            kept.append(pinned)
        }
        return kept.sorted()
    }
}

// MARK: - Stored copies

struct PromptCheckpoint {
    let tokens: [Int]
    let cache: [KVCache]
    /// Position bookkeeping some models carry between steps (Qwen 3.5).
    let state: LMOutput.State?
    /// True for the end of the instructions, which every new chat shares.
    let isPinned: Bool
    let bytes: Int
    var lastUsed: UInt64 = 0
}

/// Holds the copies within a memory budget. Not thread-safe: owned by the
/// `ModelRunner` actor.
final class PromptCheckpointStore {
    private(set) var entries: [PromptCheckpoint] = []
    private var clock: UInt64 = 0
    let budgetBytes: Int

    /// Copies of one conversation worth keeping: the newest, and the one before
    /// it for when the last message is edited or regenerated.
    private let perConversation = 2

    init(budgetBytes: Int) {
        self.budgetBytes = budgetBytes
    }

    var isEnabled: Bool { budgetBytes > 0 }
    var totalBytes: Int { entries.reduce(0) { $0 + $1.bytes } }

    func removeAll() { entries = [] }

    /// The longest copy that is a strict prefix of `tokens`.
    func longestMatch(for tokens: [Int]) -> PromptCheckpoint? {
        var best: Int?
        var bestLength = 0
        for (i, entry) in entries.enumerated() {
            let length = entry.tokens.count
            guard length > bestLength, tokens.count > length,
                tokens.starts(with: entry.tokens)
            else { continue }
            best = i
            bestLength = length
        }
        guard let best else { return nil }
        clock += 1
        entries[best].lastUsed = clock
        return entries[best]
    }

    func store(_ checkpoint: PromptCheckpoint) {
        guard isEnabled, checkpoint.bytes <= budgetBytes else { return }
        entries.removeAll { $0.tokens == checkpoint.tokens }

        if !checkpoint.isPinned {
            // Older copies of the same conversation, longest first.
            let ancestors = entries.indices
                .filter {
                    !entries[$0].isPinned
                        && checkpoint.tokens.starts(with: entries[$0].tokens)
                }
                .sorted { entries[$0].tokens.count > entries[$1].tokens.count }
            for i in ancestors.dropFirst(perConversation - 1).sorted(by: >) {
                entries.remove(at: i)
            }
        }

        var added = checkpoint
        clock += 1
        added.lastUsed = clock
        entries.append(added)

        while totalBytes > budgetBytes, entries.count > 1 {
            // Oldest first; the copy just added goes last, instructions before it.
            let victim = entries.indices.dropLast().min {
                (entries[$0].isPinned ? 1 : 0, entries[$0].lastUsed)
                    < (entries[$1].isPinned ? 1 : 0, entries[$1].lastUsed)
            }
            guard let victim else { break }
            entries.remove(at: victim)
        }
    }

    /// An independent copy of `cache`, or nil when a layer's cache type is not
    /// known to support copying (the library traps on those).
    static func snapshot(_ cache: [KVCache]) -> [KVCache]? {
        for layer in cache {
            switch layer {
            case is KVCacheSimple, is RotatingKVCache, is ArraysCache: continue
            default: return nil
            }
        }
        let copy = cache.map { $0.copy() }
        eval(copy)
        return copy
    }

    static func byteCount(_ cache: [KVCache]) -> Int {
        cache.reduce(0) { total, layer in total + layer.state.reduce(0) { $0 + $1.nbytes } }
    }

    /// A sixteenth of physical RAM, at most 4 GB. `MLX_PROMPT_CACHE_MB`
    /// overrides it; 0 turns reuse off.
    static func defaultBudgetBytes() -> Int {
        if let mb = ProcessInfo.processInfo.environment["MLX_PROMPT_CACHE_MB"],
            let value = Int(mb), value >= 0
        {
            return value * 1024 * 1024
        }
        return min(Int(ProcessInfo.processInfo.physicalMemory) / 16, 4 * 1024 * 1024 * 1024)
    }
}

// MARK: - Generation from an already-read prompt

/// Same loop as the library's `TokenIterator`, starting from the logits of a
/// prompt that has already been read. `TokenIterator` cannot be used here: it
/// has no way to pass in the model state, and Qwen 3.5 restarts its positions
/// at zero without it.
struct ResumedTokenIterator: TokenIteratorProtocol {
    private let model: any LanguageModel
    private let cache: [KVCache]
    private var state: LMOutput.State?
    private var processor: LogitProcessor?
    private let sampler: LogitSampler
    private var y: MLXArray

    let maxTokens: Int?
    let promptPrefillTime: TimeInterval
    private(set) var tokenCount = 0

    init(
        model: any LanguageModel, cache: [KVCache], promptTokens: [Int], lastOutput: LMOutput,
        parameters: GenerateParameters, promptPrefillTime: TimeInterval
    ) {
        self.model = model
        self.cache = cache
        self.state = lastOutput.state
        self.processor = parameters.processor()
        self.sampler = parameters.sampler()
        self.maxTokens = parameters.maxTokens
        self.promptPrefillTime = promptPrefillTime
        self.y = MLXArray(0)

        processor?.prompt(MLXArray(promptTokens))
        self.y = sample(lastOutput.logits)
        asyncEval(y)
    }

    private mutating func sample(_ logits: MLXArray) -> MLXArray {
        var last = logits[0..., -1, 0...]
        last = processor?.process(logits: last) ?? last
        let token = sampler.sample(logits: last)
        processor?.didSample(token: token)
        return token
    }

    mutating func next() -> Int? {
        if let maxTokens, tokenCount >= maxTokens { return nil }

        let current = y
        let output = model(
            LMInput.Text(tokens: current)[text: .newAxis], cache: cache, state: state)
        state = output.state
        y = sample(output.logits)
        asyncEval(y)

        tokenCount += 1
        return current.item(Int.self)
    }
}
