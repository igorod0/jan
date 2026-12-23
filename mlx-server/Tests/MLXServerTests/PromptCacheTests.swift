import MLXLMCommon
import XCTest

@testable import MLXServer

final class PromptPlanTests: XCTestCase {
    private func stops(_ candidates: [Int], pinned: Int? = nil, start: Int = 0, count: Int = 5000) -> [Int] {
        PromptPlan.stops(
            candidates: candidates, pinned: pinned, start: start, count: count,
            minLength: 256, minGap: 256)
    }

    func testCommonPrefix() {
        XCTAssertEqual(PromptPlan.commonPrefix([1, 2, 3], [1, 2, 4, 5]), 2)
        XCTAssertEqual(PromptPlan.commonPrefix([1, 2], [1, 2, 3]), 2)
        XCTAssertEqual(PromptPlan.commonPrefix([], [1]), 0)
        XCTAssertEqual(PromptPlan.commonPrefix([9], [1]), 0)
    }

    func testLatestStopWinsWhenStopsAreClose() {
        XCTAssertEqual(stops([4900, 4800, 3000]), [3000, 4900])
    }

    func testEndOfInstructionsIsKeptEvenWhenClose() {
        XCTAssertEqual(stops([4100], pinned: 4000), [4000, 4100])
    }

    func testAWhollySharedPromptStillLeavesATokenToRead() {
        XCTAssertEqual(stops([5000]), [4999])
    }

    func testNothingIsSavedInsideTheReusedPartOrForShortPrompts() {
        XCTAssertEqual(stops([1000, 4000], pinned: 900, start: 4000), [])
        XCTAssertEqual(stops([100], pinned: 90, count: 120), [])
    }
}

final class PromptCheckpointStoreTests: XCTestCase {
    private func checkpoint(_ tokens: [Int], pinned: Bool = false, bytes: Int = 10) -> PromptCheckpoint {
        PromptCheckpoint(tokens: tokens, cache: [], state: nil, isPinned: pinned, bytes: bytes)
    }

    func testFindsTheLongestExactPrefixOnly() {
        let store = PromptCheckpointStore(budgetBytes: 1000)
        store.store(checkpoint([1, 2], pinned: true))
        store.store(checkpoint([1, 2, 3, 4]))
        store.store(checkpoint([1, 2, 9, 9, 9]))
        XCTAssertEqual(store.longestMatch(for: [1, 2, 3, 4, 5])?.tokens, [1, 2, 3, 4])
        XCTAssertEqual(store.longestMatch(for: [1, 2, 3, 7, 5])?.tokens, [1, 2])
        XCTAssertNil(store.longestMatch(for: [2, 2, 3]))
        // An identical prompt has nothing left to read, so it cannot be used.
        XCTAssertEqual(store.longestMatch(for: [1, 2, 3, 4])?.tokens, [1, 2])
    }

    func testKeepsTwoCopiesPerConversationPlusTheInstructions() {
        let store = PromptCheckpointStore(budgetBytes: 1000)
        store.store(checkpoint([1], pinned: true))
        for length in 2...6 { store.store(checkpoint(Array(1...length))) }
        XCTAssertEqual(store.entries.map(\.tokens.count).sorted(), [1, 5, 6])
    }

    func testStaysWithinBudgetAndDropsInstructionsLast() {
        let store = PromptCheckpointStore(budgetBytes: 30)
        store.store(checkpoint([1], pinned: true))
        for first in 10...14 { store.store(checkpoint([first, 1])) }
        XCTAssertLessThanOrEqual(store.totalBytes, 30)
        XCTAssertEqual(store.entries.map { $0.tokens[0] }.sorted(), [1, 13, 14])
        store.store(checkpoint([20, 1], bytes: 31))
        XCTAssertNil(store.longestMatch(for: [20, 1, 2]))
    }

    func testZeroBudgetTurnsReuseOff() {
        let store = PromptCheckpointStore(budgetBytes: 0)
        store.store(checkpoint([1, 2], bytes: 0))
        XCTAssertTrue(store.entries.isEmpty)
    }
}
