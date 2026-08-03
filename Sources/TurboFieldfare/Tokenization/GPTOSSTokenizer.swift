import Darwin
import Foundation

public enum GPTOSSTokenizerError: Error {
    case openFailed(Int32)
    case readFailed(Int32)
    case invalidArtifact
    case regex(String)
    case unencodable(String)
    case invalidToken(Int)
}

/// o200k tokenizer loaded directly from the official Metal artifact prefix.
public struct GPTOSSTokenizer: Sendable {
    public static let endOfTextID = 199_999
    public static let returnID = 200_002
    public static let constrainID = 200_003
    public static let channelID = 200_005
    public static let startID = 200_006
    public static let endID = 200_007
    public static let messageID = 200_008
    public static let callID = 200_012
    public static let refusalID = 200_013

    private let expression: NSRegularExpression
    private let tokenBytes: [Data]
    private let ranks: [Data: Int]

    public init(modelPath: String) throws {
        let descriptor = open(modelPath, O_RDONLY)
        guard descriptor >= 0 else { throw GPTOSSTokenizerError.openFailed(errno) }
        defer { close(descriptor) }
        var prefix = Data(count: GPTOSS120BLayout.metalTokenizerEndOffset)
        let count = prefix.count
        let readCount = prefix.withUnsafeMutableBytes {
            pread(descriptor, $0.baseAddress!, count, 0)
        }
        guard readCount == count else { throw GPTOSSTokenizerError.readFailed(errno) }

        let regexRange = Range(uncheckedBounds: (
            GPTOSS120BLayout.metalTokenizerRegexOffset,
            GPTOSS120BLayout.metalTokenizerTokensOffset - 1
        ))
        guard let pattern = String(data: prefix[regexRange], encoding: .ascii) else {
            throw GPTOSSTokenizerError.invalidArtifact
        }
        do {
            expression = try NSRegularExpression(pattern: pattern)
        } catch {
            throw GPTOSSTokenizerError.regex(error.localizedDescription)
        }

        var tokens: [Data] = []
        tokens.reserveCapacity(GPTOSS120BLayout.metalVocabularySize - 16)
        var offset = GPTOSS120BLayout.metalTokenizerTokensOffset
        while tokens.count < GPTOSS120BLayout.metalVocabularySize - 16 {
            guard offset + 2 <= prefix.count else {
                throw GPTOSSTokenizerError.invalidArtifact
            }
            let length = Int(prefix[offset]) | Int(prefix[offset + 1]) << 8
            offset += 2
            guard length > 0, offset + length <= prefix.count else {
                throw GPTOSSTokenizerError.invalidArtifact
            }
            tokens.append(Data(prefix[offset..<offset + length]))
            offset += length
        }
        guard offset == GPTOSS120BLayout.metalTokenizerEndOffset else {
            throw GPTOSSTokenizerError.invalidArtifact
        }
        tokenBytes = tokens
        ranks = Dictionary(uniqueKeysWithValues: tokens.enumerated().map { ($1, $0) })
    }

    public func encode(_ text: String) throws -> [Int] {
        let fullRange = NSRange(text.startIndex..<text.endIndex, in: text)
        let matches = expression.matches(in: text, range: fullRange)
        var tokens: [Int] = []
        var covered = 0
        for match in matches {
            guard match.range.location == covered,
                  let range = Range(match.range, in: text) else {
                throw GPTOSSTokenizerError.unencodable(text)
            }
            tokens.append(contentsOf: try encodePiece(Data(text[range].utf8)))
            covered = NSMaxRange(match.range)
        }
        guard covered == fullRange.length else {
            throw GPTOSSTokenizerError.unencodable(text)
        }
        return tokens
    }

    public func decodeBytes(_ tokens: [Int], includeSpecialTokens: Bool = false) throws -> Data {
        var output = Data()
        for token in tokens {
            if token < tokenBytes.count {
                guard token >= 0 else { throw GPTOSSTokenizerError.invalidToken(token) }
                output.append(tokenBytes[token])
            } else if includeSpecialTokens, let marker = Self.specialTokens[token] {
                output.append(contentsOf: marker.utf8)
            } else if token >= GPTOSS120BLayout.metalVocabularySize {
                throw GPTOSSTokenizerError.invalidToken(token)
            }
        }
        return output
    }

    public func decode(_ tokens: [Int], includeSpecialTokens: Bool = false) throws -> String {
        String(decoding: try decodeBytes(tokens, includeSpecialTokens: includeSpecialTokens), as: UTF8.self)
    }

    public func harmonyPrompt(system: String, user: String) throws -> [Int] {
        try harmonyPrompt(system: system, userTokens: encode(user))
    }

    public func harmonyPrompt(system: String, userTokens: [Int]) throws -> [Int] {
        [Self.startID] + (try encode("system")) + [Self.messageID]
            + (try encode(system)) + [Self.endID, Self.startID]
            + (try encode("user")) + [Self.messageID]
            + userTokens + [Self.endID, Self.startID]
            + (try encode("assistant")) + [Self.channelID]
    }

    private func encodePiece(_ bytes: Data) throws -> [Int] {
        if let token = ranks[bytes] { return [token] }
        var parts = bytes.indices.map { $0..<$0 + 1 }
        while parts.count > 1 {
            var best: (index: Int, rank: Int)?
            for index in 0..<parts.count - 1 {
                let joined = parts[index].lowerBound..<parts[index + 1].upperBound
                guard let rank = ranks[Data(bytes[joined])] else { continue }
                if best == nil || rank < best!.rank {
                    best = (index, rank)
                }
            }
            guard let best else { break }
            parts[best.index] = Range(
                uncheckedBounds: (
                    parts[best.index].lowerBound,
                    parts[best.index + 1].upperBound
                )
            )
            parts.remove(at: best.index + 1)
        }
        return try parts.map {
            guard let token = ranks[Data(bytes[$0])] else {
                throw GPTOSSTokenizerError.unencodable(String(decoding: bytes, as: UTF8.self))
            }
            return token
        }
    }

    private static let specialTokens = [
        endOfTextID: "<|endoftext|>",
        returnID: "<|return|>",
        constrainID: "<|constrain|>",
        channelID: "<|channel|>",
        startID: "<|start|>",
        endID: "<|end|>",
        messageID: "<|message|>",
        callID: "<|call|>",
        refusalID: "<|refusal|>",
    ]
}
