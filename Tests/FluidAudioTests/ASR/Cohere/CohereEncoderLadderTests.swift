import CoreML
import Foundation
import XCTest

@testable import FluidAudio

/// A window that runs a shorter `cohere_encoder_v3_ladder` function gets its
/// outputs zero-padded to the full encoder's shapes (`padRows`), and the word
/// timestamp heads get the window's mel zero-padded to 3,500 frames
/// (`melArray`), the same padding `padOrTruncate` gives the full encoder. A
/// window runs the shortest function that holds it (`ladderIndex`). The
/// ladder file's 35 s function is the encoder itself, so only the shorter
/// ones load as rungs (`shorterFunctionNames`), and on macOS 15 / iOS 18 or later
/// Nano downloads the ladder file instead of `cohere_encoder_v3`.
final class CohereEncoderLadderTests: XCTestCase {

    /// Exact in Float16 (integers in [-1024, 1023]).
    private func value(row r: Int, column c: Int) -> Float {
        Float((r * 31 + c * 7) % 2048) - 1024
    }

    /// `[1, rows, columns]` holding `value(row:column:)`, with `rowStride`
    /// elements per row; padding elements hold NaN.
    private func makeArray(
        rows: Int, columns: Int, rowStride: Int, dataType: MLMultiArrayDataType
    ) throws -> MLMultiArray {
        let storage = rows * rowStride
        let elementSize = dataType == .float16 ? MemoryLayout<UInt16>.size : MemoryLayout<Float>.size
        let raw = UnsafeMutableRawPointer.allocate(byteCount: storage * elementSize, alignment: 64)
        var plane = [Float](repeating: .nan, count: storage)
        for r in 0..<rows {
            for c in 0..<columns { plane[r * rowStride + c] = value(row: r, column: c) }
        }
        switch dataType {
        case .float16:
            let dst = raw.bindMemory(to: UInt16.self, capacity: storage)
            plane.withUnsafeBufferPointer {
                Float16Conversion.fromFloat32(src: $0.baseAddress!, dst: dst, count: storage)
            }
        default:
            raw.copyMemory(from: plane, byteCount: storage * elementSize)
        }
        return try MLMultiArray(
            dataPointer: raw,
            shape: [1, NSNumber(value: rows), NSNumber(value: columns)],
            dataType: dataType,
            strides: [NSNumber(value: storage), NSNumber(value: rowStride), 1],
            deallocator: { $0.deallocate() })
    }

    /// A packed array's elements as Float.
    private func values(_ array: MLMultiArray) -> [Float] {
        var out = [Float](repeating: 0, count: array.count)
        switch array.dataType {
        case .float16:
            let src = array.dataPointer.bindMemory(to: UInt16.self, capacity: array.count)
            out.withUnsafeMutableBufferPointer {
                Float16Conversion.toFloat32(src: src, dst: $0.baseAddress!, count: array.count)
            }
        default:
            let src = array.dataPointer.bindMemory(to: Float.self, capacity: array.count)
            for i in 0..<array.count { out[i] = src[i] }
        }
        return out
    }

    func testPadRowsCopiesRowsAndZeroesTheRest() throws {
        for dataType in [MLMultiArrayDataType.float16, .float32] {
            // 64 encoder frames (a 5.12 s function) padded to the full encoder's 438,
            // from an output whose rows are padded to 16 elements.
            let source = try makeArray(rows: 64, columns: 12, rowStride: 16, dataType: dataType)
            let padded = try CoherePipeline.padRows(source, to: 438)
            XCTAssertEqual(padded.shape, [1, 438, 12])
            XCTAssertEqual(padded.dataType, dataType)
            let out = values(padded)
            for r in 0..<438 {
                for c in 0..<12 {
                    XCTAssertEqual(out[r * 12 + c], r < 64 ? value(row: r, column: c) : 0, "row \(r) column \(c)")
                }
            }
        }
    }

    func testPadRowsLeavesFullLengthOutputsAlone() throws {
        let source = try makeArray(rows: 438, columns: 4, rowStride: 4, dataType: .float16)
        XCTAssertTrue(try CoherePipeline.padRows(source, to: 438) === source)
    }

    func testMelArrayZeroPadsLikePadOrTruncate() throws {
        let nMels = CohereAsrConfig.numMelBins
        let mel = (0..<nMels).map { m in (0..<300).map { Float(m * 1000 + $0) } }
        // The window's mel as a 512-frame function sees it, then as the heads see it.
        let (short, valid) = CohereMelSpectrogram.padOrTruncate(
            mel: mel, validFrames: 300, fixedFrames: 512)
        let (full, _) = CohereMelSpectrogram.padOrTruncate(
            mel: mel, validFrames: 300, fixedFrames: 3_500)
        XCTAssertEqual(valid, 300)
        XCTAssertEqual(values(try CoherePipeline.melArray(short, frames: 3_500)), full.flatMap { $0 })
        XCTAssertEqual(values(try CoherePipeline.melArray(short, frames: 512)), short.flatMap { $0 })
    }

    func testLadderIndexPicksTheShortestFunctionThatHoldsTheWindow() {
        let ladder = [512, 1_024, 2_048]
        XCTAssertEqual(CoherePipeline.ladderIndex(forFrames: 1, ladderFrames: ladder), 0)
        XCTAssertEqual(CoherePipeline.ladderIndex(forFrames: 512, ladderFrames: ladder), 0)
        XCTAssertEqual(CoherePipeline.ladderIndex(forFrames: 513, ladderFrames: ladder), 1)
        XCTAssertEqual(CoherePipeline.ladderIndex(forFrames: 2_048, ladderFrames: ladder), 2)
        XCTAssertNil(CoherePipeline.ladderIndex(forFrames: 2_049, ladderFrames: ladder))
        XCTAssertNil(CoherePipeline.ladderIndex(forFrames: 3_500, ladderFrames: ladder))
        XCTAssertNil(CoherePipeline.ladderIndex(forFrames: 1, ladderFrames: []))
    }

    func testOnlyFunctionsShorterThanTheEncoderLoadAsRungs() {
        let names = ["enc_35000ms", "enc_5120ms", "main", "enc_20480ms", "enc_10240ms", "enc_40000ms"]
        XCTAssertEqual(
            CoherePipeline.shorterFunctionNames(names, fullMelFrames: 3_500),
            ["enc_5120ms", "enc_20480ms", "enc_10240ms"])
        XCTAssertEqual(CoherePipeline.shorterFunctionNames(names, fullMelFrames: 1_024), ["enc_5120ms"])
        XCTAssertEqual(CoherePipeline.shorterFunctionNames(["enc_35000ms"], fullMelFrames: 3_500), [])
    }

    func testNanoDownloadsTheLadderInPlaceOfTheEncoderWhereItLoads() {
        let ladderSet = ModelNames.CohereTranscribe.requiredModelsNanoLadderWithWordTimestamps
        XCTAssertEqual(
            ladderSet,
            [
                "cohere_encoder_v3_ladder.mlmodelc", "cohere_decoder_cache_external_v5_int8.mlmodelc",
                "cohere_cross_kv.mlmodelc", "vocab.json", "cohere_alignment_head.mlmodelc", "alignment_tokenizer.json",
            ])
        let expected =
            ModelNames.CohereTranscribe.encoderLadderSupported
            ? ladderSet : ModelNames.CohereTranscribe.requiredModelsNanoWithWordTimestamps
        XCTAssertEqual(ModelNames.getRequiredModelNames(for: .cohereTranscribe2NanoCoreml, variant: nil), expected)
        // Cohere Transcribe 2.0 (not Nano) has no ladder file.
        XCTAssertFalse(
            ModelNames.getRequiredModelNames(for: .cohereTranscribe2Coreml, variant: nil)
                .contains("cohere_encoder_v3_ladder.mlmodelc"))
    }
}
