#!/usr/bin/env swift
// Parakeet TDT 0.6B v3 - Minimal Standalone CoreML Transcriber
// Compile: swiftc -O -o transcriber ParakeetTranscriberV3.swift -framework CoreML -framework Accelerate
// Run: ./transcriber /path/to/audio.wav /path/to/models/

import Foundation
import CoreML
import Accelerate

// MARK: - ANE Memory Alignment
enum ANEUtils {
    static let alignment = 64
    
    static func alignedArray(shape: [NSNumber], dataType: MLMultiArrayDataType) throws -> MLMultiArray {
        let elementSize = dataType == .float32 ? 4 : 2
        let totalElements = shape.map { $0.intValue }.reduce(1, *)
        let bytesNeeded = totalElements * elementSize
        let alignedBytes = max(alignment, ((bytesNeeded + alignment - 1) / alignment) * alignment)
        
        var ptr: UnsafeMutableRawPointer?
        guard posix_memalign(&ptr, alignment, alignedBytes) == 0, let pointer = ptr else {
            throw NSError(domain: "ANE", code: -1, userInfo: nil)
        }
        
        return try MLMultiArray(
            dataPointer: pointer,
            shape: shape,
            dataType: dataType,
            strides: calculateStrides(shape),
            deallocator: { _ in free(pointer) }
        )
    }
    
    private static func calculateStrides(_ shape: [NSNumber]) -> [NSNumber] {
        var strides: [Int] = []
        var stride = 1
        for dim in shape.reversed() {
            strides.insert(stride, at: 0)
            stride *= dim.intValue
        }
        return strides.map { NSNumber(value: $0) }
    }
}

// MARK: - Reusable Feature Provider
private final class ReusableJointInput: NSObject, MLFeatureProvider {
    let encoderStep: MLMultiArray
    let decoderStep: MLMultiArray
    
    init(encoder: MLMultiArray, decoder: MLMultiArray) {
        self.encoderStep = encoder
        self.decoderStep = decoder
        super.init()
    }
    
    var featureNames: Set<String> { ["encoder_step", "decoder_step"] }
    
    func featureValue(for name: String) -> MLFeatureValue? {
        switch name {
        case "encoder_step": return MLFeatureValue(multiArray: encoderStep)
        case "decoder_step": return MLFeatureValue(multiArray: decoderStep)
        default: return nil
        }
    }
}

// MARK: - Decoder State
struct DecoderState {
    let hidden: MLMultiArray  // [2, 1, 640]
    let cell: MLMultiArray    // [2, 1, 640]
    var predictorOutput: MLMultiArray?
    var lastToken: Int?
    
    static func make() throws -> DecoderState {
        try DecoderState(
            hidden: ANEUtils.alignedArray(shape: [2, 1, 640], dataType: .float32),
            cell: ANEUtils.alignedArray(shape: [2, 1, 640], dataType: .float32),
            predictorOutput: nil,
            lastToken: nil
        )
    }
    
    mutating func update(from output: MLFeatureProvider) throws {
        if let h = output.featureValue(for: "h_out")?.multiArrayValue {
            try copyArray(from: h, to: hidden)
        }
        if let c = output.featureValue(for: "c_out")?.multiArrayValue {
            try copyArray(from: c, to: cell)
        }
    }
    
    private func copyArray(from source: MLMultiArray, to dest: MLMultiArray) throws {
        let count = source.count
        let src = source.dataPointer.bindMemory(to: Float.self, capacity: count)
        let dst = dest.dataPointer.bindMemory(to: Float.self, capacity: count)
        dst.update(from: src, count: count)
    }
}

// MARK: - Transcriber
class ParakeetTranscriber {
    private let preprocessor: MLModel
    private let encoder: MLModel
    private let decoder: MLModel
    private let joint: MLModel
    private let vocab: [Int: String]
    
    // Reusable buffers
    private let targetArray: MLMultiArray
    private let targetLength: MLMultiArray
    private let encoderStep: MLMultiArray
    private let decoderStep: MLMultiArray
    private let jointInput: ReusableJointInput
    private let tokenIdBacking: MLMultiArray
    private let tokenProbBacking: MLMultiArray
    private let durationBacking: MLMultiArray
    
    // Config
    private let blankId = 8192
    private let maxSymbolsPerStep = 5
    private let durationBins = [0, 1, 2, 3, 4]
    
    init(modelDir: URL) throws {
        // Preprocessor uses CPU-only, others use ANE
        let cpuConfig = MLModelConfiguration()
        cpuConfig.computeUnits = .cpuOnly
        let aneConfig = MLModelConfiguration()
        aneConfig.computeUnits = .cpuAndNeuralEngine
        
        preprocessor = try MLModel(contentsOf: modelDir.appendingPathComponent("Preprocessor.mlmodelc"), configuration: cpuConfig)
        encoder = try MLModel(contentsOf: modelDir.appendingPathComponent("Encoder.mlmodelc"), configuration: aneConfig)
        decoder = try MLModel(contentsOf: modelDir.appendingPathComponent("Decoder.mlmodelc"), configuration: aneConfig)
        joint = try MLModel(contentsOf: modelDir.appendingPathComponent("JointDecision.mlmodelc"), configuration: aneConfig)
        
        // Load vocabulary
        let vocabURL = modelDir.appendingPathComponent("parakeet_vocab.json")
        let vocabData = try Data(contentsOf: vocabURL)
        let vocabRaw = try JSONDecoder().decode([String: String].self, from: vocabData)
        vocab = vocabRaw.reduce(into: [:]) { $0[Int($1.key)!] = $1.value }
        
        // Pre-allocate reusable buffers
        targetArray = try ANEUtils.alignedArray(shape: [1, 1], dataType: .int32)
        targetLength = try ANEUtils.alignedArray(shape: [1], dataType: .int32)
        targetLength[0] = 1
        
        encoderStep = try ANEUtils.alignedArray(shape: [1, 1024, 1], dataType: .float32)
        decoderStep = try ANEUtils.alignedArray(shape: [1, 640, 1], dataType: .float32)
        jointInput = ReusableJointInput(encoder: encoderStep, decoder: decoderStep)
        
        tokenIdBacking = try ANEUtils.alignedArray(shape: [1, 1, 1], dataType: .int32)
        tokenProbBacking = try ANEUtils.alignedArray(shape: [1, 1, 1], dataType: .float32)
        durationBacking = try ANEUtils.alignedArray(shape: [1, 1, 1], dataType: .int32)
    }
    
    func transcribe(audio: [Float]) throws -> String {
        let (mel, melLen) = try runPreprocessor(audio: audio)
        let (encOut, encLen) = try runEncoder(mel: mel, length: melLen)
        let tokens = try runTransducer(encoder: encOut, encoderLength: encLen)
        return tokensToText(tokens)
    }
    
    private func runPreprocessor(audio: [Float]) throws -> (mel: MLMultiArray, length: Int) {
        let audioArray = try MLMultiArray(shape: [1, audio.count] as [NSNumber], dataType: .float32)
        let ptr = audioArray.dataPointer.bindMemory(to: Float.self, capacity: audio.count)
        ptr.update(from: audio, count: audio.count)
        
        let lenArray = try MLMultiArray(shape: [1] as [NSNumber], dataType: .int32)
        lenArray[0] = NSNumber(value: audio.count)
        
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "audio_signal": MLFeatureValue(multiArray: audioArray),
            "audio_length": MLFeatureValue(multiArray: lenArray)
        ])
        
        let output = try preprocessor.prediction(from: input)
        let mel = output.featureValue(for: "mel")!.multiArrayValue!
        let melLen = output.featureValue(for: "mel_length")!.multiArrayValue![0].intValue
        return (mel, melLen)
    }
    
    private func runEncoder(mel: MLMultiArray, length: Int) throws -> (encoder: MLMultiArray, length: Int) {
        let lenArray = try MLMultiArray(shape: [1] as [NSNumber], dataType: .int32)
        lenArray[0] = NSNumber(value: length)
        
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "mel": MLFeatureValue(multiArray: mel),
            "mel_length": MLFeatureValue(multiArray: lenArray)
        ])
        
        let output = try encoder.prediction(from: input)
        let encoder = output.featureValue(for: "encoder")!.multiArrayValue!
        let encLen = output.featureValue(for: "encoder_length")!.multiArrayValue![0].intValue
        return (encoder, encLen)
    }
    
    private func runTransducer(encoder: MLMultiArray, encoderLength: Int) throws -> [Int] {
        var tokens: [Int] = []
        var state = try DecoderState.make()
        
        // Prime decoder with blank
        let decOut = try runDecoder(token: blankId, state: &state)
        state.predictorOutput = decOut.featureValue(for: "decoder")?.multiArrayValue
        
        var t = 0
        print("Encoding length: \(encoderLength)")
        
        while t < encoderLength {
            try copyEncoderFrame(encoder, frame: t, into: encoderStep)
            
            // Inner loop: emit tokens until blank
            var emit = true
            var emissionsAtFrame = 0
            
            while emit && t < encoderLength {
                try copyDecoderProjection(state.predictorOutput!, into: decoderStep)
                let (token, prob, durationBin) = try runJoint()
                let duration = durationBins[max(0, min(durationBin, durationBins.count - 1))]
                
                if t < 3 && emissionsAtFrame < 2 {
                    print("Frame \(t).\(emissionsAtFrame): token=\(token), prob=\(prob)")
                }
                
                if token == blankId {
                    // Blank: advance by duration, exit inner loop
                    t += max(1, duration)
                    emit = false
                } else {
                    // Non-blank: emit token, update decoder, stay at same frame
                    tokens.append(token)
                    state.lastToken = token
                    let newDecOut = try runDecoder(token: token, state: &state)
                    state.predictorOutput = newDecOut.featureValue(for: "decoder")?.multiArrayValue
                    
                    emissionsAtFrame += 1
                    if emissionsAtFrame >= maxSymbolsPerStep {
                        t += max(1, duration)
                        emit = false
                    }
                }
            }
        }
        
        print("Total tokens: \(tokens.count)")
        
        return tokens
    }
    
    private func runDecoder(token: Int, state: inout DecoderState) throws -> MLFeatureProvider {
        targetArray[0] = NSNumber(value: token)
        
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "targets": MLFeatureValue(multiArray: targetArray),
            "target_length": MLFeatureValue(multiArray: targetLength),
            "h_in": MLFeatureValue(multiArray: state.hidden),
            "c_in": MLFeatureValue(multiArray: state.cell)
        ])
        
        let options = MLPredictionOptions()
        options.outputBackings = ["h_out": state.hidden, "c_out": state.cell]
        
        let output = try decoder.prediction(from: input, options: options)
        try state.update(from: output)
        return output
    }
    
    private func runJoint() throws -> (token: Int, prob: Float, duration: Int) {
        let options = MLPredictionOptions()
        options.outputBackings = [
            "token_id": tokenIdBacking,
            "token_prob": tokenProbBacking,
            "duration": durationBacking
        ]
        
        _ = try joint.prediction(from: jointInput, options: options)
        
        let token = tokenIdBacking.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0]
        let prob = tokenProbBacking.dataPointer.bindMemory(to: Float.self, capacity: 1)[0]
        let duration = durationBacking.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0]
        
        return (Int(token), prob, Int(duration))
    }
    
    private func copyEncoderFrame(_ encoder: MLMultiArray, frame: Int, into dest: MLMultiArray) throws {
        // encoder: [1, 1024, T], dest: [1, 1024, 1]
        let hiddenSize = 1024
        let shape = encoder.shape.map { $0.intValue }
        let timeDim = shape[2]
        let srcPtr = encoder.dataPointer.bindMemory(to: Float.self, capacity: encoder.count)
        let dstPtr = dest.dataPointer.bindMemory(to: Float.self, capacity: hiddenSize)
        
        for h in 0..<hiddenSize {
            dstPtr[h] = srcPtr[h * timeDim + frame]
        }
    }
    
    private func copyDecoderProjection(_ projection: MLMultiArray, into dest: MLMultiArray) throws {
        let count = 640
        let srcPtr = projection.dataPointer.bindMemory(to: Float.self, capacity: count)
        let dstPtr = dest.dataPointer.bindMemory(to: Float.self, capacity: count)
        dstPtr.update(from: srcPtr, count: count)
    }
    
    private func tokensToText(_ tokens: [Int]) -> String {
        var text = ""
        for id in tokens {
            guard let piece = vocab[id] else { continue }
            if piece.hasPrefix("▁") {
                text += " " + piece.dropFirst()
            } else {
                text += piece
            }
        }
        return text.trimmingCharacters(in: .whitespaces)
    }
}

// MARK: - Audio Loading (Raw float32)
func loadAudio(path: String) throws -> [Float] {
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    var samples = data.withUnsafeBytes { ptr in
        Array(UnsafeBufferPointer(start: ptr.bindMemory(to: Float.self).baseAddress!, 
                                  count: data.count / 4))
    }
    
    // Pad or truncate to exactly 15 seconds (240000 samples at 16kHz)
    let targetSamples = 240000
    if samples.count < targetSamples {
        samples.append(contentsOf: Array(repeating: 0.0, count: targetSamples - samples.count))
    } else if samples.count > targetSamples {
        samples = Array(samples.prefix(targetSamples))
    }
    return samples
}

// MARK: - Main
if CommandLine.arguments.count < 3 {
    print("Usage: transcriber <audio.raw> <model_dir>")
    exit(1)
}

let audioPath = CommandLine.arguments[1]
let modelDir = URL(fileURLWithPath: CommandLine.arguments[2])

print("Loading models from: \(modelDir.path)")
let transcriber = try ParakeetTranscriber(modelDir: modelDir)
print("Loading audio: \(audioPath)")
let audio = try loadAudio(path: audioPath)
print("Audio samples: \(audio.count)")
guard audio.count == 240000 else {
    print("Error: Audio must be exactly 240000 samples (15 seconds at 16kHz), got \(audio.count)")
    exit(1)
}
print("Transcribing...")
let text = try transcriber.transcribe(audio: audio)
print("Result: \(text)")
