#!/usr/bin/env swift
// Parakeet TDT 0.6B v2 - Minimal Standalone CoreML Transcriber
// Compile: swiftc -O -o transcriber ParakeetTranscriber.swift -framework CoreML -framework Accelerate
// Run: ./transcriber /path/to/audio.wav /path/to/models/

import Foundation
import CoreML
import Accelerate

// MARK: - ANE Memory Alignment (64-byte for DMA)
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
        return try DecoderState(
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
    private let blankId = 1024  // Model keeps outputting this - treat as blank
    private let bosId = 1
    private let eosId = 2
    private let durationBins = [0, 1, 2, 3, 4]
    private let maxSymbolsPerStep = 5
    
    init(modelDir: URL) throws {
        // Load compiled models
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        
        preprocessor = try MLModel(contentsOf: modelDir.appendingPathComponent("Melspectrogram_v2.mlmodelc"), configuration: config)
        encoder = try MLModel(contentsOf: modelDir.appendingPathComponent("ParakeetEncoder_v2.mlmodelc"), configuration: config)
        decoder = try MLModel(contentsOf: modelDir.appendingPathComponent("Decoder.mlmodelc"), configuration: config)
        joint = try MLModel(contentsOf: modelDir.appendingPathComponent("JointDecision.mlmodelc"), configuration: config)
        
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
        // 1. Preprocess
        let (mel, melLen) = try runPreprocessor(audio: audio)
        
        // 2. Encode
        let (encOut, encLen) = try runEncoder(mel: mel, length: melLen)
        
        // 3. Transducer decode
        let tokens = try runTransducer(encoder: encOut, encoderLength: encLen)
        
        // 4. Decode to text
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
        let mel = output.featureValue(for: "melspectrogram")!.multiArrayValue!
        let melLen = output.featureValue(for: "melspectrogram_length")!.multiArrayValue![0].intValue
        print("Mel shape: \(mel.shape), length: \(melLen)")
        return (mel, melLen)
    }
    
    private func runEncoder(mel: MLMultiArray, length: Int) throws -> (encoder: MLMultiArray, length: Int) {
        let lenArray = try MLMultiArray(shape: [1] as [NSNumber], dataType: .int32)
        lenArray[0] = NSNumber(value: length)
        
        let input = try MLDictionaryFeatureProvider(dictionary: [
            "audio_signal": MLFeatureValue(multiArray: mel),
            "length": MLFeatureValue(multiArray: lenArray)
        ])
        
        let output = try encoder.prediction(from: input)
        let encoder = output.featureValue(for: "encoder_output")!.multiArrayValue!
        let encLen = output.featureValue(for: "encoder_output_length")!.multiArrayValue![0].intValue
        return (encoder, encLen)
    }
    
    private func runTransducer(encoder: MLMultiArray, encoderLength: Int) throws -> [Int] {
        var tokens: [Int] = []
        var state = try DecoderState.make()
        
        // Prime decoder with blank
        let decOut = try runDecoder(token: blankId, state: &state)
        state.predictorOutput = decOut.featureValue(for: "decoder")?.multiArrayValue
        
        for t in 0..<encoderLength {
            // Copy encoder frame
            try copyEncoderFrame(encoder, frame: t, into: encoderStep)
            try copyDecoderProjection(state.predictorOutput!, into: decoderStep)
            
            // Joint
            let (token, prob, durationBin) = try runJoint()
            
            // Debug: print("Frame \(t): token=\(token)")
            
            if token != blankId {
                tokens.append(token)
                state.lastToken = token
                // Update decoder with new token
                let newDecOut = try runDecoder(token: token, state: &state)
                state.predictorOutput = newDecOut.featureValue(for: "decoder")?.multiArrayValue
            }
        }
        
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
        
        // Reuse state buffers for output (key optimization!)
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
        
        let output = try joint.prediction(from: jointInput, options: options)
        
        let token = tokenIdBacking.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0]
        let prob = tokenProbBacking.dataPointer.bindMemory(to: Float.self, capacity: 1)[0]
        let duration = durationBacking.dataPointer.bindMemory(to: Int32.self, capacity: 1)[0]
        
        return (Int(token), prob, Int(duration))
    }
    
    private func copyEncoderFrame(_ encoder: MLMultiArray, frame: Int, into dest: MLMultiArray) throws {
        // encoder shape: [1, 126, T], dest: [1, 1024, 1]
        // Actually encoder is [1, time, 1024], we need to extract [1, 1024, 1]
        let hiddenSize = 1024
        let shape = encoder.shape.map { $0.intValue }
        let timeDim = shape[1]  // 126
        let srcPtr = encoder.dataPointer.bindMemory(to: Float.self, capacity: encoder.count)
        let dstPtr = dest.dataPointer.bindMemory(to: Float.self, capacity: hiddenSize)
        
        // encoder is [batch=1, time, hidden=1024]
        // Copy frame t: src[0, t, h] -> dst[0, h, 0]
        for h in 0..<hiddenSize {
            dstPtr[h] = srcPtr[frame * hiddenSize + h]
        }
    }
    
    private func copyDecoderProjection(_ projection: MLMultiArray, into dest: MLMultiArray) throws {
        // projection: [1, 640, 1], dest: [1, 640, 1]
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

// MARK: - Audio Loading (simple mono 16kHz PCM)
func loadAudio(path: String) throws -> [Float] {
    // For production, use AVAudioFile to convert to 16kHz mono
    // This is a placeholder - assumes raw float32 16kHz PCM
    let data = try Data(contentsOf: URL(fileURLWithPath: path))
    let floats = data.withUnsafeBytes { ptr -> [Float] in
        let count = data.count / MemoryLayout<Float>.size
        return Array(UnsafeBufferPointer(start: ptr.bindMemory(to: Float.self).baseAddress!, count: count))
    }
    return floats
}

// MARK: - Main
if CommandLine.arguments.count < 3 {
    print("Usage: transcriber <audio.wav> <model_dir>")
    exit(1)
}

let audioPath = CommandLine.arguments[1]
let modelDir = URL(fileURLWithPath: CommandLine.arguments[2])

// Load and transcribe
let transcriber = try ParakeetTranscriber(modelDir: modelDir)
let audio = try loadAudio(path: audioPath)
let text = try transcriber.transcribe(audio: audio)
print(text)
