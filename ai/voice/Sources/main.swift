import FluidAudio
import Foundation

guard CommandLine.arguments.count >= 2 else {
    print("Usage: transcribe <audio.wav>")
    exit(1)
}

let audioPath = CommandLine.arguments[1]
let audioURL = URL(fileURLWithPath: audioPath)

print("Loading models...")

let models = try await AsrModels.downloadAndLoad(version: .v3)
let asrManager = AsrManager(config: .default)
try await asrManager.initialize(models: models)

print("Transcribing...")

let samples = try AudioConverter().resampleAudioFile(audioURL)
let result = try await asrManager.transcribe(samples)

print("\n\(result.text)")
print("[\(String(format: "%.0f%%", result.confidence * 100)) confidence]")