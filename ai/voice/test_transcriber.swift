import Foundation

let audioPath = CommandLine.arguments[1]
let modelDir = CommandLine.arguments[2]

print("Audio: \(audioPath)")
print("Model: \(modelDir)")

// Check file sizes
let audioData = try! Data(contentsOf: URL(fileURLWithPath: audioPath))
print("Audio data size: \(audioData.count) bytes")
print("Audio samples (float32): \(audioData.count / 4)")
