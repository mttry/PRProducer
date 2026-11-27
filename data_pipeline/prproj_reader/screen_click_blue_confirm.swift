import Cocoa
import ApplicationServices

struct Payload: Codable {
    let status: String
    let detail: String?
    let x: Double?
    let y: Double?
    let capturePath: String?
    let candidates: Int
}

struct Candidate {
    let minX: Int
    let minY: Int
    let maxX: Int
    let maxY: Int
    let count: Int
    let score: Double
}

func emit(_ payload: Payload) {
    let encoder = JSONEncoder()
    if let data = try? encoder.encode(payload), let text = String(data: data, encoding: .utf8) {
        print(text)
    } else {
        print("{\"status\":\"error\",\"detail\":\"encode_failed\",\"candidates\":0}")
    }
}

func argValue(_ name: String) -> String? {
    let args = CommandLine.arguments
    guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
    return args[index + 1]
}

func hasArg(_ name: String) -> Bool {
    CommandLine.arguments.contains(name)
}

func run(_ launchPath: String, _ args: [String]) -> Int32 {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: launchPath)
    process.arguments = args
    do {
        try process.run()
        process.waitUntilExit()
        return process.terminationStatus
    } catch {
        return -1
    }
}

func isConfirmBlue(_ color: NSColor) -> Bool {
    guard let rgb = color.usingColorSpace(.deviceRGB) else { return false }
    let r = rgb.redComponent
    let g = rgb.greenComponent
    let b = rgb.blueComponent
    let a = rgb.alphaComponent
    return a > 0.7 && b > 0.68 && g > 0.28 && r < 0.35 && (b - r) > 0.35 && (b - g) > 0.18
}

func click(at point: CGPoint) {
    guard let source = CGEventSource(stateID: .combinedSessionState) else { return }
    let move = CGEvent(mouseEventSource: source, mouseType: .mouseMoved, mouseCursorPosition: point, mouseButton: .left)
    let down = CGEvent(mouseEventSource: source, mouseType: .leftMouseDown, mouseCursorPosition: point, mouseButton: .left)
    let up = CGEvent(mouseEventSource: source, mouseType: .leftMouseUp, mouseCursorPosition: point, mouseButton: .left)
    move?.post(tap: .cghidEventTap)
    usleep(40000)
    down?.post(tap: .cghidEventTap)
    usleep(50000)
    up?.post(tap: .cghidEventTap)
}

let appName = argValue("--app-name") ?? "Adobe Premiere Pro 2026"
let keepCapture = hasArg("--keep-capture")
if let app = NSWorkspace.shared.runningApplications.first(where: { $0.localizedName == appName }) {
    app.activate(options: [.activateIgnoringOtherApps])
}
usleep(250000)

let capturePath = NSTemporaryDirectory() + "premiere-confirm-\(UUID().uuidString).png"
let status = run("/usr/sbin/screencapture", ["-x", "-t", "png", capturePath])
guard status == 0 else {
    emit(Payload(status: "capture_failed", detail: "screencapture_exit_\(status)", x: nil, y: nil, capturePath: capturePath, candidates: 0))
    exit(0)
}

guard let image = NSImage(contentsOfFile: capturePath),
      let tiff = image.tiffRepresentation,
      let bitmap = NSBitmapImageRep(data: tiff) else {
    emit(Payload(status: "decode_failed", detail: nil, x: nil, y: nil, capturePath: capturePath, candidates: 0))
    exit(0)
}

let width = bitmap.pixelsWide
let height = bitmap.pixelsHigh
let screenFrame = NSScreen.main?.frame ?? CGRect(x: 0, y: 0, width: CGFloat(width), height: CGFloat(height))
let scaleX = Double(width) / max(1.0, Double(screenFrame.width))
let scaleY = Double(height) / max(1.0, Double(screenFrame.height))
let step = 2
let sampleW = max(1, width / step)
let sampleH = max(1, height / step)
var mask = Array(repeating: UInt8(0), count: sampleW * sampleH)

for sy in 0..<sampleH {
    let y = sy * step
    for sx in 0..<sampleW {
        let x = sx * step
        if let color = bitmap.colorAt(x: x, y: y), isConfirmBlue(color) {
            mask[sy * sampleW + sx] = 1
        }
    }
}

var visited = Array(repeating: UInt8(0), count: sampleW * sampleH)
var candidates: [Candidate] = []
let dirs = [(1, 0), (-1, 0), (0, 1), (0, -1)]
let pointWidth = Double(width) / scaleX
let pointHeight = Double(height) / scaleY

for start in 0..<mask.count {
    if mask[start] == 0 || visited[start] == 1 { continue }
    var stack = [start]
    visited[start] = 1
    var minSX = start % sampleW
    var maxSX = minSX
    var minSY = start / sampleW
    var maxSY = minSY
    var count = 0

    while let current = stack.popLast() {
        count += 1
        let sx = current % sampleW
        let sy = current / sampleW
        minSX = min(minSX, sx)
        maxSX = max(maxSX, sx)
        minSY = min(minSY, sy)
        maxSY = max(maxSY, sy)

        for (dx, dy) in dirs {
            let nx = sx + dx
            let ny = sy + dy
            if nx < 0 || nx >= sampleW || ny < 0 || ny >= sampleH { continue }
            let ni = ny * sampleW + nx
            if mask[ni] == 1 && visited[ni] == 0 {
                visited[ni] = 1
                stack.append(ni)
            }
        }
    }

    let minX = minSX * step
    let maxX = maxSX * step
    let minY = minSY * step
    let maxY = maxSY * step
    let wPoints = Double(maxX - minX + step) / scaleX
    let hPoints = Double(maxY - minY + step) / scaleY
    let centerX = Double(minX + maxX) / 2.0 / scaleX
    let centerY = Double(minY + maxY) / 2.0 / scaleY
    let area = max(1.0, wPoints * hPoints)
    let density = Double(count * step * step) / max(1.0, Double((maxX - minX + step) * (maxY - minY + step)))

    if count < 80 { continue }
    if wPoints < 36 || wPoints > 180 { continue }
    if hPoints < 18 || hPoints > 80 { continue }
    if density < 0.18 { continue }
    if centerY > pointHeight - 140 { continue }
    if centerY < 80 { continue }

    // Prefer a button-like blue component in the right half of a modal.
    let score = Double(count) + centerX * 0.35 - abs(centerY - pointHeight * 0.48) * 0.12 + area * 0.02
    candidates.append(Candidate(minX: minX, minY: minY, maxX: maxX, maxY: maxY, count: count, score: score))
}

guard let best = candidates.max(by: { $0.score < $1.score }) else {
    if !keepCapture {
        try? FileManager.default.removeItem(atPath: capturePath)
    }
    emit(Payload(status: "no_button", detail: "\(width)x\(height)", x: nil, y: nil, capturePath: keepCapture ? capturePath : nil, candidates: candidates.count))
    exit(0)
}

let clickX = Double(best.minX + best.maxX) / 2.0 / scaleX
let clickY = Double(best.minY + best.maxY) / 2.0 / scaleY
click(at: CGPoint(x: clickX, y: clickY))

if !keepCapture {
    try? FileManager.default.removeItem(atPath: capturePath)
}
emit(Payload(status: "clicked", detail: "\(best.minX),\(best.minY),\(best.maxX),\(best.maxY)", x: clickX, y: clickY, capturePath: keepCapture ? capturePath : nil, candidates: candidates.count))
