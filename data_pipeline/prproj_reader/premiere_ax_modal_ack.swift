import Cocoa
import ApplicationServices

struct Config {
    var appName: String = "Adobe Premiere Pro 2026"
    var titleKeywords: [String] = []
    var buttonLabels: [String] = []
    var clickFallback: Bool = false
}

struct ResultPayload: Codable {
    let status: String
    let detail: String?
    let windowTitle: String?
    let buttonLabel: String?
}

func parseArgs() -> Config {
    var config = Config()
    var iterator = CommandLine.arguments.dropFirst().makeIterator()
    while let arg = iterator.next() {
        switch arg {
        case "--app-name":
            if let value = iterator.next() { config.appName = value }
        case "--title-keyword":
            if let value = iterator.next() { config.titleKeywords.append(value) }
        case "--button-label":
            if let value = iterator.next() { config.buttonLabels.append(value) }
        case "--click-fallback":
            config.clickFallback = true
        default:
            break
        }
    }
    return config
}

func stringValue(_ element: AXUIElement, attribute: String) -> String? {
    var value: CFTypeRef?
    let error = AXUIElementCopyAttributeValue(element, attribute as CFString, &value)
    guard error == .success else { return nil }
    return value as? String
}

func cgPointValue(_ element: AXUIElement, attribute: String) -> CGPoint? {
    var value: CFTypeRef?
    let error = AXUIElementCopyAttributeValue(element, attribute as CFString, &value)
    guard error == .success, let axValue = value else { return nil }
    guard CFGetTypeID(axValue) == AXValueGetTypeID() else { return nil }
    var point = CGPoint.zero
    guard AXValueGetValue((axValue as! AXValue), .cgPoint, &point) else { return nil }
    return point
}

func cgSizeValue(_ element: AXUIElement, attribute: String) -> CGSize? {
    var value: CFTypeRef?
    let error = AXUIElementCopyAttributeValue(element, attribute as CFString, &value)
    guard error == .success, let axValue = value else { return nil }
    guard CFGetTypeID(axValue) == AXValueGetTypeID() else { return nil }
    var size = CGSize.zero
    guard AXValueGetValue((axValue as! AXValue), .cgSize, &size) else { return nil }
    return size
}

func children(of element: AXUIElement) -> [AXUIElement] {
    var value: CFTypeRef?
    let error = AXUIElementCopyAttributeValue(element, kAXChildrenAttribute as CFString, &value)
    guard error == .success, let arr = value as? [AXUIElement] else { return [] }
    return arr
}

func matchesKeyword(_ text: String?, keywords: [String]) -> Bool {
    guard let text else { return false }
    return keywords.contains { text.localizedCaseInsensitiveContains($0) }
}

func collectButtons(in root: AXUIElement, depth: Int = 0, maxDepth: Int = 8) -> [AXUIElement] {
    if depth > maxDepth { return [] }
    var buttons: [AXUIElement] = []
    if let role = stringValue(root, attribute: kAXRoleAttribute) {
        if role == kAXButtonRole as String {
            buttons.append(root)
        }
    }
    for child in children(of: root) {
        buttons.append(contentsOf: collectButtons(in: child, depth: depth + 1, maxDepth: maxDepth))
    }
    return buttons
}

func labelForButton(_ button: AXUIElement) -> String? {
    return stringValue(button, attribute: kAXTitleAttribute)
        ?? stringValue(button, attribute: kAXDescriptionAttribute)
        ?? stringValue(button, attribute: kAXValueAttribute)
}

func pressButton(_ button: AXUIElement) -> Bool {
    return AXUIElementPerformAction(button, kAXPressAction as CFString) == .success
}

func raiseWindow(_ window: AXUIElement) {
    _ = AXUIElementPerformAction(window, kAXRaiseAction as CFString)
}

func click(at point: CGPoint) {
    guard let source = CGEventSource(stateID: .combinedSessionState) else { return }
    let move = CGEvent(mouseEventSource: source, mouseType: .mouseMoved, mouseCursorPosition: point, mouseButton: .left)
    let down = CGEvent(mouseEventSource: source, mouseType: .leftMouseDown, mouseCursorPosition: point, mouseButton: .left)
    let up = CGEvent(mouseEventSource: source, mouseType: .leftMouseUp, mouseCursorPosition: point, mouseButton: .left)
    move?.post(tap: .cghidEventTap)
    usleep(40000)
    down?.post(tap: .cghidEventTap)
    usleep(40000)
    up?.post(tap: .cghidEventTap)
}

func windowBounds(_ window: AXUIElement) -> CGRect? {
    guard let origin = cgPointValue(window, attribute: kAXPositionAttribute),
          let size = cgSizeValue(window, attribute: kAXSizeAttribute) else {
        return nil
    }
    return CGRect(origin: origin, size: size)
}

func emit(_ payload: ResultPayload) {
    let encoder = JSONEncoder()
    if let data = try? encoder.encode(payload), let text = String(data: data, encoding: .utf8) {
        print(text)
    } else {
        print("{\"status\":\"error\",\"detail\":\"encode_failed\"}")
    }
}

let config = parseArgs()

func appMatches(_ app: NSRunningApplication, requestedName: String) -> Bool {
    let candidates = [
        app.localizedName,
        app.bundleIdentifier,
        app.bundleURL?.lastPathComponent.replacingOccurrences(of: ".app", with: ""),
        app.bundleURL?.path,
    ].compactMap { $0 }

    if candidates.contains(where: { $0.compare(requestedName, options: [.caseInsensitive]) == .orderedSame }) {
        return true
    }

    if requestedName.localizedCaseInsensitiveContains("Premiere"),
       (app.bundleIdentifier ?? "").localizedCaseInsensitiveContains("PremierePro") {
        return true
    }

    return candidates.contains {
        $0.localizedCaseInsensitiveContains(requestedName)
            || requestedName.localizedCaseInsensitiveContains($0)
    }
}

let runningApps = NSWorkspace.shared.runningApplications
let app = runningApps.first(where: { appMatches($0, requestedName: config.appName) })

guard let app else {
    emit(ResultPayload(status: "no_app", detail: config.appName, windowTitle: nil, buttonLabel: nil))
    exit(0)
}

app.activate(options: [.activateIgnoringOtherApps])
usleep(120000)

let axApp = AXUIElementCreateApplication(app.processIdentifier)
var value: CFTypeRef?
let error = AXUIElementCopyAttributeValue(axApp, kAXWindowsAttribute as CFString, &value)
guard error == .success, let windows = value as? [AXUIElement], !windows.isEmpty else {
    emit(ResultPayload(status: "no_windows", detail: "\(error.rawValue)", windowTitle: nil, buttonLabel: nil))
    exit(0)
}

for window in windows {
    let title = stringValue(window, attribute: kAXTitleAttribute) ?? ""
    let titleMatched = config.titleKeywords.isEmpty || matchesKeyword(title, keywords: config.titleKeywords)
    let buttons = collectButtons(in: window)
    if !titleMatched && buttons.isEmpty {
        continue
    }

    raiseWindow(window)
    usleep(80000)

    for button in buttons {
        let label = labelForButton(button) ?? ""
        if config.buttonLabels.contains(where: { label.localizedCaseInsensitiveContains($0) }) {
            if pressButton(button) {
                emit(ResultPayload(status: "pressed_button", detail: nil, windowTitle: title, buttonLabel: label))
                exit(0)
            }
        }
    }

    if titleMatched && config.clickFallback, let bounds = windowBounds(window) {
        let point = CGPoint(
            x: bounds.origin.x + bounds.size.width - 95,
            y: bounds.origin.y + bounds.size.height - 48
        )
        click(at: point)
        emit(ResultPayload(status: "clicked_fallback", detail: nil, windowTitle: title, buttonLabel: nil))
        exit(0)
    }
}

emit(ResultPayload(status: "no_match", detail: nil, windowTitle: nil, buttonLabel: nil))
