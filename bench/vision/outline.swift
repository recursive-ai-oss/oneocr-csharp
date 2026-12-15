// Apple Vision document outline detection over a directory of photos, for the outline evaluation.
//
// Uses only public Vision API: VNDetectDocumentSegmentationRequest (the document segmentation request) and, as an
// information row, VNDetectRectanglesRequest. For every image <id>.jpg|png it writes <id>.json:
//   {"quad": [[x,y],[x,y],[x,y],[x,y]] | null, "confidence": c, "count": n}
// in pixels of the image, top-left origin, y down, clockwise from the observation's top-left. The observation with the
// highest confidence is reported; "count" is how many observations came back. timing.json holds the environment and times.
//
//   vision-outline --images DIR --out DIR [--request document|rectangles] [--cpu-only]

import CoreGraphics
import Foundation
import ImageIO
import Vision

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

var images = "", out = "", request = "document", cpuOnly = false
var args = Array(CommandLine.arguments.dropFirst())
while !args.isEmpty {
    let a = args.removeFirst()
    func value() -> String {
        if args.isEmpty { fail("missing value for \(a)") }
        return args.removeFirst()
    }
    switch a {
    case "--images": images = value()
    case "--out": out = value()
    case "--request": request = value()
    case "--cpu-only": cpuOnly = true
    default: fail("unknown argument \(a)")
    }
}
if images.isEmpty || out.isEmpty || !["document", "rectangles"].contains(request) {
    fail("usage: vision-outline --images DIR --out DIR [--request document|rectangles] [--cpu-only]")
}

let fm = FileManager.default
try fm.createDirectory(atPath: out, withIntermediateDirectories: true)
let files = try fm.contentsOfDirectory(atPath: images).filter { name in [".png", ".jpg", ".jpeg"].contains { ext in name.lowercased().hasSuffix(ext) } }.sorted()

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

var times: [String: Double] = [:]
for file in files {
    let path = (images as NSString).appendingPathComponent(file)
    let id = (file as NSString).deletingPathExtension
    guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { fail("cannot read \(path)") }
    let w = Double(image.width), h = Double(image.height)
    let t0 = now()
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    var observations: [VNRectangleObservation] = []
    if request == "document" {
        let r = VNDetectDocumentSegmentationRequest()
        if cpuOnly { r.usesCPUOnly = true }
        try handler.perform([r])
        observations = r.results ?? []
    } else {
        let r = VNDetectRectanglesRequest()
        r.maximumObservations = 5
        r.minimumConfidence = 0
        r.minimumAspectRatio = 0.2
        r.minimumSize = 0.1
        r.quadratureTolerance = 30
        if cpuOnly { r.usesCPUOnly = true }
        try handler.perform([r])
        observations = r.results ?? []
    }
    times[id] = now() - t0
    func px(_ p: CGPoint) -> [Double] { [Double(p.x) * w, (1 - Double(p.y)) * h] }  // Vision: normalized, origin bottom-left
    var json: [String: Any] = ["quad": NSNull(), "confidence": 0.0, "count": observations.count]
    if let best = observations.max(by: { $0.confidence < $1.confidence }) {
        json["quad"] = [px(best.topLeft), px(best.topRight), px(best.bottomRight), px(best.bottomLeft)]
        json["confidence"] = Double(best.confidence)
    }
    let data = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
    try data.write(to: URL(fileURLWithPath: (out as NSString).appendingPathComponent(id + ".json")))
}
let env: [String: Any] = ["os": ProcessInfo.processInfo.operatingSystemVersionString, "request": request, "cpuOnly": cpuOnly, "seconds": times]
try JSONSerialization.data(withJSONObject: env, options: [.sortedKeys]).write(to: URL(fileURLWithPath: (out as NSString).appendingPathComponent("timing.json")))
