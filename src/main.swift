import Foundation
import Metal

// ============================================================================
// metal-jfa-sdf-2d
// Live macOS Metal GPU Jump Flooding Algorithm (JFA, 1+JFA, JFA+2) 2D
// Euclidean Signed Distance Field builder vs. Exact Brute-Force GPU EDT/SDF
// across 256x256, 512x512, and 1024x1024 grids and 3 geometry regimes:
//   1. sparse_points    (64 scattered seeds)
//   2. voronoi_seeds    (512 dense Voronoi seeds)
//   3. polygon_contours (non-convex 5-point star with circular cutout -> SDF)
// ============================================================================

struct JFAParams {
    var width: UInt32
    var height: UInt32
    var step: Int32
    var pad: UInt32 = 0
}

struct BruteParams {
    var width: UInt32
    var height: UInt32
    var seedCount: UInt32
    var yOffset: UInt32
}

struct SplitMix64 {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func nextInt(_ bound: Int) -> Int {
        Int(next() % UInt64(bound))
    }
}

let EMPTY_SEED: UInt32 = 0xFFFFFFFF

func packSeed(_ x: Int, _ y: Int) -> UInt32 {
    (UInt32(x) << 16) | UInt32(y)
}

func round2(_ x: Double) -> Double { (x * 100.0).rounded() / 100.0 }
func round3(_ x: Double) -> Double { (x * 1000.0).rounded() / 1000.0 }
func round4(_ x: Double) -> Double { (x * 10000.0).rounded() / 10000.0 }
func round6(_ x: Double) -> Double { (x * 1000000.0).rounded() / 1000000.0 }

// Deterministic point-in-polygon (ray casting even-odd) for non-convex star + inner cutout
func pointInPolygon(_ px: Double, _ py: Double, _ poly: [(Double, Double)]) -> Bool {
    var inside = false
    var j = poly.count - 1
    for i in 0..<poly.count {
        let (xi, yi) = poly[i]
        let (xj, yj) = poly[j]
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside.toggle()
        }
        j = i
    }
    return inside
}

struct SeedScene {
    let name: String
    let dim: Int
    let initGrid: [UInt32]
    let seedList: [UInt32]
    let insideMask: [UInt8]
    let isSigned: Bool
}

func buildScene(name: String, dim n: Int) -> SeedScene {
    let total = n * n
    var initGrid = [UInt32](repeating: EMPTY_SEED, count: total)
    var insideMask = [UInt8](repeating: 0, count: total)
    var seedSet = Set<UInt32>()

    if name == "sparse_points" || name == "voronoi_seeds" {
        let targetSeeds = (name == "sparse_points") ? 64 : 512
        var rng = SplitMix64(state: (name == "sparse_points" ? 0x2026A001 : 0x2026B002) ^ UInt64(n))
        while seedSet.count < targetSeeds {
            let x = rng.nextInt(n)
            let y = rng.nextInt(n)
            let packed = packSeed(x, y)
            if seedSet.insert(packed).inserted {
                initGrid[y * n + x] = packed
            }
        }
        return SeedScene(name: name, dim: n, initGrid: initGrid, seedList: Array(seedSet).sorted(), insideMask: insideMask, isSigned: false)
    } else if name == "polygon_contours" {
        // Non-convex 10-vertex 5-pointed star + off-center circular cutout + satellite diamond
        var star: [(Double, Double)] = []
        let cx = Double(n) * 0.48
        let cy = Double(n) * 0.50
        let rOuter = Double(n) * 0.37
        let rInner = Double(n) * 0.165
        for k in 0..<10 {
            let ang = -Double.pi * 0.5 + Double(k) * (Double.pi / 5.0)
            let rad = (k % 2 == 0) ? rOuter : rInner
            star.append((cx + rad * cos(ang), cy + rad * sin(ang)))
        }
        let holeCx = Double(n) * 0.49
        let holeCy = Double(n) * 0.51
        let holeR2 = pow(Double(n) * 0.085, 2.0)

        let satCx = Double(n) * 0.80
        let satCy = Double(n) * 0.24
        let satR = Double(n) * 0.11
        let diamond: [(Double, Double)] = [
            (satCx, satCy - satR), (satCx + satR * 0.85, satCy),
            (satCx, satCy + satR), (satCx - satR * 0.85, satCy)
        ]

        for y in 0..<n {
            let py = Double(y) + 0.5
            for x in 0..<n {
                let px = Double(x) + 0.5
                let inStar = pointInPolygon(px, py, star)
                let dx = px - holeCx, dy = py - holeCy
                let inHole = (dx * dx + dy * dy) < holeR2
                let inDiam = pointInPolygon(px, py, diamond)
                if (inStar && !inHole) || inDiam {
                    insideMask[y * n + x] = 1
                }
            }
        }

        // Extract exact 4-connected contour pixels (inside pixel adjacent to outside pixel)
        var seeds: [UInt32] = []
        for y in 0..<n {
            for x in 0..<n {
                let cur = insideMask[y * n + x]
                if cur == 1 {
                    let onEdge = (x == 0 || x == n - 1 || y == 0 || y == n - 1) ||
                        (insideMask[y * n + (x - 1)] == 0) ||
                        (insideMask[y * n + (x + 1)] == 0) ||
                        (insideMask[(y - 1) * n + x] == 0) ||
                        (insideMask[(y + 1) * n + x] == 0)
                    if onEdge {
                        let p = packSeed(x, y)
                        initGrid[y * n + x] = p
                        seeds.append(p)
                    }
                }
            }
        }
        return SeedScene(name: name, dim: n, initGrid: initGrid, seedList: seeds, insideMask: insideMask, isSigned: true)
    } else {
        fatalError("Unknown scene: \(name)")
    }
}

func makeSchedule(variant: String, dim n: Int) -> [Int] {
    var base: [Int] = []
    var s = n / 2
    while s >= 1 {
        base.append(s)
        s >>= 1
    }
    if variant == "JFA" { return base }
    if variant == "1+JFA" { return [1] + base }
    if variant == "JFA+2" { return base + [2, 1] }
    fatalError("Unknown JFA variant: \(variant)")
}

final class MetalJFASDFEngine {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let jfaStepPipe: MTLComputePipelineState
    let toSdfPipe: MTLComputePipelineState
    let brutePipe: MTLComputePipelineState

    init(device: MTLDevice, queue: MTLCommandQueue, shaderPath: String) throws {
        self.device = device
        self.queue = queue
        let src = try String(contentsOfFile: shaderPath, encoding: .utf8)
        let lib = try device.makeLibrary(source: src, options: nil)
        func pipe(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(domain: "MetalJFA", code: 1, userInfo: [NSLocalizedDescriptionKey: "Missing kernel \(name)"])
            }
            return try device.makeComputePipelineState(function: fn)
        }
        self.jfaStepPipe = try pipe("jfa_step_kernel")
        self.toSdfPipe = try pipe("jfa_to_sdf_kernel")
        self.brutePipe = try pipe("bruteforce_sdf_kernel")
    }

    func benchmarkScene(_ scene: SeedScene, exportVerifyDir: String?) throws -> [String: Any] {
        let n = scene.dim
        let count = n * n
        let u32Bytes = count * MemoryLayout<UInt32>.stride
        let f32Bytes = count * MemoryLayout<Float>.stride

        let initBuf = device.makeBuffer(bytes: scene.initGrid, length: u32Bytes, options: .storageModeShared)!
        let pingBuf = device.makeBuffer(length: u32Bytes, options: .storageModeShared)!
        let pongBuf = device.makeBuffer(length: u32Bytes, options: .storageModeShared)!
        let maskBuf = device.makeBuffer(bytes: scene.insideMask, length: count, options: .storageModeShared)!
        let seedListBuf = device.makeBuffer(bytes: scene.seedList, length: max(scene.seedList.count, 1) * MemoryLayout<UInt32>.stride, options: .storageModeShared)!
        let jfaSdfBuf = device.makeBuffer(length: f32Bytes, options: .storageModeShared)!
        let bruteSdfBuf = device.makeBuffer(length: f32Bytes, options: .storageModeShared)!

        let tg = MTLSize(width: 16, height: 16, depth: 1)
        let grid = MTLSize(width: (n + 15) / 16, height: (n + 15) / 16, depth: 1)

        // 1. Exact Brute-Force GPU EDT / SDF Reference
        let strips = (n >= 1024 && scene.seedList.count > 1000) ? 4 : 1
        let stripH = n / strips
        let bruteWarm = 2
        let bruteTimed = (n >= 1024 && scene.seedList.count > 1000) ? 5 : 11
        var bruteTimes: [Double] = []

        for r in 0..<(bruteWarm + bruteTimed) {
            var sumGpu = 0.0
            let t0 = CFAbsoluteTimeGetCurrent()
            for st in 0..<strips {
                var bp = BruteParams(width: UInt32(n), height: UInt32(n), seedCount: UInt32(scene.seedList.count), yOffset: UInt32(st * stripH))
                let cmd = queue.makeCommandBuffer()!
                if let enc = cmd.makeComputeCommandEncoder() {
                    enc.setComputePipelineState(brutePipe)
                    enc.setBuffer(seedListBuf, offset: 0, index: 0)
                    enc.setBuffer(maskBuf, offset: 0, index: 1)
                    enc.setBuffer(bruteSdfBuf, offset: 0, index: 2)
                    enc.setBytes(&bp, length: MemoryLayout<BruteParams>.stride, index: 3)
                    enc.dispatchThreadgroups(MTLSize(width: (n + 15) / 16, height: (stripH + 15) / 16, depth: 1), threadsPerThreadgroup: tg)
                    enc.endEncoding()
                }
                cmd.commit()
                cmd.waitUntilCompleted()
                if cmd.gpuEndTime > cmd.gpuStartTime {
                    sumGpu += (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
                }
            }
            let wallMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0
            if sumGpu <= 0.0 { sumGpu = wallMs }
            if r >= bruteWarm { bruteTimes.append(sumGpu) }
        }
        bruteTimes.sort()
        let medBruteMs = bruteTimes[bruteTimes.count / 2]

        let refSdf = Array(UnsafeBufferPointer(start: bruteSdfBuf.contents().bindMemory(to: Float.self, capacity: count), count: count))

        if let vdir = exportVerifyDir, n == 256 {
            try refSdf.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: "\(vdir)/ref_\(scene.name)_256.bin"))
        }

        // 2. Benchmark JFA, 1+JFA, and JFA+2
        var variantResults: [[String: Any]] = []
        let jfaWarm = 4
        let jfaTimed = (n == 1024) ? 15 : 25

        for variant in ["JFA", "1+JFA", "JFA+2"] {
            let steps = makeSchedule(variant: variant, dim: n)
            var gpuTimes: [Double] = []

            for r in 0..<(jfaWarm + jfaTimed) {
                memcpy(pingBuf.contents(), initBuf.contents(), u32Bytes)
                let cmd = queue.makeCommandBuffer()!
                if let enc = cmd.makeComputeCommandEncoder() {
                    var curIn = pingBuf
                    var curOut = pongBuf
                    for step in steps {
                        var jp = JFAParams(width: UInt32(n), height: UInt32(n), step: Int32(step))
                        enc.setComputePipelineState(jfaStepPipe)
                        enc.setBuffer(curIn, offset: 0, index: 0)
                        enc.setBuffer(curOut, offset: 0, index: 1)
                        enc.setBytes(&jp, length: MemoryLayout<JFAParams>.stride, index: 2)
                        enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                        swap(&curIn, &curOut)
                    }
                    var fp = JFAParams(width: UInt32(n), height: UInt32(n), step: 0)
                    enc.setComputePipelineState(toSdfPipe)
                    enc.setBuffer(curIn, offset: 0, index: 0)
                    enc.setBuffer(maskBuf, offset: 0, index: 1)
                    enc.setBuffer(jfaSdfBuf, offset: 0, index: 2)
                    enc.setBytes(&fp, length: MemoryLayout<JFAParams>.stride, index: 3)
                    enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg)
                    enc.endEncoding()
                }
                cmd.commit()
                cmd.waitUntilCompleted()
                let ms = (cmd.gpuEndTime - cmd.gpuStartTime) * 1000.0
                if r >= jfaWarm && ms > 0 { gpuTimes.append(ms) }
            }
            gpuTimes.sort()
            let medJfaMs = gpuTimes[gpuTimes.count / 2]

            let gotPtr = jfaSdfBuf.contents().bindMemory(to: Float.self, capacity: count)
            var errPixels = 0
            var signMismatches = 0
            var nanInf = 0
            var maxErr = 0.0
            var sumErr = 0.0
            var sumSqErr = 0.0

            for i in 0..<count {
                let g = gotPtr[i]
                let r = refSdf[i]
                if g.isNaN || g.isInfinite || r.isNaN || r.isInfinite { nanInf += 1 }
                if (g < 0) != (r < 0) { signMismatches += 1 }
                let diff = abs(Double(g) - Double(r))
                if diff > 1e-4 { errPixels += 1 }
                if diff > maxErr { maxErr = diff }
                sumErr += diff
                sumSqErr += diff * diff
            }

            let errRatePct = 100.0 * Double(errPixels) / Double(count)
            let meanErr = sumErr / Double(count)
            let rmse = sqrt(sumSqErr / Double(count))
            let speedup = medBruteMs / medJfaMs

            let vPad = variant.padding(toLength: 5, withPad: " ", startingAt: 0)
            let sPad = scene.name.padding(toLength: 16, withPad: " ", startingAt: 0)
            print("[JFA \(sPad) \(n)x\(n) \(vPad)] " + String(format: "GPU=%.3f ms vs Brute=%.3f ms (%.2fx) | ErrPx=%5d (%.4f%%) | MaxErr=%.4f px | RMSE=%.5f px | SignErr=%d",
                         medJfaMs, medBruteMs, speedup, errPixels, errRatePct, maxErr, rmse, signMismatches))

            if let vdir = exportVerifyDir, n == 256 {
                let safeVar = variant.replacingOccurrences(of: "+", with: "p")
                let gotArr = Array(UnsafeBufferPointer(start: gotPtr, count: count))
                try gotArr.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: "\(vdir)/jfa_\(scene.name)_\(safeVar)_256.bin"))
            }

            variantResults.append([
                "variant": variant,
                "passes": steps.count,
                "jfa_gpu_ms": round3(medJfaMs),
                "bruteforce_gpu_ms": round3(medBruteMs),
                "speedup_vs_bruteforce": round2(speedup),
                "error_pixels": errPixels,
                "error_rate_pct": round4(errRatePct),
                "max_euclidean_err_px": round4(maxErr),
                "mean_euclidean_err_px": round6(meanErr),
                "rmse_px": round6(rmse),
                "sign_mismatches": signMismatches,
                "nan_or_inf": nanInf
            ])
        }

        return [
            "scene": scene.name,
            "size": "\(n)x\(n)",
            "dim": n,
            "pixels": count,
            "seed_count": scene.seedList.count,
            "is_signed_sdf": scene.isSigned,
            "bruteforce_gpu_ms": round3(medBruteMs),
            "variants": variantResults
        ]
    }
}

// ============================================================================
// MAIN CLI ENTRYPOINT
// ============================================================================

let args = CommandLine.arguments
let cwd = FileManager.default.currentDirectoryPath
var shaderPath = "\(cwd)/shaders/jfa_sdf.metal"
var outBenchPath = "\(cwd)/benchmarks.json"
var exportVerifyDir: String? = nil

var i = 1
while i < args.count {
    if args[i] == "--out", i + 1 < args.count {
        outBenchPath = args[i + 1]; i += 2
    } else if args[i] == "--shader", i + 1 < args.count {
        shaderPath = args[i + 1]; i += 2
    } else if args[i] == "--export-verify", i + 1 < args.count {
        exportVerifyDir = args[i + 1]; i += 2
    } else if args[i] == "--benchmark" {
        i += 1
    } else if args[i] == "--help" || args[i] == "-h" {
        print("Usage: ./metal-jfa-sdf-2d [--benchmark] [--out benchmarks.json] [--export-verify <dir>]")
        exit(0)
    } else {
        fputs("Unknown argument: \(args[i])\n", stderr)
        exit(2)
    }
}

do {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        fputs("ERROR: No Metal GPU device available.\n", stderr)
        exit(1)
    }
    if let vdir = exportVerifyDir {
        try FileManager.default.createDirectory(atPath: vdir, withIntermediateDirectories: true)
    }
    let engine = try MetalJFASDFEngine(device: device, queue: queue, shaderPath: shaderPath)
    let isoFmt = ISO8601DateFormatter()
    isoFmt.formatOptions = [.withInternetDateTime]
    let nowIso = isoFmt.string(from: Date())

    print("=== metal-jfa-sdf-2d ===")
    print("GPU: \(device.name) | Timestamp: \(nowIso)")

    var records: [[String: Any]] = []
    var totalSignErr = 0
    var totalNan = 0

    for sceneName in ["sparse_points", "voronoi_seeds", "polygon_contours"] {
        for dim in [256, 512, 1024] {
            let sc = buildScene(name: sceneName, dim: dim)
            let rec = try engine.benchmarkScene(sc, exportVerifyDir: exportVerifyDir)
            if let vars = rec["variants"] as? [[String: Any]] {
                for v in vars {
                    totalSignErr += (v["sign_mismatches"] as? Int) ?? 0
                    totalNan += (v["nan_or_inf"] as? Int) ?? 0
                }
            }
            records.append(rec)
        }
    }

    let report: [String: Any] = [
        "benchmark_date": "2026-12-30",
        "timestamp_utc": nowIso,
        "gpu_device": device.name,
        "algorithm": [
            "jfa_variants": "Jump Flooding Algorithm (JFA, 1+JFA, JFA+2) with 4 B packed uint32 nearest-seed coordinates + signed Euclidean finalize pass",
            "reference": "Exact brute-force GPU Euclidean Distance Transform / SDF testing every pixel against all M seed coordinates"
        ],
        "results": records,
        "audit_summary": [
            "total_sign_mismatches": totalSignErr,
            "total_nan_or_inf": totalNan
        ]
    ]

    let jsonData = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
    try jsonData.write(to: URL(fileURLWithPath: outBenchPath))
    print("Wrote benchmarks to \(outBenchPath)")

    if totalSignErr != 0 || totalNan != 0 {
        fputs("FAIL: Sign mismatch or NaN detected!\n", stderr)
        exit(1)
    }
} catch {
    fputs("ERROR: \(error)\n", stderr)
    exit(1)
}
