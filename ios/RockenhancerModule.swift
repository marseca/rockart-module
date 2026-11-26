import ExpoModulesCore
import ImageIO
import UniformTypeIdentifiers

internal final class RockenhancerException: GenericException<String> {
  override var reason: String {
    param
  }
}

public class RockenhancerModule: Module {
  public func definition() -> ModuleDefinition {
    Name("Rockenhancer")

    // Las AsyncFunction de Expo se ejecutan fuera del hilo JS y del hilo UI.
    // Entrada: URI file:// o ruta absoluta. Salida: URI file:// de un JPG en caché.
    AsyncFunction("processPreview") {
      (input: String, targetWidth: Int, jpegQuality: Int, mode: String, factors: [Double], scale: Double?) -> String in
      let safeWidth = targetWidth > 0 ? targetWidth : 1980
      let safeQuality = (1...100).contains(jpegQuality) ? jpegQuality : 50
      let normalizedMode = mode.trimmingCharacters(in: .whitespaces).lowercased()
      let safeMode = ["yxx", "lxx", "crgb", "rgb"].contains(normalizedMode) ? normalizedMode : "yxx"
      let safeScale: Double = {
        guard let s = scale, s.isFinite, s > 0 else { return 15.0 }  // escala "s" por defecto de DStretch
        return s
      }()

      let inputURL = try Self.resolveInputURL(input)
      let (rgba, width, height) = try Self.decodeRGBA(url: inputURL, targetWidth: safeWidth)

      var outWidth = 0
      var outHeight = 0
      guard let outRGBA = RKEProcessor.processRGBA(
        rgba,
        width: width,
        height: height,
        targetWidth: safeWidth,
        mode: safeMode,
        factors: factors.map { NSNumber(value: $0) },
        scale: safeScale,
        outWidth: &outWidth,
        outHeight: &outHeight
      ) else {
        throw RockenhancerException("Native processing failed")
      }

      let caches = try FileManager.default.url(
        for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
      let outputURL = caches.appendingPathComponent("out_\(Int(Date().timeIntervalSince1970 * 1000)).jpg")
      try Self.writeJPEG(
        rgba: outRGBA, width: outWidth, height: outHeight,
        quality: safeQuality, to: outputURL)
      return outputURL.absoluteString
    }
  }

  // MARK: - Helpers

  private static func resolveInputURL(_ input: String) throws -> URL {
    if input.hasPrefix("file://") {
      if let url = URL(string: input) { return url }
      let path = String(input.dropFirst("file://".count)).removingPercentEncoding ?? input
      return URL(fileURLWithPath: path)
    }
    if input.contains("://") {
      throw RockenhancerException("Unsupported URI scheme (use file:// or an absolute path): \(input)")
    }
    return URL(fileURLWithPath: input)
  }

  /// Decodifica con ImageIO aplicando la orientación EXIF y reduciendo ya al ancho objetivo
  /// (evita materializar fotos de 12+ MP completas en memoria).
  private static func decodeRGBA(url: URL, targetWidth: Int) throws -> (Data, Int, Int) {
    guard FileManager.default.fileExists(atPath: url.path) else {
      throw RockenhancerException("Input file does not exist: \(url.path)")
    }
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
      let props = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
      let pixelWidth = props[kCGImagePropertyPixelWidth] as? Int,
      let pixelHeight = props[kCGImagePropertyPixelHeight] as? Int
    else {
      throw RockenhancerException("Unable to decode image at \(url.path)")
    }

    let orientation = (props[kCGImagePropertyOrientation] as? Int) ?? 1
    let orientedWidth = orientation >= 5 ? pixelHeight : pixelWidth
    let scale = min(1.0, Double(targetWidth) / Double(max(orientedWidth, 1)))
    let maxPixelSize = max(1, Int((Double(max(pixelWidth, pixelHeight)) * scale).rounded()))

    let options: [CFString: Any] = [
      kCGImageSourceCreateThumbnailFromImageAlways: true,
      kCGImageSourceCreateThumbnailWithTransform: true,
      kCGImageSourceShouldCacheImmediately: true,
      kCGImageSourceThumbnailMaxPixelSize: maxPixelSize,
    ]
    guard let cgImage = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
      throw RockenhancerException("Failed to decode image at \(url.path)")
    }

    let width = cgImage.width
    let height = cgImage.height
    var data = Data(count: width * height * 4)
    let drawn = data.withUnsafeMutableBytes { buffer -> Bool in
      guard let space = CGColorSpace(name: CGColorSpace.sRGB),
        let context = CGContext(
          data: buffer.baseAddress, width: width, height: height, bitsPerComponent: 8,
          bytesPerRow: width * 4, space: space,
          bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
      else { return false }
      context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
      return true
    }
    guard drawn else { throw RockenhancerException("Failed to create bitmap context") }
    return (data, width, height)
  }

  private static func writeJPEG(rgba: Data, width: Int, height: Int, quality: Int, to url: URL) throws {
    guard let space = CGColorSpace(name: CGColorSpace.sRGB),
      let provider = CGDataProvider(data: rgba as CFData),
      let image = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
        bytesPerRow: width * 4, space: space,
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent),
      let destination = CGImageDestinationCreateWithURL(
        url as CFURL, UTType.jpeg.identifier as CFString, 1, nil)
    else {
      throw RockenhancerException("Failed to create JPEG destination")
    }
    let properties: [CFString: Any] = [kCGImageDestinationLossyCompressionQuality: Double(quality) / 100.0]
    CGImageDestinationAddImage(destination, image, properties as CFDictionary)
    guard CGImageDestinationFinalize(destination) else {
      throw RockenhancerException("Failed to write JPEG to \(url.path)")
    }
  }
}
