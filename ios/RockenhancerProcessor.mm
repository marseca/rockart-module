#import "RockenhancerProcessor.h"

#include <algorithm>
#include <string>
#include <vector>

#include "../cpp/RockenhancerCore.hpp"

@implementation RKEProcessor

+ (NSData *)processRGBA:(NSData *)rgba
                  width:(NSInteger)width
                 height:(NSInteger)height
            targetWidth:(NSInteger)targetWidth
                   mode:(NSString *)mode
                factors:(NSArray<NSNumber *> *)factors
                  scale:(double)scale
               outWidth:(NSInteger *)outWidth
              outHeight:(NSInteger *)outHeight {
  if (width <= 0 || height <= 0) {
    return nil;
  }
  const size_t pixelCount = (size_t)width * (size_t)height;
  if (rgba.length < pixelCount * 4) {
    return nil;
  }

  try {
    const uint8_t *src = (const uint8_t *)rgba.bytes;

    rockenhancer::Image image;
    image.width = (int)width;
    image.height = (int)height;
    image.data.resize(pixelCount * 3);
    for (size_t i = 0; i < pixelCount; ++i) {
      image.data[i * 3 + 0] = src[i * 4 + 0] / 255.0f;
      image.data[i * 3 + 1] = src[i * 4 + 1] / 255.0f;
      image.data[i * 3 + 2] = src[i * 4 + 2] / 255.0f;
    }

    std::vector<float> factorsVec;
    factorsVec.reserve(factors.count);
    for (NSNumber *f in factors) {
      factorsVec.push_back(f.floatValue);
    }

    const std::string modeStr = rockenhancer::toLowerAscii(std::string(mode.UTF8String ?: "yxx"));
    const rockenhancer::Image result =
        rockenhancer::processPipeline(image, (int)targetWidth, modeStr, factorsVec, scale);

    const size_t outCount = (size_t)result.width * (size_t)result.height;
    NSMutableData *out = [NSMutableData dataWithLength:outCount * 4];
    uint8_t *dst = (uint8_t *)out.mutableBytes;
    for (size_t i = 0; i < outCount; ++i) {
      for (int c = 0; c < 3; ++c) {
        dst[i * 4 + c] = (uint8_t)(rockenhancer::clamp01(result.data[i * 3 + c]) * 255.0f + 1e-3f);
      }
      dst[i * 4 + 3] = 255;
    }

    *outWidth = result.width;
    *outHeight = result.height;
    return out;
  } catch (...) {
    return nil;
  }
}

@end
