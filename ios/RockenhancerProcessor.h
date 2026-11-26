#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

/// Puente Obj-C++ hacia el núcleo C++ compartido con Android (cpp/RockenhancerCore.hpp).
/// Este header debe ser Obj-C puro (sin C++) porque entra en el umbrella header del módulo.
@interface RKEProcessor : NSObject

/// Redimensiona a `targetWidth` y aplica la decorrelación PCA.
/// @param rgba      Píxeles RGBX de 8 bits (4 bytes/píxel, el 4º se ignora).
/// @param mode      "yxx", "lxx", "crgb" (falso color) o "rgb" (PCA inversa).
/// @param factors   Factores del modo (3 para yxx, 3 o 4 para lxx; ignorados en crgb/rgb).
/// @param scale     Factor de estiramiento de la PCA (<= 0 = 1.0).
/// @return Píxeles RGBX del resultado (outWidth x outHeight), o nil si falla.
+ (nullable NSData *)processRGBA:(NSData *)rgba
                           width:(NSInteger)width
                          height:(NSInteger)height
                     targetWidth:(NSInteger)targetWidth
                            mode:(NSString *)mode
                         factors:(NSArray<NSNumber *> *)factors
                           scale:(double)scale
                        outWidth:(NSInteger *)outWidth
                       outHeight:(NSInteger *)outHeight;

@end

NS_ASSUME_NONNULL_END
