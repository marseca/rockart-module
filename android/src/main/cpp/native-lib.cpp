#include <jni.h>
#include <android/bitmap.h>
#include <android/log.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cctype>
#include <string>
#include <vector>

#include "RockenhancerCore.hpp"

#define LOG_TAG "RockEnhancerNative"
#define ALOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

using rockenhancer::Image;
using rockenhancer::clamp01;
using rockenhancer::toLowerAscii;

bool bitmapToImage(JNIEnv* env, jobject bitmap, Image& out) {
    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        ALOGE("Failed to get bitmap info");
        return false;
    }

    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        ALOGE("Bitmap format unsupported: %u", info.format);
        return false;
    }

    void* pixelsPtr = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixelsPtr) != ANDROID_BITMAP_RESULT_SUCCESS) {
        ALOGE("Failed to lock bitmap pixels");
        return false;
    }

    const uint8_t* pixels = static_cast<const uint8_t*>(pixelsPtr);
    out.width = static_cast<int>(info.width);
    out.height = static_cast<int>(info.height);
    out.data.resize(static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3U);

    for (int y = 0; y < out.height; ++y) {
        const uint8_t* row = pixels + static_cast<size_t>(y) * info.stride;
        for (int x = 0; x < out.width; ++x) {
            const uint8_t* px = row + static_cast<size_t>(x) * 4U;
            const size_t idx = (static_cast<size_t>(y) * out.width + x) * 3U;
            out.data[idx + 0] = px[0] / 255.0f;
            out.data[idx + 1] = px[1] / 255.0f;
            out.data[idx + 2] = px[2] / 255.0f;
        }
    }

    AndroidBitmap_unlockPixels(env, bitmap);
    return true;
}

bool imageToBitmap(JNIEnv* env, const Image& image, jobject bitmap) {
    AndroidBitmapInfo info{};
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS) {
        ALOGE("Failed to get bitmap info on write");
        return false;
    }

    if (info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
        info.width != static_cast<uint32_t>(image.width) ||
        info.height != static_cast<uint32_t>(image.height)) {
        ALOGE("Bitmap mismatch on write");
        return false;
    }

    void* pixelsPtr = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pixelsPtr) != ANDROID_BITMAP_RESULT_SUCCESS) {
        ALOGE("Failed to lock bitmap for writing");
        return false;
    }

    uint8_t* pixels = static_cast<uint8_t*>(pixelsPtr);
    for (int y = 0; y < image.height; ++y) {
        uint8_t* row = pixels + static_cast<size_t>(y) * info.stride;
        for (int x = 0; x < image.width; ++x) {
            const size_t idx = (static_cast<size_t>(y) * image.width + x) * 3U;
            row[x * 4 + 0] = static_cast<uint8_t>(clamp01(image.data[idx + 0]) * 255.0f + 1e-3f);
            row[x * 4 + 1] = static_cast<uint8_t>(clamp01(image.data[idx + 1]) * 255.0f + 1e-3f);
            row[x * 4 + 2] = static_cast<uint8_t>(clamp01(image.data[idx + 2]) * 255.0f + 1e-3f);
            row[x * 4 + 3] = 255;
        }
    }

    AndroidBitmap_unlockPixels(env, bitmap);
    return true;
}

std::vector<float> readFactors(JNIEnv* env, jfloatArray factors) {
    if (factors == nullptr) {
        return {};
    }
    const jsize len = env->GetArrayLength(factors);
    if (len <= 0) {
        return {};
    }
    std::vector<float> out(static_cast<size_t>(len));
    env->GetFloatArrayRegion(factors, 0, len, out.data());
    return out;
}

} // namespace

extern "C" JNIEXPORT jint JNICALL
Java_expo_modules_rockenhancer_RockenhancerModule_nativeProcess(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring jInputPath,
    jstring jOutputPath,
    jint targetWidth,
    jint jpegQuality,
    jstring jMode,
    jfloatArray factors,
    jfloat scale
) {
    if (jInputPath == nullptr || jOutputPath == nullptr) {
        ALOGE("Input/output path is null");
        return -10;
    }

    const char* inPathChars = env->GetStringUTFChars(jInputPath, nullptr);
    const char* outPathChars = env->GetStringUTFChars(jOutputPath, nullptr);
    if (inPathChars == nullptr || outPathChars == nullptr) {
        if (inPathChars != nullptr) {
            env->ReleaseStringUTFChars(jInputPath, inPathChars);
        }
        if (outPathChars != nullptr) {
            env->ReleaseStringUTFChars(jOutputPath, outPathChars);
        }
        ALOGE("Failed to read input/output path chars");
        return -11;
    }

    std::string inputPath(inPathChars);
    std::string outputPath(outPathChars);
    env->ReleaseStringUTFChars(jInputPath, inPathChars);
    env->ReleaseStringUTFChars(jOutputPath, outPathChars);

    std::string mode = "yxx";
    if (jMode != nullptr) {
        const char* modeChars = env->GetStringUTFChars(jMode, nullptr);
        if (modeChars != nullptr) {
            mode = toLowerAscii(std::string(modeChars));
            env->ReleaseStringUTFChars(jMode, modeChars);
        }
    }

    const std::vector<float> factorsVec = readFactors(env, factors);

    jclass optionsCls = env->FindClass("android/graphics/BitmapFactory$Options");
    jmethodID optionsCtor = env->GetMethodID(optionsCls, "<init>", "()V");
    jobject optionsObj = env->NewObject(optionsCls, optionsCtor);

    jfieldID inPreferredConfigField = env->GetFieldID(
        optionsCls,
        "inPreferredConfig",
        "Landroid/graphics/Bitmap$Config;"
    );

    jclass bitmapConfigCls = env->FindClass("android/graphics/Bitmap$Config");
    jmethodID valueOfConfig = env->GetStaticMethodID(
        bitmapConfigCls,
        "valueOf",
        "(Ljava/lang/String;)Landroid/graphics/Bitmap$Config;"
    );
    jstring argbStr = env->NewStringUTF("ARGB_8888");
    jobject argbConfig = env->CallStaticObjectMethod(bitmapConfigCls, valueOfConfig, argbStr);
    env->SetObjectField(optionsObj, inPreferredConfigField, argbConfig);
    env->DeleteLocalRef(argbStr);

    jclass bitmapFactoryCls = env->FindClass("android/graphics/BitmapFactory");
    jmethodID decodeMethod = env->GetStaticMethodID(
        bitmapFactoryCls,
        "decodeFile",
        "(Ljava/lang/String;Landroid/graphics/BitmapFactory$Options;)Landroid/graphics/Bitmap;"
    );

    jstring inputPathJ = env->NewStringUTF(inputPath.c_str());
    jobject bitmap = env->CallStaticObjectMethod(bitmapFactoryCls, decodeMethod, inputPathJ, optionsObj);
    env->DeleteLocalRef(inputPathJ);

    if (bitmap == nullptr) {
        ALOGE("Failed to decode bitmap at %s", inputPath.c_str());
        return -1;
    }

    Image image{};
    if (!bitmapToImage(env, bitmap, image)) {
        env->DeleteLocalRef(bitmap);
        return -2;
    }

    const int safeJpegQuality = (jpegQuality >= 1 && jpegQuality <= 100) ? jpegQuality : 50;
    Image finalImg = rockenhancer::processPipeline(
        image, targetWidth, mode, factorsVec, static_cast<double>(scale));

    jclass bitmapCls = env->FindClass("android/graphics/Bitmap");
    jmethodID createBitmapMethod = env->GetStaticMethodID(
        bitmapCls,
        "createBitmap",
        "(IILandroid/graphics/Bitmap$Config;)Landroid/graphics/Bitmap;"
    );

    jobject outBitmap = env->CallStaticObjectMethod(
        bitmapCls,
        createBitmapMethod,
        finalImg.width,
        finalImg.height,
        argbConfig
    );

    if (outBitmap == nullptr) {
        ALOGE("Failed to allocate output bitmap");
        env->DeleteLocalRef(bitmap);
        return -3;
    }

    if (!imageToBitmap(env, finalImg, outBitmap)) {
        env->DeleteLocalRef(bitmap);
        env->DeleteLocalRef(outBitmap);
        return -4;
    }

    jclass fosCls = env->FindClass("java/io/FileOutputStream");
    jmethodID fosCtor = env->GetMethodID(fosCls, "<init>", "(Ljava/lang/String;)V");
    jstring outputPathJ = env->NewStringUTF(outputPath.c_str());
    jobject fos = env->NewObject(fosCls, fosCtor, outputPathJ);
    env->DeleteLocalRef(outputPathJ);

    if (fos == nullptr) {
        ALOGE("Failed to create FileOutputStream for %s", outputPath.c_str());
        env->DeleteLocalRef(bitmap);
        env->DeleteLocalRef(outBitmap);
        return -5;
    }

    jclass compressFormatCls = env->FindClass("android/graphics/Bitmap$CompressFormat");
    jfieldID jpegField = env->GetStaticFieldID(
        compressFormatCls,
        "JPEG",
        "Landroid/graphics/Bitmap$CompressFormat;"
    );
    jobject jpegFormat = env->GetStaticObjectField(compressFormatCls, jpegField);

    jmethodID compressMethod = env->GetMethodID(
        bitmapCls,
        "compress",
        "(Landroid/graphics/Bitmap$CompressFormat;ILjava/io/OutputStream;)Z"
    );

    const jboolean compressed = env->CallBooleanMethod(outBitmap, compressMethod, jpegFormat, safeJpegQuality, fos);

    jmethodID closeMethod = env->GetMethodID(fosCls, "close", "()V");
    env->CallVoidMethod(fos, closeMethod);

    env->DeleteLocalRef(bitmap);
    env->DeleteLocalRef(outBitmap);
    env->DeleteLocalRef(fos);

    return compressed ? 0 : -6;
}
