// Núcleo portable (sin dependencias de plataforma) del procesado RockEnhancer:
// resize bilineal + decorrelación PCA en espacio YXX o LXX.
// Lo comparten Android (JNI) e iOS (Obj-C++).
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace rockenhancer {

constexpr double kEps = 1e-8;

struct Image {
    int width{};
    int height{};
    std::vector<float> data; // Interleaved 3 channels.
};

inline float clamp01(float v) {
    return std::max(0.0f, std::min(1.0f, v));
}

inline Image resizeBilinear(const Image& src, int targetWidth) {
    if (targetWidth <= 0 || src.width <= 0 || src.height <= 0) {
        return src;
    }
    if (targetWidth == src.width) {
        return src;
    }

    const float scale = static_cast<float>(targetWidth) / static_cast<float>(src.width);
    const int targetHeight = std::max(1, static_cast<int>(std::round(src.height * scale)));

    Image out;
    out.width = targetWidth;
    out.height = targetHeight;
    out.data.resize(static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3U);

    for (int y = 0; y < targetHeight; ++y) {
        const float gy = (static_cast<float>(y) + 0.5f) / scale - 0.5f;
        int y0 = static_cast<int>(std::floor(gy));
        int y1 = std::min(y0 + 1, src.height - 1);
        const float dy = gy - static_cast<float>(y0);
        y0 = std::max(y0, 0);

        for (int x = 0; x < targetWidth; ++x) {
            const float gx = (static_cast<float>(x) + 0.5f) / scale - 0.5f;
            int x0 = static_cast<int>(std::floor(gx));
            int x1 = std::min(x0 + 1, src.width - 1);
            const float dx = gx - static_cast<float>(x0);
            x0 = std::max(x0, 0);

            for (int c = 0; c < 3; ++c) {
                const float v00 = src.data[(static_cast<size_t>(y0) * src.width + x0) * 3U + c];
                const float v01 = src.data[(static_cast<size_t>(y0) * src.width + x1) * 3U + c];
                const float v10 = src.data[(static_cast<size_t>(y1) * src.width + x0) * 3U + c];
                const float v11 = src.data[(static_cast<size_t>(y1) * src.width + x1) * 3U + c];

                const float v0 = v00 + (v01 - v00) * dx;
                const float v1 = v10 + (v11 - v10) * dx;
                out.data[(static_cast<size_t>(y) * targetWidth + x) * 3U + c] = v0 + (v1 - v0) * dy;
            }
        }
    }

    return out;
}

inline void computeMeanAndCovariance(
    const Image& img,
    std::array<double, 3>& mean,
    double cov[3][3]
) {
    mean = {0.0, 0.0, 0.0};
    const size_t count = img.data.size() / 3U;
    if (count == 0) {
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                cov[r][c] = 0.0;
            }
        }
        return;
    }

    for (size_t i = 0; i < count; ++i) {
        mean[0] += img.data[i * 3U + 0];
        mean[1] += img.data[i * 3U + 1];
        mean[2] += img.data[i * 3U + 2];
    }
    mean[0] /= static_cast<double>(count);
    mean[1] /= static_cast<double>(count);
    mean[2] /= static_cast<double>(count);

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            cov[r][c] = 0.0;
        }
    }

    for (size_t i = 0; i < count; ++i) {
        const double c0 = img.data[i * 3U + 0] - mean[0];
        const double c1 = img.data[i * 3U + 1] - mean[1];
        const double c2 = img.data[i * 3U + 2] - mean[2];

        cov[0][0] += c0 * c0;
        cov[0][1] += c0 * c1;
        cov[0][2] += c0 * c2;
        cov[1][0] += c1 * c0;
        cov[1][1] += c1 * c1;
        cov[1][2] += c1 * c2;
        cov[2][0] += c2 * c0;
        cov[2][1] += c2 * c1;
        cov[2][2] += c2 * c2;
    }

    const double denom = static_cast<double>(count > 1 ? (count - 1) : 1);
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            cov[r][c] /= denom;
        }
    }
}

inline void jacobiEigenDecomposition(double a[3][3], double eigenValues[3], double eigenVectors[3][3]) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            eigenVectors[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }

    constexpr int kMaxIter = 24;
    for (int iter = 0; iter < kMaxIter; ++iter) {
        int p = 0;
        int q = 1;
        double maxOff = std::fabs(a[0][1]);

        if (std::fabs(a[0][2]) > maxOff) {
            p = 0;
            q = 2;
            maxOff = std::fabs(a[0][2]);
        }
        if (std::fabs(a[1][2]) > maxOff) {
            p = 1;
            q = 2;
            maxOff = std::fabs(a[1][2]);
        }

        if (maxOff < 1e-12) {
            break;
        }

        const double app = a[p][p];
        const double aqq = a[q][q];
        const double apq = a[p][q];

        const double phi = 0.5 * std::atan2(2.0 * apq, aqq - app);
        const double c = std::cos(phi);
        const double s = std::sin(phi);

        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;

        for (int k = 0; k < 3; ++k) {
            if (k != p && k != q) {
                const double akp = a[k][p];
                const double akq = a[k][q];
                a[k][p] = a[p][k] = c * akp - s * akq;
                a[k][q] = a[q][k] = s * akp + c * akq;
            }
        }

        for (int k = 0; k < 3; ++k) {
            const double vip = eigenVectors[k][p];
            const double viq = eigenVectors[k][q];
            eigenVectors[k][p] = c * vip - s * viq;
            eigenVectors[k][q] = s * vip + c * viq;
        }
    }

    eigenValues[0] = a[0][0];
    eigenValues[1] = a[1][1];
    eigenValues[2] = a[2][2];
}

// Escala "s" de la interfaz de DStretch (por defecto 15, opciones 5..50).
constexpr double kDefaultDStretchScale = 15.0;

// Decorrelación al estilo DStretch: out = mu + k * V * diag(1/sqrt(lambda)) * V^T * (x - mu).
// Cada componente principal queda con desviación típica ABSOLUTA k (en las unidades del
// espacio de trabajo), no relativa a la imagen; la media se conserva.
inline void pcaDecorrelateAndStretch(Image& img, double k) {
    const size_t count = img.data.size() / 3U;
    if (count == 0) {
        return;
    }

    std::array<double, 3> mean{};
    double cov[3][3]{};
    computeMeanAndCovariance(img, mean, cov);

    double eigenValues[3]{};
    double eigenVectors[3][3]{};
    jacobiEigenDecomposition(cov, eigenValues, eigenVectors);

    constexpr double kEigenFloor = 1e-12;
    double gain[3]{};
    for (int i = 0; i < 3; ++i) {
        gain[i] = k / std::sqrt(std::max(std::fabs(eigenValues[i]), kEigenFloor));
    }

    double t[3][3]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double acc = 0.0;
            for (int i = 0; i < 3; ++i) {
                acc += eigenVectors[r][i] * gain[i] * eigenVectors[c][i];
            }
            t[r][c] = acc;
        }
    }

    for (size_t i = 0; i < count; ++i) {
        const double d0 = img.data[i * 3U + 0] - mean[0];
        const double d1 = img.data[i * 3U + 1] - mean[1];
        const double d2 = img.data[i * 3U + 2] - mean[2];
        for (int r = 0; r < 3; ++r) {
            img.data[i * 3U + static_cast<size_t>(r)] =
                static_cast<float>(t[r][0] * d0 + t[r][1] * d1 + t[r][2] * d2 + mean[r]);
        }
    }
}

// Matriz fija aplicada alrededor de la media (sin PCA): out = mu + m * (x - mu).
inline void applyFixedMatrix(Image& img, const double m[3][3]) {
    const size_t count = img.data.size() / 3U;
    if (count == 0) {
        return;
    }
    double mean[3]{0.0, 0.0, 0.0};
    for (size_t i = 0; i < count; ++i) {
        for (int c = 0; c < 3; ++c) {
            mean[c] += img.data[i * 3U + static_cast<size_t>(c)];
        }
    }
    for (double& v : mean) {
        v /= static_cast<double>(count);
    }
    for (size_t i = 0; i < count; ++i) {
        const double d0 = img.data[i * 3U + 0] - mean[0];
        const double d1 = img.data[i * 3U + 1] - mean[1];
        const double d2 = img.data[i * 3U + 2] - mean[2];
        for (int r = 0; r < 3; ++r) {
            img.data[i * 3U + static_cast<size_t>(r)] =
                static_cast<float>(m[r][0] * d0 + m[r][1] * d1 + m[r][2] * d2 + mean[r]);
        }
    }
}

inline Image allocateLike(const Image& src) {
    Image out;
    out.width = src.width;
    out.height = src.height;
    out.data.resize(src.data.size());
    return out;
}

inline double srgbToLinear(double c) {
    c = std::clamp(c, 0.0, 1.0);
    return c > 0.04045 ? std::pow((c + 0.055) / 1.055, 2.4) : c / 12.92;
}

inline double linearToSrgb(double c) {
    c = std::max(c, 0.0);
    return c > 0.0031308 ? (1.055 * std::pow(c, 1.0 / 2.4) - 0.055) : (12.92 * c);
}

inline double fLab(double t) {
    return t > 0.008856 ? std::cbrt(t) : (7.787 * t + 16.0 / 116.0);
}

inline double fLabInv(double t) {
    const double t3 = t * t * t;
    return t3 > 0.008856 ? t3 : (t - 16.0 / 116.0) / 7.787;
}

inline void rgbToYxx(const Image& rgb, Image& yxx, double yMul, double uMul, double vMul) {
    yxx = allocateLike(rgb);
    const size_t count = rgb.data.size() / 3U;
    for (size_t i = 0; i < count; ++i) {
        const double r = rgb.data[i * 3U + 0];
        const double g = rgb.data[i * 3U + 1];
        const double b = rgb.data[i * 3U + 2];

        const double y = 0.299 * r + 0.587 * g + 0.114 * b;
        const double u = yMul * (b - uMul * y);
        const double v = yMul * (r - vMul * y);

        yxx.data[i * 3U + 0] = static_cast<float>(y);
        yxx.data[i * 3U + 1] = static_cast<float>(u);
        yxx.data[i * 3U + 2] = static_cast<float>(v);
    }
}

inline void yxxToRgb(const Image& yxx, Image& rgb, double yMul, double uMul, double vMul) {
    rgb = allocateLike(yxx);
    const double safeYMul = std::fabs(yMul) < kEps ? 1.0 : yMul;
    const size_t count = yxx.data.size() / 3U;

    for (size_t i = 0; i < count; ++i) {
        const double y = yxx.data[i * 3U + 0];
        const double u = yxx.data[i * 3U + 1];
        const double v = yxx.data[i * 3U + 2];

        const double r = v / safeYMul + vMul * y;
        const double b = u / safeYMul + uMul * y;
        const double g = (y - 0.299 * r - 0.114 * b) / 0.587;

        rgb.data[i * 3U + 0] = static_cast<float>(r);
        rgb.data[i * 3U + 1] = static_cast<float>(g);
        rgb.data[i * 3U + 2] = static_cast<float>(b);
    }
}

inline void rgbToLxx(
    const Image& rgb,
    Image& lxx,
    double lxxmul1,
    double lxxmul2,
    double lxxmula,
    double lxxmulb
) {
    constexpr double d65Xn = 95.047;
    constexpr double d65Yn = 100.0;
    constexpr double d65Zn = 108.883;

    lxx = allocateLike(rgb);
    const size_t count = rgb.data.size() / 3U;

    const double safeMul1 = std::fabs(lxxmul1) < kEps ? 1.0 : lxxmul1;
    const double safeMul2 = std::fabs(lxxmul2) < kEps ? 1.0 : lxxmul2;

    for (size_t i = 0; i < count; ++i) {
        const double r = srgbToLinear(rgb.data[i * 3U + 0]);
        const double g = srgbToLinear(rgb.data[i * 3U + 1]);
        const double b = srgbToLinear(rgb.data[i * 3U + 2]);

        const double x = (0.4124 * r + 0.3576 * g + 0.1805 * b) * 100.0;
        const double y = (0.2126 * r + 0.7152 * g + 0.0722 * b) * 100.0;
        const double z = (0.0193 * r + 0.1192 * g + 0.9505 * b) * 100.0;

        const double fx = fLab(x / d65Xn);
        const double fy = fLab(y / d65Yn);
        const double fz = fLab(z / d65Zn);

        const double l = 116.0 * fy - 16.0;
        const double a = (1.0 / safeMul1) * 250.0 * (fx - lxxmula * fy);
        const double bb = (1.0 / safeMul2) * 100.0 * (lxxmulb * fy - fz);

        lxx.data[i * 3U + 0] = static_cast<float>(l);
        lxx.data[i * 3U + 1] = static_cast<float>(a);
        lxx.data[i * 3U + 2] = static_cast<float>(bb);
    }
}

inline void lxxToRgb(
    const Image& lxx,
    Image& rgb,
    double lxxmul1,
    double lxxmul2,
    double lxxmula,
    double lxxmulb
) {
    constexpr double d65Xn = 95.047;
    constexpr double d65Yn = 100.0;
    constexpr double d65Zn = 108.883;

    rgb = allocateLike(lxx);
    const size_t count = lxx.data.size() / 3U;

    for (size_t i = 0; i < count; ++i) {
        const double l = lxx.data[i * 3U + 0];
        const double a = lxx.data[i * 3U + 1];
        const double b = lxx.data[i * 3U + 2];

        // DStretch recorta f a [0, 1]: X, Y, Z nunca superan el blanco de referencia.
        const double fy0 = (l + 16.0) / 116.0;
        const double fx = std::clamp(lxxmul1 * a * 0.004 + lxxmula * fy0, 0.0, 1.0);
        const double fz = std::clamp(fy0 * lxxmulb - lxxmul2 * b * 0.01, 0.0, 1.0);
        const double fy = std::clamp(fy0, 0.0, 1.0);

        const double x = fLabInv(fx) * d65Xn / 100.0;
        const double y = fLabInv(fy) * d65Yn / 100.0;
        const double z = fLabInv(fz) * d65Zn / 100.0;

        const double rl = 3.2406 * x + -1.5372 * y + -0.4986 * z;
        const double gl = -0.9689 * x + 1.8758 * y + 0.0415 * z;
        const double bl = 0.0557 * x + -0.2040 * y + 1.0570 * z;

        rgb.data[i * 3U + 0] = static_cast<float>(linearToSrgb(rl));
        rgb.data[i * 3U + 1] = static_cast<float>(linearToSrgb(gl));
        rgb.data[i * 3U + 2] = static_cast<float>(linearToSrgb(bl));
    }
}

inline void clipImage(Image& img) {
    for (float& v : img.data) {
        v = clamp01(v);
    }
}

// YXX: k = 3*s en unidades 0..255 de DStretch -> 3*s/255 con nuestros datos en [0, 1].
inline Image applyYxxPcaStretch(
    const Image& rgb,
    double scale,
    const std::array<double, 3>& yxxScales
) {
    Image yxx;
    rgbToYxx(rgb, yxx, yxxScales[0], yxxScales[1], yxxScales[2]);
    pcaDecorrelateAndStretch(yxx, 3.0 * scale / 255.0);

    Image out;
    yxxToRgb(yxx, out, yxxScales[0], yxxScales[1], yxxScales[2]);
    clipImage(out);
    return out;
}

// LXX: k = 3*s/2 en unidades Lab (L en 0..100), igual que DStretch.
inline Image applyLxxPcaStretch(
    const Image& rgb,
    double scale,
    const std::array<double, 4>& lxxScales
) {
    Image lxx;
    rgbToLxx(rgb, lxx, lxxScales[0], lxxScales[1], lxxScales[2], lxxScales[3]);
    pcaDecorrelateAndStretch(lxx, 1.5 * scale);

    Image out;
    lxxToRgb(lxx, out, lxxScales[0], lxxScales[1], lxxScales[2], lxxScales[3]);
    clipImage(out);
    return out;
}

// RGB: decorrelación directa en RGB con k = 3*s (0..255) -> 3*s/255.
inline Image applyRgbPcaStretch(const Image& rgb, double scale) {
    Image out = rgb;
    pcaDecorrelateAndStretch(out, 3.0 * scale / 255.0);
    clipImage(out);
    return out;
}

// CRGB (falso color): matriz fija de DStretch escalada por s/10, sin PCA.
inline Image applyCrgbStretch(const Image& rgb, double scale) {
    static constexpr double kCrgb[3][3] = {
        {0.37, 0.34, 0.30},
        {-3.8, 7.7, -4.0},
        {-1.8, 0.22, 2.0},
    };
    double m[3][3]{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            m[r][c] = kCrgb[r][c] * scale / 10.0;
        }
    }
    Image out = rgb;
    applyFixedMatrix(out, m);
    clipImage(out);
    return out;
}

inline std::string toLowerAscii(std::string value) {
    for (char& ch : value) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return value;
}

// Pipeline completo sobre una imagen RGB float [0,1]: resize a targetWidth + PCA.
// `mode` debe venir en minúsculas ("yxx" | "lxx" | "crgb" | "rgb").
// `scale` es la escala "s" de DStretch (<= 0 -> 15, su valor por defecto).
inline Image processPipeline(
    const Image& image,
    int targetWidth,
    const std::string& mode,
    const std::vector<float>& factorsVec,
    double scale = kDefaultDStretchScale
) {
    const int desiredWidth = targetWidth > 0 ? targetWidth : 1980;
    const double stretchScale = (scale > 0.0 && std::isfinite(scale)) ? scale : kDefaultDStretchScale;

    Image resized = resizeBilinear(image, desiredWidth);

    if (mode == "crgb") {
        return applyCrgbStretch(resized, stretchScale);
    }
    if (mode == "rgb") {
        return applyRgbPcaStretch(resized, stretchScale);
    }

    if (mode == "lxx") {
        std::array<double, 4> lxxScales{1.0, 1.0, 1.0, 1.0};
        if (factorsVec.size() >= 4) {
            lxxScales = {factorsVec[0], factorsVec[1], factorsVec[2], factorsVec[3]};
        } else if (factorsVec.size() >= 3) {
            lxxScales = {factorsVec[0], factorsVec[0], factorsVec[1], factorsVec[2]};
        }
        return applyLxxPcaStretch(resized, stretchScale, lxxScales);
    }

    std::array<double, 3> yxxScales{1.0, 0.8, 0.4};
    if (factorsVec.size() >= 3) {
        yxxScales = {factorsVec[0], factorsVec[1], factorsVec[2]};
    }
    return applyYxxPcaStretch(resized, stretchScale, yxxScales);
}

} // namespace rockenhancer
