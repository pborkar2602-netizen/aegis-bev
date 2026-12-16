#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace aegis_bev {

// Dependency-free offscreen RGB HUD renderer writing standard P6 PPM frames, batch-encoded via
// `ffmpeg -i frame_%06d.ppm ... chaos_hud_demo.mp4`. Includes a tiny 5x7 bitmap font so every
// panel is labelled with live, measured numbers (no external font / image libraries).
class ChaosHudRenderer {
public:
    static constexpr int32_t kWidth = 1280;
    static constexpr int32_t kHeight = 720;

    static void fill_rect(std::vector<uint8_t>& canvas, int32_t x0, int32_t y0, int32_t w, int32_t h,
                          uint8_t r, uint8_t g, uint8_t b) {
        for (int32_t y = std::max(0, y0); y < std::min(kHeight, y0 + h); ++y) {
            for (int32_t x = std::max(0, x0); x < std::min(kWidth, x0 + w); ++x) {
                const size_t idx = (static_cast<size_t>(y) * kWidth + x) * 3;
                canvas[idx + 0] = r;
                canvas[idx + 1] = g;
                canvas[idx + 2] = b;
            }
        }
    }

    static const uint8_t* glyph(char c) {
        static const uint8_t kBlank[7] = {0, 0, 0, 0, 0, 0, 0};
        static const uint8_t kAlpha[26][7] = {
            {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11},{0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E},
            {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E},{0x1E,0x11,0x11,0x11,0x11,0x11,0x1E},
            {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F},{0x1F,0x10,0x10,0x1E,0x10,0x10,0x10},
            {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F},{0x11,0x11,0x11,0x1F,0x11,0x11,0x11},
            {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E},{0x07,0x02,0x02,0x02,0x02,0x12,0x0C},
            {0x11,0x12,0x14,0x18,0x14,0x12,0x11},{0x10,0x10,0x10,0x10,0x10,0x10,0x1F},
            {0x11,0x1B,0x15,0x15,0x11,0x11,0x11},{0x11,0x11,0x19,0x15,0x13,0x11,0x11},
            {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E},{0x1E,0x11,0x11,0x1E,0x10,0x10,0x10},
            {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D},{0x1E,0x11,0x11,0x1E,0x14,0x12,0x11},
            {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E},{0x1F,0x04,0x04,0x04,0x04,0x04,0x04},
            {0x11,0x11,0x11,0x11,0x11,0x11,0x0E},{0x11,0x11,0x11,0x11,0x11,0x0A,0x04},
            {0x11,0x11,0x11,0x15,0x15,0x15,0x0A},{0x11,0x11,0x0A,0x04,0x0A,0x11,0x11},
            {0x11,0x11,0x11,0x0A,0x04,0x04,0x04},{0x1F,0x01,0x02,0x04,0x08,0x10,0x1F},
        };
        static const uint8_t kDigit[10][7] = {
            {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E},{0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
            {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F},{0x1F,0x02,0x04,0x02,0x01,0x11,0x0E},
            {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02},{0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
            {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E},{0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
            {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E},{0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
        };
        static const uint8_t kDot[7] = {0, 0, 0, 0, 0, 0x0C, 0x0C};
        static const uint8_t kColon[7] = {0, 0x0C, 0x0C, 0, 0x0C, 0x0C, 0};
        static const uint8_t kDash[7] = {0, 0, 0, 0x1F, 0, 0, 0};
        static const uint8_t kSlash[7] = {0, 0x01, 0x02, 0x04, 0x08, 0x10, 0};
        static const uint8_t kLPar[7] = {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02};
        static const uint8_t kRPar[7] = {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08};
        static const uint8_t kEq[7] = {0, 0, 0x1F, 0, 0x1F, 0, 0};
        static const uint8_t kPct[7] = {0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03};
        static const uint8_t kPlus[7] = {0, 0x04, 0x04, 0x1F, 0x04, 0x04, 0};
        static const uint8_t kGt[7] = {0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08};
        if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
        if (c >= 'A' && c <= 'Z') return kAlpha[c - 'A'];
        if (c >= '0' && c <= '9') return kDigit[c - '0'];
        switch (c) {
            case '.': return kDot;
            case ':': return kColon;
            case '-': return kDash;
            case '/': return kSlash;
            case '(': return kLPar;
            case ')': return kRPar;
            case '=': return kEq;
            case '%': return kPct;
            case '+': return kPlus;
            case '>': return kGt;
            default: return kBlank;
        }
    }

    // Draw text with a 1-px dark drop shadow; `scale` = pixel size of one font dot.
    static void draw_text(std::vector<uint8_t>& canvas, int32_t x, int32_t y, const std::string& s, int32_t scale,
                          uint8_t r, uint8_t g, uint8_t b) {
        for (int pass = 0; pass < 2; ++pass) {
            const int32_t off = (pass == 0) ? 1 : 0;
            const uint8_t cr = pass == 0 ? 0 : r, cg = pass == 0 ? 0 : g, cb = pass == 0 ? 0 : b;
            int32_t cx = x;
            for (char c : s) {
                const uint8_t* gl = glyph(c);
                for (int32_t row = 0; row < 7; ++row) {
                    for (int32_t col = 0; col < 5; ++col) {
                        if (gl[row] & (0x10 >> col)) {
                            fill_rect(canvas, cx + col * scale + off, y + row * scale + off, scale, scale, cr, cg, cb);
                        }
                    }
                }
                cx += 6 * scale;
            }
        }
    }

    // BEV grid convention: row index = +x (forward), col index = +y (left), both ascending.
    // Rendered robot-centric with forward = up and left = left, as a square inside the panel.
    static void render_bev_panel(
        std::vector<uint8_t>& canvas,
        int32_t ox,
        int32_t oy,
        int32_t pw,
        int32_t ph,
        const uint8_t* bev_cls_256x256,
        const uint8_t* observed_256x256 = nullptr
    ) {
        fill_rect(canvas, ox, oy, pw, ph, 16, 18, 24);
        const int32_t side = std::min(pw, ph) - 8;
        const int32_t sx0 = ox + (pw - side) / 2;
        const int32_t sy0 = oy + (ph - side) / 2;
        for (int32_t y = 0; y < side; ++y) {
            const int32_t gx_row = 255 - std::min(255, (y * 256) / side);   // forward up
            for (int32_t x = 0; x < side; ++x) {
                const int32_t gy_col = 255 - std::min(255, (x * 256) / side);  // left on the left
                const int32_t cell = gx_row * 256 + gy_col;
                const uint8_t cls = bev_cls_256x256[cell];
                uint8_t r = 30, g = 34, b = 42;
                if (cls == 0) { r = 34; g = 139; b = 90; }        // free / traversable
                else if (cls == 1) { r = 230; g = 165; b = 35; }  // rough / slope
                else if (cls == 2) { r = 220; g = 45; b = 55; }   // hazard / wall
                if (observed_256x256 != nullptr && observed_256x256[cell] == 0) {
                    r = static_cast<uint8_t>(r / 3); g = static_cast<uint8_t>(g / 3); b = static_cast<uint8_t>(b / 3);
                }
                const size_t idx = (static_cast<size_t>(sy0 + y) * kWidth + (sx0 + x)) * 3;
                canvas[idx + 0] = r;
                canvas[idx + 1] = g;
                canvas[idx + 2] = b;
            }
        }
        // Ego-vehicle marker at grid centre
        fill_rect(canvas, sx0 + side / 2 - 3, sy0 + side / 2 - 5, 6, 10, 240, 240, 240);
    }

    static void render_trust_panel(
        std::vector<uint8_t>& canvas,
        int32_t ox,
        int32_t oy,
        int32_t pw,
        int32_t ph,
        const float* cam_trust_256x256
    ) {
        fill_rect(canvas, ox, oy, pw, ph, 16, 18, 24);
        const int32_t side = std::min(pw, ph) - 8;
        const int32_t sx0 = ox + (pw - side) / 2;
        const int32_t sy0 = oy + (ph - side) / 2;
        for (int32_t y = 0; y < side; ++y) {
            const int32_t gx_row = 255 - std::min(255, (y * 256) / side);
            for (int32_t x = 0; x < side; ++x) {
                const int32_t gy_col = 255 - std::min(255, (x * 256) / side);
                const float w = std::min(1.0f, std::max(0.0f, cam_trust_256x256[gx_row * 256 + gy_col]));
                // low camera trust (LiDAR fallback) = deep blue, high camera trust = warm amber
                const uint8_t r = static_cast<uint8_t>(20.0f + 220.0f * w);
                const uint8_t g = static_cast<uint8_t>(40.0f + 160.0f * (1.0f - std::abs(w - 0.5f) * 2.0f));
                const uint8_t b = static_cast<uint8_t>(180.0f * (1.0f - w) + 40.0f);
                const size_t idx = (static_cast<size_t>(sy0 + y) * kWidth + (sx0 + x)) * 3;
                canvas[idx + 0] = r;
                canvas[idx + 1] = g;
                canvas[idx + 2] = b;
            }
        }
    }

    static bool write_ppm(const std::string& path, const std::vector<uint8_t>& canvas) {
        std::ofstream ofs(path, std::ios::binary);
        if (!ofs.is_open()) return false;
        ofs << "P6\n" << kWidth << " " << kHeight << "\n255\n";
        ofs.write(reinterpret_cast<const char*>(canvas.data()), static_cast<std::streamsize>(canvas.size()));
        return ofs.good();
    }
};

}  // namespace aegis_bev
