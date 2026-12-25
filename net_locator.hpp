#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace bifrost {

inline constexpr const char* DEFAULT_NETS_DIR          = "C:/Users/kygru/Documents/ChessBase/CompBase/Bifrost/Netze";
inline constexpr const char* DEFAULT_ONNX_FILE         = "BT3-768x15_fp16.onnx";
inline constexpr const char* FALLBACK_ONNX_FILE        = "C1-512-15.onnx";
inline constexpr const char* DEFAULT_NNUE_FILE         = "nn-1a298aa575a0.nnue";
inline constexpr const char* DEFAULT_REP_DIR           = "C:/Users/kygru/Documents/ChessBase/CompBase/Repertoire";
inline constexpr const char* DEFAULT_WHITE_PGN         = "basicrepweiss.pgn";
inline constexpr const char* DEFAULT_BLACK_PGN         = "basicrepschwarz.pgn";
inline constexpr const char* DEFAULT_SYZYGY_DIR        = "Y:/Syzygy";
inline constexpr const char* LEGACY_DEFAULT_SYZYGY_DIR = "C:/Users/kygru/Documents/ChessBase/CompBase/Syzygy";

struct ResolvedNets {
    std::string nets_dir;
    std::string onnx_path;
    std::string nnue_path;
};

inline std::string find_file_in_candidates(const std::string& filename_or_path,
                                           const std::vector<std::filesystem::path>& dirs) {
    namespace fs = std::filesystem;
    if (filename_or_path.empty() || filename_or_path == "<empty>" || filename_or_path == "None") {
        return "";
    }

    std::error_code ec;
    fs::path direct(filename_or_path);
    if (direct.is_absolute() && fs::exists(direct, ec)) {
        return direct.string();
    }
    if (fs::exists(direct, ec)) {
        return fs::absolute(direct, ec).string();
    }
    for (const auto& d : dirs) {
        if (d.empty()) continue;
        fs::path cand = d / direct.filename();
        if (fs::exists(cand, ec)) {
            return fs::absolute(cand, ec).string();
        }
    }
    return "";
}

inline ResolvedNets resolve_default_nets(const std::string& exe_dir,
                                         const std::string& custom_nets_dir,
                                         const std::string& weights_opt,
                                         const std::string& nnue_opt) {
    namespace fs = std::filesystem;
    std::error_code ec;
    std::vector<fs::path> search_dirs;

    if (!custom_nets_dir.empty()) search_dirs.emplace_back(custom_nets_dir);
    if (!exe_dir.empty()) {
        fs::path base(exe_dir);
        search_dirs.push_back(base / "Netze");
        search_dirs.push_back(base / ".." / "Netze");
        search_dirs.push_back(base / ".." / ".." / "Netze");
        search_dirs.push_back(base / ".." / ".." / ".." / "Netze");
    }
    search_dirs.emplace_back(DEFAULT_NETS_DIR);

    ResolvedNets out;
    for (const auto& d : search_dirs) {
        if (fs::exists(d, ec) && fs::is_directory(d, ec)) {
            out.nets_dir = fs::absolute(d, ec).string();
            break;
        }
    }

    const std::string target_onnx = weights_opt.empty() ? std::string(DEFAULT_ONNX_FILE) : weights_opt;
    const std::string target_nnue = nnue_opt.empty()    ? std::string(DEFAULT_NNUE_FILE) : nnue_opt;

    out.onnx_path = find_file_in_candidates(target_onnx, search_dirs);
    if (out.onnx_path.empty() && target_onnx == DEFAULT_ONNX_FILE) {
        out.onnx_path = find_file_in_candidates(FALLBACK_ONNX_FILE, search_dirs);
    }
    out.nnue_path = find_file_in_candidates(target_nnue, search_dirs);
    return out;
}

inline std::string resolve_repertoire_path(const std::string& exe_dir,
                                           const std::string& rep_dir,
                                           const std::string& file_opt) {
    namespace fs = std::filesystem;
    std::vector<fs::path> dirs;
    if (!rep_dir.empty()) dirs.emplace_back(rep_dir);
    if (!exe_dir.empty()) {
        fs::path base(exe_dir);
        dirs.push_back(base / "Repertoire");
        dirs.push_back(base / ".." / "Repertoire");
        dirs.push_back(base / ".." / ".." / "Repertoire");
        dirs.push_back(base / ".." / ".." / ".." / "Repertoire");
    }
    dirs.emplace_back(DEFAULT_REP_DIR);
    return find_file_in_candidates(file_opt, dirs);
}

inline std::string resolve_syzygy_path(const std::string& exe_dir,
                                       const std::string& custom_syzygy_opt) {
    namespace fs = std::filesystem;
    if (custom_syzygy_opt == "<empty>" || custom_syzygy_opt == "None") {
        return "";
    }
    if (custom_syzygy_opt.find(';') != std::string::npos) {
        return custom_syzygy_opt;
    }

    std::error_code ec;
    std::vector<fs::path> dirs;
    if (!custom_syzygy_opt.empty()) dirs.emplace_back(custom_syzygy_opt);
    if (!exe_dir.empty()) {
        fs::path base(exe_dir);
        dirs.push_back(base / "Syzygy");
        dirs.push_back(base / ".." / "Syzygy");
        dirs.push_back(base / ".." / ".." / "Syzygy");
        dirs.push_back(base / ".." / ".." / ".." / "Syzygy");
    }
    dirs.emplace_back(DEFAULT_SYZYGY_DIR);
    dirs.emplace_back(LEGACY_DEFAULT_SYZYGY_DIR);

    for (const auto& d : dirs) {
        if (!d.empty() && fs::exists(d, ec) && fs::is_directory(d, ec)) {
            return fs::absolute(d, ec).string();
        }
    }
    return custom_syzygy_opt;
}

} // namespace bifrost
