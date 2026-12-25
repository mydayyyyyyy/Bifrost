#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winhttp.h>
#endif

#include "bifrost/lichess_rating.hpp"
#include <algorithm>
#include <cctype>
#include <sstream>
#include <vector>

namespace bifrost {

const char* speed_to_str(TimeControlSpeed s) {
    switch (s) {
        case TimeControlSpeed::ULTRABULLET: return "ultrabullet";
        case TimeControlSpeed::BULLET:      return "bullet";
        case TimeControlSpeed::BLITZ:       return "blitz";
        case TimeControlSpeed::RAPID:       return "rapid";
        case TimeControlSpeed::CLASSICAL:   return "classical";
        default:                            return "unknown";
    }
}

TimeControlSpeed classify_lichess_speed(int wtime_ms, int btime_ms, int winc_ms, int binc_ms) {
    const int max_time_ms = std::max(wtime_ms, btime_ms);
    const int max_inc_ms  = std::max(winc_ms, binc_ms);
    if (max_time_ms <= 0 && max_inc_ms <= 0) {
        return TimeControlSpeed::UNKNOWN;
    }
    const int init_sec = (max_time_ms > 0) ? ((max_time_ms + 5000) / 1000) : 0;
    const int inc_sec  = (max_inc_ms > 0)  ? ((max_inc_ms + 400) / 1000)   : 0;
    const int est_sec  = init_sec + 40 * inc_sec;

    if (est_sec < 29)   return TimeControlSpeed::ULTRABULLET;
    if (est_sec < 179)  return TimeControlSpeed::BULLET;
    if (est_sec < 479)  return TimeControlSpeed::BLITZ;
    if (est_sec < 1499) return TimeControlSpeed::RAPID;
    return TimeControlSpeed::CLASSICAL;
}

int LichessLiveRatings::rating_for(TimeControlSpeed s) const {
    switch (s) {
        case TimeControlSpeed::ULTRABULLET:
            if (ultrabullet > 0 && ultrabullet_games > 0) return ultrabullet;
            if (bullet > 0 && bullet_games > 0) return bullet;
            break;
        case TimeControlSpeed::BULLET:
            if (bullet > 0 && bullet_games > 0) return bullet;
            break;
        case TimeControlSpeed::BLITZ:
            if (blitz > 0 && blitz_games > 0) return blitz;
            break;
        case TimeControlSpeed::RAPID:
            if (rapid > 0 && rapid_games > 0) return rapid;
            break;
        case TimeControlSpeed::CLASSICAL:
            if (classical > 0 && classical_games > 0) return classical;
            break;
        default:
            break;
    }
    if (blitz > 0 && blitz_games > 0) return blitz;
    if (bullet > 0 && bullet_games > 0) return bullet;
    if (rapid > 0 && rapid_games > 0) return rapid;
    if (classical > 0 && classical_games > 0) return classical;
    if (ultrabullet > 0 && ultrabullet_games > 0) return ultrabullet;
    return 0;
}

OpponentInfo parse_uci_opponent(const std::string& raw_value) {
    OpponentInfo info;
    if (raw_value.empty() || raw_value == "<empty>" || raw_value == "None") {
        return info;
    }

    std::istringstream iss(raw_value);
    std::vector<std::string> toks;
    std::string t;
    while (iss >> t) {
        toks.push_back(t);
    }
    if (toks.empty()) return info;

    auto try_parse_elo = [](const std::string& s, int& out_elo) -> bool {
        if (s.empty() || s.size() > 5) return false;
        for (unsigned char c : s) {
            if (!std::isdigit(c)) return false;
        }
        int v = std::stoi(s);
        if (v >= 100 && v <= 5000) {
            out_elo = v;
            return true;
        }
        return false;
    };

    int type_idx = -1;
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string low = toks[i];
        for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (low == "computer" || low == "human") {
            type_idx = static_cast<int>(i);
            info.is_computer = (low == "computer");
            break;
        }
    }

    if (type_idx >= 2) {
        info.title = (toks[0] == "none") ? "" : toks[0];
        (void)try_parse_elo(toks[static_cast<size_t>(type_idx - 1)], info.elo);
        for (size_t j = static_cast<size_t>(type_idx + 1); j < toks.size(); ++j) {
            if (!info.name.empty()) info.name += " ";
            info.name += toks[j];
        }
        info.valid = !info.name.empty() || info.elo > 0;
        return info;
    }

    for (size_t i = 0; i < toks.size(); ++i) {
        if (info.elo == 0 && try_parse_elo(toks[i], info.elo)) {
            continue;
        }
        if (i == 0 && (toks[i] == "BOT" || toks[i] == "GM" || toks[i] == "IM" || toks[i] == "FM" || toks[i] == "none")) {
            info.title = (toks[i] == "none") ? "" : toks[i];
            continue;
        }
        if (!info.name.empty()) info.name += " ";
        info.name += toks[i];
    }
    info.valid = (info.elo > 0 || !info.name.empty());
    return info;
}

namespace {

bool extract_int_field(const std::string& obj, const std::string& field_name, int& out_val) {
    const std::string needle = "\"" + field_name + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    while (pos < obj.size() && (std::isspace(static_cast<unsigned char>(obj[pos])) || obj[pos] == ':')) {
        ++pos;
    }
    if (pos >= obj.size()) return false;
    bool neg = false;
    if (obj[pos] == '-') {
        neg = true;
        ++pos;
    }
    if (pos >= obj.size() || !std::isdigit(static_cast<unsigned char>(obj[pos]))) return false;
    int val = 0;
    while (pos < obj.size() && std::isdigit(static_cast<unsigned char>(obj[pos]))) {
        val = val * 10 + (obj[pos] - '0');
        ++pos;
    }
    out_val = neg ? -val : val;
    return true;
}

void extract_perf_category(const std::string& perfs_sub, const std::string& cat,
                           int& out_rating, int& out_games) {
    const std::string needle = "\"" + cat + "\"";
    size_t pos = perfs_sub.find(needle);
    if (pos == std::string::npos) return;
    size_t brace_open = perfs_sub.find('{', pos + needle.size());
    if (brace_open == std::string::npos) return;

    int depth = 0;
    size_t brace_close = std::string::npos;
    for (size_t i = brace_open; i < perfs_sub.size(); ++i) {
        if (perfs_sub[i] == '{') ++depth;
        else if (perfs_sub[i] == '}') {
            --depth;
            if (depth == 0) {
                brace_close = i;
                break;
            }
        }
    }
    if (brace_close == std::string::npos || brace_close <= brace_open) return;

    const std::string block = perfs_sub.substr(brace_open, brace_close - brace_open + 1);
    int r = 0, g = -1;
    if (extract_int_field(block, "rating", r)) {
        out_rating = r;
        if (extract_int_field(block, "games", g)) {
            out_games = g;
        } else {
            out_games = 1;
        }
    }
}

} // namespace

bool parse_lichess_user_json(const std::string& json, LichessLiveRatings& out) {
    out = LichessLiveRatings{};
    size_t perfs_pos = json.find("\"perfs\"");
    if (perfs_pos == std::string::npos) return false;
    const std::string sub = json.substr(perfs_pos);

    extract_perf_category(sub, "ultraBullet", out.ultrabullet, out.ultrabullet_games);
    if (out.ultrabullet == 0) {
        extract_perf_category(sub, "ultrabullet", out.ultrabullet, out.ultrabullet_games);
    }
    extract_perf_category(sub, "bullet",    out.bullet,    out.bullet_games);
    extract_perf_category(sub, "blitz",     out.blitz,     out.blitz_games);
    extract_perf_category(sub, "rapid",     out.rapid,     out.rapid_games);
    extract_perf_category(sub, "classical", out.classical, out.classical_games);

    return out.has_any() || out.bullet > 0 || out.blitz > 0;
}

bool fetch_lichess_live_ratings(const std::string& username, LichessLiveRatings& out, std::string& status_msg) {
    if (username.empty() || username == "<empty>" || username == "None") {
        status_msg = "LichessUser is empty.";
        return false;
    }

#ifdef _WIN32
    std::wstring wpath = L"/api/user/";
    for (unsigned char c : username) {
        if (std::isalnum(c) || c == '-' || c == '_') {
            wpath.push_back(static_cast<wchar_t>(c));
        }
    }

    HINTERNET hSession = WinHttpOpen(L"BifrostChessEngine/0.5.7",
                                     WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                                     WINHTTP_NO_PROXY_NAME,
                                     WINHTTP_NO_PROXY_BYPASS, 0);
    if (!hSession) {
        status_msg = "WinHttpOpen failed.";
        return false;
    }
    WinHttpSetTimeouts(hSession, 700, 700, 700, 700);

    HINTERNET hConnect = WinHttpConnect(hSession, L"lichess.org", INTERNET_DEFAULT_HTTPS_PORT, 0);
    if (!hConnect) {
        WinHttpCloseHandle(hSession);
        status_msg = "WinHttpConnect(lichess.org) failed.";
        return false;
    }

    LPCWSTR acceptTypes[] = {L"application/json", nullptr};
    HINTERNET hRequest = WinHttpOpenRequest(hConnect, L"GET", wpath.c_str(),
                                            nullptr, WINHTTP_NO_REFERER,
                                            acceptTypes, WINHTTP_FLAG_SECURE);
    if (!hRequest) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        status_msg = "WinHttpOpenRequest failed.";
        return false;
    }

    BOOL ok = WinHttpSendRequest(hRequest, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
                                 WINHTTP_NO_REQUEST_DATA, 0, 0, 0);
    if (ok) ok = WinHttpReceiveResponse(hRequest, nullptr);

    std::string body;
    if (ok) {
        DWORD statusCode = 0;
        DWORD statusSize = sizeof(statusCode);
        WinHttpQueryHeaders(hRequest,
                            WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX,
                            &statusCode, &statusSize, WINHTTP_NO_HEADER_INDEX);
        if (statusCode == 200) {
            DWORD avail = 0;
            while (WinHttpQueryDataAvailable(hRequest, &avail) && avail > 0 && body.size() < 65536) {
                const DWORD to_read = std::min<DWORD>(avail, 8192);
                std::string chunk(to_read, '\0');
                DWORD readBytes = 0;
                if (!WinHttpReadData(hRequest, chunk.data(), to_read, &readBytes) || readBytes == 0) {
                    break;
                }
                chunk.resize(readBytes);
                body += chunk;
            }
        } else {
            status_msg = "Lichess API returned HTTP " + std::to_string(statusCode) + " for user '" + username + "'.";
        }
    } else {
        status_msg = "Lichess API HTTPS request timed out or failed.";
    }

    WinHttpCloseHandle(hRequest);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);

    if (body.empty()) return false;
    if (parse_lichess_user_json(body, out)) {
        status_msg = "Fetched live Lichess ratings for '" + username +
                     "' (bullet=" + std::to_string(out.bullet) +
                     ", blitz=" + std::to_string(out.blitz) + ").";
        return true;
    }
    status_msg = "Failed to parse Lichess JSON response for '" + username + "'.";
    return false;
#else
    (void)out;
    status_msg = "Live WinHTTP Lichess fetch only active on Windows builds; use SelfElo option on Linux.";
    return false;
#endif
}

} // namespace bifrost
