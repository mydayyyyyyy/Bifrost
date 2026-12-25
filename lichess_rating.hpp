#pragma once

#include <string>

namespace bifrost {

enum class TimeControlSpeed {
    UNKNOWN = 0,
    ULTRABULLET,
    BULLET,
    BLITZ,
    RAPID,
    CLASSICAL
};

const char* speed_to_str(TimeControlSpeed s);

// Classifies game speed according to Lichess formula: initial_seconds + 40 * increment_seconds
TimeControlSpeed classify_lichess_speed(int wtime_ms, int btime_ms, int winc_ms, int binc_ms);

struct LichessLiveRatings {
    int ultrabullet = 0;
    int bullet = 0;
    int blitz = 0;
    int rapid = 0;
    int classical = 0;

    int ultrabullet_games = 0;
    int bullet_games = 0;
    int blitz_games = 0;
    int rapid_games = 0;
    int classical_games = 0;

    bool has_any() const {
        return (bullet > 0 && bullet_games > 0) ||
               (blitz > 0 && blitz_games > 0) ||
               (rapid > 0 && rapid_games > 0) ||
               (classical > 0 && classical_games > 0) ||
               (ultrabullet > 0 && ultrabullet_games > 0);
    }

    int rating_for(TimeControlSpeed s) const;
};

struct OpponentInfo {
    std::string title;
    int elo = 0;
    bool is_computer = false;
    bool valid = false;
    std::string name;
};

OpponentInfo parse_uci_opponent(const std::string& raw_value);
bool parse_lichess_user_json(const std::string& json, LichessLiveRatings& out);
bool fetch_lichess_live_ratings(const std::string& username, LichessLiveRatings& out, std::string& status_msg);

} // namespace bifrost
