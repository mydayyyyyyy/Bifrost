#include "bifrost/board.hpp"
#include "bifrost/ceres_encoder.hpp"
#include "bifrost/evaluator.hpp"
#include "bifrost/lichess_rating.hpp"
#include "bifrost/logger.hpp"
#include "bifrost/mcgs.hpp"
#include "bifrost/net_locator.hpp"
#include "bifrost/pgn_book.hpp"
#include "bifrost/sf_nnue_bridge.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>

namespace {

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

bool parse_bool(const std::string& v) {
    return v == "true" || v == "True" || v == "TRUE" || v == "1";
}

} // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    using namespace bifrost;
    init_attack_tables();
    init_policy_tables();

    std::string exe_dir;
    if (argc > 0 && argv[0]) {
        std::error_code ec;
        auto p = std::filesystem::absolute(argv[0], ec);
        if (!ec) exe_dir = p.parent_path().string();
    }

    std::string nets_dir     = DEFAULT_NETS_DIR;
    std::string weights_file = DEFAULT_ONNX_FILE;
    std::string nnue_file    = DEFAULT_NNUE_FILE;
    std::string syzygy_path  = DEFAULT_SYZYGY_DIR;
    std::string backend      = "DirectML";

    bool own_book               = true;
    bool ponder_enabled         = false;
    bool dynamic_book_by_elo    = true;
    std::string lichess_user    = "BifrostEngine";
    int configured_self_elo     = 0;
    int uci_rating_adv          = 0;
    bool has_uci_rating_adv     = false;
    OpponentInfo opp_info{};
    LichessLiveRatings live_ratings{};
    bool have_live_ratings      = false;
    std::chrono::steady_clock::time_point last_live_fetch{};

    std::string rep_dir      = DEFAULT_REP_DIR;
    std::string white_pgn    = DEFAULT_WHITE_PGN;
    std::string black_pgn    = DEFAULT_BLACK_PGN;

    bool enable_log          = true;
    std::string log_file     = "bifrost_v0.5.7.log";

    Evaluator evaluator;
    SfNnueBridge nnue_bridge;
    PgnRepertoireBook pgn_book;
    DecisionLogger logger;

    auto update_logger = [&]() {
        std::filesystem::path lp(log_file);
        if (lp.is_relative() && !exe_dir.empty()) {
            lp = std::filesystem::path(exe_dir) / lp;
        }
        logger.configure(enable_log, lp.string());
    };
    update_logger();

    auto refresh_live_ratings = [&](bool force, bool verbose) {
        if (!dynamic_book_by_elo || configured_self_elo > 0) return;
        if (lichess_user.empty() || lichess_user == "<empty>" || lichess_user == "None") return;
        auto now = std::chrono::steady_clock::now();
        if (!force && have_live_ratings) {
            auto sec = std::chrono::duration_cast<std::chrono::seconds>(now - last_live_fetch).count();
            if (sec < 25) return;
        }
        last_live_fetch = now;
        LichessLiveRatings fetched{};
        std::string msg;
        if (fetch_lichess_live_ratings(lichess_user, fetched, msg)) {
            live_ratings = fetched;
            have_live_ratings = true;
            if (verbose) {
                std::cout << "info string [Bifrost LiveElo] " << msg << std::endl;
            }
        } else if (verbose && !msg.empty()) {
            std::cout << "info string [Bifrost LiveElo] " << msg << std::endl;
        }
    };

    auto reload_books = [&](bool verbose) {
        std::string w_path = resolve_repertoire_path(exe_dir, rep_dir, white_pgn);
        std::string b_path = resolve_repertoire_path(exe_dir, rep_dir, black_pgn);
        std::string w_msg, b_msg;
        pgn_book.load_file(w_path, WHITE, w_msg);
        pgn_book.load_file(b_path, BLACK, b_msg);
        if (verbose) {
            std::cout << "info string " << w_msg << "\n"
                      << "info string " << b_msg << std::endl;
        }
    };

    auto reload_syzygy = [&](bool verbose) {
        std::string resolved_tb = resolve_syzygy_path(exe_dir, syzygy_path);
        std::string tb_msg;
        nnue_bridge.init_syzygy(resolved_tb, tb_msg);
        if (verbose) {
            std::cout << "info string " << tb_msg << std::endl;
        }
    };

    auto reload_all_nets = [&](bool verbose) {
        ResolvedNets res = resolve_default_nets(exe_dir, nets_dir, weights_file, nnue_file);
        std::string gpu_msg, nnue_msg;
        evaluator.load_weights(res.onnx_path, backend, gpu_msg);
        nnue_bridge.load_network(res.nnue_path, nnue_msg);
        if (verbose) {
            std::cout << "info string " << gpu_msg << "\n"
                      << "info string " << nnue_msg << std::endl;
        }
    };

    bool resources_initialized = false;
    auto ensure_initialized = [&](bool verbose) {
        if (!resources_initialized) {
            reload_all_nets(verbose);
            reload_syzygy(verbose);
            reload_books(verbose);
            resources_initialized = true;
        }
    };

    SearchConfig cfg;
    McgsEngine engine(evaluator, nnue_bridge, logger);
    PositionHistory pos_history;
    pos_history.reset_startpos();

    std::mutex worker_mtx;
    std::condition_variable worker_cv;
    bool worker_busy = false;
    bool worker_has_job = false;
    bool worker_exit = false;
    PositionHistory pending_snap;
    SearchLimits pending_lim{};

    std::thread search_thread([&]() {
        while (true) {
            PositionHistory snap;
            SearchLimits lim;
            {
                std::unique_lock<std::mutex> lk(worker_mtx);
                worker_cv.wait(lk, [&]() { return worker_exit || worker_has_job; });
                if (worker_exit) return;
                snap = std::move(pending_snap);
                lim = pending_lim;
                worker_has_job = false;
                worker_busy = true;
            }
            engine.search(snap, lim, true);
            {
                std::lock_guard<std::mutex> lk(worker_mtx);
                worker_busy = false;
            }
            worker_cv.notify_all();
        }
    });

    auto join_search = [&]() {
        std::unique_lock<std::mutex> lk(worker_mtx);
        worker_cv.wait(lk, [&]() { return !worker_busy && !worker_has_job; });
    };

    std::string line;
    while (std::getline(std::cin, line)) {
        line = trim(line);
        if (line.empty()) continue;

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "uci") {
            std::cout << "id name Bifrost 0.5.7\n"
                      << "id author Kim & Gemini\n"
                      << "option name Threads type spin default 1 min 1 max 32\n"
                      << "option name ScoutThreads type spin default 10 min 1 max 32\n"
                      << "option name ScoutDepth type spin default 9 min 2 max 14\n"
                      << "option name Ponder type check default false\n"
                      << "option name MultiPV type spin default 1 min 1 max 16\n"
                      << "option name Contempt type spin default 12 min -50 max 50\n"
                      << "option name AnalyzeContempt type check default false\n"
                      << "option name AdaptiveBatch type check default true\n"
                      << "option name MoveOverhead type spin default 30 min 0 max 1000\n"
                      << "option name WeightsFile type string default " << DEFAULT_ONNX_FILE << "\n"
                      << "option name NnueFile type string default " << DEFAULT_NNUE_FILE << "\n"
                      << "option name SyzygyPath type string default " << DEFAULT_SYZYGY_DIR << "\n"
                      << "option name Syzygy50MoveRule type check default true\n"
                      << "option name OwnBook type check default true\n"
                      << "option name SoftBook type check default false\n"
                      << "option name DynamicBookByElo type check default true\n"
                      << "option name LichessUser type string default BifrostEngine\n"
                      << "option name SelfElo type spin default 0 min 0 max 4000\n"
                      << "option name UCI_Opponent type string default <empty>\n"
                      << "option name UCI_RatingAdv type spin default 0 min -3000 max 3000\n"
                      << "option name AlekhineG6Bias type check default true\n"
                      << "option name StyleToleranceCp type spin default 30 min 0 max 80\n"
                      << "option name Clear Hash type button\n"
                      << "uciok" << std::endl;
        } else if (cmd == "isready") {
            ensure_initialized(true);
            std::cout << "readyok" << std::endl;
        } else if (cmd == "ucinewgame") {
            engine.request_stop();
            join_search();
            engine.clear_graph();
            evaluator.clear_cache();
            pos_history.reset_startpos();
            ensure_initialized(false);
            refresh_live_ratings(false, true);
            logger.log_game_header(evaluator.active_backend_name(), nnue_bridge.active_name());
        } else if (cmd == "setoption") {
            engine.request_stop();
            join_search();

            std::string tok, opt_name, opt_val;
            bool reading_name = false;
            while (iss >> tok) {
                if (tok == "name" && opt_name.empty()) {
                    reading_name = true;
                    continue;
                }
                if (tok == "value") {
                    reading_name = false;
                    std::string rest;
                    std::getline(iss, rest);
                    opt_val = trim(rest);
                    break;
                }
                if (reading_name) {
                    if (!opt_name.empty()) opt_name += " ";
                    opt_name += tok;
                }
            }

            if (opt_name == "Clear Hash") {
                engine.clear_graph();
                evaluator.clear_cache();
            } else if (opt_name == "NetsDir") {
                nets_dir = opt_val;
                reload_all_nets(true);
                resources_initialized = true;
            } else if (opt_name == "WeightsFile") {
                weights_file = opt_val;
                ResolvedNets res = resolve_default_nets(exe_dir, nets_dir, weights_file, nnue_file);
                std::string msg;
                evaluator.load_weights(res.onnx_path, backend, msg);
                std::cout << "info string " << msg << std::endl;
            } else if (opt_name == "NnueFile") {
                nnue_file = opt_val;
                ResolvedNets res = resolve_default_nets(exe_dir, nets_dir, weights_file, nnue_file);
                std::string msg;
                nnue_bridge.load_network(res.nnue_path, msg);
                std::cout << "info string " << msg << std::endl;
            } else if (opt_name == "Backend") {
                backend = opt_val;
                if (resources_initialized) {
                    ResolvedNets res = resolve_default_nets(exe_dir, nets_dir, weights_file, nnue_file);
                    std::string msg;
                    evaluator.load_weights(res.onnx_path, backend, msg);
                    std::cout << "info string " << msg << std::endl;
                }
            } else if (opt_name == "Lc0InputFormat") {
                if (opt_val == "Classical") evaluator.set_lc0_input_mode(Lc0InputMode::CLASSICAL);
                else if (opt_val == "CanonicalHectoplies") evaluator.set_lc0_input_mode(Lc0InputMode::CANONICAL_HECTOPLIES);
                else evaluator.set_lc0_input_mode(Lc0InputMode::CANONICAL_V2);
            } else if (opt_name == "PolicyTemp") {
                evaluator.set_policy_temperature(std::stof(opt_val));
            } else if (opt_name == "NnCacheEntries") {
                evaluator.set_cache_capacity(static_cast<size_t>(std::max(0, std::stoi(opt_val))));
            } else if (opt_name == "SyzygyPath") {
                syzygy_path = opt_val;
                cfg.use_syzygy = !(syzygy_path.empty() || syzygy_path == "<empty>" || syzygy_path == "None");
                engine.update_config(cfg);
                reload_syzygy(true);
            } else if (opt_name == "Syzygy50MoveRule") {
                cfg.syzygy_50_move_rule = parse_bool(opt_val);
                engine.update_config(cfg);
            } else if (opt_name == "MultiPV") {
                cfg.multi_pv = std::clamp(std::stoi(opt_val), 1, 16);
                engine.update_config(cfg);
            } else if (opt_name == "Contempt") {
                cfg.contempt_cp = std::clamp(std::stoi(opt_val), -50, 50);
                engine.update_config(cfg);
            } else if (opt_name == "AnalyzeContempt") {
                cfg.analyze_contempt = parse_bool(opt_val);
                engine.update_config(cfg);
            } else if (opt_name == "AdaptiveBatch") {
                cfg.adaptive_batch = parse_bool(opt_val);
                engine.update_config(cfg);
            } else if (opt_name == "RootFpuReduction") {
                cfg.root_fpu_reduction = std::clamp(std::stof(opt_val), 0.0f, 1.0f);
                engine.update_config(cfg);
            } else if (opt_name == "RootCpuctMult") {
                cfg.root_cpuct_mult = std::clamp(std::stof(opt_val), 0.5f, 2.5f);
                engine.update_config(cfg);
            } else if (opt_name == "RootPolicyTemp") {
                cfg.root_policy_temp = std::clamp(std::stof(opt_val), 0.5f, 2.0f);
                engine.update_config(cfg);
            } else if (opt_name == "OwnBook") {
                own_book = parse_bool(opt_val);
            } else if (opt_name == "SoftBook") {
                cfg.soft_book = parse_bool(opt_val);
                engine.update_config(cfg);
            } else if (opt_name == "DynamicBookByElo") {
                dynamic_book_by_elo = parse_bool(opt_val);
            } else if (opt_name == "LichessUser") {
                lichess_user = opt_val;
                have_live_ratings = false;
                refresh_live_ratings(true, true);
            } else if (opt_name == "SelfElo") {
                configured_self_elo = std::clamp(std::stoi(opt_val), 0, 4000);
            } else if (opt_name == "UCI_Opponent") {
                opp_info = parse_uci_opponent(opt_val);
                if (opp_info.valid) {
                    refresh_live_ratings(false, true);
                    std::cout << "info string [Bifrost Opponent] " << (opp_info.name.empty() ? "unknown" : opp_info.name)
                              << " (elo=" << opp_info.elo
                              << ", type=" << (opp_info.is_computer ? "computer" : "human") << ")" << std::endl;
                }
            } else if (opt_name == "UCI_RatingAdv") {
                uci_rating_adv = std::clamp(std::stoi(opt_val), -3000, 3000);
                has_uci_rating_adv = true;
            } else if (opt_name == "AlekhineG6Bias") {
                cfg.alekhine_g6_bias = parse_bool(opt_val);
                engine.update_config(cfg);
            } else if (opt_name == "StyleToleranceCp") {
                cfg.style_tolerance_cp = std::clamp(std::stoi(opt_val), 0, 80);
                engine.update_config(cfg);
            } else if (opt_name == "Ponder") {
                ponder_enabled = parse_bool(opt_val);
                (void)ponder_enabled;
            } else if (opt_name == "RepertoireDir") {
                rep_dir = opt_val;
                reload_books(true);
            } else if (opt_name == "WhiteRepertoire") {
                white_pgn = opt_val;
                std::string msg;
                pgn_book.load_file(resolve_repertoire_path(exe_dir, rep_dir, white_pgn), WHITE, msg);
                std::cout << "info string " << msg << std::endl;
            } else if (opt_name == "BlackRepertoire") {
                black_pgn = opt_val;
                std::string msg;
                pgn_book.load_file(resolve_repertoire_path(exe_dir, rep_dir, black_pgn), BLACK, msg);
                std::cout << "info string " << msg << std::endl;
            } else if (opt_name == "EnableLog") {
                enable_log = parse_bool(opt_val);
                update_logger();
            } else if (opt_name == "LogFile") {
                log_file = opt_val;
                update_logger();
            } else if (opt_name == "Threads") {
                cfg.search_threads = std::max(1, std::stoi(opt_val));
                engine.update_config(cfg);
            } else if (opt_name == "ScoutThreads") {
                cfg.scout_threads = std::clamp(std::stoi(opt_val), 1, 32);
                engine.update_config(cfg);
            } else if (opt_name == "BatchSize") {
                cfg.batch_size = std::max(1, std::stoi(opt_val));
                engine.update_config(cfg);
            } else if (opt_name == "EnableCpuScout") {
                cfg.enable_cpu_scout = parse_bool(opt_val);
                engine.update_config(cfg);
            } else if (opt_name == "SubgraphReuse") {
                cfg.subgraph_reuse = parse_bool(opt_val);
                engine.update_config(cfg);
            } else if (opt_name == "ScoutDepth") {
                cfg.scout_depth = std::clamp(std::stoi(opt_val), 2, 14);
                engine.update_config(cfg);
            } else if (opt_name == "RefutationMarginCp") {
                cfg.refutation_margin_cp = std::max(50, std::stoi(opt_val));
                engine.update_config(cfg);
            } else if (opt_name == "UncertaintyTrigger") {
                cfg.uncertainty_trigger = std::stof(opt_val);
                engine.update_config(cfg);
            } else if (opt_name == "MlhWeight") {
                cfg.mlh_weight = std::max(0.0f, std::stof(opt_val));
                engine.update_config(cfg);
            } else if (opt_name == "FpuReduction") {
                cfg.fpu_reduction = std::clamp(std::stof(opt_val), 0.0f, 1.0f);
                engine.update_config(cfg);
            } else if (opt_name == "LcbStdevs") {
                cfg.lcb_stdevs = std::clamp(std::stof(opt_val), 0.0f, 5.0f);
                engine.update_config(cfg);
            } else if (opt_name == "LcbMinVisitRatio") {
                cfg.lcb_min_visit_ratio = std::clamp(std::stof(opt_val), 0.05f, 0.95f);
                engine.update_config(cfg);
            } else if (opt_name == "MoveOverhead") {
                cfg.move_overhead_ms = std::max(0, std::stoi(opt_val));
                engine.update_config(cfg);
            } else if (opt_name == "Cpuct") {
                cfg.cpuct = std::stof(opt_val);
                engine.update_config(cfg);
            }
        } else if (cmd == "position") {
            engine.request_stop();
            join_search();

            std::string sub;
            iss >> sub;
            if (sub == "startpos") {
                pos_history.reset_startpos();
                iss >> sub;
            } else if (sub == "fen") {
                std::string fen, tok;
                while (iss >> tok) {
                    if (tok == "moves") {
                        sub = "moves";
                        break;
                    }
                    if (!fen.empty()) fen += " ";
                    fen += tok;
                }
                if (!pos_history.reset_fen(fen)) {
                    std::cout << "info string Invalid FEN ignored" << std::endl;
                    pos_history.reset_startpos();
                }
            }

            if (sub == "moves") {
                std::string mv_str;
                while (iss >> mv_str) {
                    Move m = pos_history.current().parse_uci_move(mv_str);
                    if (!m.is_none()) pos_history.push_move(m);
                }
            }
        } else if (cmd == "go") {
            ensure_initialized(false);
            engine.request_stop();
            join_search();

            SearchLimits lim;
            std::string tok;
            while (iss >> tok) {
                if (tok == "movetime") iss >> lim.movetime_ms;
                else if (tok == "wtime") iss >> lim.wtime_ms;
                else if (tok == "btime") iss >> lim.btime_ms;
                else if (tok == "winc") iss >> lim.winc_ms;
                else if (tok == "binc") iss >> lim.binc_ms;
                else if (tok == "movestogo") iss >> lim.movestogo;
                else if (tok == "nodes") iss >> lim.max_nodes;
                else if (tok == "depth") iss >> lim.max_depth;
                else if (tok == "infinite") lim.infinite = true;
                else if (tok == "ponder") lim.ponder = true;
            }
            if (!lim.infinite && lim.movetime_ms == 0 && lim.wtime_ms == 0 &&
                lim.btime_ms == 0 && lim.max_nodes == 0 && lim.max_depth == 0) {
                lim.movetime_ms = 1000;
            }

            if (own_book && !lim.infinite && cfg.multi_pv <= 1) {
                const Board& cur_b = pos_history.current();
                const TimeControlSpeed tc_speed = classify_lichess_speed(lim.wtime_ms, lim.btime_ms, lim.winc_ms, lim.binc_ms);
                int eff_self_elo = 0;
                std::string self_src = "none";

                if (configured_self_elo > 0) {
                    eff_self_elo = configured_self_elo;
                    self_src = "SelfElo";
                } else if (has_uci_rating_adv && opp_info.elo > 0) {
                    eff_self_elo = opp_info.elo + uci_rating_adv;
                    self_src = "RatingAdv";
                } else {
                    if (!have_live_ratings && dynamic_book_by_elo && opp_info.elo > 0 && cur_b.fullmove_number() <= 4) {
                        refresh_live_ratings(true, true);
                    }
                    if (have_live_ratings) {
                        eff_self_elo = live_ratings.rating_for(tc_speed);
                        self_src = std::string("live:") + speed_to_str(tc_speed);
                    }
                }

                const bool solid_white = dynamic_book_by_elo &&
                                         (cur_b.side_to_move() == WHITE) &&
                                         (opp_info.elo > 0) &&
                                         (eff_self_elo > 0) &&
                                         (opp_info.elo >= eff_self_elo);

                std::string prof_note;
                if (dynamic_book_by_elo && opp_info.elo > 0 && eff_self_elo > 0) {
                    prof_note = std::string(solid_white ? "SOLID" : "FULL") +
                                " Self=" + std::to_string(eff_self_elo) + "[" + self_src + "]" +
                                " vs Opp=" + std::to_string(opp_info.elo);
                    if (!opp_info.name.empty()) prof_note += "[" + opp_info.name + "]";
                }

                Move book_mv{};
                int bw = 0, btw = 0;
                if (pgn_book.probe(cur_b, book_mv, bw, btw, solid_white)) {
                    if (cfg.soft_book) {
                        lim.preferred_moves.push_back(book_mv);
                        std::cout << "info string [Bifrost SoftBook] Guiding search with repertoire move: "
                                  << book_mv.to_uci() << " (tol=" << cfg.style_tolerance_cp << "cp";
                        if (!prof_note.empty()) std::cout << ", " << prof_note;
                        std::cout << ")" << std::endl;
                    } else if (!lim.ponder) {
                        MoveDecisionLog b_log;
                        b_log.move_number = cur_b.fullmove_number();
                        b_log.stm = cur_b.side_to_move();
                        b_log.fen = cur_b.to_fen();
                        b_log.book_hit = true;
                        b_log.book_weight = bw;
                        b_log.book_total_weight = btw;
                        b_log.book_profile_note = prof_note;
                        b_log.chosen_move = book_mv;
                        logger.log_move(b_log);

                        std::cout << "info string [Bifrost Book] Repertoire hit: " << book_mv.to_uci()
                                  << " (weight=" << bw << "/" << btw;
                        if (!prof_note.empty()) std::cout << " | " << prof_note;
                        std::cout << ")\n"
                                  << "bestmove " << book_mv.to_uci() << std::endl;
                        continue;
                    }
                }
            }

            {
                std::lock_guard<std::mutex> lk(worker_mtx);
                engine.reset_stop();
                engine.set_ponder(lim.ponder);
                pending_snap = pos_history;
                pending_lim = lim;
                worker_has_job = true;
            }
            worker_cv.notify_one();
        } else if (cmd == "perft") {
            int depth = 4;
            iss >> depth;
            auto t0 = std::chrono::steady_clock::now();
            uint64_t n = perft(pos_history.current(), depth);
            auto t1 = std::chrono::steady_clock::now();
            int64_t ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count());
            std::cout << "perft(" << depth << ") = " << n
                      << " (" << ms << " ms, " << (n * 1000ULL / static_cast<uint64_t>(ms)) << " nps)"
                      << std::endl;
        } else if (cmd == "d") {
            std::cout << "FEN: " << pos_history.current().to_fen()
                      << "\nHash: 0x" << std::hex << pos_history.current().hash() << std::dec << std::endl;
        } else if (cmd == "wait") {
            join_search();
        } else if (cmd == "ponderhit") {
            engine.notify_ponderhit();
        } else if (cmd == "stop") {
            engine.request_stop();
            join_search();
        } else if (cmd == "quit") {
            engine.request_stop();
            join_search();
            break;
        }
    }

    engine.request_stop();
    join_search();
    {
        std::lock_guard<std::mutex> lk(worker_mtx);
        worker_exit = true;
    }
    worker_cv.notify_all();
    if (search_thread.joinable()) search_thread.join();
    return 0;
}
