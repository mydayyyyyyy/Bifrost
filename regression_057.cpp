#include "bifrost/board.hpp"
#include "bifrost/ceres_encoder.hpp"
#include "bifrost/evaluator.hpp"
#include "bifrost/logger.hpp"
#include "bifrost/mcgs.hpp"
#include "bifrost/lichess_rating.hpp"
#include "bifrost/net_locator.hpp"
#include "bifrost/pgn_book.hpp"
#include "bifrost/sf_nnue_bridge.hpp"
#include <set>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

using namespace bifrost;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

double simulate_root_rank_score(uint32_t visits, uint32_t max_hv, float prior, float mq,
                                float emp_var = 0.02f, float stdevs = 2.40f,
                                uint32_t lcb_min_v = 8, float ratio = 0.34f) {
    GraphEdge e;
    e.visits = visits;
    e.prior = prior;
    e.total_q = static_cast<double>(mq) * visits;
    e.total_sq_q = (static_cast<double>(mq) * mq + emp_var) * visits;

    float lcb = e.lcb_q(stdevs, mq - 0.35f);
    uint32_t dyn_min_cap = (max_hv <= 2u)
                           ? max_hv
                           : std::max<uint32_t>(2u, static_cast<uint32_t>(std::ceil(0.45f * static_cast<float>(max_hv))));
    uint32_t capped_min_v = std::min<uint32_t>(lcb_min_v, dyn_min_cap);
    uint32_t visit_gate = std::max<uint32_t>(
        capped_min_v,
        static_cast<uint32_t>(std::ceil(ratio * static_cast<float>(max_hv))));

    double vs = static_cast<double>(visits) / static_cast<double>(std::max<uint32_t>(1u, max_hv));
    if (visits >= visit_gate || visits == max_hv) {
        return 1000.0 + 100.0 * static_cast<double>(lcb) + 3.5 * vs + 0.4 * prior;
    }
    return 500.0 + 100.0 * vs + 25.0 * static_cast<double>(lcb) + 0.3 * prior;
}

} // namespace

int main() {
    init_attack_tables();
    init_policy_tables();

    // 1. Perft & Board legality regression
    {
        Board start = Board::startpos();
        check(bifrost::perft(start, 1) == 20ULL, "Startpos perft(1) == 20");
        check(bifrost::perft(start, 2) == 400ULL, "Startpos perft(2) == 400");
        check(bifrost::perft(start, 3) == 8902ULL, "Startpos perft(3) == 8902");
        check(bifrost::perft(start, 4) == 197281ULL, "Startpos perft(4) == 197281");

        Board kiwipete;
        bool ok = kiwipete.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        check(ok, "Kiwipete FEN parse");
        check(bifrost::perft(kiwipete, 1) == 48ULL, "Kiwipete perft(1) == 48");
        check(bifrost::perft(kiwipete, 2) == 2039ULL, "Kiwipete perft(2) == 2039");
        check(bifrost::perft(kiwipete, 3) == 97862ULL, "Kiwipete perft(3) == 97862");

        Board ep_pin;
        ok = ep_pin.set_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1");
        check(ok, "Endgame pin FEN parse");
        check(bifrost::perft(ep_pin, 3) == 2812ULL, "Endgame pin perft(3) == 2812");
        check(bifrost::perft(ep_pin, 4) == 43238ULL, "Endgame pin perft(4) == 43238");
    }

    // 2. Encoder & policy index checks
    {
        Board b = Board::startpos();
        std::vector<Board> hist{b};
        std::vector<float> planes(LC0_PLANE_FLOATS, 0.0f);
        encode_lc0_112_planes(hist, planes.data(), Lc0InputMode::CANONICAL_HECTOPLIES);
        check(planes[111 * 64] == 1.0f, "LC0 plane 111 constant ones");
        MoveList ml;
        b.generate_legal_moves(ml);
        for (int i = 0; i < ml.count; ++i) {
            int idx = move_to_policy_index(ml[i], WHITE, false, false);
            check(idx >= 0 && idx < 1858, "Startpos policy index in [0, 1858)");
        }
    }

    // 3. v0.5.0 & v0.5.1 LCB / Visit-Gate Regression Checks
    {
        // v0.5.0 G13 M68: 8-visit c3c4 (+0.2118) MUST NOT beat 86-visit e1f1 (-0.1444)
        check(simulate_root_rank_score(86, 86, 0.456f, -0.1444f) >
              simulate_root_rank_score(8, 86, 0.065f, 0.2118f),
              "Block v0.5.0 G13 M68 8v outlier c3c4 vs 86v e1f1");

        // v0.5.0 G6 M23: 17-visit e7f8 (prior=0.006, +0.3976) MUST NOT beat 53-visit f7f6 (+0.3129)
        check(simulate_root_rank_score(53, 53, 0.106f, 0.3129f) >
              simulate_root_rank_score(17, 53, 0.006f, 0.3976f),
              "Block v0.5.0 G6 M23 17v outlier e7f8 vs 53v f7f6");

        // v0.5.0 G6 M26: 7-visit c8c7 (+0.1613) MUST NOT beat 125-visit f8g7 (-0.3480)
        check(simulate_root_rank_score(125, 125, 0.793f, -0.3480f) >
              simulate_root_rank_score(7, 125, 0.043f, 0.1613f),
              "Block v0.5.0 G6 M26 7v outlier c8c7 vs 125v f8g7");

        // v0.5.0 G6 M38: 9-visit a2e6 (+0.2839) MUST NOT beat 59-visit b2a3 (-0.1266)
        check(simulate_root_rank_score(59, 59, 0.341f, -0.1266f) >
              simulate_root_rank_score(9, 59, 0.187f, 0.2839f),
              "Block v0.5.0 G6 M38 9v outlier a2e6 vs 59v b2a3");

        // v0.5.1 G1 M25: 13-visit f4d3 (+0.6527) MUST BEAT 14-visit f4d5 (+0.2393)
        check(simulate_root_rank_score(13, 14, 0.223f, 0.6527f) >
              simulate_root_rank_score(14, 14, 0.326f, 0.2393f),
              "Fix v0.5.1 G1 M25 16-visit cliff (13v +0.65 beats 14v +0.24)");

        // v0.5.1 G10 M32: 2-visit e4c4 (+0.8158) MUST BEAT 3-visit h7h6 (+0.4968)
        check(simulate_root_rank_score(2, 3, 0.423f, 0.8158f) >
              simulate_root_rank_score(3, 3, 0.090f, 0.4968f),
              "Fix v0.5.1 G10 M32 low-budget cliff (2v +0.82 beats 3v +0.50)");

        // v0.5.1 G16 M27: 3-visit e8f6 (+0.8565) MUST BEAT 4-visit e8g7 (+0.5252)
        check(simulate_root_rank_score(3, 4, 0.210f, 0.8565f) >
              simulate_root_rank_score(4, 4, 0.060f, 0.5252f),
              "Fix v0.5.1 G16 M27 low-budget cliff (3v +0.86 beats 4v +0.53)");

        // v0.5.1 G15 M13: 7-visit g4h5 (+0.3666) MUST BEAT 15-visit e3f5 (+0.0866)
        check(simulate_root_rank_score(7, 15, 0.288f, 0.3666f) >
              simulate_root_rank_score(15, 15, 0.352f, 0.0866f),
              "Fix v0.5.1 G15 M13 cliff (7v +0.37 beats 15v +0.09)");
    }

    // 4. Full MCGS search & Mate-in-1 + Cold-Root-Primer pipeline check
    {
        Evaluator ev;
        SfNnueBridge nnue;
        DecisionLogger logger;
        logger.configure(false, "");
        McgsEngine engine(ev, nnue, logger);
        SearchConfig cfg;
        cfg.batch_size = 16;
        cfg.scout_threads = 2;
        engine.update_config(cfg);

        PositionHistory ph;
        ph.reset_fen("6k1/5ppp/8/8/8/8/5PPP/4R1K1 w - - 0 1");
        SearchLimits lim;
        lim.max_nodes = 32;
        engine.reset_stop();
        auto tel = engine.search(ph, lim, false);
        check(tel.best_move.to_uci() == "e1e8", "MCGS finds immediate Mate-in-1 e1e8");

        PositionHistory ph2;
        ph2.reset_fen("r1r3k1/pQb2ppp/2p1pn2/q1PnB3/P2P1N2/5B1P/5PP1/RR4K1 w - - 5 25");
        lim.max_nodes = 64;
        engine.reset_stop();
        auto tel2 = engine.search(ph2, lim, false);
        check(!tel2.best_move.is_none(), "MCGS cold-root primer + search returns valid legal move");
    }


    // 5. v0.5.3 Ponder-Hit, Ponder-Move & Blitz-Budget Checks
    {
        Evaluator ev;
        SfNnueBridge nnue;
        DecisionLogger logger;
        logger.configure(false, "");
        McgsEngine engine(ev, nnue, logger);
        SearchConfig cfg;
        cfg.batch_size = 16;
        cfg.scout_threads = 2;
        engine.update_config(cfg);

        // 5a. Normal search returns a legal ponder_move from PV
        PositionHistory ph;
        ph.reset_startpos();
        SearchLimits lim;
        lim.max_nodes = 96;
        engine.reset_stop();
        engine.set_ponder(false);
        auto tel = engine.search(ph, lim, false);
        check(!tel.best_move.is_none(), "Startpos search returns valid best_move");
        check(!tel.ponder_move.is_none(), "Startpos search extracts non-empty ponder_move from PV");
        Board after_best = ph.current();
        bool ok_best = after_best.make_move(tel.best_move);
        check(ok_best, "best_move is legal on startpos");
        Move parsed_ponder = after_best.parse_uci_move(tel.ponder_move.to_uci());
        check(!parsed_ponder.is_none(), "ponder_move is legal in position after best_move");

        // 5b. go ponder waits until ponderhit, then completes cleanly within budget
        SearchLimits plim;
        plim.wtime_ms = 6000;
        plim.btime_ms = 6000;
        plim.winc_ms = 100;
        plim.binc_ms = 100;
        plim.ponder = true;
        engine.reset_stop();
        engine.set_ponder(true);

        std::atomic<bool> search_done{false};
        SearchTelemetry ptel{};
        auto t0 = std::chrono::steady_clock::now();
        std::thread pt([&]() {
            ptel = engine.search(ph, plim, false);
            search_done.store(true, std::memory_order_release);
        });

        std::this_thread::sleep_for(std::chrono::milliseconds(140));
        check(!search_done.load(std::memory_order_acquire), "go ponder does NOT exit before ponderhit/stop");
        engine.notify_ponderhit();
        pt.join();
        auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0).count();
        check(search_done.load(std::memory_order_acquire), "go ponder finishes cleanly after ponderhit");
        check(!ptel.best_move.is_none(), "go ponder + ponderhit returns valid best_move");
        check(elapsed_ms >= 140 && elapsed_ms < 2500, "go ponder + ponderhit respects clock after hit");

        // 5c. go ponder + stop (ponder miss) aborts promptly
        engine.reset_stop();
        engine.set_ponder(true);
        std::atomic<bool> miss_done{false};
        auto t1 = std::chrono::steady_clock::now();
        std::thread pt2([&]() {
            (void)engine.search(ph, plim, false);
            miss_done.store(true, std::memory_order_release);
        });
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
        check(!miss_done.load(std::memory_order_acquire), "go ponder active prior to stop");
        engine.request_stop();
        pt2.join();
        auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t1).count();
        check(miss_done.load(std::memory_order_acquire), "go ponder exits on stop (ponder miss)");
        check(stop_ms < 1000, "go ponder stop completes quickly");
    }


    // 6. v0.5.4 Alekhine ...g6 / ...Bg7 Style-Bias Detector Checks
    {
        // 6a. 1. e4 Nf6 2. e5 -> must NOT interrupt 2...Nd5!
        PositionHistory ph_a1;
        ph_a1.reset_startpos();
        ph_a1.push_move(ph_a1.current().parse_uci_move("e2e4"));
        ph_a1.push_move(ph_a1.current().parse_uci_move("g8f6"));
        ph_a1.push_move(ph_a1.current().parse_uci_move("e4e5"));
        check(McgsEngine::detect_alekhine_style_move(ph_a1).is_none(),
              "Alekhine detector does NOT interrupt 2...Nd5");

        // 6b. 1. e4 Nf6 2. e5 Nd5 3. d4 d6 4. c4 Nb6 5. f4 (Four Pawns Attack, coda_bot game!) -> MUST suggest g7g6
        PositionHistory ph_a2;
        ph_a2.reset_startpos();
        for (const char* u : {"e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6", "c2c4", "d5b6", "f2f4"}) {
            ph_a2.push_move(ph_a2.current().parse_uci_move(u));
        }
        check(McgsEngine::detect_alekhine_style_move(ph_a2).to_uci() == "g7g6",
              "Alekhine Four Pawns after 5.f4 prefers g7g6");

        // 6c. After 5...g6 6. Nf3 -> MUST suggest f8g7
        ph_a2.push_move(ph_a2.current().parse_uci_move("g7g6"));
        ph_a2.push_move(ph_a2.current().parse_uci_move("g1f3"));
        check(McgsEngine::detect_alekhine_style_move(ph_a2).to_uci() == "f8g7",
              "Alekhine Four Pawns after 5...g6 6.Nf3 prefers f8g7");

        // 6d. After 6...Bg7 7. Nc3 -> fianchetto complete, no further bias
        ph_a2.push_move(ph_a2.current().parse_uci_move("f8g7"));
        ph_a2.push_move(ph_a2.current().parse_uci_move("b1c3"));
        check(McgsEngine::detect_alekhine_style_move(ph_a2).is_none(),
              "Alekhine detector turns off once Bg7 is played");

        // 6e. FEN-only detection for Four Pawns Attack
        PositionHistory ph_fen;
        ph_fen.reset_fen("rnbqkb1r/ppp1pppp/1n1p4/4P3/2PP1P2/8/PP4PP/RNBQKBNR b KQkq - 0 5");
        check(McgsEngine::detect_alekhine_style_move(ph_fen).to_uci() == "g7g6",
              "Alekhine FEN-only Four Pawns detects g7g6");

        // 6f. Non-Alekhine (French Defense 1.e4 e6 2.d4 d5 3.e5) -> must NOT trigger
        PositionHistory ph_fr;
        ph_fr.reset_startpos();
        for (const char* u : {"e2e4", "e7e6", "d2d4", "d7d5", "e4e5"}) {
            ph_fr.push_move(ph_fr.current().parse_uci_move(u));
        }
        check(McgsEngine::detect_alekhine_style_move(ph_fr).is_none(),
              "French Defense does NOT trigger Alekhine g6 bias");

        // 6g. 1. e4 Nf6 2. e5 Nd5 3. d4 d6 4. c4 -> Nd5 is attacked by c4, must NOT suggest g7g6!
        PositionHistory ph_c4;
        ph_c4.reset_startpos();
        for (const char* u : {"e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6", "c2c4"}) {
            ph_c4.push_move(ph_c4.current().parse_uci_move(u));
        }
        check(McgsEngine::detect_alekhine_style_move(ph_c4).is_none(),
              "Alekhine detector does NOT interrupt 4...Nb6 when c4 attacks Nd5");

        // 6h. 1. e4 Nf6 2. e5 Nd5 3. d4 d6 4. Nf3 (Modern Alekhine) -> MUST suggest g7g6!
        PositionHistory ph_mod;
        ph_mod.reset_startpos();
        for (const char* u : {"e2e4", "g8f6", "e4e5", "f6d5", "d2d4", "d7d6", "g1f3"}) {
            ph_mod.push_move(ph_mod.current().parse_uci_move(u));
        }
        check(McgsEngine::detect_alekhine_style_move(ph_mod).to_uci() == "g7g6",
              "Modern Alekhine after 4.Nf3 prefers g7g6");
    }

    // 7. v0.5.5 Cycle-Spam Immunity, Saving Repetition Draw & 4-Ply Poisoned-Capture Regression
    {
        Evaluator ev;
        SfNnueBridge nnue;
        DecisionLogger logger;
        logger.configure(false, "");
        McgsEngine engine(ev, nnue, logger);
        SearchConfig cfg;
        cfg.batch_size = 16;
        cfg.scout_threads = 2;
        engine.update_config(cfg);

        // 7a. Optional-cycle blunder check: avoids hanging 1...Nf2+?? despite Kg1 repetition branch
        PositionHistory ph_trap;
        ph_trap.reset_fen("3q1rk1/5ppp/8/8/8/3n4/6PP/5R1K b - - 0 1");
        SearchLimits lim1;
        lim1.max_nodes = 256;
        engine.reset_stop();
        engine.set_ponder(false);
        auto tel1 = engine.search(ph_trap, lim1, false);
        check(!tel1.best_move.is_none(), "Cycle-trap test returns a valid move");
        check(tel1.best_move.to_uci() != "d3f2", "Avoids hanging 1...Nf2+?? despite Kg1 repetition branch");

        // 7b. Genuine saving 3-fold repetition when down massive material MUST still be chosen!
        PositionHistory ph_save;
        ph_save.reset_fen("6k1/8/8/8/8/8/5PPP/Q1R3K1 b - - 0 1");
        for (const char* u : {"g8h7", "g1h1", "h7g8", "h1g1", "g8h7", "g1h1", "h7g8", "h1g1", "g8h7", "g1h1"}) {
            ph_save.push_move(ph_save.current().parse_uci_move(u));
        }
        // Now 4...Kg8 reaches the starting position for the 3rd time (saving draw despite down Q+R+3P)
        SearchLimits lim2;
        lim2.max_nodes = 128;
        engine.reset_stop();
        auto tel2 = engine.search(ph_save, lim2, false);
        check(tel2.best_move.to_uci() == "h7g8", "Genuine saving 3-fold repetition is still taken when losing");

        // 7c. 4-ply poisoned capture Q-lag test: 1.Qxb5?? Bxf2+! 2.Kh1 Rxb5!
        PositionHistory ph_4ply;
        ph_4ply.reset_fen("1r4k1/q4ppp/8/1pb5/Q7/8/5PPP/6K1 w - - 0 1");
        SearchLimits lim3;
        lim3.max_nodes = 320;
        engine.reset_stop();
        auto tel3 = engine.search(ph_4ply, lim3, false);
        check(!tel3.best_move.is_none(), "4-ply tactical trap returns valid move");
        check(tel3.best_move.to_uci() != "a4b5", "3-ply root minimax anchor + scout avoids 4-ply 1.Qxb5?? Bxf2+! 2.Kh1 Rxb5!");
    }


    // 8. v0.5.6 Parallel Batch Verification & Rule-50 Urgency Regression
    {
        SfNnueBridge nnue;
        CpuScoutPool pool(nnue);
        pool.configure(6, 250);
        pool.start(4, [](const ScoutResult&) {});

        Board root = Board::startpos();
        MoveList legals;
        root.generate_legal_moves(legals);

        std::vector<VerifyBatchItem> batch(4);
        for (size_t i = 0; i < 4; ++i) {
            Board b = root;
            b.make_move(legals[static_cast<int>(i)]);
            batch[i].after_move = b;
        }
        bool batch_ok = pool.verify_batch_tactical_cp(batch, 5, 8000ULL, 60, nullptr);
        check(batch_ok, "Parallel 4-candidate verify_batch_tactical_cp completes cleanly");
        bool all_depths_ok = true;
        for (const auto& it : batch) {
            if (!it.ok || it.out_completed_depth < 2) all_depths_ok = false;
        }
        check(all_depths_ok, "All 4 parallel verified candidates reach depth >= 2");
        pool.stop();

        // 8b. Rule-50 urgency at halfmove_clock=98: White must reset 50-move clock via pawn push or capture
        Evaluator ev;
        DecisionLogger logger;
        logger.configure(false, "");
        McgsEngine engine(ev, nnue, logger);
        SearchConfig cfg;
        cfg.batch_size = 16;
        cfg.scout_threads = 2;
        engine.update_config(cfg);

        PositionHistory ph_r50;
        ph_r50.reset_fen("8/7k/KP4p1/3Q4/8/8/8/8 w - - 98 80");
        SearchLimits lim_r50;
        lim_r50.max_nodes = 256;
        engine.reset_stop();
        auto tel_r50 = engine.search(ph_r50, lim_r50, false);
        const bool resets_clock = (tel_r50.best_move.is_capture() ||
                                   ph_r50.current().piece_type_at(tel_r50.best_move.from()) == PAWN);
        check(resets_clock, "At halfmove_clock=98, Bifrost resets 50-move clock via pawn push or capture instead of allowing ply-2 50-move draw");
    }


    // 9. v0.5.7 Default Syzygy Path, Live Lichess Speed/JSON/Opponent & Relative-Elo Book Filtering
    {
        check(std::string(DEFAULT_SYZYGY_DIR) == "Y:/Syzygy", "DEFAULT_SYZYGY_DIR points to Y:/Syzygy");

        OpponentInfo oi = parse_uci_opponent("BOT 2998 computer Kagisane");
        check(oi.valid && oi.elo == 2998 && oi.is_computer && oi.name == "Kagisane",
              "parse_uci_opponent parses standard BOT 2998 computer Kagisane");

        OpponentInfo oi_h = parse_uci_opponent("none 2450 human TestPlayer");
        check(oi_h.valid && oi_h.elo == 2450 && !oi_h.is_computer && oi_h.name == "TestPlayer",
              "parse_uci_opponent parses human opponent");

        check(classify_lichess_speed(60000, 60000, 1000, 1000) == TimeControlSpeed::BULLET,
              "60+1 classified as BULLET");
        check(classify_lichess_speed(60000, 60000, 2000, 2000) == TimeControlSpeed::BULLET,
              "60+2 classified as BULLET");
        check(classify_lichess_speed(180000, 180000, 1000, 1000) == TimeControlSpeed::BLITZ,
              "180+1 classified as BLITZ");
        check(classify_lichess_speed(180000, 180000, 2000, 2000) == TimeControlSpeed::BLITZ,
              "180+2 classified as BLITZ");

        const std::string sample_json =
            R"({"id":"bifrostengine","username":"BifrostEngine","perfs":{"bullet":{"games":18,"rating":2803,"rd":65},"blitz":{"games":24,"rating":2732,"rd":58},"rapid":{"games":0,"rating":1500,"prov":true}}})";
        LichessLiveRatings lr;
        bool j_ok = parse_lichess_user_json(sample_json, lr);
        check(j_ok && lr.bullet == 2803 && lr.blitz == 2732, "parse_lichess_user_json extracts live Bullet 2803 & Blitz 2732");
        check(lr.rating_for(TimeControlSpeed::BULLET) == 2803, "rating_for(BULLET) == 2803");
        check(lr.rating_for(TimeControlSpeed::BLITZ) == 2732, "rating_for(BLITZ) == 2732");
        check(lr.rating_for(TimeControlSpeed::RAPID) == 2732, "0-game RAPID falls back to active Blitz rating instead of provisional 1500");

        // Test White Repertoire Book filtering (SOLID when OppElo >= SelfElo vs FULL when OppElo < SelfElo)
        PgnRepertoireBook book;
        std::string bmsg;
        bool loaded = book.load_file("Repertoire/basicrepweiss.pgn", WHITE, bmsg);
        if (!loaded) loaded = book.load_file("../Repertoire/basicrepweiss.pgn", WHITE, bmsg);
        check(loaded, "Clean basicrepweiss.pgn loads cleanly");

        // After 1. d4 Nf6: SOLID must ONLY pick c2c4 or c1g5 (never b1c3 or f2f3)
        Board b_nf6 = Board::startpos();
        b_nf6.make_move(b_nf6.parse_uci_move("d2d4"));
        b_nf6.make_move(b_nf6.parse_uci_move("g8f6"));
        std::set<std::string> solid_nf6_moves;
        std::set<std::string> full_nf6_moves;
        for (int iter = 0; iter < 80; ++iter) {
            Move m{}; int w = 0, tw = 0;
            if (book.probe(b_nf6, m, w, tw, true)) solid_nf6_moves.insert(m.to_uci());
            if (book.probe(b_nf6, m, w, tw, false)) full_nf6_moves.insert(m.to_uci());
        }
        check(solid_nf6_moves.count("f2f3") == 0 && solid_nf6_moves.count("b1c3") == 0 &&
              solid_nf6_moves.count("c2c4") == 1 && solid_nf6_moves.count("c1g5") == 1,
              "SOLID book after 1.d4 Nf6 picks exclusively 2.c4 and 2.Bg5 (no 2.f3 / 2.Nc3)");
        check(full_nf6_moves.size() == 4, "FULL book after 1.d4 Nf6 equally samples all 4 repertoire options");

        // After 1. d4 d5: SOLID must ONLY pick c2c4 (never 2.e4 BDG)
        Board b_d5 = Board::startpos();
        b_d5.make_move(b_d5.parse_uci_move("d2d4"));
        b_d5.make_move(b_d5.parse_uci_move("d7d5"));
        bool solid_d5_only_c4 = true;
        for (int iter = 0; iter < 30; ++iter) {
            Move m{}; int w = 0, tw = 0;
            if (!book.probe(b_d5, m, w, tw, true) || m.to_uci() != "c2c4") solid_d5_only_c4 = false;
        }
        check(solid_d5_only_c4, "SOLID book after 1.d4 d5 picks exclusively 2.c4 (no BDG 2.e4)");

        // After 1. d4 e6: SOLID falls back cleanly to 2.c4 instead of French Alapin Gambit 2.e4
        Board b_e6 = Board::startpos();
        b_e6.make_move(b_e6.parse_uci_move("d2d4"));
        b_e6.make_move(b_e6.parse_uci_move("e7e6"));
        Move m_e6{}; int w_e6 = 0, tw_e6 = 0;
        check(book.probe(b_e6, m_e6, w_e6, tw_e6, true) && m_e6.to_uci() == "c2c4",
              "SOLID book after 1.d4 e6 avoids Alapin Gambit 2.e4 and plays 2.c4");
    }

    // 10. v0.5.7 laura-bot Endgame Repetition Guard & Spin-Lock Immunity Check
    {
        Evaluator ev;
        SfNnueBridge nnue;
        DecisionLogger logger;
        logger.configure(false, "");
        McgsEngine engine(ev, nnue, logger);
        SearchConfig cfg;
        cfg.batch_size = 16;
        cfg.scout_threads = 2;
        engine.update_config(cfg);

        // Exact G#9 (laura-bot) Move 93 repetition position:
        // White has 93. Kxh6 (winning capture) vs 93. Kh8 (allows 93...Kf8 3-fold repetition!)
        PositionHistory ph_laura;
        ph_laura.reset_fen("8/5k1K/7p/6pP/6P1/8/8/8 w - - 16 91");
        for (const char* u : {"h7h8", "f7f8", "h8h7", "f8f7"}) {
            ph_laura.push_move(ph_laura.current().parse_uci_move(u));
        }
        SearchLimits lim_l;
        lim_l.max_nodes = 128;
        engine.reset_stop();
        auto tel_l = engine.search(ph_laura, lim_l, false);
        check(tel_l.best_move.to_uci() == "h7h6",
              "laura-bot Move 93 regression: chooses winning capture h7h6 instead of repeating h7h8");

        // G#19 NoaBot Move 15->16 reused-graph search completes with real simulations and low collisions
        PositionHistory ph_noa;
        ph_noa.reset_fen("rn2k2r/1b2bppp/p1p1p3/1pq1N3/4BB2/6P1/P1Q1PP1P/R4RK1 w kq - 1 15");
        SearchLimits lim_n1;
        lim_n1.max_nodes = 160;
        engine.reset_stop();
        (void)engine.search(ph_noa, lim_n1, false);
        ph_noa.push_move(ph_noa.current().parse_uci_move("c2d3"));
        ph_noa.push_move(ph_noa.current().parse_uci_move("c5a3"));
        SearchLimits lim_n2;
        lim_n2.movetime_ms = 180;
        engine.reset_stop();
        auto tel_n2 = engine.search(ph_noa, lim_n2, false);
        check(!tel_n2.best_move.is_none() && tel_n2.collisions < 10000ULL,
              "NoaBot Move 16 reused-tree search stays completely free of collision spin-locks");
    }

    std::cout << "[Bifrost Regression v0.5.7] " << g_passed << " / " << (g_passed + g_failed)
              << " Checks bestanden (" << g_failed << " Fehler)\n";
    return (g_failed == 0) ? 0 : 1;
}
