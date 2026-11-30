/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Unit tests for the configurable play-style preferences (src/style.h).
  Every UCI style option gets a crafted position where one move satisfies
  the preference and a reference move does not; the test verifies the
  feature semantics and the resulting root-move bonus for each option.

  Build and run with tests/style_test.sh.
*/

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "engine.h"
#include "position.h"
#include "search.h"
#include "style.h"
#include "types.h"
#include "uci.h"
#include "ucioption.h"

using namespace Stockfish;
using namespace Stockfish::Search;

namespace {

int  checksRun      = 0;
int  checksFailed   = 0;
bool currentFailed  = false;
std::string currentName;

void begin(const std::string& name) {
    currentName   = name;
    currentFailed = false;
    std::cout << "== " << name << "\n";
}

void end() {
    ++checksRun;
    if (currentFailed)
    {
        ++checksFailed;
        std::cout << "   RESULT: FAIL\n";
    }
    else
        std::cout << "   RESULT: pass\n";
}

void check(bool ok, const std::string& what) {
    if (!ok)
    {
        currentFailed = true;
        std::cout << "   FAIL: " << what << "\n";
    }
    else
        std::cout << "   ok:   " << what << "\n";
}

bool is_signed_option(usize i) {
    return i == Simplification || i == PiecePreference || i == CentreControl || i == Risk;
}

void fill_options(OptionsMap& options) {
    for (usize i = 0; i < STYLE_OPTION_NB; ++i)
        options.add(std::string(StyleOptionNames[i]), Option(0, is_signed_option(i) ? -100 : 0, 100));
}

void set_option(OptionsMap& options, usize i, int value) {
    std::istringstream is(
      "name " + std::string(StyleOptionNames[i]) + " value " + std::to_string(value));
    options.setoption(is);
}

int bonus_of(Position& pos, const std::string& uci, usize option, int setting) {
    OptionsMap options;
    fill_options(options);
    set_option(options, option, setting);

    const Move            move   = UCIEngine::to_move(pos, uci);
    const Style::Features before = Style::features(pos, pos.side_to_move());
    return style_move_bonus(pos, move, before, options);
}

int feature_delta(Position& pos, const std::string& uci, usize option) {
    const Color           us     = pos.side_to_move();
    const Move            move   = UCIEngine::to_move(pos, uci);
    const Style::Features before = Style::features(pos, us);
    pos.do_move(move);
    const Style::Features after = Style::features(pos, us);
    pos.undo_move(move);
    return after[option] - before[option];
}

struct Scenario {
    const char* name;
    usize       option;
    const char* fen;
    const char* preferred;  // move that satisfies the preference
    const char* reference;  // move that does not
};

// One scenario per style preference. In every scenario the preferred move
// must increase the corresponding feature more than the reference move.
constexpr Scenario scenarios[] = {
  {"Prefer Closed Positions", PreferClosed, "4k3/8/8/4p3/8/8/4P3/4K3 w - -", "e2e4", "e1d2"},
  {"Queen Retention", QueenRetention, "4k3/P7/8/8/8/8/8/4K3 w - -", "a7a8q", "e1d2"},
  {"Aggression", Aggression, "6k1/8/8/8/8/8/8/4K2R w - -", "h1h7", "e1d2"},
  {"Prophylaxis", Prophylaxis, "4k3/8/8/3n4/2P5/8/8/4K3 w - -", "c4d5", "e1d2"},
  {"Simplification", Simplification, "3qk3/8/8/8/8/8/8/3QK3 w - -", "d1d8", "e1e2"},
  {"Play For Win", PlayForWin, "4k3/8/8/8/2p5/3P4/8/4K3 w - -", "d3c4", "e1d2"},
  {"King Attack", KingAttack, "6k1/8/8/8/8/8/8/4K2R w - -", "h1h7", "e1d2"},
  {"Pawn Storm", PawnStorm, "6k1/8/8/8/8/8/5P2/K7 w - -", "f2f4", "a1a2"},
  {"Opposite Wings", OppositeWings, "6k1/8/8/8/8/8/5P2/K7 w - -", "f2f4", "a1a2"},
  {"Piece Preference", PiecePreference,
   "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "b1c3", "a2a3"},
  {"Rook Activity", RookActivity, "4k3/8/8/8/8/8/8/R3K3 w - -", "a1d1", "e1d2"},
  {"Bishop Pair", BishopPair, "1b2k3/P7/8/8/8/8/8/4K3 w - -", "a7a8b", "e1d2"},
  {"Space", Space, "4k3/8/8/8/1P6/8/8/4K3 w - -", "b4b5", "e1d2"},
  {"Centre Control", CentreControl,
   "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "f2f4", "a2a3"},
  {"Pawn Weaknesses", PawnWeaknesses, "4k3/8/8/8/2p5/1P6/1P6/4K3 w - -", "b3c4", "e1d2"},
  {"Pawn Tension", PawnTension, "4k3/8/8/3p4/8/8/4P3/4K3 w - -", "e2e4", "e1d2"},
  {"Development", Development, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "b1c3",
   "a2a3"},
  {"Own King Safety", OwnKingSafety, "7k/8/8/8/8/8/2r5/K1R5 w - -", "c1c2", "a1b1"},
  {"King Activity", KingActivity, "4k3/8/8/8/8/8/4K3/8 w - -", "e2d3", "e2d2"},
  {"Mobility", Mobility, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", "b1c3", "a2a3"},
  {"Outposts", Outposts, "4k3/8/8/8/4P3/2N5/8/4K3 w - -", "c3d5", "e1d2"},
  {"Passed Pawns", PassedPawns, "4k3/8/2P5/8/8/8/8/4K3 w - -", "c6c7", "e1d2"},
  {"Risk", Risk, "4k3/8/8/3n4/8/2N5/8/4K3 w - -", "c3d5", "e1d1"},
  {"Defence", Defence, "4k3/8/8/8/8/2r5/2N5/4K3 w - -", "c2d4", "e1d2"},
  {"Play For Draw", PlayForDraw, "4k3/8/8/3n4/8/2N5/2r5/4K3 w - -", "c3d5", "e1d1"},
};

void test_scenarios() {
    for (const Scenario& s : scenarios)
    {
        begin(std::string(s.name) + " (" + std::string(StyleOptionNames[s.option]) + ")");

        Position pos;
        check(!pos.set(s.fen, false), std::string("position accepted: ") + s.fen);

        const Move preferred = UCIEngine::to_move(pos, s.preferred);
        const Move reference = UCIEngine::to_move(pos, s.reference);
        check(preferred.is_ok(), std::string("legal preferred move ") + s.preferred);
        check(reference.is_ok(), std::string("legal reference move ") + s.reference);
        if (!preferred.is_ok() || !reference.is_ok())
        {
            end();
            continue;
        }

        // Feature semantics: the preferred move must push the option's own
        // feature up more than the reference move.
        const int deltaPreferred = feature_delta(pos, s.preferred, s.option);
        const int deltaReference = feature_delta(pos, s.reference, s.option);
        check(deltaPreferred > deltaReference,
              "feature delta " + std::to_string(deltaPreferred) + " (preferred) > "
                + std::to_string(deltaReference) + " (reference)");

        // Preference off: no move is prioritized.
        check(bonus_of(pos, s.preferred, s.option, 0) == 0
                && bonus_of(pos, s.reference, s.option, 0) == 0,
              "zero bonus when the option is 0");

        // Preference at max: the preferred move is prioritized.
        const int bonusPreferred = bonus_of(pos, s.preferred, s.option, 100);
        const int bonusReference = bonus_of(pos, s.reference, s.option, 100);
        check(bonusPreferred > bonusReference,
              "bonus " + std::to_string(bonusPreferred) + " (preferred) > "
                + std::to_string(bonusReference) + " (reference) at setting 100");

        // Bonuses stay within the documented clamp.
        check(std::abs(bonusPreferred) <= 120 && std::abs(bonusReference) <= 120,
              "bonuses clamped to [-120, 120]");

        // Signed sliders invert the preference at their negative extreme.
        if (is_signed_option(s.option))
        {
            const int negPreferred = bonus_of(pos, s.preferred, s.option, -100);
            const int negReference = bonus_of(pos, s.reference, s.option, -100);
            check(negPreferred < negReference,
                  "bonus " + std::to_string(negPreferred) + " (preferred) < "
                    + std::to_string(negReference) + " (reference) at setting -100");
        }

        end();
    }
}

void test_novelty() {
    begin("Novelty (" + std::string(StyleOptionNames[Novelty]) + ")");

    // Two positions and their legal moves; the pseudo-random novelty feature
    // is derived from the position key, so it is sampled across positions.
    const char* fens[] = {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -",
                          "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq -"};

    std::vector<std::pair<std::string, std::string>> positionMoves;
    for (const char* fen : fens)
    {
        Position pos;
        check(!pos.set(fen, false), std::string("position accepted: ") + fen);
        for (const std::string& uci :
             {"a2a3", "a2a4", "b2b3", "b2b4", "c2c3", "c2c4", "d2d3", "d2d4", "e2e3",
              "e2e4", "f2f3", "f2f4", "g2g3", "g2g4", "h2h3", "h2h4", "b1a3", "b1c3",
              "g1f3", "g1h3"})
            if (UCIEngine::to_move(pos, uci).is_ok())
                positionMoves.emplace_back(fen, uci);
    }

    std::vector<int> bonuses, again;
    for (const auto& [fen, uci] : positionMoves)
    {
        Position pos;
        pos.set(fen, false);
        bonuses.push_back(bonus_of(pos, uci, Novelty, 100));
    }

    // Deterministic: the same move always yields the same bonus.
    for (const auto& [fen, uci] : positionMoves)
    {
        Position pos;
        pos.set(fen, false);
        again.push_back(bonus_of(pos, uci, Novelty, 100));
    }
    check(bonuses == again, "bonuses are deterministic");

    // The option off: no bonus at all.
    bool allZero = true;
    for (const auto& [fen, uci] : positionMoves)
    {
        Position pos;
        pos.set(fen, false);
        allZero &= bonus_of(pos, uci, Novelty, 0) == 0;
    }
    check(allZero, "zero bonus when the option is 0");

    // Novelties decorrelate moves from each other instead of pushing one plan.
    const auto [lo, hi] = std::minmax_element(bonuses.begin(), bonuses.end());
    check(*lo != *hi, "bonuses vary across moves (" + std::to_string(*lo) + " .. "
                        + std::to_string(*hi) + ")");
    check(*lo < 0 && *hi > 0, "bonuses have mixed signs across positions");

    end();
}

RootMove make_root_move(const Position& pos, const std::string& uci, Value score, int styleBonus) {
    RootMove rm(UCIEngine::to_move(pos, uci));
    rm.score      = score;
    rm.styleBonus = styleBonus;
    return rm;
}

void test_root_move_ordering() {
    begin("Root move ordering");

    Position pos;
    check(!pos.set("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -", false),
          "position accepted");

    // Equal scores: the style bonus decides.
    {
        std::vector<RootMove> rms = {make_root_move(pos, "e2e4", 30, 0),
                                     make_root_move(pos, "d2d4", 30, 40)};
        std::sort(rms.begin(), rms.end());
        check(rms[0].pv[0] == UCIEngine::to_move(pos, "d2d4"), "style bonus breaks an equal-score tie");
    }

    // Small score gap: the style bonus can outweigh it.
    {
        std::vector<RootMove> rms = {make_root_move(pos, "e2e4", 40, 0),
                                     make_root_move(pos, "d2d4", 0, 120)};
        std::sort(rms.begin(), rms.end());
        check(rms[0].pv[0] == UCIEngine::to_move(pos, "d2d4"), "style bonus outweighs a 40 cp deficit");
    }

    // Decisive scores ignore the style bonus entirely.
    {
        std::vector<RootMove> rms = {make_root_move(pos, "e2e4", VALUE_TB, 0),
                                     make_root_move(pos, "d2d4", 300, 120)};
        std::sort(rms.begin(), rms.end());
        check(rms[0].pv[0] == UCIEngine::to_move(pos, "e2e4"), "decisive score is never overridden");

        std::vector<RootMove> rms2 = {make_root_move(pos, "e2e4", VALUE_MATED_IN_MAX_PLY, 120),
                                      make_root_move(pos, "d2d4", -300, 0)};
        std::sort(rms2.begin(), rms2.end());
        check(rms2[0].pv[0] == UCIEngine::to_move(pos, "d2d4"), "decisive loss is never rescued");
    }

    // Unsearched moves (-VALUE_INFINITE) ignore the style bonus too.
    {
        std::vector<RootMove> rms = {make_root_move(pos, "e2e4", -VALUE_INFINITE, 120),
                                     make_root_move(pos, "d2d4", -VALUE_INFINITE, 0)};
        rms[0].previousScore = 10;
        rms[1].previousScore = 50;
        std::sort(rms.begin(), rms.end());
        check(rms[0].pv[0] == UCIEngine::to_move(pos, "d2d4"), "unsearched moves use previousScore only");
    }

    end();
}

void test_style_options_enabled() {
    begin("style_options_enabled");

    OptionsMap options;
    fill_options(options);
    check(!style_options_enabled(options), "disabled when every option is 0");

    for (usize i = 0; i < STYLE_OPTION_NB; ++i)
    {
        OptionsMap one;
        fill_options(one);
        set_option(one, i, 1);
        if (style_options_enabled(one) != true)
        {
            check(false, std::string("enabled by ") + std::string(StyleOptionNames[i]));
            break;
        }
    }
    check(true, "enabled by any single non-zero option");

    end();
}

void test_engine_registration() {
    begin("Engine UCI registration");

    Engine                     engine;
    const OptionsMap&          options = engine.get_options();

    for (usize i = 0; i < STYLE_OPTION_NB; ++i)
    {
        const std::string name(StyleOptionNames[i]);
        check(options.count(name) == 1, "engine registers \"" + name + "\"");
    }

    // Reading a setting back through the option map must round-trip.
    OptionsMap& mutableOptions = engine.get_options();
    set_option(mutableOptions, Aggression, 77);
    check(int(options[std::string(StyleOptionNames[Aggression])]) == 77,
          "\"Aggression\" round-trips through setoption");

    end();
}

}  // namespace

int main() {
    test_scenarios();
    test_novelty();
    test_root_move_ordering();
    test_style_options_enabled();
    test_engine_registration();

    std::cout << "\n" << (checksRun - checksFailed) << "/" << checksRun << " test groups passed\n";
    return checksFailed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
