/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.
*/

#ifndef STYLE_H_INCLUDED
#define STYLE_H_INCLUDED

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>

#include "attacks.h"
#include "bitboard.h"
#include "position.h"
#include "ucioption.h"

namespace Stockfish::Search {

// Each slider is neutral at zero. Signed sliders use positive values for
// simplification, knight preference, central control, risk taking, and draw seeking.
enum StyleOption : usize {
    PreferClosed,
    QueenRetention,
    Aggression,
    Prophylaxis,
    Simplification,
    PlayForWin,
    KingAttack,
    PawnStorm,
    OppositeWings,
    PiecePreference,
    RookActivity,
    BishopPair,
    Space,
    CentreControl,
    PawnWeaknesses,
    PawnTension,
    Development,
    OwnKingSafety,
    KingActivity,
    Mobility,
    Outposts,
    PassedPawns,
    Risk,
    Defence,
    PlayForDraw,
    Novelty,
    STYLE_OPTION_NB
};

inline constexpr std::array<std::string_view, STYLE_OPTION_NB> StyleOptionNames = {
  "Prefer Closed Positions", "Queen Retention", "Aggression", "Prophylaxis",
  "Simplification", "Play For Win", "King Attack", "Pawn Storm", "Opposite Wings",
  "Piece Preference", "Rook Activity", "Bishop Pair", "Space", "Centre Control",
  "Pawn Weaknesses", "Pawn Tension", "Development", "Own King Safety", "King Activity",
  "Mobility", "Outposts", "Passed Pawns", "Risk", "Defence", "Play For Draw", "Novelty"};

inline constexpr std::array<int, STYLE_OPTION_NB> StyleOptionWeights = {
  4, 24, 8, 6, 8, 10, 8, 6, 8, 5, 4, 20, 3, 3, 7, 4, 4, 8, 4, 2, 6, 8, 6, 6, 8, 1};

inline bool style_options_enabled(const OptionsMap& options) {
    for (const auto name : StyleOptionNames)
        if (int(options[std::string(name)]) != 0)
            return true;
    return false;
}

namespace Style {

using Features = std::array<int, STYLE_OPTION_NB>;

inline int pawn_blockage(const Position& pos, Color color) {
    int      count = 0;
    Bitboard pawns = pos.pieces(color, PAWN);
    while (pawns)
    {
        const Square square = pop_lsb(pawns);
        const Square front  = Square(square + pawn_push(color));
        if (is_ok(front) && (pos.pieces(~color, PAWN) & front))
            ++count;
    }
    return count;
}

inline int square_control(const Position& pos, Color color, Bitboard target) {
    int count = 0;
    for (PieceType type : {KNIGHT, BISHOP, ROOK, QUEEN, KING})
    {
        Bitboard pieces = pos.pieces(color, type);
        while (pieces)
            count += popcount(Attacks::attacks_bb(type, pop_lsb(pieces), pos.pieces()) & target);
    }
    const Bitboard pawns = pos.pieces(color, PAWN);
    count += popcount(color == WHITE ? pawn_attacks_bb<WHITE>(pawns) & target
                                     : pawn_attacks_bb<BLACK>(pawns) & target);
    return count;
}

inline int king_pressure(const Position& pos, Color attacker) {
    const Square   king = pos.square<KING>(~attacker);
    const Bitboard zone = Attacks::attacks_bb(KING, king) | square_bb(king);
    return square_control(pos, attacker, zone);
}

inline int undefended_attacked_pieces(const Position& pos, Color defender) {
    int count = 0;
    for (PieceType type : {KNIGHT, BISHOP, ROOK, QUEEN})
    {
        Bitboard pieces = pos.pieces(defender, type);
        while (pieces)
        {
            const Square square = pop_lsb(pieces);
            const Bitboard attackers = pos.attackers_to(square);
            if ((attackers & pos.pieces(~defender)) && !(attackers & pos.pieces(defender)))
                count += type == QUEEN ? 3 : type == ROOK ? 2 : 1;
        }
    }
    return count;
}

inline int material_balance(const Position& pos, Color color) {
    return int(pos.non_pawn_material(color)) + 100 * pos.count<PAWN>(color);
}

inline int pawn_weaknesses(const Position& pos, Color color) {
    int      weaknesses = 0;
    Bitboard pawns      = pos.pieces(color, PAWN);
    for (File file = FILE_A; file <= FILE_H; ++file)
    {
        const int onFile = popcount(pawns & file_bb(file));
        if (onFile > 1)
            weaknesses += onFile - 1;
        if (!onFile)
            continue;
        const Bitboard adjacentFiles = (file > FILE_A ? file_bb(File(file - 1)) : 0)
                                     | (file < FILE_H ? file_bb(File(file + 1)) : 0);
        if (!(pawns & adjacentFiles))
            weaknesses += onFile;
    }
    return weaknesses;
}

inline int passed_pawn_progress(const Position& pos, Color color) {
    int      progress = 0;
    Bitboard pawns    = pos.pieces(color, PAWN);
    const Bitboard enemyPawns = pos.pieces(~color, PAWN);
    while (pawns)
    {
        const Square square = pop_lsb(pawns);
        bool          passed = true;
        Bitboard      enemies = enemyPawns;
        while (enemies)
        {
            const Square enemy = pop_lsb(enemies);
            if (std::abs(int(file_of(enemy)) - int(file_of(square))) <= 1
                && relative_rank(color, enemy) > relative_rank(color, square))
            {
                passed = false;
                break;
            }
        }
        if (passed)
            progress += 1 + std::max(0, int(relative_rank(color, square)) - int(RANK_4));
    }
    return progress;
}

inline int piece_activity(const Position& pos, Color color, PieceType type) {
    int      activity = 0;
    Bitboard pieces   = pos.pieces(color, type);
    while (pieces)
        activity += popcount(Attacks::attacks_bb(type, pop_lsb(pieces), pos.pieces())
                             & ~pos.pieces(color));
    return activity;
}

inline int rook_activity(const Position& pos, Color color) {
    int      activity = 0;
    Bitboard rooks    = pos.pieces(color, ROOK);
    const Bitboard friendlyPawns = pos.pieces(color, PAWN);
    while (rooks)
    {
        const Square square = pop_lsb(rooks);
        if (!(friendlyPawns & file_bb(square)))
            activity += 2;
        if (relative_rank(color, square) == RANK_7)
            activity += 2;
        activity += 1 + edge_distance(file_of(square));
    }
    return activity;
}

inline int outpost_activity(const Position& pos, Color color) {
    const Bitboard friendlyPawns = pos.pieces(color, PAWN);
    const Bitboard enemyPawns    = pos.pieces(~color, PAWN);
    const Bitboard support = color == WHITE ? pawn_attacks_bb<WHITE>(friendlyPawns)
                                             : pawn_attacks_bb<BLACK>(friendlyPawns);
    const Bitboard enemyPawnAttacks = color == WHITE ? pawn_attacks_bb<BLACK>(enemyPawns)
                                                      : pawn_attacks_bb<WHITE>(enemyPawns);
    int activity = 0;
    for (PieceType type : {KNIGHT, BISHOP})
    {
        Bitboard pieces = pos.pieces(color, type);
        while (pieces)
        {
            const Square square = pop_lsb(pieces);
            if (relative_rank(color, square) >= RANK_5 && (support & square)
                && !(enemyPawnAttacks & square))
                activity += type == KNIGHT ? 2 : 1;
        }
    }
    return activity;
}

inline int mobility(const Position& pos, Color color) {
    int count = 0;
    for (PieceType type : {KNIGHT, BISHOP, ROOK, QUEEN, KING})
    {
        Bitboard pieces = pos.pieces(color, type);
        while (pieces)
            count += popcount(Attacks::attacks_bb(type, pop_lsb(pieces), pos.pieces())
                              & ~pos.pieces(color));
    }
    const Bitboard pawns = pos.pieces(color, PAWN);
    const Bitboard pawnMoves = color == WHITE ? pawn_attacks_bb<WHITE>(pawns)
                                               : pawn_attacks_bb<BLACK>(pawns);
    count += popcount(pawnMoves & ~pos.pieces(color));
    return count;
}

inline int development(const Position& pos, Color color) {
    int      developed = 0;
    Bitboard minors    = pos.pieces(color, KNIGHT, BISHOP);
    while (minors)
    {
        const Square square = pop_lsb(minors);
        if (relative_rank(color, square) != RANK_1)
            ++developed;
    }
    const Square king = pos.square<KING>(color);
    if (relative_rank(color, king) != RANK_1 || file_of(king) != FILE_E)
        developed += 2;
    return developed;
}

inline Features features(const Position& pos, Color us) {
    constexpr Bitboard Center = 0x0000001818000000ULL;
    const Color         them  = ~us;
    const Square        ownKing = pos.square<KING>(us);
    const Square        enemyKing = pos.square<KING>(them);
    const Bitboard      ownPawns = pos.pieces(us, PAWN);
    const Bitboard      enemyPawns = pos.pieces(them, PAWN);

    int storm = 0;
    Bitboard pawns = ownPawns;
    while (pawns)
    {
        const Square square = pop_lsb(pawns);
        if (std::abs(int(file_of(square)) - int(file_of(enemyKing))) <= 1)
            storm += std::max(0, int(relative_rank(us, square)) - int(RANK_3));
    }

    int tension = 0;
    Bitboard attackingPawns = ownPawns;
    while (attackingPawns)
    {
        const Square square = pop_lsb(attackingPawns);
        tension += popcount((Attacks::attacks_bb(PAWN, square, us) & enemyPawns));
    }

    int space = 0;
    Bitboard occupied = pos.pieces(us);
    while (occupied)
        space += relative_rank(us, pop_lsb(occupied)) >= RANK_5;

    const int ownMaterial = material_balance(pos, us);
    const int enemyMaterial = material_balance(pos, them);
    const int oppositeWings = (file_of(ownKing) <= FILE_D && file_of(enemyKing) >= FILE_E)
                           || (file_of(enemyKing) <= FILE_D && file_of(ownKing) >= FILE_E);
    const Bitboard ownKingZone = Attacks::attacks_bb(KING, ownKing) | square_bb(ownKing);
    const int kingShelter = popcount(pawn_attacks_bb<WHITE>(ownPawns) & ownKingZone)
                          + popcount(pawn_attacks_bb<BLACK>(ownPawns) & ownKingZone);
    const int centralControl = square_control(pos, us, Center) - square_control(pos, them, Center);
    const int flankControl = square_control(pos, us, ~Center) - square_control(pos, them, ~Center);

    return {pawn_blockage(pos, us) + pawn_blockage(pos, them),
            int(pos.count<QUEEN>(us)),
            king_pressure(pos, us) + 2 * undefended_attacked_pieces(pos, them),
            -mobility(pos, them),
            -popcount(pos.pieces(QUEEN)) * 12 - popcount(pos.pieces(ROOK)) * 9
              - popcount(pos.pieces(BISHOP)) * 9 - popcount(pos.pieces(KNIGHT)) * 9,
            std::abs(ownMaterial - enemyMaterial),
            king_pressure(pos, us),
            storm,
            oppositeWings * (storm + king_pressure(pos, us)),
            piece_activity(pos, us, KNIGHT) - piece_activity(pos, us, BISHOP),
            rook_activity(pos, us),
            piece_activity(pos, us, BISHOP) + 4 * int(pos.count<BISHOP>(us) >= 2),
            space,
            centralControl - flankControl,
            -pawn_weaknesses(pos, us),
            tension,
            development(pos, us),
            -king_pressure(pos, them) + kingShelter,
            popcount(ownKingZone & Center) * int(pos.non_pawn_material() < 2200)
              + int(pos.non_pawn_material() < 1200) * edge_distance(file_of(ownKing)) * 2,
            mobility(pos, us),
            outpost_activity(pos, us),
            passed_pawn_progress(pos, us),
            std::abs(ownMaterial - enemyMaterial) / 100 + king_pressure(pos, us)
              + undefended_attacked_pieces(pos, them),
            -undefended_attacked_pieces(pos, us) - king_pressure(pos, them),
            -std::abs(ownMaterial - enemyMaterial)
              - (pos.count<KNIGHT>() + pos.count<BISHOP>() + pos.count<ROOK>()
                 + pos.count<QUEEN>()) * 20,
            int((pos.key() ^ (pos.key() >> 32)) % 17) - 8};
}

}  // namespace Style

inline int style_move_bonus(Position&             pos,
                            Move                 move,
                            const Style::Features& before,
                            const OptionsMap&    options) {
    const Color us = pos.side_to_move();
    pos.do_move(move);
    const Style::Features after = Style::features(pos, us);
    pos.undo_move(move);

    int bonus = 0;
    for (usize i = 0; i < STYLE_OPTION_NB; ++i)
    {
        const int setting = int(options[std::string(StyleOptionNames[i])]);
        bonus += (after[i] - before[i]) * setting * StyleOptionWeights[i] / 100;
    }
    return std::clamp(bonus, -120, 120);
}

}  // namespace Stockfish::Search

#endif  // STYLE_H_INCLUDED
