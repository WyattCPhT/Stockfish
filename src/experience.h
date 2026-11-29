/*
  Stockfish, a UCI chess playing engine derived from Glaurung 2.1
  Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS file)

  Stockfish is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Stockfish is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
*/

#ifndef EXPERIENCE_H_INCLUDED
#define EXPERIENCE_H_INCLUDED

#include <cstdint>
#include <filesystem>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "types.h"

namespace Stockfish {

class Position;

// Persistent, confidence-gated position experience. This is deliberately separate
// from the transposition table: its values are never search bounds.
class Experience {
   public:
    struct Entry {
        Key      key;
        u64      fingerprint;
        Move     move;
        Bound    bound;
        u8       source;
        Value    score;
        u32      variance;
        u16      depth;
        u16      effectiveDepth;
        u32      weight;
        u32      observations;
        u64      nodes;
        u64      lastSeen;
        u64      engineId;
        u64      networkId;
        u16      wins;
        u16      draws;
        u16      losses;
        u16      contradictions;
        u8       quality;
        u8       resultReliability;
        u16      flags;
    };

    struct Stats {
        u64 positions       = 0;
        u64 moves           = 0;
        u64 observations    = 0;
        u64 contradictions  = 0;
        u64 rejected        = 0;
        u64 lookups         = 0;
        u64 hits            = 0;
        u64 bytes           = 0;
        u64 memoryBytes     = 0;
    };

    Experience() = default;
    Experience(const Experience&)            = delete;
    Experience& operator=(const Experience&) = delete;

    static u64 metadata_id(std::string_view value);
    static int confidence(const Entry& entry, u64 engineId, u64 networkId);
    static u64 position_fingerprint(const Position& position);

    void set_memory_limit(usize megabytes);
    void set_file_limit(usize megabytes);
    void set_read_only(bool readOnly);
    void set_max_moves(usize moves);

    bool load(const std::filesystem::path& path, std::string& error);
    void reset();
    bool save(const std::filesystem::path& path, u64 engineId, u64 networkId,
              std::string& error);
    bool save(const std::filesystem::path& path, u64 engineId, u64 networkId,
              std::string& error, bool force);
    bool verify(const std::filesystem::path& path, std::string& error) const;
    bool auto_save_allowed() const;

    std::vector<Entry> lookup(const Position& position) const;
    bool observe(const Position& position, Move move, Value score, Depth depth, u64 nodes,
                 u64 engineId, u64 networkId);
    Stats stats() const;
    void clear();

   private:
    using Entries = std::vector<Entry>;
    using Index   = std::unordered_map<Key, Entries>;

    bool read_file(const std::filesystem::path& path, Index& result, Stats& stats,
                   std::string& error, bool missingIsEmpty = false) const;
    bool write_file(const std::filesystem::path& path, u64 engineId, u64 networkId,
                    std::string& error, bool force);

    mutable std::shared_mutex mutex;
    Index                    entries;
    mutable Stats            counters;
    usize                    memoryLimitMB = 128;
    usize                    fileLimitMB   = 1024;
    usize                    maxMoves      = 4;
    bool                     dirty         = false;
    bool                     readOnly      = false;
    bool                     autoSaveAllowed = true;
    u64                      revision      = 0;
};

}  // namespace Stockfish

#endif  // #ifndef EXPERIENCE_H_INCLUDED
