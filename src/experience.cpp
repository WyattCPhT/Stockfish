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

#include "experience.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <limits>
#include <iterator>
#include <mutex>
#include <string_view>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "position.h"

namespace Stockfish {
namespace {

constexpr std::array<char, 8> Magic{'S', 'F', 'E', 'X', 'P', '0', '1', '\0'};
constexpr u32 FormatVersion   = 1;
constexpr u32 KeySchema       = 1;
constexpr u32 HeaderSize      = 56;
constexpr u32 RecordSize      = 84;
constexpr u32 MaxRecordCount  = 100'000'000;
constexpr u16 ExactScore      = 1;
constexpr u16 Rule50Sensitive = 2;

void put_u16(std::string& out, u16 value) {
    out.push_back(char(value));
    out.push_back(char(value >> 8));
}
void put_u32(std::string& out, u32 value) {
    for (int i = 0; i < 4; ++i)
        out.push_back(char(value >> (8 * i)));
}
void put_u64(std::string& out, u64 value) {
    for (int i = 0; i < 8; ++i)
        out.push_back(char(value >> (8 * i)));
}
u16 get_u16(std::string_view data, usize& offset) {
    const u16 value = u16(u8(data[offset])) | (u16(u8(data[offset + 1])) << 8);
    offset += 2;
    return value;
}
u32 get_u32(std::string_view data, usize& offset) {
    u32 value = 0;
    for (int i = 0; i < 4; ++i)
        value |= u32(u8(data[offset++])) << (8 * i);
    return value;
}
u64 get_u64(std::string_view data, usize& offset) {
    u64 value = 0;
    for (int i = 0; i < 8; ++i)
        value |= u64(u8(data[offset++])) << (8 * i);
    return value;
}
u32 crc32(std::string_view data) {
    u32 crc = 0xffffffffU;
    for (unsigned char byte : data)
    {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320U & (0U - (crc & 1)));
    }
    return ~crc;
}
void encode_entry(std::string& out, const Experience::Entry& entry) {
    put_u64(out, entry.key);
    put_u64(out, entry.fingerprint);
    put_u16(out, entry.move.raw());
    out.push_back(char(entry.bound));
    out.push_back(char(entry.source));
    put_u32(out, u32(entry.score));
    put_u32(out, entry.variance);
    put_u16(out, entry.depth);
    put_u16(out, entry.effectiveDepth);
    put_u32(out, entry.weight);
    put_u32(out, entry.observations);
    put_u64(out, entry.nodes);
    put_u64(out, entry.lastSeen);
    put_u64(out, entry.engineId);
    put_u64(out, entry.networkId);
    put_u16(out, entry.wins);
    put_u16(out, entry.draws);
    put_u16(out, entry.losses);
    put_u16(out, entry.contradictions);
    out.push_back(char(entry.quality));
    out.push_back(char(entry.resultReliability));
    put_u16(out, entry.flags);
}

bool valid_entry(const Experience::Entry& entry) {
    const Move move(entry.move.raw());
    return entry.fingerprint != 0 && move.is_ok()
        && (entry.bound == BOUND_EXACT || entry.bound == BOUND_LOWER
            || entry.bound == BOUND_UPPER)
        && entry.score > -VALUE_INFINITE && entry.score < VALUE_INFINITE
        && (entry.flags & ~(ExactScore | Rule50Sensitive)) == 0;
}

}  // namespace

u64 Experience::metadata_id(std::string_view value) {
    // FNV-1a provides a stable compatibility tag, not a cryptographic identity.
    u64 hash = 14695981039346656037ULL;
    for (unsigned char byte : value)
    {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash ? hash : 1;
}

u64 Experience::position_fingerprint(const Position& position) {
    // Verify the Zobrist key with all piece-square assignments and rule context.
    // This distinguishes Chess960 castling layouts with identical ordinary piece
    // placement, as well as halfmove clocks and en-passant/castling state.
    u64 hash = 0x9e3779b97f4a7c15ULL;
    const auto mix = [&hash](u64 value) {
        value += 0x9e3779b97f4a7c15ULL;
        value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
        value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
        hash ^= value ^ (value >> 31);
        hash = (hash << 27) | (hash >> 37);
        hash = hash * 5 + 0x52dce729;
    };

    for (Square square = SQ_A1; square <= SQ_H8; ++square)
        mix(u64(position.piece_on(square)) | (u64(square) << 8));

    mix(u64(position.side_to_move()));
    mix(u64(position.is_chess960()));
    mix(u64(position.rule50_count()));
    mix(u64(position.ep_square()));
    for (CastlingRights right : {WHITE_OO, WHITE_OOO, BLACK_OO, BLACK_OOO})
        if (position.can_castle(right))
            mix(u64(right) | (u64(position.castling_rook_square(right)) << 8));

    return hash ? hash : 1;
}

int Experience::confidence(const Entry& entry, u64 engineId, u64 networkId) {
    // A bounded quality score (not a calibrated probability). Network mismatch
    // halves confidence; repeated correlated visits are capped at five votes.
    if (entry.bound != BOUND_EXACT || !(entry.flags & ExactScore) || entry.depth < 1)
        return 0;

    const int effective = std::min<int>(entry.effectiveDepth, entry.depth);
    const int depthScore = std::min(40, effective * 3);
    const int observations = std::min<u32>(entry.observations, 5);
    const int supportScore = observations * 8;
    const int variancePenalty = std::min<u32>(30, entry.variance / 64);
    const int contradictionPenalty = std::min<u16>(30, entry.contradictions * 5);
    int score = std::clamp(depthScore + supportScore - variancePenalty - contradictionPenalty, 0, 100);
    if (entry.networkId != networkId)
        score /= 2;
    if (entry.engineId != engineId)
        score = score * 3 / 4;
    return score;
}

void Experience::set_memory_limit(usize megabytes) {
    std::unique_lock<std::shared_mutex> lock(mutex);
    memoryLimitMB = std::max<usize>(1, megabytes);
}
void Experience::set_file_limit(usize megabytes) {
    std::unique_lock<std::shared_mutex> lock(mutex);
    fileLimitMB = std::max<usize>(1, megabytes);
}
void Experience::set_read_only(bool value) {
    std::unique_lock<std::shared_mutex> lock(mutex);
    readOnly = value;
}
void Experience::set_max_moves(usize moves) {
    std::unique_lock<std::shared_mutex> lock(mutex);
    maxMoves = std::max<usize>(1, moves);
}

bool Experience::read_file(const std::filesystem::path& path, Index& result, Stats& stats,
                           std::string& error, bool missingIsEmpty) const {
    std::error_code ec;
    const u64 fileSize = std::filesystem::file_size(path, ec);
    if (ec)
    {
        if (ec == std::errc::no_such_file_or_directory && missingIsEmpty)
            return true;
        error = "cannot determine experience database size: " + ec.message();
        return false;
    }
    usize fileLimit;
    {
        std::shared_lock<std::shared_mutex> lock(mutex);
        fileLimit = fileLimitMB;
    }
    if (fileSize > u64(fileLimit) * 1024 * 1024)
    {
        error = "experience database exceeds Experience Max File MB";
        return false;
    }
    if (fileSize >= HeaderSize)
    {
        usize memoryLimit;
        {
            std::shared_lock<std::shared_mutex> lock(mutex);
            memoryLimit = memoryLimitMB;
        }
        const u64 maximumRecords = (fileSize - HeaderSize) / RecordSize;
        if (maximumRecords > u64(memoryLimit) * 1024 * 1024 / 256)
        {
            error = "experience database exceeds Experience Memory MB";
            return false;
        }
    }

    std::ifstream file(path, std::ios::binary);
    if (!file)
    {
        error = "cannot open experience database";
        return false;
    }

    std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (bytes.size() != fileSize)
    {
        error = "experience database changed while it was being read";
        return false;
    }
    if (bytes.size() < HeaderSize)
    {
        error = "experience database header is truncated";
        return false;
    }

    const std::string_view data(bytes);
    if (!std::equal(Magic.begin(), Magic.end(), data.begin()))
    {
        error = "experience database magic does not match";
        return false;
    }

    usize offset = Magic.size();
    const u32 version = get_u32(data, offset);
    const u32 keySchema = get_u32(data, offset);
    const u64 count = get_u64(data, offset);
    (void) get_u64(data, offset);  // Writer engine ID; records carry their own IDs.
    (void) get_u64(data, offset);  // Writer NNUE ID; records carry their own IDs.
    const u64 bodySize = get_u64(data, offset);
    const u32 bodyCrc = get_u32(data, offset);
    (void) get_u32(data, offset);  // Header CRC reserved for format v2.

    if (version != FormatVersion || keySchema != KeySchema)
    {
        error = "unsupported experience database format or key schema";
        return false;
    }
    if (count > MaxRecordCount || bodySize != count * RecordSize
        || bodySize != bytes.size() - HeaderSize
        || crc32(data.substr(HeaderSize)) != bodyCrc)
    {
        error = "experience database length or checksum is invalid";
        return false;
    }

    offset = HeaderSize;
    for (u64 i = 0; i < count; ++i)
    {
        Entry entry{};
        entry.key = get_u64(data, offset);
        entry.fingerprint = get_u64(data, offset);
        entry.move = Move(get_u16(data, offset));
        entry.bound = Bound(u8(data[offset++]));
        entry.source = u8(data[offset++]);
        const u32 rawScore = get_u32(data, offset);
        entry.score = Value(rawScore <= u32(std::numeric_limits<i32>::max())
                              ? i64(rawScore)
                              : i64(rawScore) - (i64(1) << 32));
        entry.variance = get_u32(data, offset);
        entry.depth = get_u16(data, offset);
        entry.effectiveDepth = get_u16(data, offset);
        entry.weight = get_u32(data, offset);
        entry.observations = get_u32(data, offset);
        entry.nodes = get_u64(data, offset);
        entry.lastSeen = get_u64(data, offset);
        entry.engineId = get_u64(data, offset);
        entry.networkId = get_u64(data, offset);
        entry.wins = get_u16(data, offset);
        entry.draws = get_u16(data, offset);
        entry.losses = get_u16(data, offset);
        entry.contradictions = get_u16(data, offset);
        entry.quality = u8(data[offset++]);
        entry.resultReliability = u8(data[offset++]);
        entry.flags = get_u16(data, offset);

        if (!valid_entry(entry))
        {
            error = "experience database contains an invalid record";
            return false;
        }
        auto& candidates = result[entry.key];
        auto existing = std::find_if(candidates.begin(), candidates.end(), [&](const Entry& e) {
            return e.fingerprint == entry.fingerprint && e.move == entry.move;
        });
        if (existing == candidates.end())
            candidates.push_back(entry);
        else if (entry.depth > existing->depth
                 || (entry.depth == existing->depth && entry.observations > existing->observations))
            *existing = entry;
    }

    stats.moves = 0;
    for (const auto& [key, candidates] : result)
    {
        (void) key;
        stats.moves += candidates.size();
    }
    stats.positions = result.size();
    stats.bytes = bytes.size();
    return true;
}

bool Experience::load(const std::filesystem::path& path, std::string& error) {
    Index loaded;
    Stats loadedStats;
    if (!read_file(path, loaded, loadedStats, error, true))
    {
        std::unique_lock<std::shared_mutex> lock(mutex);
        autoSaveAllowed = false;
        return false;
    }

    usize memoryLimit;
    {
        std::shared_lock<std::shared_mutex> lock(mutex);
        memoryLimit = memoryLimitMB;
    }
    const usize estimate = loadedStats.moves * 256;
    if (loadedStats.moves > std::numeric_limits<usize>::max() / 256
        || estimate > memoryLimit * 1024 * 1024)
    {
        error = "experience database exceeds Experience Memory MB";
        std::unique_lock<std::shared_mutex> lock(mutex);
        autoSaveAllowed = false;
        return false;
    }

    std::unique_lock<std::shared_mutex> lock(mutex);
    entries = std::move(loaded);
    ++revision;
    counters = {};
    counters.positions = loadedStats.positions;
    counters.moves = loadedStats.moves;
    counters.bytes = loadedStats.bytes;
    counters.memoryBytes = estimate;
    for (const auto& [key, candidates] : entries)
    {
        (void) key;
        for (const Entry& entry : candidates)
        {
            counters.observations += entry.observations;
            counters.contradictions += entry.contradictions;
        }
    }
    dirty = false;
    autoSaveAllowed = true;
    return true;
}

bool Experience::verify(const std::filesystem::path& path, std::string& error) const {
    Index verified;
    Stats verifiedStats;
    return read_file(path, verified, verifiedStats, error);
}

bool Experience::auto_save_allowed() const {
    std::shared_lock<std::shared_mutex> lock(mutex);
    return autoSaveAllowed;
}

std::vector<Experience::Entry> Experience::lookup(const Position& position) const {
    std::unique_lock<std::shared_mutex> lock(mutex);
    ++counters.lookups;
    const auto found = entries.find(position.key());
    if (found == entries.end())
        return {};

    const u64 fingerprint = position_fingerprint(position);
    std::vector<Entry> result;
    for (const Entry& entry : found->second)
        if (entry.fingerprint == fingerprint && entry.bound == BOUND_EXACT
            && (entry.flags & ExactScore) && position.legal(entry.move))
            result.push_back(entry);

    if (!result.empty())
        ++counters.hits;
    return result;
}

bool Experience::observe(const Position& position, Move move, Value score, Depth depth, u64 nodes,
                         u64 engineId, u64 networkId) {
    if (!move || !position.legal(move) || depth < 1 || nodes == 0 || is_decisive(score)
        || score <= -VALUE_INFINITE || score >= VALUE_INFINITE)
        return false;

    const Key key = position.key();
    const u64 fingerprint = position_fingerprint(position);
    const u64 timestamp = u64(std::chrono::duration_cast<std::chrono::seconds>(
      std::chrono::system_clock::now().time_since_epoch()).count());

    std::unique_lock<std::shared_mutex> lock(mutex);
    if (readOnly)
    {
        ++counters.rejected;
        return false;
    }
    auto positionIt = entries.find(key);
    auto entry = positionIt == entries.end()
      ? Entries::iterator{}
      : std::find_if(positionIt->second.begin(), positionIt->second.end(), [&](const Entry& e) {
            return e.fingerprint == fingerprint && e.move == move;
        });

    if (positionIt == entries.end() || entry == positionIt->second.end())
    {
        const usize positionMoves = positionIt == entries.end() ? 0
          : std::count_if(positionIt->second.begin(), positionIt->second.end(),
              [fingerprint](const Entry& candidate) { return candidate.fingerprint == fingerprint; });
        if (positionMoves >= maxMoves
            || counters.memoryBytes + 256 > memoryLimitMB * 1024 * 1024)
        {
            ++counters.rejected;
            return false;
        }
        auto& candidates = entries[key];
        candidates.push_back(Entry{key, fingerprint, move, BOUND_EXACT, 0, score, 0,
                                   u16(std::min(depth, 65535)), u16(std::min(depth, 65535)),
                                   1, 1, nodes, timestamp, engineId, networkId, 0, 0, 0, 0,
                                   100, 0, u16(ExactScore | Rule50Sensitive)});
        ++counters.moves;
        if (positionMoves == 0)
            ++counters.positions;
        counters.memoryBytes += 256;
    }
    else
    {
        // Same-engine repeated searches are useful, but cap their aggregate weight
        // so many correlated shallow observations cannot dominate deeper evidence.
        const bool networkChanged = entry->networkId != networkId;
        const bool engineChanged = entry->engineId != engineId;
        const bool incompatible = networkChanged || engineChanged;
        const bool contradiction = !incompatible && std::abs(score - entry->score) > 96;
        if (incompatible)
        {
            entry->networkId = networkId;
            entry->engineId = engineId;
            entry->score = score;
            entry->variance = 0;
            entry->weight = 0;
        }
        if (contradiction)
        {
            entry->contradictions = std::min<u16>(65535, entry->contradictions + 1);
            ++counters.contradictions;
        }

        const u32 oldWeight = incompatible ? 0 : std::min<u32>(entry->weight, 8);
        const u32 oldObservations = entry->observations;
        const u32 newWeight = std::min<u32>(u32(std::max(1, depth - int(entry->depth) + 2)), 4);
        const u32 totalWeight = oldWeight + newWeight;
        const i64 difference = i64(score) - entry->score;
        entry->variance = oldWeight == 0 ? 0 : u32(std::min<u64>(std::numeric_limits<u32>::max(),
          (u64(oldWeight) * entry->variance
           + u64(newWeight) * u64(difference * difference)) / totalWeight));
        entry->score = Value((i64(entry->score) * oldWeight + i64(score) * newWeight) / totalWeight);
        entry->weight = std::min<u32>(oldWeight + newWeight, 8);
        entry->observations = incompatible ? 1
          : std::min<u32>(oldObservations + 1, 1000000);
        entry->depth = std::max<u16>(entry->depth, u16(std::min(depth, 65535)));
        entry->effectiveDepth = std::max<u16>(entry->effectiveDepth, u16(std::min(depth, 65535)));
        entry->nodes = std::min<u64>(std::numeric_limits<u64>::max() - nodes, entry->nodes) + nodes;
        entry->lastSeen = timestamp;
        entry->engineId = engineId;
    }

    ++counters.observations;
    dirty = true;
    ++revision;
    return true;
}

Experience::Stats Experience::stats() const {
    std::shared_lock<std::shared_mutex> lock(mutex);
    Stats result = counters;
    result.positions = 0;
    for (const auto& [key, candidates] : entries)
    {
        (void) key;
        std::vector<u64> fingerprints;
        fingerprints.reserve(candidates.size());
        for (const Entry& entry : candidates)
            if (std::find(fingerprints.begin(), fingerprints.end(), entry.fingerprint)
                == fingerprints.end())
                fingerprints.push_back(entry.fingerprint);
        result.positions += fingerprints.size();
    }
    result.moves = 0;
    for (const auto& [key, candidates] : entries)
    {
        (void) key;
        result.moves += candidates.size();
    }
    return result;
}

void Experience::reset() {
    std::unique_lock<std::shared_mutex> lock(mutex);
    entries.clear();
    counters = {};
    dirty = false;
    autoSaveAllowed = true;
    ++revision;
}

void Experience::clear() {
    std::unique_lock<std::shared_mutex> lock(mutex);
    entries.clear();
    counters = {};
    dirty = true;
    autoSaveAllowed = true;
    ++revision;
}

bool Experience::save(const std::filesystem::path& path, u64 engineId, u64 networkId,
                      std::string& error) {
    return write_file(path, engineId, networkId, error, false);
}
bool Experience::save(const std::filesystem::path& path, u64 engineId, u64 networkId,
                      std::string& error, bool force) {
    return write_file(path, engineId, networkId, error, force);
}

bool Experience::write_file(const std::filesystem::path& path, u64 engineId, u64 networkId,
                             std::string& error, bool force) {
    std::unique_lock<std::shared_mutex> lock(mutex);
    if (readOnly && !force)
    {
        error = "experience database is read-only";
        return false;
    }
    const u64 savedRevision = revision;
    if (!dirty && !force)
        return true;

    std::vector<Entry> records;
    records.reserve(counters.moves);
    for (const auto& [key, candidates] : entries)
    {
        (void) key;
        records.insert(records.end(), candidates.begin(), candidates.end());
    }
    std::sort(records.begin(), records.end(), [](const Entry& lhs, const Entry& rhs) {
        return lhs.key != rhs.key ? lhs.key < rhs.key
                                  : lhs.fingerprint != rhs.fingerprint
                                      ? lhs.fingerprint < rhs.fingerprint
                                      : lhs.move.raw() < rhs.move.raw();
    });

    std::string body;
    body.reserve(records.size() * RecordSize);
    for (const Entry& entry : records)
        encode_entry(body, entry);

    const u64 maximumBytes = u64(fileLimitMB) * 1024 * 1024;
    if (body.size() + HeaderSize > maximumBytes)
    {
        error = "experience database exceeds Experience Max File MB";
        return false;
    }

    std::string bytes(Magic.begin(), Magic.end());
    put_u32(bytes, FormatVersion);
    put_u32(bytes, KeySchema);
    put_u64(bytes, records.size());
    put_u64(bytes, engineId);
    put_u64(bytes, networkId);
    put_u64(bytes, body.size());
    put_u32(bytes, crc32(body));
    put_u32(bytes, 0);
    bytes += body;

    std::error_code directoryError;
    if (path.has_parent_path())
    {
        std::filesystem::create_directories(path.parent_path(), directoryError);
        if (directoryError)
        {
            error = "cannot create experience database directory: " + directoryError.message();
            return false;
        }
    }

    std::filesystem::path temporary = path;
    temporary += ".tmp";
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        if (!file || !file.write(bytes.data(), std::streamsize(bytes.size())))
        {
            error = "cannot write experience database temporary file";
            return false;
        }
        file.flush();
        if (!file)
        {
            error = "cannot flush experience database temporary file";
            return false;
        }
    }

#ifdef _WIN32
    if (!MoveFileExW(temporary.c_str(), path.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
    {
        error = "cannot atomically replace experience database (Windows error "
              + std::to_string(GetLastError()) + ")";
        return false;
    }
#else
    std::error_code ec;
    std::filesystem::rename(temporary, path, ec);
    if (ec)
    {
        error = "cannot atomically replace experience database: " + ec.message();
        return false;
    }
#endif

    counters.bytes = bytes.size();
    dirty = (revision != savedRevision);
    return true;
}

}  // namespace Stockfish
