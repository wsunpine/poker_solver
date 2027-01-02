#include "postflop_solver.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "cards.h"

namespace {
constexpr int kDeck = 52;

// Cards are numbered 13 * suit + rank.
int swap_suit(int card, int a, int b) {
    int suit = card / 13;
    return card % 13 + 13 * (suit == a ? b : suit == b ? a : suit);
}

int hole_key(int c1, int c2) {
    return std::min(c1, c2) * kDeck + std::max(c1, c2);
}

std::string action_name(const TreeNode &parent, const TreeNode &child) {
    int player = parent.player;
    int before = player == 0 ? parent.contrib0 : parent.contrib1;
    int after = player == 0 ? child.contrib0 : child.contrib1;
    int owed = std::max(parent.contrib0, parent.contrib1) - before;
    if (owed > 0 && child.terminal_winner == 1 - player) {
        return "f";
    }
    if (after - before == owed) {
        return "c";
    }
    return (owed == 0 ? "b" : "r") + std::to_string(after - before - owed);
}

std::vector<std::string> node_paths(const Tree &tree) {
    std::vector<std::string> paths(tree.nodes.size());
    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        for (int child : tree.nodes[i].next) {
            std::string name = action_name(tree.nodes[i], tree.nodes[child]);
            paths[child] = paths[i].empty() ? name : paths[i] + "/" + name;
        }
    }
    return paths;
}

Tree showdown_only() {
    Tree tree;
    tree.nodes.push_back(TreeNode{});
    return tree;
}

const std::vector<double> &fallback(const std::vector<double> &sizes, const std::vector<double> &other) {
    return sizes.empty() ? other : sizes;
}

void decode(const std::int16_t *in, float scale, std::size_t size, float *out) {
    for (std::size_t i = 0; i < size; ++i) {
        out[i] = static_cast<float>(in[i]) * scale;
    }
}

float encode(const float *in, std::size_t size, std::int16_t *out) {
    float top = 0.0f;
    for (std::size_t i = 0; i < size; ++i) {
        top = std::max(top, std::fabs(in[i]));
    }
    if (top <= 0.0f) {
        std::fill(out, out + size, std::int16_t(0));
        return 0.0f;
    }
    float factor = 32767.0f / top;
    for (std::size_t i = 0; i < size; ++i) {
        float scaled = in[i] * factor;
        out[i] = static_cast<std::int16_t>(static_cast<int>(scaled + (scaled < 0.0f ? -0.5f : 0.5f)));
    }
    return top / 32767.0f;
}
}

PostflopSolver::PostflopSolver(const SubgameConfig &config, const PostflopOptions &options)
    : board_(config.board_cards), pot_(config.pot), stack_(config.stack), isomorphism_(options.isomorphism) {
    if (board_.size() != 3 && board_.size() != 4) {
        throw std::runtime_error("Postflop solver requires 3 or 4 board cards");
    }
    if (pot_ <= 0 || stack_ <= 0) {
        throw std::runtime_error("Postflop solver requires a positive pot and stack");
    }
    threads_ = options.threads > 0 ? options.threads : static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    build_root(config);
    build_next(root_, board_);
    if (board_.size() == 3) {
        parallel(static_cast<int>(root_.next.size()), [&](int task, int) {
            std::vector<int> board = board_;
            board.push_back(root_.next[task].card);
            build_next(root_.next[task], board);
        });
    }
    betting_ = build_betting(config, static_cast<int>(board_.size()), pot_, 0);

    std::size_t cells = 0;
    for (const auto &line : betting_->next) {
        for (const Deal &deal : root_.next) {
            cells += count_cells(*line, deal);
        }
    }
    memory_ = cells * sizeof(std::int16_t);
    if (static_cast<double>(memory_) > options.max_memory_gb * 1e9) {
        std::ostringstream message;
        message << "This game needs about " << std::ceil(memory_ / 1e8) / 10 << " GB (limit " << options.max_memory_gb
                << "). Use fewer bet sizes or tighter ranges.";
        throw std::runtime_error(message.str());
    }
    std::size_t cards = root_.next.size();
    games_.resize(betting_->next.size() * cards);
    parallel(static_cast<int>(games_.size()),
             [&](int task, int) { build_subgame(games_[task], *betting_->next[task / cards], root_.next[task % cards]); });

    std::size_t count = betting_->tree.nodes.size();
    regrets_.resize(count);
    sums_.resize(count);
    reach_.resize(count);
    strategy_.resize(count);
    values_.resize(count);
    evs_.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
        const TreeNode &node = betting_->tree.nodes[i];
        if (node.player >= 0) {
            std::size_t size = node.action_count * root_.sides[node.player].cards.size();
            regrets_[i].assign(size, 0.0f);
            sums_[i].assign(size, 0.0f);
            strategy_[i].resize(size);
        }
    }
    std::size_t need = 0;
    for (const auto &line : betting_->next) {
        need = std::max(need, arena_need(*line));
    }
    arenas_.resize(threads_);
    for (Arena &arena : arenas_) {
        arena.data.resize(need + 4 * std::max(root_.sides[0].cards.size(), root_.sides[1].cards.size()));
    }
}

template <typename Work> void PostflopSolver::parallel(int tasks, const Work &work) const {
    std::atomic<int> next{0};
    std::exception_ptr failure;
    std::mutex lock;
    auto loop = [&](int thread) {
        try {
            for (int task = next++; task < tasks; task = next++) {
                work(task, thread);
            }
        } catch (...) {
            std::lock_guard<std::mutex> guard(lock);
            failure = std::current_exception();
            next = tasks;
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads_; ++i) {
        pool.emplace_back(loop, i);
    }
    loop(0);
    for (std::thread &thread : pool) {
        thread.join();
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
}

// Setup ---------------------------------------------------------------------------------

void PostflopSolver::build_root(const SubgameConfig &config) {
    std::array<std::unordered_map<int, int>, 2> index;
    for (int p = 0; p < 2; ++p) {
        std::vector<std::array<int, 2>> hands = config.players[p].hands;
        std::vector<double> weights = config.players[p].weights;
        if (hands.empty()) {
            for (int a = 0; a < kDeck; ++a) {
                for (int b = a + 1; b < kDeck; ++b) {
                    hands.push_back({a, b});
                }
            }
        }
        if (weights.empty()) {
            weights.assign(hands.size(), 1.0);
        }
        Side &side = root_.sides[p];
        double total = 0.0;
        for (std::size_t i = 0; i < hands.size(); ++i) {
            int c1 = std::min(hands[i][0], hands[i][1]);
            int c2 = std::max(hands[i][0], hands[i][1]);
            bool blocked = std::any_of(board_.begin(), board_.end(), [&](int c) { return c == c1 || c == c2; });
            if (blocked || weights[i] <= 0.0) {
                continue;
            }
            int slot = static_cast<int>(side.cards.size());
            if (!index[p].emplace(hole_key(c1, c2), slot).second) {
                throw std::runtime_error("Duplicate hand in range");
            }
            side.global.push_back(slot);
            side.parent.push_back(slot);
            side.cards.push_back(Hole{c1, c2});
            weights_[p].push_back(static_cast<float>(weights[i]));
            total += weights[i];
        }
        if (total <= 0.0) {
            throw std::runtime_error("A range has no hands on this board");
        }
        for (float &w : weights_[p]) {
            w = static_cast<float>(w / total);
        }
    }
    for (int p = 0; p < 2; ++p) {
        for (const Hole &hole : root_.sides[p].cards) {
            auto at = index[1 - p].find(hole_key(hole.c1, hole.c2));
            root_.sides[p].same.push_back(at == index[1 - p].end() ? -1 : at->second);
        }
    }
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            bool equal = true;
            for (int p = 0; p < 2 && equal; ++p) {
                const Side &side = root_.sides[p];
                for (std::size_t h = 0; h < side.cards.size() && equal; ++h) {
                    int c1 = swap_suit(side.cards[h].c1, a, b);
                    int c2 = swap_suit(side.cards[h].c2, a, b);
                    bool blocked =
                        std::any_of(board_.begin(), board_.end(), [&](int c) { return c == c1 || c == c2; });
                    auto at = index[p].find(hole_key(c1, c2));
                    // Hands blocked after the swap only matter if the board is not symmetric,
                    // and then the swap is rejected anyway.
                    equal = blocked || (at != index[p].end() && std::fabs(weights_[p][at->second] - weights_[p][h]) <=
                                                                    1e-4f * weights_[p][h]);
                }
            }
            ranges_swap_[a][b] = equal;
        }
    }
}

bool PostflopSolver::swappable(int a, int b, const std::vector<int> &board) const {
    return ranges_swap_[a][b] && std::all_of(board.begin(), board.end(), [&](int card) {
               return std::find(board.begin(), board.end(), swap_suit(card, a, b)) != board.end();
           });
}

void PostflopSolver::build_next(Deal &deal, const std::vector<int> &board) const {
    std::array<std::unordered_map<int, int>, 2> index;
    for (int p = 0; p < 2; ++p) {
        for (std::size_t h = 0; h < deal.sides[p].cards.size(); ++h) {
            index[p][hole_key(deal.sides[p].cards[h].c1, deal.sides[p].cards[h].c2)] = static_cast<int>(h);
        }
    }
    bool river = board.size() == 4;
    std::array<int, kDeck> slot;
    slot.fill(-1);
    for (int card = 0; card < kDeck; ++card) {
        if (std::find(board.begin(), board.end(), card) != board.end()) {
            continue;
        }
        int suit = card / 13;
        int lowest = suit;
        for (int other = 0; isomorphism_ && other < suit && lowest == suit; ++other) {
            if (swappable(other, suit, board)) {
                lowest = other;
            }
        }
        if (lowest != suit) {
            Twin twin;
            for (int p = 0; p < 2; ++p) {
                for (const Hole &hole : deal.sides[p].cards) {
                    twin.hands[p].push_back(
                        index[p].at(hole_key(swap_suit(hole.c1, lowest, suit), swap_suit(hole.c2, lowest, suit))));
                }
            }
            deal.next[slot[swap_suit(card, lowest, suit)]].twins.push_back(std::move(twin));
            continue;
        }

        Deal child;
        child.card = card;
        std::array<std::vector<Strength>, 2> strengths;
        std::vector<Strength> ordered;
        for (int p = 0; river && p < 2; ++p) {
            for (const Hole &hole : deal.sides[p].cards) {
                Strength value{};
                if (hole.c1 != card && hole.c2 != card) {
                    value = evaluate_7({hole.c1, hole.c2, board[0], board[1], board[2], board[3], card});
                    ordered.push_back(value);
                }
                strengths[p].push_back(value);
            }
        }
        std::sort(ordered.begin(), ordered.end());
        ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());

        std::array<std::vector<int>, 2> local;
        for (int p = 0; p < 2; ++p) {
            const Side &above = deal.sides[p];
            Side &side = child.sides[p];
            std::vector<std::pair<int, int>> ranked;
            for (std::size_t i = 0; i < above.cards.size(); ++i) {
                if (above.cards[i].c1 == card || above.cards[i].c2 == card) {
                    continue;
                }
                int rank = 0;
                if (river) {
                    auto at = std::lower_bound(ordered.begin(), ordered.end(), strengths[p][i]);
                    rank = static_cast<int>(at - ordered.begin());
                }
                ranked.emplace_back(rank, static_cast<int>(i));
            }
            std::sort(ranked.begin(), ranked.end());
            local[p].assign(above.cards.size(), -1);
            for (const auto &[strength, parent] : ranked) {
                local[p][parent] = static_cast<int>(side.cards.size());
                side.cards.push_back(above.cards[parent]);
                side.global.push_back(above.global[parent]);
                side.parent.push_back(parent);
                if (river) {
                    side.strength.push_back(strength);
                }
            }
        }
        for (int p = 0; p < 2; ++p) {
            for (int parent : child.sides[p].parent) {
                int other = deal.sides[p].same[parent];
                child.sides[p].same.push_back(other < 0 ? -1 : local[1 - p][other]);
            }
        }
        slot[card] = static_cast<int>(deal.next.size());
        deal.next.push_back(std::move(child));
    }
}

std::unique_ptr<PostflopSolver::Betting> PostflopSolver::build_betting(const SubgameConfig &config, int street,
                                                                       int pot, int paid) const {
    auto betting = std::make_unique<Betting>();
    betting->pot = pot;
    betting->paid = paid;
    betting->river = street == 5;
    if (paid < stack_) {
        BettingConfig rules;
        rules.pot = pot;
        rules.stack = stack_ - paid;
        rules.include_all_in = config.include_all_in;
        rules.all_in_spr = config.all_in_spr;
        bool first = street == static_cast<int>(board_.size());
        const auto &bets = street == 4 ? config.turn_bet_sizes : config.river_bet_sizes;
        const auto &raises = street == 4 ? config.turn_raise_sizes : config.river_raise_sizes;
        rules.max_raises = first ? config.max_raises : street == 4 ? config.turn_max_raises : config.river_max_raises;
        for (int p = 0; p < 2; ++p) {
            rules.first_bets[p] = fallback(first ? config.first_bets[p] : bets, config.bet_sizes);
            rules.first_raises[p] = fallback(first ? config.first_raises[p] : raises,
                                             first ? config.bet_sizes : rules.first_bets[p]);
            rules.next_raises[p] = first ? fallback(config.next_raises[p], config.bet_sizes) : rules.first_raises[p];
        }
        betting->tree = build_betting_tree(rules);
    } else {
        betting->tree = showdown_only();
    }
    const std::vector<TreeNode> &nodes = betting->tree.nodes;
    betting->line_of.assign(nodes.size(), -1);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        for (int p = 0; p < 2; ++p) {
            betting->rows[p].push_back(betting->row_count[p]);
            betting->row_count[p] += nodes[i].player == p ? 2 * nodes[i].action_count : 0;
        }
        if (!betting->river && nodes[i].player < 0 && nodes[i].terminal_winner < 0) {
            betting->line_of[i] = static_cast<int>(betting->next.size());
            betting->line_nodes.push_back(static_cast<int>(i));
            betting->next.push_back(
                build_betting(config, street + 1, pot + nodes[i].contrib0 + nodes[i].contrib1, paid + nodes[i].contrib0));
        }
    }
    return betting;
}

std::size_t PostflopSolver::count_cells(const Betting &betting, const Deal &deal) const {
    std::size_t total = 0;
    for (int p = 0; p < 2; ++p) {
        total += betting.row_count[p] * deal.sides[p].cards.size();
    }
    for (const auto &line : betting.next) {
        for (const Deal &next : deal.next) {
            total += count_cells(*line, next);
        }
    }
    return total;
}

std::size_t PostflopSolver::arena_need(const Betting &betting) const {
    // Every level holds a strategy, a reach, the action values and one update buffer; every
    // new card holds both reaches and the child's values.
    std::size_t hands = std::max(root_.sides[0].cards.size(), root_.sides[1].cards.size());
    std::size_t level = static_cast<std::size_t>(3 * betting.tree.max_actions + 1) * hands;
    std::size_t deeper = 0;
    for (const auto &line : betting.next) {
        deeper = std::max(deeper, arena_need(*line));
    }
    return level * (betting.tree.max_depth + 1) + 4 * hands + deeper;
}

void PostflopSolver::build_subgame(Subgame &game, const Betting &betting, const Deal &deal) {
    game.betting = &betting;
    game.deal = &deal;
    game.data.assign(betting.row_count[0] * deal.sides[0].cards.size() + betting.row_count[1] * deal.sides[1].cards.size(),
                     0);
    game.scale.assign(2 * betting.tree.nodes.size(), 0.0f);
    game.next.resize(betting.next.size() * deal.next.size());
    for (std::size_t i = 0; i < game.next.size(); ++i) {
        build_subgame(game.next[i], *betting.next[i / deal.next.size()], deal.next[i % deal.next.size()]);
    }
}

// Evaluation kernels --------------------------------------------------------------------

void PostflopSolver::live_weights(const Side &hero, const Side &villain, const float *opp, float *out) {
    double total = 0.0;
    std::array<double, kDeck> by_card{};
    for (std::size_t i = 0; i < villain.cards.size(); ++i) {
        total += opp[i];
        by_card[villain.cards[i].c1] += opp[i];
        by_card[villain.cards[i].c2] += opp[i];
    }
    for (std::size_t h = 0; h < hero.cards.size(); ++h) {
        // The identical combo is subtracted twice above, so add it back once.
        double same = hero.same[h] >= 0 ? opp[hero.same[h]] : 0.0;
        out[h] = static_cast<float>(total - by_card[hero.cards[h].c1] - by_card[hero.cards[h].c2] + same);
    }
}

void PostflopSolver::fold_values(const Side &hero, const Side &villain, const float *opp, double payoff, float *out) {
    live_weights(hero, villain, opp, out);
    for (std::size_t h = 0; h < hero.cards.size(); ++h) {
        out[h] = static_cast<float>(out[h] * payoff);
    }
}

void PostflopSolver::showdown_values(const Side &hero, const Side &villain, const float *opp, double pot,
                                 double contrib, float *out) {
    // value = pot/2 * (live + win - lose) - contrib * live, and live - lose is the weight of
    // hands that do not beat hero. Both sides are sorted by strength, so one sweep that reads
    // the running totals before and after adding each tie group finds both terms.
    const int hero_count = static_cast<int>(hero.cards.size());
    const int villain_count = static_cast<int>(villain.cards.size());
    double total = 0.0;
    std::array<double, kDeck> by_card{};
    auto add = [&](int v) {
        total += opp[v];
        by_card[villain.cards[v].c1] += opp[v];
        by_card[villain.cards[v].c2] += opp[v];
    };
    auto below = [&](int h) { return total - by_card[hero.cards[h].c1] - by_card[hero.cards[h].c2]; };
    // The identical combo is subtracted twice by ``below``, so add it back once.
    auto same = [&](int h) { return hero.same[h] >= 0 ? static_cast<double>(opp[hero.same[h]]) : 0.0; };
    int v = 0;
    for (int start = 0, end = 0; start < hero_count; start = end) {
        const int strength = hero.strength[start];
        for (; v < villain_count && villain.strength[v] < strength; ++v) {
            add(v);
        }
        for (end = start; end < hero_count && hero.strength[end] == strength; ++end) {
            out[end] = static_cast<float>(below(end));
        }
        for (; v < villain_count && villain.strength[v] == strength; ++v) {
            add(v);
        }
        for (int h = start; h < end; ++h) {
            out[h] += static_cast<float>(below(h) + same(h));
        }
    }
    for (; v < villain_count; ++v) {
        add(v);
    }
    const double half = 0.5 * pot;
    for (int h = 0; h < hero_count; ++h) {
        out[h] = static_cast<float>(half * out[h] - contrib * (below(h) + same(h)));
    }
}

void PostflopSolver::normalize(const float *weights, int actions, int hands, float *out) {
    // Regret matching for regrets; plain normalization for strategy sums.
    // Work in short blocks of hands so that every inner loop vectorizes.
    constexpr int kBlock = 64;
    const float uniform = 1.0f / static_cast<float>(actions);
    std::array<float, kBlock> total;
    for (int start = 0; start < hands; start += kBlock) {
        const int count = std::min(kBlock, hands - start);
        total.fill(0.0f);
        for (int a = 0; a < actions; ++a) {
            const float *row = weights + a * hands + start;
            for (int h = 0; h < count; ++h) {
                total[h] += std::max(row[h], 0.0f);
            }
        }
        for (int a = 0; a < actions; ++a) {
            const float *row = weights + a * hands + start;
            float *target = out + a * hands + start;
            for (int h = 0; h < count; ++h) {
                float share = std::max(row[h], 0.0f) / std::max(total[h], 1e-30f);
                target[h] = total[h] > 1e-30f ? share : uniform;
            }
        }
    }
}

void PostflopSolver::add_regrets(float *regrets, const float *values, const float *node_values, int actions,
                                 int hands) const {
    for (int a = 0; a < actions; ++a) {
        for (int h = 0; h < hands; ++h) {
            float old = regrets[a * hands + h];
            regrets[a * hands + h] =
                old * (old > 0.0f ? positive_keep_ : negative_keep_) + values[a * hands + h] - node_values[h];
        }
    }
}

void PostflopSolver::add_twins(const Deal &deal, int player, const float *full, std::size_t hands, float *out) {
    for (const Twin &twin : deal.twins) {
        const std::vector<int> &swapped = twin.hands[player];
        for (std::size_t h = 0; h < hands; ++h) {
            out[h] += full[swapped[h]];
        }
    }
}

// Later streets ---------------------------------------------------------------------------
//
// ``own`` is the probability that hero's play reaches the node, without the range weight,
// so that 16-bit strategy sums do not lose lightly weighted hands. ``opp`` includes it.

void PostflopSolver::deal_next(const Context &ctx, Subgame &game, int line, const float *own, const float *opp,
                               float *out) {
    const Deal &deal = *game.deal;
    const std::size_t hands = deal.sides[ctx.player].cards.size();
    const std::size_t mark = ctx.arena->used;
    std::array<float *, 2> reach;
    std::size_t widest = std::max(hands, deal.sides[1 - ctx.player].cards.size());
    for (int p = 0; p < 2; ++p) {
        reach[p] = ctx.arena->take(widest);
    }
    float *part = ctx.arena->take(hands);
    float *full = ctx.arena->take(hands);
    std::fill(out, out + hands, 0.0f);
    for (std::size_t c = 0; c < deal.next.size(); ++c) {
        const Deal &next = deal.next[c];
        for (int p = 0; p < 2; ++p) {
            const float *from = p == ctx.player ? own : opp;
            const std::vector<int> &parent = next.sides[p].parent;
            for (std::size_t h = 0; h < parent.size(); ++h) {
                reach[p][h] = from[parent[h]];
            }
        }
        visit(ctx, game.next[line * deal.next.size() + c], 0, reach[ctx.player], reach[1 - ctx.player], part);
        std::fill(full, full + hands, 0.0f);
        const std::vector<int> &parent = next.sides[ctx.player].parent;
        for (std::size_t h = 0; h < parent.size(); ++h) {
            full[parent[h]] = part[h];
            out[parent[h]] += part[h];
        }
        add_twins(next, ctx.player, full, hands, out);
    }
    // Only turns are dealt to inside a subgame: 52 cards minus four on the board and two hands.
    for (std::size_t h = 0; h < hands; ++h) {
        out[h] *= 1.0f / 44.0f;
    }
    ctx.arena->used = mark;
}

void PostflopSolver::visit(const Context &ctx, Subgame &game, int index, const float *own, const float *opp,
                           float *out) {
    const Betting &betting = *game.betting;
    const TreeNode &node = betting.tree.nodes[index];
    const Side &hero = game.deal->sides[ctx.player];
    const Side &villain = game.deal->sides[1 - ctx.player];
    int hands = static_cast<int>(hero.cards.size());
    if (node.player < 0) {
        double pot = betting.pot + node.contrib0 + node.contrib1;
        double contrib = betting.paid + (ctx.player == 0 ? node.contrib0 : node.contrib1);
        if (node.terminal_winner >= 0) {
            fold_values(hero, villain, opp, (node.terminal_winner == ctx.player ? pot : 0.0) - contrib, out);
        } else if (betting.river) {
            showdown_values(hero, villain, opp, pot, contrib, out);
        } else {
            deal_next(ctx, game, betting.line_of[index], own, opp, out);
        }
        return;
    }

    int actions = node.action_count;
    int actor_hands = static_cast<int>(game.deal->sides[node.player].cards.size());
    std::size_t size = static_cast<std::size_t>(actions) * actor_hands;
    std::int16_t *regrets = game.data.data() + betting.rows[0][index] * game.deal->sides[0].cards.size() +
                            betting.rows[1][index] * game.deal->sides[1].cards.size();
    std::int16_t *sums = regrets + size;
    float *scale = game.scale.data() + 2 * index;

    const std::size_t mark = ctx.arena->used;
    float *strategy = ctx.arena->take(size);
    float *reach = ctx.arena->take(actor_hands);
    float *values = ctx.arena->take(static_cast<std::size_t>(actions) * hands);

    bool training = ctx.mode == Mode::Train;
    bool mine = node.player == ctx.player;
    if (training || !mine) {
        float *buffer = ctx.arena->take(size);
        decode(training ? regrets : sums, scale[training ? 0 : 1], size, buffer);
        normalize(buffer, actions, actor_hands, strategy);
        ctx.arena->used -= size;
    }

    const float *base = mine ? own : opp;
    for (int a = 0; a < actions; ++a) {
        bool moves = !mine || training;
        if (moves) {
            for (int h = 0; h < actor_hands; ++h) {
                reach[h] = base[h] * strategy[a * actor_hands + h];
            }
        }
        visit(ctx, game, node.next[a], mine && moves ? reach : own, mine ? opp : reach, values + a * hands);
    }

    if (mine && !training) {
        std::copy(values, values + hands, out);
        for (int a = 1; a < actions; ++a) {
            for (int h = 0; h < hands; ++h) {
                out[h] = std::max(out[h], values[a * hands + h]);
            }
        }
    } else {
        std::fill(out, out + hands, 0.0f);
        for (int a = 0; a < actions; ++a) {
            for (int h = 0; h < hands; ++h) {
                out[h] += values[a * hands + h] * (mine ? strategy[a * hands + h] : 1.0f);
            }
        }
        if (mine) {
            float *buffer = ctx.arena->take(size);
            decode(regrets, scale[0], size, buffer);
            add_regrets(buffer, values, out, actions, hands);
            scale[0] = encode(buffer, size, regrets);
            decode(sums, scale[1] * sum_keep_, size, buffer);
            for (int a = 0; a < actions; ++a) {
                for (int h = 0; h < hands; ++h) {
                    buffer[a * hands + h] += own[h] * strategy[a * hands + h];
                }
            }
            scale[1] = encode(buffer, size, sums);
        }
    }
    ctx.arena->used = mark;
}

// First street ------------------------------------------------------------------------------

void PostflopSolver::solve_next(int player, Mode mode) {
    const std::size_t cards = root_.next.size();
    std::vector<std::vector<float>> results(games_.size());
    parallel(static_cast<int>(games_.size()), [&](int task, int thread) {
        const Deal &deal = root_.next[task % cards];
        int node = betting_->line_nodes[task / cards];
        Arena &arena = arenas_[thread];
        arena.used = 0;
        std::array<float *, 2> reach;
        for (int p = 0; p < 2; ++p) {
            const std::vector<int> &parent = deal.sides[p].parent;
            reach[p] = arena.take(parent.size());
            for (std::size_t h = 0; h < parent.size(); ++h) {
                reach[p][h] = reach_[node][p][parent[h]];
            }
        }
        results[task].resize(deal.sides[player].cards.size());
        visit(Context{player, mode, &arena}, games_[task], 0, reach[player], reach[1 - player], results[task].data());
    });

    // Reduce in a fixed order so results do not depend on the thread count.
    const std::size_t hands = root_.sides[player].cards.size();
    const float share = 1.0f / static_cast<float>(kDeck - static_cast<int>(board_.size()) - 4);
    std::vector<float> full(hands);
    for (std::size_t line = 0; line < betting_->next.size(); ++line) {
        std::vector<float> &total = values_[betting_->line_nodes[line]];
        total.assign(hands, 0.0f);
        for (std::size_t c = 0; c < cards; ++c) {
            const std::vector<int> &parent = root_.next[c].sides[player].parent;
            std::fill(full.begin(), full.end(), 0.0f);
            for (std::size_t h = 0; h < parent.size(); ++h) {
                full[parent[h]] = results[line * cards + c][h] * share;
                total[parent[h]] += full[parent[h]];
            }
            add_twins(root_.next[c], player, full.data(), hands, total.data());
        }
    }
}

void PostflopSolver::pass(int player, Mode mode) {
    bool training = mode == Mode::Train;
    const Tree &tree = betting_->tree;
    const int hands = static_cast<int>(root_.sides[player].cards.size());
    reach_[0][player].assign(hands, 1.0f);
    reach_[0][1 - player] = weights_[1 - player];
    // Nodes are stored breadth first, so parents always come before children.
    for (std::size_t i = 0; i < tree.nodes.size(); ++i) {
        const TreeNode &node = tree.nodes[i];
        if (node.player < 0) {
            continue;
        }
        int actor_hands = static_cast<int>(root_.sides[node.player].cards.size());
        normalize((training ? regrets_ : sums_)[i].data(), node.action_count, actor_hands, strategy_[i].data());
        for (int a = 0; a < node.action_count; ++a) {
            auto &child = reach_[node.next[a]];
            child[1 - node.player] = reach_[i][1 - node.player];
            child[node.player].resize(actor_hands);
            for (int h = 0; h < actor_hands; ++h) {
                child[node.player][h] = reach_[i][node.player][h] * strategy_[i][a * actor_hands + h];
            }
        }
    }

    solve_next(player, mode);

    const Side &hero = root_.sides[player];
    const Side &villain = root_.sides[1 - player];
    for (std::size_t i = tree.nodes.size(); i-- > 0;) {
        const TreeNode &node = tree.nodes[i];
        std::vector<float> &out = values_[i];
        const std::vector<float> &opp = reach_[i][1 - player];
        double paid = player == 0 ? node.contrib0 : node.contrib1;
        if (node.player < 0) {
            if (node.terminal_winner >= 0) {
                out.resize(hands);
                double pot = pot_ + node.contrib0 + node.contrib1;
                fold_values(hero, villain, opp.data(), (node.terminal_winner == player ? pot : 0.0) - paid, out.data());
            }
            continue;
        }
        bool mine = node.player == player;
        int actions = node.action_count;
        out.assign(hands, 0.0f);
        for (int a = 0; a < actions; ++a) {
            const std::vector<float> &child = values_[node.next[a]];
            for (int h = 0; h < hands; ++h) {
                if (!mine) {
                    out[h] += child[h];
                } else if (training) {
                    out[h] += child[h] * strategy_[i][a * hands + h];
                } else {
                    out[h] = a == 0 ? child[h] : std::max(out[h], child[h]);
                }
            }
        }
        if (!mine) {
            continue;
        }
        if (training) {
            for (int a = 0; a < actions; ++a) {
                add_regrets(regrets_[i].data() + a * hands, values_[node.next[a]].data(), out.data(), 1, hands);
                for (int h = 0; h < hands; ++h) {
                    float &sum = sums_[i][a * hands + h];
                    sum = sum * sum_keep_ + reach_[i][player][h] * strategy_[i][a * hands + h];
                }
            }
            continue;
        }
        // EVs count chips from this point on, so folding is worth zero.
        std::vector<float> live(hands);
        live_weights(hero, villain, opp.data(), live.data());
        evs_[i].resize(static_cast<std::size_t>(actions) * hands);
        for (int a = 0; a < actions; ++a) {
            const std::vector<float> &child = values_[node.next[a]];
            for (int h = 0; h < hands; ++h) {
                evs_[i][a * hands + h] = live[h] > 1e-9f ? child[h] / live[h] + static_cast<float>(paid) : 0.0f;
            }
        }
    }
}

void PostflopSolver::run(int iterations) {
    for (int i = 0; i < iterations; ++i) {
        ++iteration_;
        // DCFR discounts with alpha 1.5, beta 0 and gamma 3, which converge in about a
        // third fewer iterations than linear CFR on flops.
        const double past = iteration_ - 1;
        const double scaled = std::pow(past, 1.5);
        positive_keep_ = static_cast<float>(scaled / (scaled + 1.0));
        negative_keep_ = 0.5f;
        sum_keep_ = static_cast<float>(std::pow(past / iteration_, 3.0));
        for (int player = 0; player < 2; ++player) {
            pass(player, Mode::Train);
        }
    }
}

double PostflopSolver::exploitability() {
    double total = 0.0;
    double deals = 0.0;
    for (int player = 0; player < 2; ++player) {
        pass(player, Mode::BestResponse);
        std::vector<float> live(root_.sides[player].cards.size());
        live_weights(root_.sides[player], root_.sides[1 - player], weights_[1 - player].data(), live.data());
        deals = 0.0;
        for (std::size_t h = 0; h < live.size(); ++h) {
            total += static_cast<double>(weights_[player][h]) * values_[0][h];
            deals += static_cast<double>(weights_[player][h]) * live[h];
        }
    }
    if (deals <= 0.0) {
        throw std::runtime_error("The two ranges have no compatible hands");
    }
    return (total / deals - pot_) / 2.0;
}

// Output ------------------------------------------------------------------------------------

void PostflopSolver::write_json(const std::string &path, bool include_later) const {
    if (include_later && isomorphism_) {
        throw std::runtime_error("Writing later streets needs isomorphism switched off");
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to write strategy to " + path);
    }
    out << std::setprecision(6);
    // Rows are hands, columns are actions.
    auto matrix = [&](const std::vector<float> &data, int actions) {
        std::size_t hands = data.size() / actions;
        out << "[";
        for (std::size_t h = 0; h < hands; ++h) {
            out << (h ? ",[" : "[");
            for (int a = 0; a < actions; ++a) {
                out << (a ? "," : "") << data[a * hands + h];
            }
            out << "]";
        }
        out << "]";
    };
    auto entry = [&](bool &first, const std::string &key, const Tree &tree, const TreeNode &node,
                     const std::vector<float> &strategy) {
        out << (first ? "\"" : ",\"") << key << "\":{\"actions\":[";
        first = false;
        for (int a = 0; a < node.action_count; ++a) {
            out << (a ? ",\"" : "\"") << action_name(node, tree.nodes[node.next[a]]) << "\"";
        }
        out << "],\"strategy\":";
        matrix(strategy, node.action_count);
    };
    auto name = [](const std::string &line) { return line.empty() ? std::string("root") : line; };

    out << "{\"players\":[";
    for (int p = 0; p < 2; ++p) {
        const Side &side = root_.sides[p];
        int hands = static_cast<int>(side.cards.size());
        out << (p ? ",{\"hands\":[" : "{\"hands\":[");
        for (int h = 0; h < hands; ++h) {
            out << (h ? ",\"" : "\"") << card_str(side.cards[h].c1) << card_str(side.cards[h].c2) << "\"";
        }
        out << "],\"profile\":{";
        std::vector<std::string> paths = node_paths(betting_->tree);
        bool first = true;
        for (std::size_t i = 0; i < paths.size(); ++i) {
            const TreeNode &node = betting_->tree.nodes[i];
            if (node.player != p) {
                continue;
            }
            std::vector<float> strategy(sums_[i].size());
            normalize(sums_[i].data(), node.action_count, hands, strategy.data());
            entry(first, name(paths[i]), betting_->tree, node, strategy);
            out << ",\"evs\":";
            matrix(evs_[i], node.action_count);
            out << "}";
        }
        out << "}";
        if (include_later) {
            // Keys are "line|card|line" per street; "hands" are row numbers in the main list.
            out << ",\"later\":{";
            first = true;
            std::function<void(const Subgame &, const std::string &)> walk = [&](const Subgame &game,
                                                                                 const std::string &prefix) {
                const Tree &tree = game.betting->tree;
                const Side &local = game.deal->sides[p];
                std::vector<std::string> lines = node_paths(tree);
                for (std::size_t i = 0; i < lines.size(); ++i) {
                    const TreeNode &node = tree.nodes[i];
                    if (node.player != p) {
                        continue;
                    }
                    std::size_t size = node.action_count * local.cards.size();
                    const std::int16_t *sums = game.data.data() + size +
                                               game.betting->rows[0][i] * game.deal->sides[0].cards.size() +
                                               game.betting->rows[1][i] * game.deal->sides[1].cards.size();
                    std::vector<float> weights(size);
                    std::vector<float> strategy(size);
                    decode(sums, game.scale[2 * i + 1], size, weights.data());
                    normalize(weights.data(), node.action_count, static_cast<int>(local.cards.size()), strategy.data());
                    entry(first, prefix + name(lines[i]), tree, node, strategy);
                    out << ",\"hands\":[";
                    for (std::size_t h = 0; h < local.global.size(); ++h) {
                        out << (h ? "," : "") << local.global[h];
                    }
                    out << "]}";
                }
                std::size_t cards = game.deal->next.size();
                for (std::size_t n = 0; n < game.next.size(); ++n) {
                    walk(game.next[n], prefix + lines[game.betting->line_nodes[n / cards]] + "|" +
                                           card_str(game.deal->next[n % cards].card) + "|");
                }
            };
            std::size_t cards = root_.next.size();
            for (std::size_t n = 0; n < games_.size(); ++n) {
                walk(games_[n], paths[betting_->line_nodes[n / cards]] + "|" + card_str(root_.next[n % cards].card) + "|");
            }
            out << "}";
        }
        out << "}";
    }
    out << "]}";
}
