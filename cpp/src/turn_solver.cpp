#include "turn_solver.h"

#include <algorithm>
#include <atomic>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <thread>

#include "cards.h"

namespace {
constexpr int kDeck = 52;
// 52 cards minus four on the board and two in each hand.
constexpr double kRiversPerDeal = 44.0;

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
}

TurnSolver::TurnSolver(const SubgameConfig &config, int threads)
    : board_(config.board_cards), pot_(config.pot), stack_(config.stack) {
    if (board_.size() != 4) {
        throw std::runtime_error("Turn solver requires 4 board cards");
    }
    if (pot_ <= 0 || stack_ <= 0) {
        throw std::runtime_error("Turn solver requires a positive pot and stack");
    }
    threads_ = threads > 0 ? threads : std::max(1u, std::thread::hardware_concurrency());
    build_sides(config);
    build_rivers();

    auto pick = [&](const std::vector<double> &sizes) { return sizes.empty() ? config.bet_sizes : sizes; };
    BettingConfig betting;
    betting.pot = pot_;
    betting.stack = stack_;
    betting.include_all_in = config.include_all_in;
    betting.max_raises = config.max_raises;
    for (int p = 0; p < 2; ++p) {
        betting.first_bets[p] = pick(config.first_bets[p]);
        betting.first_raises[p] = pick(config.first_raises[p]);
        betting.next_raises[p] = pick(config.next_raises[p]);
    }
    turn_ = build_betting_tree(betting);

    betting.max_raises = config.river_max_raises;
    for (int p = 0; p < 2; ++p) {
        betting.first_bets[p] = pick(config.river_bet_sizes);
        betting.first_raises[p] = config.river_raise_sizes.empty() ? betting.first_bets[p] : config.river_raise_sizes;
        betting.next_raises[p] = betting.first_raises[p];
    }
    line_of_.assign(turn_.nodes.size(), -1);
    for (std::size_t i = 0; i < turn_.nodes.size(); ++i) {
        const TreeNode &node = turn_.nodes[i];
        if (node.player >= 0 || node.terminal_winner >= 0) {
            continue;
        }
        Line line;
        line.turn_node = static_cast<int>(i);
        line.contrib = node.contrib0;
        line.pot = pot_ + node.contrib0 + node.contrib1;
        betting.pot = line.pot;
        betting.stack = stack_ - line.contrib;
        line.tree = betting.stack > 0 ? build_betting_tree(betting) : showdown_only();
        line_of_[i] = static_cast<int>(lines_.size());
        lines_.push_back(std::move(line));
    }

    int n0 = static_cast<int>(sides_[0].cards.size());
    int n1 = static_cast<int>(sides_[1].cards.size());
    turn_store_ = make_store(turn_, n0, n1);
    for (const Line &line : lines_) {
        for (const River &river : rivers_) {
            river_stores_.push_back(make_store(line.tree, static_cast<int>(river.sides[0].cards.size()),
                                               static_cast<int>(river.sides[1].cards.size())));
        }
    }

    reach_.resize(turn_.nodes.size());
    strategy_.resize(turn_.nodes.size());
    values_.resize(turn_.nodes.size());
    evs_.resize(turn_.nodes.size());
    for (int p = 0; p < 2; ++p) {
        reach_[0][p] = weights_[p];
    }

    // Each river level needs a strategy, one child reach and the action values.
    std::size_t need = 0;
    for (const Line &line : lines_) {
        std::size_t level = static_cast<std::size_t>(2 * line.tree.max_actions + 1) * std::max(n0, n1);
        need = std::max(need, level * (line.tree.max_depth + 1));
    }
    arenas_.resize(threads_);
    for (Arena &arena : arenas_) {
        arena.data.resize(need);
    }
}

void TurnSolver::build_sides(const SubgameConfig &config) {
    std::array<std::array<int, kDeck * kDeck>, 2> index;
    for (int p = 0; p < 2; ++p) {
        index[p].fill(-1);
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
        double total = 0.0;
        for (std::size_t i = 0; i < hands.size(); ++i) {
            int c1 = std::min(hands[i][0], hands[i][1]);
            int c2 = std::max(hands[i][0], hands[i][1]);
            bool blocked = std::any_of(board_.begin(), board_.end(), [&](int c) { return c == c1 || c == c2; });
            if (blocked || weights[i] <= 0.0) {
                continue;
            }
            int &slot = index[p][c1 * kDeck + c2];
            if (slot >= 0) {
                throw std::runtime_error("Duplicate hand in range");
            }
            slot = static_cast<int>(sides_[p].cards.size());
            sides_[p].global.push_back(slot);
            sides_[p].cards.push_back(Hole{c1, c2});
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
        for (const Hole &hole : sides_[p].cards) {
            sides_[p].same.push_back(index[1 - p][hole.c1 * kDeck + hole.c2]);
        }
    }
}

void TurnSolver::build_rivers() {
    for (int card = 0; card < kDeck; ++card) {
        if (std::find(board_.begin(), board_.end(), card) != board_.end()) {
            continue;
        }
        River river;
        river.card = card;
        std::array<std::vector<Strength>, 2> strengths;
        std::vector<Strength> ordered;
        for (int p = 0; p < 2; ++p) {
            for (const Hole &hole : sides_[p].cards) {
                Strength value{};
                if (hole.c1 != card && hole.c2 != card) {
                    value = evaluate_7({hole.c1, hole.c2, board_[0], board_[1], board_[2], board_[3], card});
                    ordered.push_back(value);
                }
                strengths[p].push_back(value);
            }
        }
        std::sort(ordered.begin(), ordered.end());
        ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());

        std::array<std::vector<int>, 2> local;
        for (int p = 0; p < 2; ++p) {
            Side &side = river.sides[p];
            std::vector<std::pair<int, int>> ranked;
            for (std::size_t i = 0; i < sides_[p].cards.size(); ++i) {
                const Hole &hole = sides_[p].cards[i];
                if (hole.c1 == card || hole.c2 == card) {
                    continue;
                }
                auto at = std::lower_bound(ordered.begin(), ordered.end(), strengths[p][i]);
                ranked.emplace_back(static_cast<int>(at - ordered.begin()), static_cast<int>(i));
            }
            std::sort(ranked.begin(), ranked.end());
            local[p].assign(sides_[p].cards.size(), -1);
            for (const auto &[strength, global] : ranked) {
                local[p][global] = static_cast<int>(side.cards.size());
                side.cards.push_back(sides_[p].cards[global]);
                side.global.push_back(global);
                side.strength.push_back(strength);
            }
        }
        for (int p = 0; p < 2; ++p) {
            Side &side = river.sides[p];
            for (int global : side.global) {
                int other = sides_[p].same[global];
                side.same.push_back(other < 0 ? -1 : local[1 - p][other]);
            }
        }
        rivers_.push_back(std::move(river));
    }
}

TurnSolver::Store TurnSolver::make_store(const Tree &tree, int hands0, int hands1) {
    Store store;
    std::size_t size = 0;
    for (const TreeNode &node : tree.nodes) {
        store.offset.push_back(size);
        if (node.player >= 0) {
            size += 2 * static_cast<std::size_t>(node.action_count) * (node.player == 0 ? hands0 : hands1);
        }
    }
    store.data.assign(size, 0.0f);
    return store;
}

std::size_t TurnSolver::memory_bytes() const {
    std::size_t total = turn_store_.data.size();
    for (const Store &store : river_stores_) {
        total += store.data.size();
    }
    return total * sizeof(float);
}

// Evaluation kernels --------------------------------------------------------------------

void TurnSolver::live_weights(const Side &hero, const Side &villain, const float *opp, float *out) {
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

void TurnSolver::fold_values(const Side &hero, const Side &villain, const float *opp, double payoff, float *out) {
    live_weights(hero, villain, opp, out);
    for (std::size_t h = 0; h < hero.cards.size(); ++h) {
        out[h] = static_cast<float>(out[h] * payoff);
    }
}

void TurnSolver::showdown_values(const Side &hero, const Side &villain, const float *opp, double pot,
                                 double contrib, float *out) {
    live_weights(hero, villain, opp, out);
    int hero_count = static_cast<int>(hero.cards.size());
    int villain_count = static_cast<int>(villain.cards.size());
    for (int h = 0; h < hero_count; ++h) {
        out[h] = static_cast<float>(out[h] * (0.5 * pot - contrib));
    }
    // value = pot/2 * (live + win - lose) - contrib * live. Hands are sorted by strength, so
    // one sweep up adds the wins and one sweep down subtracts the losses.
    double half = 0.5 * pot;
    double total = 0.0;
    std::array<double, kDeck> by_card{};
    for (int h = 0, v = 0; h < hero_count; ++h) {
        for (; v < villain_count && villain.strength[v] < hero.strength[h]; ++v) {
            total += opp[v];
            by_card[villain.cards[v].c1] += opp[v];
            by_card[villain.cards[v].c2] += opp[v];
        }
        out[h] += static_cast<float>(half * (total - by_card[hero.cards[h].c1] - by_card[hero.cards[h].c2]));
    }
    total = 0.0;
    by_card.fill(0.0);
    for (int h = hero_count - 1, v = villain_count - 1; h >= 0; --h) {
        for (; v >= 0 && villain.strength[v] > hero.strength[h]; --v) {
            total += opp[v];
            by_card[villain.cards[v].c1] += opp[v];
            by_card[villain.cards[v].c2] += opp[v];
        }
        out[h] -= static_cast<float>(half * (total - by_card[hero.cards[h].c1] - by_card[hero.cards[h].c2]));
    }
}

void TurnSolver::current_strategy(const float *regret, int actions, int hands, float *out) {
    for (int h = 0; h < hands; ++h) {
        float total = 0.0f;
        for (int a = 0; a < actions; ++a) {
            total += std::max(regret[a * hands + h], 0.0f);
        }
        for (int a = 0; a < actions; ++a) {
            out[a * hands + h] = total > 0.0f ? std::max(regret[a * hands + h], 0.0f) / total : 1.0f / actions;
        }
    }
}

void TurnSolver::average_strategy(const float *sums, int actions, int hands, float *out) {
    // Strategy sums are never negative, so the same normalization applies.
    current_strategy(sums, actions, hands, out);
}

void TurnSolver::update(float *regret, float *sums, const float *strategy, const float *values,
                        const float *node_values, const float *own, int actions, int hands) const {
    float weight = static_cast<float>(iteration_);
    for (int a = 0; a < actions; ++a) {
        for (int h = 0; h < hands; ++h) {
            regret[a * hands + h] += weight * (values[a * hands + h] - node_values[h]);
            sums[a * hands + h] += weight * own[h] * strategy[a * hands + h];
        }
    }
}

// Tree passes -----------------------------------------------------------------------------

void TurnSolver::visit_river(const RiverContext &ctx, int index, const float *own, const float *opp, float *out) {
    const TreeNode &node = ctx.line->tree.nodes[index];
    const Side &hero = ctx.river->sides[ctx.player];
    const Side &villain = ctx.river->sides[1 - ctx.player];
    int hands = static_cast<int>(hero.cards.size());
    if (node.player < 0) {
        double pot = ctx.line->pot + node.contrib0 + node.contrib1;
        double contrib = ctx.line->contrib + (ctx.player == 0 ? node.contrib0 : node.contrib1);
        if (node.terminal_winner >= 0) {
            fold_values(hero, villain, opp, (node.terminal_winner == ctx.player ? pot : 0.0) - contrib, out);
        } else {
            showdown_values(hero, villain, opp, pot, contrib, out);
        }
        return;
    }

    int actions = node.action_count;
    int actor_hands = static_cast<int>(ctx.river->sides[node.player].cards.size());
    std::size_t size = static_cast<std::size_t>(actions) * actor_hands;
    float *regret = ctx.store->data.data() + ctx.store->offset[index];
    float *sums = regret + size;

    std::size_t mark = ctx.arena->used;
    float *strategy = ctx.arena->data.data() + mark;
    float *reach = strategy + size;
    float *values = reach + actor_hands;
    ctx.arena->used += size + actor_hands + static_cast<std::size_t>(actions) * hands;

    bool training = ctx.mode == Mode::Train;
    bool mine = node.player == ctx.player;
    if (training) {
        current_strategy(regret, actions, actor_hands, strategy);
    } else if (!mine) {
        average_strategy(sums, actions, actor_hands, strategy);
    }

    const float *base = mine ? own : opp;
    for (int a = 0; a < actions; ++a) {
        bool moves = !mine || training;
        if (moves) {
            for (int h = 0; h < actor_hands; ++h) {
                reach[h] = base[h] * strategy[a * actor_hands + h];
            }
        }
        visit_river(ctx, node.next[a], mine && moves ? reach : own, mine ? opp : reach, values + a * hands);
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
            update(regret, sums, strategy, values, out, own, actions, hands);
        }
    }
    ctx.arena->used = mark;
}

void TurnSolver::solve_rivers(int player, Mode mode) {
    int river_count = static_cast<int>(rivers_.size());
    int tasks = static_cast<int>(lines_.size()) * river_count;
    std::vector<std::vector<float>> results(tasks);
    std::atomic<int> next{0};
    auto work = [&](Arena &arena) {
        std::array<std::vector<float>, 2> reach;
        for (int task = next++; task < tasks; task = next++) {
            const Line &line = lines_[task / river_count];
            const River &river = rivers_[task % river_count];
            for (int p = 0; p < 2; ++p) {
                const std::vector<int> &global = river.sides[p].global;
                reach[p].resize(global.size());
                for (std::size_t i = 0; i < global.size(); ++i) {
                    reach[p][i] = reach_[line.turn_node][p][global[i]];
                }
            }
            arena.used = 0;
            results[task].resize(river.sides[player].cards.size());
            RiverContext ctx{&line, &river, &river_stores_[task], &arena, player, mode};
            visit_river(ctx, 0, reach[player].data(), reach[1 - player].data(), results[task].data());
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads_; ++i) {
        pool.emplace_back(work, std::ref(arenas_[i]));
    }
    work(arenas_[0]);
    for (std::thread &thread : pool) {
        thread.join();
    }

    // Reduce in a fixed order so results do not depend on the thread count.
    for (std::size_t l = 0; l < lines_.size(); ++l) {
        std::vector<float> &total = values_[lines_[l].turn_node];
        total.assign(sides_[player].cards.size(), 0.0f);
        for (int r = 0; r < river_count; ++r) {
            const std::vector<int> &global = rivers_[r].sides[player].global;
            const std::vector<float> &part = results[l * river_count + r];
            for (std::size_t i = 0; i < global.size(); ++i) {
                total[global[i]] += static_cast<float>(part[i] / kRiversPerDeal);
            }
        }
    }
}

void TurnSolver::pass(int player, Mode mode) {
    bool training = mode == Mode::Train;
    // Nodes are stored breadth first, so parents always come before children.
    for (std::size_t i = 0; i < turn_.nodes.size(); ++i) {
        const TreeNode &node = turn_.nodes[i];
        if (node.player < 0) {
            continue;
        }
        int hands = static_cast<int>(sides_[node.player].cards.size());
        int actions = node.action_count;
        const float *regret = turn_store_.data.data() + turn_store_.offset[i];
        strategy_[i].resize(static_cast<std::size_t>(actions) * hands);
        if (training) {
            current_strategy(regret, actions, hands, strategy_[i].data());
        } else {
            average_strategy(regret + static_cast<std::size_t>(actions) * hands, actions, hands, strategy_[i].data());
        }
        for (int a = 0; a < actions; ++a) {
            auto &child = reach_[node.next[a]];
            child[1 - node.player] = reach_[i][1 - node.player];
            child[node.player].resize(hands);
            for (int h = 0; h < hands; ++h) {
                child[node.player][h] = reach_[i][node.player][h] * strategy_[i][a * hands + h];
            }
        }
    }

    solve_rivers(player, mode);

    int hands = static_cast<int>(sides_[player].cards.size());
    std::vector<float> action_values;
    for (std::size_t i = turn_.nodes.size(); i-- > 0;) {
        const TreeNode &node = turn_.nodes[i];
        std::vector<float> &out = values_[i];
        const std::vector<float> &opp = reach_[i][1 - player];
        if (node.player < 0) {
            if (node.terminal_winner >= 0) {
                out.resize(hands);
                double contrib = player == 0 ? node.contrib0 : node.contrib1;
                double pot = pot_ + node.contrib0 + node.contrib1;
                fold_values(sides_[player], sides_[1 - player], opp.data(),
                            (node.terminal_winner == player ? pot : 0.0) - contrib, out.data());
            }
            continue;
        }
        bool mine = node.player == player;
        int actions = node.action_count;
        action_values.resize(static_cast<std::size_t>(actions) * hands);
        out.assign(hands, 0.0f);
        for (int a = 0; a < actions; ++a) {
            const std::vector<float> &child = values_[node.next[a]];
            std::copy(child.begin(), child.end(), action_values.begin() + a * hands);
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
            float *regret = turn_store_.data.data() + turn_store_.offset[i];
            update(regret, regret + static_cast<std::size_t>(actions) * hands, strategy_[i].data(),
                   action_values.data(), out.data(), reach_[i][player].data(), actions, hands);
            continue;
        }
        // EVs count chips from this point on, so folding is worth zero.
        std::vector<float> live(hands);
        live_weights(sides_[player], sides_[1 - player], opp.data(), live.data());
        float paid = static_cast<float>(player == 0 ? node.contrib0 : node.contrib1);
        evs_[i].resize(action_values.size());
        for (int a = 0; a < actions; ++a) {
            for (int h = 0; h < hands; ++h) {
                evs_[i][a * hands + h] = live[h] > 1e-9f ? action_values[a * hands + h] / live[h] + paid : 0.0f;
            }
        }
    }
}

void TurnSolver::run(int iterations) {
    for (int i = 0; i < iterations; ++i) {
        ++iteration_;
        for (int player = 0; player < 2; ++player) {
            pass(player, Mode::Train);
        }
    }
}

double TurnSolver::exploitability() {
    double total = 0.0;
    double deals = 0.0;
    for (int player = 0; player < 2; ++player) {
        pass(player, Mode::BestResponse);
        std::vector<float> live(sides_[player].cards.size());
        live_weights(sides_[player], sides_[1 - player], weights_[1 - player].data(), live.data());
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

void TurnSolver::write_json(const std::string &path, bool include_rivers) const {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to write strategy to " + path);
    }
    out << std::setprecision(6);
    // Rows are hands in the given order; columns are actions.
    auto matrix = [&](const std::vector<float> &data, int actions, const std::vector<int> &order) {
        int hands = static_cast<int>(order.size());
        out << "[";
        for (int h = 0; h < hands; ++h) {
            out << (h ? ",[" : "[");
            for (int a = 0; a < actions; ++a) {
                out << (a ? "," : "") << data[a * hands + order[h]];
            }
            out << "]";
        }
        out << "]";
    };
    auto actions_of = [&](const Tree &tree, const TreeNode &node) {
        out << "{\"actions\":[";
        for (int a = 0; a < node.action_count; ++a) {
            out << (a ? ",\"" : "\"") << action_name(node, tree.nodes[node.next[a]]) << "\"";
        }
        out << "],\"strategy\":";
    };
    auto averages = [](const Tree &tree, const Store &store, std::size_t node, int hands) {
        int actions = tree.nodes[node].action_count;
        std::size_t size = static_cast<std::size_t>(actions) * hands;
        std::vector<float> result(size);
        average_strategy(store.data.data() + store.offset[node] + size, actions, hands, result.data());
        return result;
    };

    std::vector<std::string> turn_paths = node_paths(turn_);
    out << "{\"players\":[";
    for (int p = 0; p < 2; ++p) {
        int hands = static_cast<int>(sides_[p].cards.size());
        out << (p ? ",{\"hands\":[" : "{\"hands\":[");
        for (int h = 0; h < hands; ++h) {
            out << (h ? ",\"" : "\"") << card_str(sides_[p].cards[h].c1) << card_str(sides_[p].cards[h].c2) << "\"";
        }
        out << "],\"profile\":{";
        bool first = true;
        for (std::size_t i = 0; i < turn_.nodes.size(); ++i) {
            if (turn_.nodes[i].player != p) {
                continue;
            }
            out << (first ? "\"" : ",\"") << (turn_paths[i].empty() ? "root" : turn_paths[i]) << "\":";
            first = false;
            actions_of(turn_, turn_.nodes[i]);
            matrix(averages(turn_, turn_store_, i, hands), turn_.nodes[i].action_count, sides_[p].global);
            out << ",\"evs\":";
            matrix(evs_[i], turn_.nodes[i].action_count, sides_[p].global);
            out << "}";
        }
        out << "}";
        if (include_rivers) {
            // Keys are "turn line|river card|river line"; rows follow "river_hands".
            out << ",\"river_hands\":{";
            for (std::size_t r = 0; r < rivers_.size(); ++r) {
                out << (r ? ",\"" : "\"") << card_str(rivers_[r].card) << "\":[";
                const std::vector<int> &global = rivers_[r].sides[p].global;
                for (std::size_t h = 0; h < global.size(); ++h) {
                    out << (h ? "," : "") << global[h];
                }
                out << "]";
            }
            out << "},\"rivers\":{";
            first = true;
            for (std::size_t task = 0; task < river_stores_.size(); ++task) {
                const Line &line = lines_[task / rivers_.size()];
                const River &river = rivers_[task % rivers_.size()];
                int count = static_cast<int>(river.sides[p].cards.size());
                std::vector<int> order(count);
                std::iota(order.begin(), order.end(), 0);
                std::vector<std::string> paths = node_paths(line.tree);
                for (std::size_t i = 0; i < line.tree.nodes.size(); ++i) {
                    if (line.tree.nodes[i].player != p) {
                        continue;
                    }
                    out << (first ? "\"" : ",\"") << turn_paths[line.turn_node] << "|" << card_str(river.card) << "|"
                        << (paths[i].empty() ? "root" : paths[i]) << "\":";
                    first = false;
                    actions_of(line.tree, line.tree.nodes[i]);
                    matrix(averages(line.tree, river_stores_[task], i, count), line.tree.nodes[i].action_count, order);
                    out << "}";
                }
            }
            out << "}";
        }
        out << "}";
    }
    out << "]}";
}
