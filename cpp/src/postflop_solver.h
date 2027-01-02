#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "river_game.h"
#include "subgame_config.h"

struct PostflopOptions {
    int threads = 0;            // 0 = all cores
    bool isomorphism = true;    // merge next cards that differ only by a suit swap
    double max_memory_gb = 10;  // refuse larger games before allocating them
};

// Heads-up solver for a flop or turn and every later street (DCFR, alternating updates).
//
// Each street's betting tree ends in folds or in "lines" that see the next card. The first
// street is kept in floats. Later streets are compressed to 16 bits with one scale per
// decision node, and are solved in parallel over (line, next card). No rake.
class PostflopSolver {
public:
    PostflopSolver(const SubgameConfig &config, const PostflopOptions &options);

    void run(int iterations);
    // Computes both best responses against the average strategies and stores action EVs.
    double exploitability();
    // ``include_later`` also writes later streets; it needs isomorphism switched off.
    void write_json(const std::string &path, bool include_later) const;

    int iterations() const { return iteration_; }
    std::size_t line_count() const { return betting_->next.size(); }
    std::size_t card_count() const { return root_.next.size(); }
    std::size_t memory_bytes() const { return memory_; }

private:
    struct Hole {
        int c1 = 0;
        int c2 = 0;
    };

    // Hands of one player in the order used by a deal; same[i] is the opponent's index of the
    // identical combo, or -1.
    struct Side {
        std::vector<Hole> cards;
        std::vector<int> same;
        std::vector<int> global;
        std::vector<int> parent;    // index in the previous street's deal
        std::vector<int> strength;  // ascending on the river, empty before
    };

    // A card that plays like the deal it is attached to after swapping two suits.
    // hands[p][h] is the previous street's index of hand h after the swap.
    struct Twin {
        std::array<std::vector<int>, 2> hands;
    };

    struct Deal {
        int card = -1;
        std::array<Side, 2> sides;
        std::vector<Twin> twins;
        std::vector<Deal> next;
    };

    struct Betting {
        int pot = 0;   // at the start of the street
        int paid = 0;  // by each player on earlier streets
        bool river = false;
        Tree tree;
        std::array<std::vector<std::size_t>, 2> rows;  // action rows stored before each node
        std::array<std::size_t, 2> row_count{{0, 0}};
        std::vector<int> line_of;  // node -> line, or -1
        std::vector<int> line_nodes;
        std::vector<std::unique_ptr<Betting>> next;  // per line
    };

    // One later street: a betting tree on one runout.
    struct Subgame {
        const Betting *betting = nullptr;
        const Deal *deal = nullptr;
        std::vector<std::int16_t> data;  // per node: regrets then strategy sums, [action][hand]
        std::vector<float> scale;        // two per node
        std::vector<Subgame> next;       // [line * cards + card]
    };

    struct Arena {
        std::vector<float> data;
        std::size_t used = 0;
        float *take(std::size_t size) {
            float *start = data.data() + used;
            used += size;
            return start;
        }
    };

    enum class Mode { Train, BestResponse };

    struct Context {
        int player;
        Mode mode;
        Arena *arena;
    };

    void build_root(const SubgameConfig &config);
    void build_next(Deal &deal, const std::vector<int> &board) const;
    bool swappable(int a, int b, const std::vector<int> &board) const;
    std::unique_ptr<Betting> build_betting(const SubgameConfig &config, int street, int pot, int paid) const;
    std::size_t count_cells(const Betting &betting, const Deal &deal) const;
    std::size_t arena_need(const Betting &betting) const;
    static void build_subgame(Subgame &game, const Betting &betting, const Deal &deal);

    template <typename Work> void parallel(int tasks, const Work &work) const;

    void pass(int player, Mode mode);
    void solve_next(int player, Mode mode);
    void visit(const Context &ctx, Subgame &game, int node, const float *own, const float *opp, float *out);
    void deal_next(const Context &ctx, Subgame &game, int line, const float *own, const float *opp, float *out);

    static void live_weights(const Side &hero, const Side &villain, const float *opp, float *out);
    static void fold_values(const Side &hero, const Side &villain, const float *opp, double payoff, float *out);
    static void showdown_values(const Side &hero, const Side &villain, const float *opp, double pot,
                                double contrib, float *out);
    static void normalize(const float *weights, int actions, int hands, float *out);
    void add_regrets(float *regrets, const float *values, const float *node_values, int actions, int hands) const;
    static void add_twins(const Deal &deal, int player, const float *full, std::size_t hands, float *out);

    std::vector<int> board_;
    int pot_ = 0;
    int stack_ = 0;
    int threads_ = 1;
    bool isomorphism_ = true;
    int iteration_ = 0;
    float positive_keep_ = 0.0f;
    float negative_keep_ = 0.0f;
    float sum_keep_ = 0.0f;
    std::size_t memory_ = 0;

    Deal root_;
    std::array<std::vector<float>, 2> weights_;
    std::array<std::array<bool, 4>, 4> ranges_swap_{};
    std::unique_ptr<Betting> betting_;
    std::vector<Subgame> games_;  // [line * cards + card]

    // First street, per node.
    std::vector<std::vector<float>> regrets_;
    std::vector<std::vector<float>> sums_;
    std::vector<std::array<std::vector<float>, 2>> reach_;
    std::vector<std::vector<float>> strategy_;
    std::vector<std::vector<float>> values_;
    std::vector<std::vector<float>> evs_;
    std::vector<Arena> arenas_;
};
