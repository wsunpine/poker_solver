#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "river_game.h"
#include "subgame_config.h"

// Heads-up turn and river solver (linear CFR, alternating updates).
//
// The turn betting tree ends in folds or in "lines" that see a river. Every line owns one
// river betting tree, solved separately for each river card. Payoffs include chips put in
// on the turn. No rake.
class TurnSolver {
public:
    TurnSolver(const SubgameConfig &config, int threads);

    void run(int iterations);
    // Computes both best responses against the average strategies and stores action EVs.
    double exploitability();
    void write_json(const std::string &path, bool include_rivers) const;

    int iterations() const { return iteration_; }
    std::size_t line_count() const { return lines_.size(); }
    std::size_t memory_bytes() const;

private:
    struct Hole {
        int c1 = 0;
        int c2 = 0;
    };

    // Hands of one player, in the order used by a street; same[i] is the opponent's index
    // of the identical combo, or -1.
    struct Side {
        std::vector<Hole> cards;
        std::vector<int> same;
        std::vector<int> global;
        std::vector<int> strength;  // ascending on the river, empty on the turn
    };

    struct River {
        int card = 0;
        std::array<Side, 2> sides;
    };

    struct Line {
        int turn_node = 0;
        int pot = 0;
        int contrib = 0;
        Tree tree;
    };

    // Regrets then strategy sums for each decision node, laid out [action][hand].
    struct Store {
        std::vector<std::size_t> offset;
        std::vector<float> data;
    };

    struct Arena {
        std::vector<float> data;
        std::size_t used = 0;
    };

    enum class Mode { Train, BestResponse };

    struct RiverContext {
        const Line *line;
        const River *river;
        Store *store;
        Arena *arena;
        int player;
        Mode mode;
    };

    void build_sides(const SubgameConfig &config);
    void build_rivers();
    static Store make_store(const Tree &tree, int hands0, int hands1);

    void pass(int player, Mode mode);
    void solve_rivers(int player, Mode mode);
    void visit_river(const RiverContext &ctx, int node, const float *own, const float *opp, float *out);

    static void live_weights(const Side &hero, const Side &villain, const float *opp, float *out);
    static void fold_values(const Side &hero, const Side &villain, const float *opp, double payoff, float *out);
    static void showdown_values(const Side &hero, const Side &villain, const float *opp, double pot,
                                double contrib, float *out);
    static void current_strategy(const float *regret, int actions, int hands, float *out);
    static void average_strategy(const float *sums, int actions, int hands, float *out);
    void update(float *regret, float *sums, const float *strategy, const float *values, const float *node_values,
                const float *own, int actions, int hands) const;

    std::vector<int> board_;
    int pot_ = 0;
    int stack_ = 0;
    int threads_ = 1;
    int iteration_ = 0;

    std::array<Side, 2> sides_;
    std::array<std::vector<float>, 2> weights_;
    Tree turn_;
    std::vector<int> line_of_;  // turn node -> line, or -1
    std::vector<Line> lines_;
    std::vector<River> rivers_;
    Store turn_store_;
    std::vector<Store> river_stores_;  // [line * rivers + river]

    std::vector<Arena> arenas_;
    std::vector<std::array<std::vector<float>, 2>> reach_;  // per turn node
    std::vector<std::vector<float>> strategy_;              // per turn node
    std::vector<std::vector<float>> values_;                // per turn node
    std::vector<std::vector<float>> evs_;                   // per turn node, [action][hand]
};
