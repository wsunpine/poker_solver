#pragma once

#include <array>
#include <vector>

#include "cards.h"

struct Hand {
    std::array<int, 2> cards{};
    double weight = 1.0;
    Strength strength{};
};

struct Action {
    char label = 'c';
    int amount = 0;
};

struct TreeNode {
    int player = -1;
    int terminal_winner = -1;
    int contrib0 = 0;
    int contrib1 = 0;
    int action_count = 0;
    std::vector<int> next;
};

struct Tree {
    int root = 0;
    int max_actions = 0;
    int max_depth = 0;
    std::vector<TreeNode> nodes;
};

struct RiverConfig {
    std::vector<int> board_cards;
    int pot = 1000;
    int stack = 9500;
    std::vector<double> bet_sizes{0.5, 1.0};
    // Per-player sizes (0 = out of position); empty means bet_sizes.
    std::array<std::vector<double>, 2> first_bets;
    std::array<std::vector<double>, 2> first_raises;
    std::array<std::vector<double>, 2> next_raises;
    bool include_all_in = true;
    double all_in_spr = 1e18;
    int max_raises = 1000;
    std::array<std::vector<std::array<int, 2>>, 2> ranges{};
    std::array<std::vector<double>, 2> range_weights{};
};

constexpr double kNoSprLimit = 1e18;

struct BettingConfig {
    int pot = 0;
    int stack = 0;
    std::array<std::vector<double>, 2> first_bets;
    std::array<std::vector<double>, 2> first_raises;
    std::array<std::vector<double>, 2> next_raises;
    bool include_all_in = true;
    // All-in is offered only when the raise would be at most this many pots.
    double all_in_spr = kNoSprLimit;
    int max_raises = 1000;
};

// One street of heads-up betting, nodes in breadth-first order.
Tree build_betting_tree(const BettingConfig &config);

class RiverGame {
public:
    explicit RiverGame(const RiverConfig &config);

    Tree build_tree() const;

    int base_pot = 0;
    int stack = 0;
    std::vector<int> board_cards;
    std::vector<double> bet_sizes;
    // Per-player sizes (0 = out of position); empty means bet_sizes.
    std::array<std::vector<double>, 2> first_bets;
    std::array<std::vector<double>, 2> first_raises;
    std::array<std::vector<double>, 2> next_raises;
    bool include_all_in = true;
    double all_in_spr = 1e18;
    int max_raises = 1000;

    std::array<std::vector<Hand>, 2> hands;
    std::array<std::vector<double>, 2> hand_weights;

private:
    std::vector<Hand> build_hands(const std::vector<std::array<int, 2>> &hole_cards,
                                  const std::vector<double> &weights) const;
};
