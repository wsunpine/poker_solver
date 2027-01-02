#pragma once

#include <array>
#include <string>
#include <vector>

struct SubgamePlayerConfig {
    std::vector<std::array<int, 2>> hands;
    std::vector<double> weights;
};

struct SubgameConfig {
    std::vector<int> board_cards;
    int pot = 1000;
    int stack = 9500;
    std::vector<double> bet_sizes{0.5, 1.0};
    // Per-player sizes (0 = out of position); empty means bet_sizes.
    std::array<std::vector<double>, 2> first_bets;
    std::array<std::vector<double>, 2> first_raises;
    std::array<std::vector<double>, 2> next_raises;
    bool include_all_in = true;
    int max_raises = 1000;
    std::array<SubgamePlayerConfig, 2> players;
    double all_in_spr = 1e18;
    // Later streets of flop and turn subgames. Empty sizes fall back to bet_sizes.
    std::vector<double> turn_bet_sizes;
    std::vector<double> turn_raise_sizes;
    int turn_max_raises = 1000;
    std::vector<double> river_bet_sizes;
    std::vector<double> river_raise_sizes;
    int river_max_raises = 1000;
};

SubgameConfig load_subgame_config(const std::string &path);
