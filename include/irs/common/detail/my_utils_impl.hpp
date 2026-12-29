#ifndef MY_UTILS_HPP
#define MY_UTILS_HPP
#include <vector>
#include <algorithm>
#include <memory>
#include <iostream>
#include <cmath>
#include <tuple>
#include <chrono>
#include <random>
#include "../../sampling/detail/sampler_impl.hpp"

typedef std::pair<int, int> Interval;

struct Node 
{
    int key = 0;
    int dep = 0;
    int left_child  = -1;
    int right_child = -1;
    unsigned int num = 0;
    unsigned int left_offset = 0;
    unsigned int left_len = 0;
    unsigned int right_offset = 0;
    unsigned int right_len = 0;

    unsigned int DFSorder_left = 0;
    unsigned int DFSorder_right = 0;
    int left_margin = 0;
    int right_margin = 0;
};

struct WeightedNode : Node 
{
    // Inherits basic Node fields: key, left_margin, right_margin, left_child, right_child, etc.
    // Adds samplers for weighted selection
    std::unique_ptr<SegmentTreeWalkerAlias> left_sampler;
    std::unique_ptr<SegmentTreeWalkerAlias> right_sampler;
        
    // Caches for total weights to speed up top-level selection
    double weight_total = 0.0;
    double weight_dfs_total = 0.0;
};

struct Node_log
{
    int node_index = -1;
    unsigned int _case = 0;
    unsigned int num1 = 0;
    unsigned int num2 = 0;
    Node_log() = default;
    Node_log(int node_idx, unsigned int case_type, unsigned int num1_, unsigned int num2_)
    : node_index(node_idx), _case(case_type), num1(num1_), num2(num2_) {}
};
#endif
