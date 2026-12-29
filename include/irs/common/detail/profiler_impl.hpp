#ifndef PROFILER_HPP
#define PROFILER_HPP

#include <vector>
#include <algorithm>
#include <memory>
#include <iostream>
#include <stdexcept>
#include <cmath>
#include <map>
#include <cstdint>
#include <random>
#include <chrono>
#include <string>

class Profiler {
private:
    std::chrono::high_resolution_clock::time_point start_time;
    std::map<std::string, double> accumulated_time;
    std::map<std::string, int> call_count;
    std::string current_section;
    
public:
    void start_section(const std::string& section_name) {
        current_section = section_name;
        start_time = std::chrono::high_resolution_clock::now();
    }
    
    void end_section() {
        auto end_time = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time);
        
        accumulated_time[current_section] += duration.count();
        call_count[current_section]++;
    }
    
    void add_measurement(const std::string& section_name, double microseconds) {
        accumulated_time[section_name] += microseconds;
        call_count[section_name]++;
    }
    
    void report() const {
        std::cout << "\n=== Profiling Report ===\n";
        for (const auto& [section, time] : accumulated_time) {
            int calls = call_count.at(section);
            double avg_time = time / calls;
            std::cout << section << ": " << time << " miu s (Call time: " << calls 
                      << ", average: " << avg_time << " miu s)\n";
        }
        std::cout << "===================\n";
    }
    
    void clear() {
        accumulated_time.clear();
        call_count.clear();
    }
};

#endif