#include <iostream>
#include <vector>
#include <chrono>
#include <cstdlib> // For rand()
#include "kdtree.h"

using namespace std;

int main() {
    int numVectors = 50000;
    int dimensions = 3; // Testing 16D spatial vectors

    cout << "Generating " << numVectors << " random " << dimensions << "D vectors...\n";

    vector<VectorPoint> dataset;
    Node* root = nullptr;

    // 1. Populate both the flat list (for Brute Force) and K-D Tree
    for (int i = 0; i < numVectors; i++) {
        VectorPoint pt;
        pt.name = "Vec_" + to_string(i);
        for (int d = 0; d < dimensions; d++) {
            pt.numbers.push_back((double)rand() / RAND_MAX);
        }
        dataset.push_back(pt);
        root = insert(root, pt);
    }

    // Create a random search target
    VectorPoint query;
    query.name = "Benchmark_Query";
    for (int d = 0; d < dimensions; d++) {
        query.numbers.push_back((double)rand() / RAND_MAX);
    }

    // 2. Benchmark Brute-Force Linear Search (100 queries)
    double linearBestDist = 1e9;
    auto startLinear = chrono::high_resolution_clock::now();
    for (int q = 0; q < 100; q++) {
        linearSearch(dataset, query, linearBestDist);
    }
    auto stopLinear = chrono::high_resolution_clock::now();
    auto linearTime = chrono::duration_cast<chrono::microseconds>(stopLinear - startLinear).count();

    // 3. Benchmark Your K-D Tree Search (100 queries)
    Node* kdBestNode = nullptr;
    double kdBestDist = 1e9;
    auto startKD = chrono::high_resolution_clock::now();
    for (int q = 0; q < 100; q++) {
        kdBestDist = 1e9;
        nearestNeighbor(root, query, kdBestNode, kdBestDist);
    }
    auto stopKD = chrono::high_resolution_clock::now();
    auto kdTime = chrono::duration_cast<chrono::microseconds>(stopKD - startKD).count();

    // 4. Print Resume-Ready Comparison Table
    cout << "\n==================================================\n";
    cout << "   BENCHMARK RESULTS (50,000 Vectors | 100 Queries)\n";
    cout << "==================================================\n";
    cout << "Brute-Force O(N) Time:  " << linearTime << " microseconds\n";
    cout << "Custom K-D Tree Time:   " << kdTime << " microseconds\n";
    cout << "Speedup Factor:         " << (double)linearTime / kdTime << "x faster!\n";
    cout << "Accuracy Check (Dist):  Linear=" << linearBestDist << " | K-D=" << kdBestDist << "\n";
    cout << "==================================================\n";

    return 0;
}
