#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <cmath>
#include "kdtree.h"

using namespace std;

int main() {
    Node* root = nullptr;
    int count = 0;

    ifstream file("vectors.txt");
    if (!file.is_open()) {
        cout << "[Error] vectors.txt not found!\n";
        return 1;
    }

    string line;
    while (getline(file, line)) {
        stringstream ss(line);
        VectorPoint pt;
        if (!(ss >> pt.name)) continue;

        double val;
        while (ss >> val) {
            pt.numbers.push_back(val);
        }
        root = insert(root, pt);
        count++;
    }
    file.close();

    ifstream qFile("query.txt");
    if (!qFile.is_open()) {
        cout << "[Error] query.txt not found!\n";
        return 1;
    }

    VectorPoint query;
    query.name = "User_Query";
    double qVal;
    while (qFile >> qVal) {
        query.numbers.push_back(qVal);
    }
    qFile.close();

    vector<pair<double, Node*>> topMatches;

    auto start = chrono::high_resolution_clock::now();
    topKSearch(root, query, 3, topMatches);
    auto stop = chrono::high_resolution_clock::now();
    auto duration = chrono::duration_cast<chrono::microseconds>(stop - start);

       cout << "[C++ K-D Engine | Indexed " << count << " chunks | Latency: " << duration.count() << " us]\n";
    cout << "--------------------------------------------------\n";

    for (int i = 0; i < topMatches.size(); i++) {
        string cleanText = topMatches[i].second->point.name;
        replace(cleanText.begin(), cleanText.end(), '_', ' ');

        // Restore ~NL~ back into real line breaks for clean code formatting
        size_t pos = 0;
        while ((pos = cleanText.find("~NL~", pos)) != string::npos) {
            cleanText.replace(pos, 4, "\n");
            pos += 1;
        }
        
        double dist = topMatches[i].first;
        int matchScore = max(0, min(100, (int)round((1.0 - (dist * dist) / 2.0) * 100)));

        cout << "Match #" << (i + 1) << " [" << matchScore << "% Relevance]:\n";
        cout << cleanText << "\n\n";
    }
