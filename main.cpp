#include <iostream>
#include <fstream>
#include <sstream>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include "kdtree.h"

using namespace std;

string replaceAll(string str, const string& from, const string& to) {
    size_t pos = 0;
    while ((pos = str.find(from, pos)) != string::npos) {
        str.replace(pos, from.length(), to);
        pos += to.length();
    }
    return str;
}

string escapeJson(const string& s) {
    string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') continue;
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char buf[8];
            snprintf(buf, sizeof(buf), "\\u%04x", c);
            out += buf;
        } else {
            out += static_cast<char>(c);
        }
    }
    return out;
}

int main() {
    Node* root = nullptr;
    int count = 0;

    ifstream file("vectors.txt");
    if (!file.is_open()) {
        cout << "{\"error\": \"vectors.txt not found\"}";
        return 1;
    }

    auto buildStart = chrono::high_resolution_clock::now();
    string line;
    while (getline(file, line)) {
        stringstream ss(line);
        VectorPoint pt;
        if (!(ss >> pt.name)) continue;

        double val;
        while (ss >> val) {
            pt.numbers.push_back(val);
        }
        if (!pt.numbers.empty()) {
            root = insert(root, pt);
            count++;
        }
    }
    file.close();
    auto buildStop = chrono::high_resolution_clock::now();
    auto buildUs = chrono::duration_cast<chrono::microseconds>(buildStop - buildStart).count();

    ifstream qFile("query.txt");
    if (!qFile.is_open()) {
        deleteTree(root);
        cout << "{\"error\": \"query.txt not found\"}";
        return 1;
    }

    VectorPoint query;
    query.name = "User_Query";
    double qVal;
    while (qFile >> qVal) {
        query.numbers.push_back(qVal);
    }
    qFile.close();

    if (query.numbers.empty() || root == nullptr) {
        deleteTree(root);
        cout << "{\"indexed\": " << count << ",\"dims\": 0,\"build_us\": " << buildUs << ",\"search_us\": 0,\"matches\": []}";
        return 0;
    }

    vector<pair<double, Node*>> topMatches;

    auto searchStart = chrono::high_resolution_clock::now();
    topKSearch(root, query, 5, topMatches);
    auto searchStop = chrono::high_resolution_clock::now();
    auto searchUs = chrono::duration_cast<chrono::microseconds>(searchStop - searchStart).count();

    cout << "{";
    cout << "\"indexed\": " << count << ",";
    cout << "\"dims\": " << query.numbers.size() << ",";
    cout << "\"build_us\": " << buildUs << ",";
    cout << "\"search_us\": " << searchUs << ",";
    cout << "\"matches\": [";

    for (size_t i = 0; i < topMatches.size(); i++) {
        string cleanText = replaceAll(topMatches[i].second->point.name, "~SP~", " ");
        cleanText = replaceAll(cleanText, "~NL~", "\n");

        double dist = topMatches[i].first;
        int matchScore = max(0, min(100, (int)round((1.0 - (dist * dist) / 2.0) * 100)));

        cout << "{";
        cout << "\"rank\": " << (i + 1) << ",";
        cout << "\"score\": " << matchScore << ",";
        cout << "\"text\": \"" << escapeJson(cleanText) << "\"";
        cout << "}";
        if (i + 1 < topMatches.size()) cout << ",";
    }

    cout << "]}";

    deleteTree(root);
    return 0;
}
