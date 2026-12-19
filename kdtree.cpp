#include "kdtree.h"
#include <cmath>
#include<algorithm>

using namespace std;

// 1. Euclidean Distance Math
double getDistance(const VectorPoint& p1, const VectorPoint& p2) {
    double sum = 0.0;
    for (int i = 0; i < p1.numbers.size(); i++) {
        double diff = p1.numbers[i] - p2.numbers[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

// 2. Recursive K-D Tree Insert
Node* insert(Node* root, VectorPoint pt, int depth) {
    if (root == nullptr) {
        return new Node(pt);
    }

    int axis = depth % pt.numbers.size();

    if (pt.numbers[axis] < root->point.numbers[axis]) {
        root->left = insert(root->left, pt, depth + 1);
    } else {
        root->right = insert(root->right, pt, depth + 1);
    }

    return root;
}

// 3. Top-K Nearest Neighbor Search with Hyperplane Pruning
void topKSearch(Node* root, const VectorPoint& target, int kResults, vector<pair<double, Node*>>& bestList, int depth) {
    if (root == nullptr) return;

    double d = getDistance(root->point, target);
    bestList.push_back({d, root});
    sort(bestList.begin(), bestList.end());
    if (bestList.size() > kResults) {
        bestList.pop_back(); // Keep only the top K closest matches
    }

    int axis = depth % target.numbers.size();
    Node* nearBranch = (target.numbers[axis] < root->point.numbers[axis]) ? root->left : root->right;
    Node* farBranch  = (target.numbers[axis] < root->point.numbers[axis]) ? root->right : root->left;

    topKSearch(nearBranch, target, kResults, bestList, depth + 1);

    double worstBestDist = (bestList.size() < kResults) ? 1e9 : bestList.back().first;
    if (abs(target.numbers[axis] - root->point.numbers[axis]) < worstBestDist) {
        topKSearch(farBranch, target, kResults, bestList, depth + 1);
    }
}

// 4. Brute-Force Linear Search (O(N) baseline for benchmarking)
VectorPoint linearSearch(const vector<VectorPoint>& points, const VectorPoint& target, double& bestDist) {
    VectorPoint bestPoint;
    bestDist = 1e9;

    for (int i = 0; i < points.size(); i++) {
        double d = getDistance(points[i], target);
        if (d < bestDist) {
            bestDist = d;
            bestPoint = points[i];
        }
    }
    return bestPoint;
}

