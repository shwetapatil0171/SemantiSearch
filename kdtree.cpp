#include "kdtree.h"
#include <cmath>
#include <algorithm>

using namespace std;

double getDistance(const VectorPoint& p1, const VectorPoint& p2) {
    if (p1.numbers.size() != p2.numbers.size() || p1.numbers.empty()) {
        return 1e9;
    }
    double sum = 0.0;
    for (size_t i = 0; i < p1.numbers.size(); i++) {
        double diff = p1.numbers[i] - p2.numbers[i];
        sum += diff * diff;
    }
    return sqrt(sum);
}

Node* insert(Node* root, VectorPoint pt, int depth) {
    if (pt.numbers.empty()) return root;
    if (root == nullptr) {
        return new Node(pt);
    }

    int axis = depth % static_cast<int>(pt.numbers.size());

    if (pt.numbers[axis] < root->point.numbers[axis]) {
        root->left = insert(root->left, pt, depth + 1);
    } else {
        root->right = insert(root->right, pt, depth + 1);
    }

    return root;
}

void topKSearch(Node* root, const VectorPoint& target, int kResults, vector<pair<double, Node*>>& bestList, int depth) {
    if (root == nullptr || target.numbers.empty()) return;

    double d = getDistance(root->point, target);
    bestList.push_back({d, root});
    sort(bestList.begin(), bestList.end());
    if (bestList.size() > static_cast<size_t>(kResults)) {
        bestList.pop_back();
    }

    int axis = depth % static_cast<int>(target.numbers.size());
    Node* nearBranch = (target.numbers[axis] < root->point.numbers[axis]) ? root->left : root->right;
    Node* farBranch  = (target.numbers[axis] < root->point.numbers[axis]) ? root->right : root->left;

    topKSearch(nearBranch, target, kResults, bestList, depth + 1);

    double worstBestDist = (bestList.size() < static_cast<size_t>(kResults)) ? 1e9 : bestList.back().first;
    if (abs(target.numbers[axis] - root->point.numbers[axis]) < worstBestDist) {
        topKSearch(farBranch, target, kResults, bestList, depth + 1);
    }
}

void deleteTree(Node* root) {
    if (root == nullptr) return;
    deleteTree(root->left);
    deleteTree(root->right);
    delete root;
}

VectorPoint linearSearch(const vector<VectorPoint>& points, const VectorPoint& target, double& bestDist) {
    VectorPoint bestPoint;
    bestDist = 1e9;

    for (size_t i = 0; i < points.size(); i++) {
        double d = getDistance(points[i], target);
        if (d < bestDist) {
            bestDist = d;
            bestPoint = points[i];
        }
    }
    return bestPoint;
}
