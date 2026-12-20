#ifndef KDTREE_H
#define KDTREE_H

#include <vector>
#include <string>
#include <utility>

struct VectorPoint {
    std::string name;
    std::vector<double> numbers;
};

struct Node {
    VectorPoint point;
    Node* left;
    Node* right;

    Node(VectorPoint pt) : point(pt), left(nullptr), right(nullptr) {}
};

double getDistance(const VectorPoint& p1, const VectorPoint& p2);
Node* insert(Node* root, VectorPoint pt, int depth = 0);
void topKSearch(Node* root, const VectorPoint& target, int kResults, std::vector<std::pair<double, Node*>>& bestList, int depth = 0);
void deleteTree(Node* root);
VectorPoint linearSearch(const std::vector<VectorPoint>& points, const VectorPoint& target, double& bestDist);

#endif

