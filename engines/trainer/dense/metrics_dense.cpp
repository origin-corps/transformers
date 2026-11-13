#include "metrics_dense.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace quant {
namespace dense_engine {

float compute_token_accuracy(const std::vector<int>& preds,
                             const std::vector<int>& labels) {
    if (preds.empty() || preds.size() != labels.size()) return 0.0f;
    int64_t correct = 0;
    for (size_t i = 0; i < preds.size(); i++)
        if (preds[i] == labels[i]) correct++;
    return (float)correct / (float)preds.size();
}

float compute_f1(const std::vector<int>& preds, const std::vector<int>& labels) {
    if (preds.empty() || preds.size() != labels.size()) return 0.0f;
    std::set<int> labels_set;
    for (auto l : labels) labels_set.insert(l);
    for (auto p : preds) labels_set.insert(p);
    double f1_sum = 0.0;
    for (int c : labels_set) {
        int64_t tp = 0, fp = 0, fn = 0;
        for (size_t i = 0; i < preds.size(); i++) {
            if (preds[i] == c && labels[i] == c) tp++;
            else if (preds[i] == c && labels[i] != c) fp++;
            else if (preds[i] != c && labels[i] == c) fn++;
        }
        double prec = (tp + fp) > 0 ? (double)tp / (double)(tp + fp) : 0.0;
        double rec = (tp + fn) > 0 ? (double)tp / (double)(tp + fn) : 0.0;
        if (prec + rec > 0) f1_sum += 2.0 * prec * rec / (prec + rec);
    }
    return (float)(f1_sum / (double)labels_set.size());
}

float compute_bleu(const std::vector<int>& candidate,
                   const std::vector<int>& reference, int max_n) {
    if (candidate.empty() || reference.empty()) return 0.0f;
    std::vector<double> precs;
    for (int n = 1; n <= max_n; n++) {
        std::map<std::vector<int>, int> cand_counts, ref_counts;
        for (size_t i = 0; i + n <= candidate.size(); i++) {
            std::vector<int> gram(candidate.begin() + i,
                                  candidate.begin() + i + n);
            cand_counts[gram]++;
        }
        for (size_t i = 0; i + n <= reference.size(); i++) {
            std::vector<int> gram(reference.begin() + i,
                                  reference.begin() + i + n);
            ref_counts[gram]++;
        }
        int64_t match = 0, total = 0;
        for (auto& kv : cand_counts) {
            auto it = ref_counts.find(kv.first);
            int64_t rc = it != ref_counts.end() ? it->second : 0;
            match += std::min<int64_t>(kv.second, rc);
            total += kv.second;
        }
        precs.push_back(total > 0 ? (double)match / (double)total : 0.0);
    }
    double bp = candidate.size() < reference.size()
                    ? std::exp(1.0 - (double)reference.size() / (double)candidate.size())
                    : 1.0;
    double geo = 0.0;
    for (double p : precs) geo += std::log(p > 0 ? p : 1e-9);
    geo = std::exp(geo / (double)precs.size());
    return (float)(bp * geo);
}

float compute_rouge_l(const std::vector<int>& candidate,
                      const std::vector<int>& reference) {
    size_t m = candidate.size(), n = reference.size();
    if (m == 0 || n == 0) return 0.0f;
    std::vector<std::vector<int>> dp(m + 1, std::vector<int>(n + 1, 0));
    for (size_t i = 1; i <= m; i++)
        for (size_t j = 1; j <= n; j++) {
            if (candidate[i - 1] == reference[j - 1])
                dp[i][j] = dp[i - 1][j - 1] + 1;
            else
                dp[i][j] = std::max(dp[i - 1][j], dp[i][j - 1]);
        }
    int lcs = dp[m][n];
    return (float)(2.0 * lcs / (double)(m + n));
}

float compute_perplexity(float avg_nll) { return std::exp(avg_nll); }

void ConfusionMatrix::increment(int64_t truth, int64_t pred) {
    int64_t c = std::max(truth, pred) + 1;
    if (c > classes) {
        // Grow the matrix PRESERVING existing counts (top-left copy). The
        // old code re-assigned a zeroed matrix, silently wiping every
        // previously recorded cell whenever a higher class index appeared.
        std::vector<std::vector<int64_t>> grown(
            (size_t)c, std::vector<int64_t>((size_t)c, 0));
        for (size_t i = 0; i < matrix.size(); i++)
            for (size_t j = 0; j < matrix[i].size(); j++)
                grown[i][j] = matrix[i][j];
        matrix = std::move(grown);
        classes = c;
    }
    matrix[(size_t)truth][(size_t)pred]++;
}

float ConfusionMatrix::accuracy() const {
    int64_t total = 0, correct = 0;
    for (size_t i = 0; i < matrix.size(); i++) {
        for (size_t j = 0; j < matrix[i].size(); j++) {
            total += matrix[i][j];
            if (i == j) correct += matrix[i][j];
        }
    }
    return total > 0 ? (float)((double)correct / (double)total) : 0.0f;
}

float ConfusionMatrix::precision(int64_t c) const {
    int64_t tp = 0, fp = 0;
    for (size_t i = 0; i < matrix.size(); i++) {
        if (matrix[i][(size_t)c] > 0) tp += matrix[i][(size_t)c];
    }
    for (size_t i = 0; i < matrix.size(); i++)
        if (i != (size_t)c) fp += matrix[i][(size_t)c];
    return (tp + fp) > 0 ? (float)((double)tp / (double)(tp + fp)) : 0.0f;
}

float ConfusionMatrix::recall(int64_t c) const {
    int64_t tp = 0, fn = 0;
    for (size_t j = 0; j < matrix.size(); j++) {
        if (matrix[(size_t)c][j] > 0) tp += matrix[(size_t)c][j];
    }
    for (size_t i = 0; i < matrix.size(); i++)
        if (i != (size_t)c) fn += matrix[i][(size_t)c];
    return (tp + fn) > 0 ? (float)((double)tp / (double)(tp + fn)) : 0.0f;
}

float ConfusionMatrix::f1(int64_t c) const {
    double p = precision(c), r = recall(c);
    return (p + r) > 0 ? (float)(2.0 * p * r / (p + r)) : 0.0f;
}

ClassificationReport build_report(const ConfusionMatrix& cm) {
    ClassificationReport r;
    r.accuracy = cm.accuracy();
    if (cm.classes <= 0) return r;
    double f1_sum = 0, prec_sum = 0, rec_sum = 0;
    std::vector<double> f1_per_class((size_t)cm.classes);
    std::vector<int64_t> support((size_t)cm.classes, 0);
    int64_t total = 0;
    for (int64_t i = 0; i < cm.classes; i++) {
        for (int64_t j = 0; j < cm.classes; j++) support[(size_t)i] += cm.matrix[(size_t)i][j];
        total += support[(size_t)i];
    }
    for (int64_t i = 0; i < cm.classes; i++) {
        double f = cm.f1(i);
        f1_per_class[(size_t)i] = f;
        f1_sum += f;
        prec_sum += cm.precision(i);
        rec_sum += cm.recall(i);
    }
    r.macro_f1 = (float)(f1_sum / (double)cm.classes);
    r.macro_precision = (float)(prec_sum / (double)cm.classes);
    r.macro_recall = (float)(rec_sum / (double)cm.classes);
    if (total > 0) {
        double wsum = 0.0;
        for (int64_t i = 0; i < cm.classes; i++)
            wsum += f1_per_class[(size_t)i] * (double)support[(size_t)i] / (double)total;
        r.weighted_f1 = (float)wsum;
    }
    return r;
}

std::vector<int> argmax_rows(const Tensor& logits) {
    std::vector<int> out;
    if (logits.rank() != 2) return out;
    int64_t rows = logits.dim(0), cols = logits.dim(1);
    const float* d = logits.data<float>();
    for (int64_t r = 0; r < rows; r++) {
        int64_t best = 0;
        float bv = d[r * cols];
        for (int64_t c = 1; c < cols; c++)
            if (d[r * cols + c] > bv) { bv = d[r * cols + c]; best = c; }
        out.push_back((int)best);
    }
    return out;
}

float top1_accuracy(const Tensor& logits, const std::vector<int>& labels) {
    std::vector<int> preds = argmax_rows(logits);
    return compute_token_accuracy(preds, labels);
}

float topk_accuracy(const Tensor& logits, const std::vector<int>& labels, int k) {
    if (logits.rank() != 2 || k <= 0) return 0.0f;
    int64_t rows = logits.dim(0), cols = logits.dim(1);
    const float* d = logits.data<float>();
    int64_t correct = 0;
    for (int64_t r = 0; r < rows; r++) {
        std::vector<int64_t> order((size_t)cols);
        for (int64_t c = 0; c < cols; c++) order[(size_t)c] = c;
        std::partial_sort(order.begin(), order.begin() + std::min<int64_t>(k, cols), order.end(),
                          [&](int64_t a, int64_t b) { return d[r * cols + a] > d[r * cols + b]; });
        for (int64_t c = 0; c < std::min<int64_t>(k, cols); c++)
            if (order[(size_t)c] == labels[r]) { correct++; break; }
    }
    return rows > 0 ? (float)correct / (float)rows : 0.0f;
}

} // namespace dense_engine
} // namespace quant
