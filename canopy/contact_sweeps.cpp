// Coordinate descent on the unilateral contact multipliers. Each row of B
// touches at most four vertices. Keep B^T lambda current after every update.
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" int canopy_contact_sweeps_seeded(int rows, int cols, const int *offset,
        const int *column, const double *value, const double *gap, double alpha,
        double tolerance, int limit, double *lambda) {
    std::vector<double> motion(cols, 0.0), diagonal(rows, alpha);
    for (int i = 0; i < rows; ++i) {
        for (int k = offset[i]; k < offset[i+1]; ++k) {
            diagonal[i] += value[k] * value[k];
            motion[column[k]] += value[k] * lambda[i];
        }
        if (!(diagonal[i] > 0.0)) return 0;
    }
    auto residual = [&](int i) {
        double r = gap[i] + alpha * lambda[i];
        for (int k = offset[i]; k < offset[i+1]; ++k)
            r += value[k] * motion[column[k]];
        return r;
    };
    for (int sweep = 1; sweep <= limit; ++sweep) {
        for (int j = 0; j < rows; ++j) {
            int i = sweep % 2 ? j : rows-1-j;
            double updated = std::max(0.0, lambda[i] - residual(i) / diagonal[i]);
            double delta = updated - lambda[i];
            if (delta == 0.0) continue;
            lambda[i] = updated;
            for (int k = offset[i]; k < offset[i+1]; ++k)
                motion[column[k]] += delta * value[k];
        }
        if (sweep % 4 == 0 || sweep == limit) {
            bool converged = true;
            for (int i = 0; i < rows; ++i) {
                double error = std::min(residual(i), diagonal[i] * lambda[i]);
                if (!(std::abs(error) <= tolerance)) { converged = false; break; }
            }
            if (converged) return sweep;
        }
    }
    return 0;
}
