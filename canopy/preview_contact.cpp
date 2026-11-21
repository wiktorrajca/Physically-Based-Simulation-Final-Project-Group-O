// Native proximity impulses and a separating-plane motion filter for the cloth
// preview.
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
struct Vec {
    double x, y, z;
    Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
    Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
    Vec operator*(double s) const { return {x * s, y * s, z * s}; }
};
double dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec cross(Vec a, Vec b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
Vec load(const double *array, int id) {
    return {array[3 * id], array[3 * id + 1], array[3 * id + 2]};
}
double sqr(Vec a) { return dot(a, a); }
struct Box {
    double lo[3], hi[3];
    void extend(const Box &b) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], b.lo[k]);
            hi[k] = std::max(hi[k], b.hi[k]);
        }
    }
    bool overlaps(const Box &b) const {
        for (int k = 0; k < 3; ++k)
            if (hi[k] < b.lo[k] || b.hi[k] < lo[k])
                return false;
        return true;
    }
};

struct Plane {
    int id;
    Vec normal;
    double bound;
};

// The closest-point direction proposes a plane. Check separation using
// every endpoint before using that plane to bound subsequent motion.
void add_planes(const double *x, std::vector<Plane> &planes,
                const double *radii, double *frozen, const int *first,
                int size_a, const int *second, int size_b, Vec normal) {
    Vec origin = load(x, first[0]);
    double length = std::sqrt(sqr(normal));
    if (length > 0)
        normal = normal * (1 / length);
    double low = std::numeric_limits<double>::infinity();
    double high = -low;
    for (int j = 0; j < size_a; ++j)
        low = std::min(low, dot(load(x, first[j]) - origin, normal));
    for (int j = 0; j < size_b; ++j)
        high = std::max(high, dot(load(x, second[j]) - origin, normal));
    if (!(low > high + 1e-12)) {
        for (int j = 0; j < size_a; ++j)
            frozen[first[j]] = 0;
        for (int j = 0; j < size_b; ++j)
            frozen[second[j]] = 0;
        return;
    }
    double middle = 0.5 * (low + high);
    for (int j = 0; j < size_a; ++j) {
        int id = first[j];
        double bound = .9 * (dot(load(x, id) - origin, normal) - middle);
        if (bound < radii[id])
            planes.push_back({id, normal * (-1), bound});
    }
    for (int j = 0; j < size_b; ++j) {
        int id = second[j];
        double bound = .9 * (middle - dot(load(x, id) - origin, normal));
        if (bound < radii[id])
            planes.push_back({id, normal, bound});
    }
}
struct PointOnPrimitive {
    Vec point;
    double weights[3];
};

PointOnPrimitive segment_point(Vec p, Vec a, Vec b) {
    Vec e = b - a;
    double length2 = sqr(e);
    double u = length2 > 0 ? std::clamp(dot(p - a, e) / length2, 0., 1.) : 0.;
    return {a + e * u, {1 - u, u, 0}};
}
PointOnPrimitive triangle_point(Vec p, Vec a, Vec b, Vec c) {
    Vec ab = b - a, ac = c - a, n = cross(ab, ac);
    double n2 = sqr(n);
    if (n2 > 0) {
        Vec r = p - a;
        double u = dot(cross(r, ac), n) / n2, v = dot(cross(ab, r), n) / n2;
        if (u >= 0 && v >= 0 && u + v <= 1)
            return {a + ab * u + ac * v, {1 - u - v, u, v}};
    }
    auto q = segment_point(p, a, b);
    auto r = segment_point(p, b, c);
    if (sqr(p - r.point) < sqr(p - q.point))
        q = {r.point, {0, r.weights[0], r.weights[1]}};
    r = segment_point(p, a, c);
    if (sqr(p - r.point) < sqr(p - q.point))
        q = {r.point, {r.weights[0], 0, r.weights[1]}};
    return q;
}

struct EdgePair {
    Vec normal;
    double u, v;
};
EdgePair edge_pair(Vec a, Vec b, Vec c, Vec d) {
    Vec e = b - a, f = d - c, n = cross(e, f), r = c - a;
    double n2 = sqr(n);
    if (n2 > 0) {
        double u = dot(cross(r, f), n) / n2, v = dot(cross(r, e), n) / n2;
        if (u >= 0 && u <= 1 && v >= 0 && v <= 1)
            return {(a + e * u) - (c + f * v), u, v};
    }
    auto q = segment_point(a, c, d);
    EdgePair result{a - q.point, 0, q.weights[1]};
    q = segment_point(b, c, d);
    if (sqr(b - q.point) < sqr(result.normal))
        result = {b - q.point, 1, q.weights[1]};
    q = segment_point(c, a, b);
    if (sqr(q.point - c) < sqr(result.normal))
        result = {q.point - c, q.weights[1], 0};
    q = segment_point(d, a, b);
    if (sqr(q.point - d) < sqr(result.normal))
        result = {q.point - d, q.weights[1], 1};
    return result;
}
struct Contact {
    int ids[4];
    double weights[4];
    Vec normal;
    double target_speed = 0;
    double inverse_response = 0;
    double impulse = 0;
};
void add_contact(std::vector<Contact> &pairs, Contact pair, const double *inv,
                 double reach, double gap, double dt) {
    double dist2 = sqr(pair.normal);
    if (!(dist2 > 0) || dist2 >= reach * reach)
        return;
    double dist = std::sqrt(dist2);
    pair.normal = pair.normal * (1 / dist);
    double response = 0;
    for (int k = 0; k < 4; ++k)
        response += inv[pair.ids[k]] * pair.weights[k] * pair.weights[k];
    if (response == 0)
        return;
    pair.inverse_response = 1 / response;
    pair.target_speed = (gap - dist) / dt;
    pair.impulse = 0;
    pairs.push_back(pair);
}

} // namespace

extern "C" void canopy_limit_motion(const double *x, double *delta, int n,
                                    const int *edges, int ne, const int *faces,
                                    int nf, double *scale) {
    std::vector<Box> vertices(n), edge_boxes(ne), face_boxes(nf);
    std::vector<double> radii(n);
    std::vector<Plane> planes;
    for (int i = 0; i < n; ++i) {
        scale[i] = 1;
        // In the projection below, each half-space contains zero motion.
        // Projection cannot increase this radius, so the box stays valid.
        radii[i] = std::sqrt(sqr(load(delta, i)));
        for (int k = 0; k < 3; ++k) {
            double p = x[3 * i + k];
            vertices[i].lo[k] = p - radii[i] - 1e-12;
            vertices[i].hi[k] = p + radii[i] + 1e-12;
        }
    }
    for (int i = 0; i < ne; ++i) {
        edge_boxes[i] = vertices[edges[2 * i]];
        edge_boxes[i].extend(vertices[edges[2 * i + 1]]);
    }
    for (int i = 0; i < nf; ++i) {
        const int *tri = faces + 3 * i;
        face_boxes[i] = vertices[tri[0]];
        face_boxes[i].extend(vertices[tri[1]]);
        face_boxes[i].extend(vertices[tri[2]]);
        Vec a = load(x, tri[0]), b = load(x, tri[1]), c = load(x, tri[2]);
        for (int v = 0; v < n; ++v) {
            if (!face_boxes[i].overlaps(vertices[v]) || v == tri[0] ||
                v == tri[1] || v == tri[2])
                continue;
            Vec p = load(x, v);
            add_planes(x, planes, radii.data(), scale, &v, 1, tri, 3,
                       p - triangle_point(p, a, b, c).point);
        }
    }
    for (int i = 0; i < ne; ++i) {
        const int *first = edges + 2 * i;
        Vec a = load(x, first[0]), b = load(x, first[1]);
        for (int j = i + 1; j < ne; ++j) {
            if (!edge_boxes[i].overlaps(edge_boxes[j]))
                continue;
            const int *second = edges + 2 * j;
            if (first[0] == second[0] || first[0] == second[1] ||
                first[1] == second[0] || first[1] == second[1])
                continue;
            add_planes(
                x, planes, radii.data(), scale, first, 2, second, 2,
                edge_pair(a, b, load(x, second[0]), load(x, second[1])).normal);
        }
    }
    for (int k = 0; k < 4; ++k) {
        for (const auto &plane : planes) {
            Vec d = load(delta, plane.id);
            double violation = dot(d, plane.normal) - plane.bound;
            if (violation <= 0)
                continue;
            d = d - plane.normal * violation;
            delta[3 * plane.id] = d.x;
            delta[3 * plane.id + 1] = d.y;
            delta[3 * plane.id + 2] = d.z;
        }
    }
    // A later projection can violate an earlier plane. Contract each
    // displacement once at the end to satisfy all of its plane bounds.
    for (const auto &plane : planes) {
        double approach = dot(load(delta, plane.id), plane.normal);
        if (approach > plane.bound)
            scale[plane.id] = std::min(scale[plane.id], plane.bound / approach);
    }
}

extern "C" void canopy_project_velocities(const double *x, double *v,
                                          const double *inv, int n,
                                          const int *edges, int ne,
                                          const int *faces, int nf, double gap,
                                          double dt, int iterations) {
    double speed2 = 0;
    for (int i = 0; i < n; ++i)
        speed2 = std::max(speed2, sqr(load(v, i)));
    double reach = gap + 2 * dt * std::sqrt(speed2);
    double margin = reach / 2;
    std::vector<Box> vertices(n), edge_boxes(ne);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < 3; ++k) {
            vertices[i].lo[k] = x[3 * i + k] - margin;
            vertices[i].hi[k] = x[3 * i + k] + margin;
        }
    for (int i = 0; i < ne; ++i) {
        edge_boxes[i] = vertices[edges[2 * i]];
        edge_boxes[i].extend(vertices[edges[2 * i + 1]]);
    }
    std::vector<Contact> pairs;
    for (int i = 0; i < nf; ++i) {
        const int *tri = faces + 3 * i;
        Box box = vertices[tri[0]];
        box.extend(vertices[tri[1]]);
        box.extend(vertices[tri[2]]);
        Vec a = load(x, tri[0]), b = load(x, tri[1]), c = load(x, tri[2]);
        for (int j = 0; j < n; ++j) {
            if (!box.overlaps(vertices[j]) || j == tri[0] || j == tri[1] ||
                j == tri[2])
                continue;
            Vec p = load(x, j);
            auto q = triangle_point(p, a, b, c);
            add_contact(pairs,
                        {{j, tri[0], tri[1], tri[2]},
                         {1, -q.weights[0], -q.weights[1], -q.weights[2]},
                         p - q.point},
                        inv, reach, gap, dt);
        }
    }
    for (int i = 0; i < ne; ++i) {
        const int *first = edges + 2 * i;
        Vec a = load(x, first[0]), b = load(x, first[1]);
        for (int j = i + 1; j < ne; ++j) {
            if (!edge_boxes[i].overlaps(edge_boxes[j]))
                continue;
            const int *second = edges + 2 * j;
            if (first[0] == second[0] || first[0] == second[1] ||
                first[1] == second[0] || first[1] == second[1])
                continue;
            auto q = edge_pair(a, b, load(x, second[0]), load(x, second[1]));
            add_contact(pairs,
                        {{first[0], first[1], second[0], second[1]},
                         {1 - q.u, q.u, q.v - 1, -q.v},
                         q.normal},
                        inv, reach, gap, dt);
        }
    }
    for (int iteration = 0; iteration < iterations; ++iteration) {
        for (auto &pair : pairs) {
            Vec relative{0, 0, 0};
            for (int k = 0; k < 4; ++k)
                relative = relative + load(v, pair.ids[k]) * pair.weights[k];
            double next =
                std::max(0., pair.impulse + (pair.target_speed -
                                             dot(relative, pair.normal)) *
                                                pair.inverse_response);
            double change = next - pair.impulse;
            if (change == 0)
                continue;
            pair.impulse = next;
            for (int k = 0; k < 4; ++k) {
                int id = pair.ids[k];
                Vec dv = pair.normal * (inv[id] * pair.weights[k] * change);
                v[3 * id] += dv.x;
                v[3 * id + 1] += dv.y;
                v[3 * id + 2] += dv.z;
            }
        }
    }
}
