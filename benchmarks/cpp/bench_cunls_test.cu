// What the cuNLS runners' numbers rest on, checked without a GPU: the
// derivatives of bench_cunls.h's Jet, and the iteration clock.
#include "bench_cunls.h"

using bench::Jet;

static int failures = 0;

static void check(bool ok, const char* what) {
    if (ok) return;
    fprintf(stderr, "FAILED: %s\n", what);
    failures++;
}

static bool close(float a, double b) { return std::fabs(a - b) <= 1e-5 * (1.0 + std::fabs(b)); }

// Every operation against its derivatives written out, at x = 0.6, y = -1.7.
static void derivatives() {
    const double a = 0.6, b = -1.7, r2 = a * a + b * b;
    Jet<2> x(0.6f), y(-1.7f);
    x.v[0] = 1.0f;
    y.v[1] = 1.0f;
    const auto is = [](const Jet<2>& j, double value, double dx, double dy, const char* what) {
        check(close(j.a, value) && close(j.v[0], dx) && close(j.v[1], dy), what);
    };
    is(-x, -a, -1, 0, "-x");
    is(x + y, a + b, 1, 1, "x + y");
    is(x - y, a - b, 1, -1, "x - y");
    is(x * y, a * b, b, a, "x y");
    is(x / y, a / b, 1 / b, -a / (b * b), "x / y");
    is(x + 2.0f, a + 2, 1, 0, "x + 2");
    is(2.0f + x, a + 2, 1, 0, "2 + x");
    is(x - 2.0f, a - 2, 1, 0, "x - 2");
    is(2.0f - x, 2 - a, -1, 0, "2 - x");
    is(x * 2.0f, 2 * a, 2, 0, "x 2");
    is(2.0f * x, 2 * a, 2, 0, "2 x");
    is(sin(x), std::sin(a), std::cos(a), 0, "sin x");
    is(cos(x), std::cos(a), -std::sin(a), 0, "cos x");
    is(asin(x), std::asin(a), 1 / std::sqrt(1 - a * a), 0, "asin x");
    is(sqrt(x), std::sqrt(a), 0.5 / std::sqrt(a), 0, "sqrt x");
    is(atan2(y, x), std::atan2(b, a), -b / r2, a / r2, "atan2(y, x)");
}

// A solve of three attempts, the second rejected: the factors are called with
// derivatives after an accepted step only, and the cost stays at a rejected one.
static void iterations() {
    bench::CunlsIterations clock;
    clock.start();
    clock.evaluated(false);  // setup, before the first linearization
    clock.evaluated(true);
    clock.evaluated(false);  // attempt 1, accepted
    clock.evaluated(true);
    clock.evaluated(false);  // attempt 2, rejected
    clock.evaluated(false);  // attempt 3, accepted
    cunls::MinimizerSummary s;
    s.num_iterations = 3;
    s.iteration_costs = {9.0f, 4.0f, 4.0f};
    s.final_cost = 1.0f;
    const std::vector<bench::Iteration> iters = clock.take(s);
    check(clock.accepted() == 2, "two accepted steps");
    check(iters.size() == 2, "an iteration ends with its accepted attempt");
    check(iters.size() == 2 && iters[0].clean && !iters[1].clean, "the iteration that retried is not clean");
}

int main() {
    derivatives();
    iterations();
    return failures;
}
