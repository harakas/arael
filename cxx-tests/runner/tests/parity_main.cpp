// Builds the fixture problem through the generated C++ interface,
// solves, and prints "name value" lines for the Rust side to compare.
#include <fit.hpp>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <type_traits>

using namespace cxx_fit;

// The former names of SolveOrdering and SchurMethod still compile, as
// deprecated aliases, in the model's namespace and in arael's.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
static_assert(std::is_same<FaerOrdering, SolveOrdering>::value, "FaerOrdering is SolveOrdering");
static_assert(std::is_same<SchurSolve, SchurMethod>::value, "SchurSolve is SchurMethod");
static_assert(std::is_same<arael::FaerOrdering, arael::SolveOrdering>::value, "arael::FaerOrdering");
static_assert(std::is_same<arael::SchurSolve, arael::SchurMethod>::value, "arael::SchurSolve");
#pragma GCC diagnostic pop

static void p(const char* n, double v) { std::printf("%s %.17e\n", n, v); }
static void pi(const char* n, long v) { std::printf("%s %ld\n", n, v); }

static void fill(Fit& fit) {
    // Reserved up front: a wrapper taken from push() dangles if a later
    // push grows the collection (see the push() docs in the header).
    fit.obs().reserve(6);
    fit.items().reserve(3);
    for (int i = 0; i < 6; i++) {
        auto o = fit.obs().push();
        o.set_x(double(i));
        o.set_y(2.0 * i + 1.0 + (i % 2 == 0 ? 0.05 : -0.05));
    }
    double t[3] = {1.5, -0.3, 0.7};
    double w[3] = {1.0, 2.0, 0.5};
    for (int i = 0; i < 3; i++) {
        auto n = fit.items().push();
        n.set_t(t[i]);
        n.set_w(w[i]);
    }
    auto vn = fit.vns().push();
    vn.set_v(vect<double, 4>{{0.4, -0.1, 0.9, 0.0}});
    vn.set_t(vect<double, 4>{{0.1, 0.2, 0.5, -0.3}});
    vn.set_h(matrix<double, 2, 4>{{
        vect<double, 4>{{1.0, 0.5, 0.0, -0.2}},
        vect<double, 4>{{0.0, 1.0, 0.3, 0.4}}}});
    vn.set_wp(0.7);
    vn.set_w(1.3);
}

// fill()'s problem through the batch calls: many elements per push and
// one field of a range of elements per call.
static void fill_cols(Fit& fit) {
    double xs[6], ys[6];
    for (int i = 0; i < 6; i++) {
        xs[i] = double(i);
        ys[i] = 2.0 * i + 1.0 + (i % 2 == 0 ? 0.05 : -0.05);
    }
    pi("cxx_cols_first", fit.obs().push_many(6));
    fit.obs().set_x(0, xs, 6);
    fit.obs().set_y(0, ys, 6);
    const double t[3] = {1.5, -0.3, 0.7};
    const double w[3] = {1.0, 2.0, 0.5};
    fit.items().push_many(3);
    fit.items().set_t(0, t, 3);
    fit.items().set_w(0, w, 3);
    fit.vns().push_many(1);
    const vect<double, 4> v{{0.4, -0.1, 0.9, 0.0}};
    const vect<double, 4> vt{{0.1, 0.2, 0.5, -0.3}};
    const matrix<double, 2, 4> h{{
        vect<double, 4>{{1.0, 0.5, 0.0, -0.2}},
        vect<double, 4>{{0.0, 1.0, 0.3, 0.4}}}};
    const double wp = 0.7, wv = 1.3;
    fit.vns().set_v(0, &v, 1);
    fit.vns().set_t(0, &vt, 1);
    fit.vns().set_h(0, &h, 1);
    fit.vns().set_wp(0, &wp, 1);
    fit.vns().set_w(0, &wv, 1);
}

int main() {
    // Log control crosses the FFI; Warn quiets the backend's INFO
    // chatter for this run.
    set_log_level(LogLevel::Warn);
    // Links and runs; a no-op in this build, which has no worker threads.
    pool_shutdown();
    flush_gpu_kernels();
    pi("log_smoke", 1);
    const AraelVersion ver = arael_version();
    pi("arael_version_major", ver.major);
    pi("arael_version_minor", ver.minor);
    pi("arael_version_patch", ver.patch);
    pi("arael_version_pre_len", long(std::strlen(ver.pre)));

    // LmStatus helpers mirror Rust's is_success / as_str.
    for (int i = 0; i <= 11; i++) {
        char nm[24];
        std::snprintf(nm, sizeof nm, "st_ok_%d", i);
        pi(nm, is_success(LmStatus(i)) ? 1 : 0);
        std::snprintf(nm, sizeof nm, "st_len_%d", i);
        pi(nm, long(std::strlen(as_str(LmStatus(i)))));
    }
    Fit fit;
    fill(fit);
    pi("clean", std::strlen(fit.validate()) == 0 ? 1 : 0);
    pi("n_obs", fit.obs().size());
    pi("n_items", fit.items().size());
    p("obs3_y", fit.obs()[3].y());
    p("item1_t", fit.items()[1].t());

    // The config holds the preset's actual Rust values -- print every
    // field so the Rust side can verify the layout end to end.
    LmConfig defs;
    p("cfg_abs", defs.abs_precision);
    p("cfg_rel", defs.rel_precision);
    pi("cfg_max_iters", defs.max_iters);
    pi("cfg_min_iters", defs.min_iters);
    pi("cfg_patience", defs.patience);
    pi("cfg_threads", defs.num_threads);
    pi("cfg_verbose", defs.verbose ? 1 : 0);
    p("cfg_lambda", defs.initial_lambda);
    p("cfg_cost_threshold", defs.cost_threshold);
    p("cfg_lambda_floor", defs.lambda_floor);
    pi("cfg_grad_has", defs.gradient_tolerance.has_value() ? 1 : 0);
    pi("cfg_time_has", defs.time_limit_seconds.has_value() ? 1 : 0);
    pi("cfg_maxacc_has", defs.max_accepted_iters.has_value() ? 1 : 0);
    pi("cfg_dev_obs", defs.device_observer_params ? 1 : 0);
    p("cfg_wc_lambda", LmConfig::well_conditioned().initial_lambda);

    // The ill_conditioned preset selects the Nielsen lambda driver;
    // its exposed fields equal conservative's, so only a solve's
    // trajectory can pin that the driver crossed the FFI.
    Fit fic;
    fill(fic);
    LmResult ric = fic.solve_dense(LmConfig::ill_conditioned()).value();
    pi("ic_status", long(ric.status));
    pi("ic_iters", ric.iterations);
    p("ic_end", ric.end_cost);
    p("ic_lambda", ric.final_lambda);

    LmConfig cfg;
    cfg.max_iters = 50;
    LmResult r = fit.solve_dense(cfg).value();
    pi("dense_status", long(r.status));
    p("dense_start", r.start_cost);
    p("dense_end", r.end_cost);
    pi("dense_iters", r.iterations);
    p("dense_m", fit.m());
    p("dense_c", fit.c());
    for (int i = 0; i < 3; i++) {
        char name[16];
        std::snprintf(name, sizeof name, "dense_v%d", i);
        p(name, fit.items()[i].v());
    }
    p("vn_t2", fit.vns()[0].t()[2]);
    p("vn_h13", fit.vns()[0].h()[1][3]);
    for (int k = 0; k < 4; k++) {
        char name[16];
        std::snprintf(name, sizeof name, "dense_vn%d", k);
        p(name, fit.vns()[0].v()[k]);
    }

    // The batch path: fill_cols() solves to fill()'s digits; the column
    // getters read the solution back.
    {
        Fit fc;
        fill_cols(fc);
        pi("cxx_cols_clean", std::strlen(fc.validate()) == 0 ? 1 : 0);
        LmResult rc = fc.solve_dense(cfg).value();
        p("cxx_cols_end", rc.end_cost);
        p("cxx_cols_m", fc.m());
        p("cxx_cols_c", fc.c());
        for (int i = 0; i < 3; i++) {
            char name[24];
            std::snprintf(name, sizeof name, "cxx_cols_v%d", i);
            p(name, fc.items()[i].v());
        }
        double v[3] = {0, 0, 0};
        pi("cxx_cols_get_ok", fc.items().get_v(0, v, 3) ? 1 : 0);
        p("cxx_cols_get_v_sum", v[0] + v[1] + v[2]);
        double y3 = 0;
        fc.obs().get_y(3, &y3, 1);
        p("cxx_cols_obs3_y", y3);
        matrix<double, 2, 4> h{};
        fc.vns().get_h(0, &h, 1);
        p("cxx_cols_h13", h[1][3]);
        // a strided read: x into the second double of each pair
        double pairs[12] = {0};
        fc.obs().get_x(0, pairs + 1, 6, 2 * sizeof(double));
        p("cxx_cols_stride_x2", pairs[5]);
        // stride 0 sets every element to one value
        const double one = 1.0;
        fc.items().set_w(0, &one, 3, 0);
        double ws[3] = {0, 0, 0};
        fc.items().get_w(0, ws, 3);
        p("cxx_cols_broadcast_w", ws[0] + ws[1] + ws[2]);
        // a range past the end is refused and changes nothing
        pi("cxx_cols_past_end", fc.obs().set_x(5, pairs, 2) ? 1 : 0);
        pi("cxx_cols_past_end_get", fc.obs().get_x(4, pairs, 3) ? 1 : 0);
        double x5 = 0;
        fc.obs().get_x(5, &x5, 1);
        p("cxx_cols_x5", x5);
        // bool columns
        const bool frozen[3] = {false, true, false};
        fc.items().set_v_optimize(0, frozen, 3);
        bool opt[3] = {true, true, true};
        fc.items().get_v_optimize(0, opt, 3);
        pi("cxx_cols_opt", (opt[0] ? 0 : 1) + (opt[1] ? 2 : 0) + (opt[2] ? 0 : 4));
        // a deque's batch push, its math column and its refs
        fc.poses().push_back();
        pi("cxx_cols_deque_first", fc.poses().push_back_many(3));
        const vect3d pos[3] = {{1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}, {3.0, 0.5, 0.0}};
        fc.poses().set_pos(1, pos, 3);
        vect3d pz{};
        fc.poses().get_pos(3, &pz, 1);
        p("cxx_cols_deque_pos3y", pz.y);
        PoseRef pr[4];
        fc.poses().get_refs(0, pr, 4);
        bool same = true;
        for (uint32_t i = 0; i < 4; i++) {
            same = same && pr[i].raw == fc.poses().ref_at(i).raw;
        }
        pi("cxx_cols_deque_refs", same ? 1 : 0);
        // ref columns from the refs
        uint32_t ties = fc.ties().push_many(3);
        fc.ties().set_a(ties, pr, 3);
        fc.ties().set_b(ties, pr + 1, 3);
        PoseRef ta[3], tb[3];
        fc.ties().get_a(ties, ta, 3);
        fc.ties().get_b(ties, tb, 3);
        pi("cxx_cols_tie_refs", ta[2].raw == pr[2].raw && tb[2].raw == pr[3].raw
                                     && fc.ties()[1].b().raw == pr[2].raw ? 1 : 0);
        // a refs::Vec's refs
        NRef nr[3];
        fc.items().get_refs(0, nr, 3);
        pi("cxx_cols_item_refs", nr[2].raw == fc.items().ref_at(2).raw ? 1 : 0);
    }

    // Covariance at the solution: the 1x1 marginal of the first item.
    auto cov = fit.assemble_covariance(CovMode::AllMarginals);
    pi("cov_ok", cov.is_ok() ? 1 : 0);
    if (cov.is_ok()) {
        auto m = cov->marginal(fit.items()[0]);
        pi("cov_item0_ok", m.is_ok() ? 1 : 0);
        p("cov_item0", m.value());
        // The assembly reports what it decided.
        auto pl = cov->plan();
        pi("cov_plan_ordering", long(pl.ordering));
        pi("cov_plan_symbolics", long(pl.symbolics_built));
        pi("cov_plan_block_route", pl.block_route ? 1 : 0);
        pi("cov_plan_has_flops", pl.candidate_flops.has_value() ? 1 : 0);
    }

    // Assemblies are owned and independent: an older view keeps
    // answering from its own assembly after a new one is made.
    if (cov.is_ok()) {
        double before = cov->marginal(fit.items()[0]).value();
        auto cov2 = fit.assemble_covariance(CovMode::TriDiagonal);
        pi("cov2_ok", cov2.is_ok() ? 1 : 0);
        pi("cov_independent",
           cov->marginal(fit.items()[0]).value() == before ? 1 : 0);
    }

    // Per-constraint cost breakdown (the root is jacobian-enabled).
    auto ct = fit.cost_table();
    pi("ct_n", long(ct.size()));
    for (const auto& row : ct)
        p((std::string("ct_") + row.first).c_str(), row.second);

    // Jacobian diagnostics (owned snapshot).
    auto jac = fit.calc_jacobian();
    pi("jac_m", long(jac.num_residuals()));
    pi("jac_n", long(jac.num_params()));
    auto sv = jac.singular_values();
    pi("jac_sv_n", long(sv.size()));
    p("jac_sv0", sv.front());
    p("jac_sv_last", sv.back());
    auto svn = jac.singular_values(true);
    p("jac_svn0", svn.front());
    p("jac_svn_last", svn.back());
    auto cn = jac.column_l2_norms();
    pi("jac_cn_n", long(cn.size()));
    p("jac_cn0", cn.front());
    p("jac_cn_last", cn.back());

    Fit fit2;
    fill(fit2);
    LmResult r2 = fit2.solve_sparse(cfg).value();
    pi("sparse_status", long(r2.status));
    p("sparse_end", r2.end_cost);
    p("sparse_m", fit2.m());
    p("sparse_c", fit2.c());

    // The sparse backend's plan crosses as data; a dense result
    // carries none.
    auto plan2 = r2.plan();
    pi("plan_has", plan2.has_value() ? 1 : 0);
    pi("plan_reduced", plan2.has_value() && plan2->reduced ? 1 : 0);
    pi("plan_elim_blocks", plan2.has_value() ? plan2->eliminated_blocks : 0);
    pi("plan_elim_params", plan2.has_value() ? plan2->eliminated_params : 0);
    pi("plan_kept_params", plan2.has_value() ? plan2->kept_params : 0);
    pi("plan_bandwidth", plan2.has_value() ? plan2->kept_bandwidth : 0);
    pi("plan_envelope", plan2.has_value() && plan2->envelope ? 1 : 0);
    pi("plan_ordering", plan2.has_value() && plan2->ordering.has_value()
        ? long(plan2->ordering.value()) : -1);
    pi("plan_flop_ratio_has",
       plan2.has_value() && plan2->flop_ratio.has_value() ? 1 : 0);
    p("plan_flop_ratio", plan2.has_value() && plan2->flop_ratio.has_value()
        ? plan2->flop_ratio.value() : -1.0);
    pi("plan_dense_none", r.plan().has_value() ? 0 : 1);

    // What the solve's threads did crosses as data.
    auto th2 = r2.threads();
    pi("th_sweeps_asked", th2.sweeps_asked);
    pi("th_linear", th2.linear);
    pi("th_fell_back", th2.fell_back ? 1 : 0);
    pi("th_has_sweeps", th2.sweeps.has_value() ? 1 : 0);
    pi("th_threads", th2.sweeps.has_value() ? th2.sweeps->threads : 0);
    pi("th_assembly_calls", th2.sweeps.has_value() ? th2.sweeps->assembly.calls : 0);
    pi("th_cost_threaded", th2.sweeps.has_value() && th2.sweeps->cost.threaded ? 1 : 0);
    pi("th_whole_self", th2.sweeps.has_value() ? long(th2.sweeps->whole.self_blocks) : 0);
    pi("th_held", long(r2.threads_held().size()));

    // Sparse options: the defaults are the Rust defaults, and each
    // knob drives the backend (pinned by the plan it produces).
    SparseOptions so;
    pi("so_schur", long(so.schur));
    pi("so_grouping", long(so.schur_grouping));
    pi("so_grouping_width", so.schur_grouping_max_width);
    p("so_grouping_l2", so.schur_grouping_l2_factor);
    pi("so_short_sums", so.schur_short_sums ? 1 : 0);
    pi("so_ordering", long(so.ordering));
    pi("so_envelope", long(so.envelope));
    pi("so_panel", so.envelope_panel_width);
    pi("so_supernodal", so.supernodal ? 1 : 0);
    pi("so_narrow_band", so.narrow_band ? 1 : 0);
    p("so_flop_margin", so.flop_margin);
    p("so_obvious", so.obvious_flop_ratio);
    pi("so_block_sn", long(so.block_supernodal));
    p("so_bs_batch", so.block_supernodal_batch);
    pi("so_bs_lean", so.block_supernodal_memory_lean ? 1 : 0);
    pi("so_gpu", long(so.gpu));
    pi("so_gpu_index", so.gpu_index);
    pi("so_gpu_assembly", so.gpu_assembly ? 1 : 0);
    pi("so_gpu_wide", long(so.gpu_wide));
    pi("so_gpu_memory_limit", long(so.gpu_memory_limit));

    // A GPU asked of an interface built without a GPU runtime: the
    // solve fails as an unavailable solver.
    Fit f30;
    fill(f30);
    SparseOptions so30;
    so30.gpu = GpuBackend::Cuda;
    SolveResult r30 = f30.solve_sparse(cfg, so30);
    pi("gpu_kind", r30.is_err() ? long(r30.error().failure.kind) : -99);
    // Metal the same; its devices have no f64.
    Fit f31;
    fill(f31);
    SparseOptions so31;
    so31.gpu = GpuBackend::Metal;
    SolveResult r31 = f31.solve_sparse(cfg, so31);
    pi("gpu_kind_metal", r31.is_err() ? long(r31.error().failure.kind) : -99);
    pi("has_f64_metal", arael::has_f64(GpuBackend::Metal) ? 1 : 0);
    pi("has_f64_cuda", arael::has_f64(GpuBackend::Cuda) ? 1 : 0);

    Fit f11;
    fill(f11);
    SparseOptions so11;
    so11.schur = SchurPolicy::Force;
    so11.schur_grouping = SchurGrouping::Auto;
    so11.schur_grouping_max_width = 12;
    so11.schur_grouping_l2_factor = 0.5;
    so11.schur_short_sums = false;
    pi("so_grouping_auto", long(so11.schur_grouping));
    so11.ordering = SolveOrdering::Natural;
    so11.envelope = EnvelopeMode::Always;
    LmResult r11 = f11.solve_sparse(cfg, so11).value();
    p("opt_end", r11.end_cost);
    SchurPlan p11 = r11.plan().value();
    pi("opt_reduced", p11.reduced ? 1 : 0);
    pi("opt_grouped_pairs", p11.grouped_pairs);
    pi("opt_grouping_status", long(p11.grouping_status));
    pi("opt_grouping_candidates", p11.grouping_candidates);
    pi("opt_grouping_width", p11.grouping_width);
    pi("opt_envelope", p11.envelope ? 1 : 0);
    pi("opt_ordering", p11.ordering.has_value() ? long(p11.ordering.value()) : -1);

    Fit f12;
    fill(f12);
    SparseOptions so12;
    so12.schur = SchurPolicy::Force;
    so12.ordering = SolveOrdering::Amd;
    so12.envelope = EnvelopeMode::Never;
    so12.supernodal = false;
    LmResult r12 = f12.solve_sparse(cfg, so12).value();
    p("opt2_end", r12.end_cost);
    SchurPlan p12 = r12.plan().value();
    pi("opt2_reduced", p12.reduced ? 1 : 0);
    pi("opt2_envelope", p12.envelope ? 1 : 0);
    pi("opt2_ordering", p12.ordering.has_value() ? long(p12.ordering.value()) : -1);

    // The block supernodal knobs: Always takes that route where the
    // envelope declined, Never leaves it to faer's scalar one.
    Fit f20;
    fill(f20);
    SparseOptions so20;
    so20.schur = SchurPolicy::Force;
    so20.envelope = EnvelopeMode::Never;
    so20.block_supernodal = BlockSupernodalMode::Always;
    so20.block_supernodal_memory_lean = true;
    LmResult r20 = f20.solve_sparse(cfg, so20).value();
    p("opt3_end", r20.end_cost);
    pi("opt3_block_sn", r20.plan().value().block_supernodal ? 1 : 0);

    Fit f21;
    fill(f21);
    SparseOptions so21;
    so21.schur = SchurPolicy::Force;
    so21.envelope = EnvelopeMode::Never;
    so21.block_supernodal = BlockSupernodalMode::Never;
    LmResult r21 = f21.solve_sparse(cfg, so21).value();
    p("opt4_end", r21.end_cost);
    pi("opt4_block_sn", r21.plan().value().block_supernodal ? 1 : 0);

    // LmSession: warm solves reuse the analysis and stay bit-identical
    // to cold ones; a parameter-count change re-analyzes by itself.
    Fit f13;
    fill(f13);
    LmSession sess;
    LmResult rs1 = sess.solve(f13, cfg).value();
    p("sess_end1", rs1.end_cost);
    f13.set_m(0.0);
    f13.set_c(0.0);
    for (uint32_t i = 0; i < f13.items().size(); i++)
        f13.items()[i].set_v(0.0);
    LmResult rs2 = sess.solve(f13, cfg).value();
    p("sess_end2", rs2.end_cost);
    pi("sess_warm_equals_cold", rs2.end_cost == rs1.end_cost ? 1 : 0);
    // The covariance over the session's context: the marginal the model's
    // own assembly gives at this solution.
    auto cs = sess.assemble_covariance(f13, CovMode::AllMarginals);
    pi("sess_cov_ok", cs.is_ok() ? 1 : 0);
    if (cs.is_ok()) p("sess_cov_item0", cs->marginal(f13.items()[0]).value());
    // The covariance asked for in the config, carried by the result.
    LmConfig cfgc = cfg;
    cfgc.covariance = CovMode::AllMarginals;
    LmResult rc = f13.solve_dense(cfgc).value();
    auto rcov = rc.covariance();
    pi("cfg_cov_ok", rcov.is_ok() ? 1 : 0);
    if (rcov.is_ok()) p("cfg_cov_item0", rcov->marginal(f13.items()[0]).value());
    pi("cfg_cov_absent", rs2.covariance().is_err() ? 1 : 0);
    sess.invalidate();
    f13.set_m(0.0);
    f13.set_c(0.0);
    for (uint32_t i = 0; i < f13.items().size(); i++)
        f13.items()[i].set_v(0.0);
    LmResult rs3 = sess.solve(f13, cfg).value();
    pi("sess_invalidate_agrees", rs3.end_cost == rs1.end_cost ? 1 : 0);
    // The push changes the structure: a warm solve through it fails.
    sess.invalidate();
    auto n13 = f13.items().push();
    n13.set_t(0.5);
    n13.set_w(1.0);
    LmResult rs4 = sess.solve(f13, cfg).value();
    p("sess_end4", rs4.end_cost);

    // A session built over explicit options follows them.
    Fit f14;
    fill(f14);
    SparseOptions so14;
    so14.schur = SchurPolicy::Force;
    so14.ordering = SolveOrdering::Natural;
    so14.envelope = EnvelopeMode::Always;
    LmSession sessf(so14);
    LmResult rs5 = sessf.solve(f14, cfg).value();
    p("sessf_end", rs5.end_cost);
    pi("sessf_envelope", rs5.plan().value().envelope ? 1 : 0);

    // The iterative Schur route: CG solves the reduced system; the
    // plan carries its iteration total.
    Fit f15;
    fill(f15);
    SparseOptions so15;
    so15.schur = SchurPolicy::Force;
    so15.schur_solve = SchurMethod::Iterative;
    LmResult r15 = f15.solve_sparse(cfg, so15).value();
    p("cg_end", r15.end_cost);
    SchurPlan p15 = r15.plan().value();
    pi("cg_iters_has", p15.cg_iterations.has_value() ? 1 : 0);
    pi("cg_iters", p15.cg_iterations.has_value() ? long(p15.cg_iterations.value()) : -1);

    // Observer callback + timing + report + conditional covariance.
    Fit f7;
    pi("report_default_empty", std::strlen(LmResult().report()) == 0 ? 1 : 0);
    fill(f7);
    LmConfig cfg7 = cfg;
    cfg7.gather_timing = true;
    struct ObsState { uint32_t calls; uint32_t last_params_len; } obs{0, 0};
    cfg7.observer = [](void* user, const LmIter* it) -> bool {
        auto* s = static_cast<ObsState*>(user);
        s->calls++;
        s->last_params_len = it->params_len;
        return true;
    };
    cfg7.observer_user = &obs;
    LmResult r7 = f7.solve_dense(cfg7).value();
    pi("obs_calls_eq_iters", obs.calls == r7.iterations ? 1 : 0);
    pi("obs_params_len", obs.last_params_len);
    p("obs_end", r7.end_cost);
    pi("tm_has", r7.has_timing ? 1 : 0);
    pi("tm_total_pos", r7.timing.total > 0.0 ? 1 : 0);
    pi("tm_assembly_count", r7.timing.assembly_count);
    pi("tm_solve_count", r7.timing.linear_solve_count);
    pi("tm_cost_count", r7.timing.cost_eval_count);
    // Per-attempt timeline: exact solver figures, sane wall times.
    auto steps = r7.steps();
    pi("steps_len", (int)steps.size());
    if (!steps.empty()) {
        const auto& s0 = steps.front();
        const auto& sn = steps.back();
        pi("step0_iter", (int)s0.iter);
        pi("step0_inner", (int)s0.inner);
        pi("step0_accepted", s0.accepted ? 1 : 0);
        p("step0_lambda", s0.lambda);
        p("step0_cost", s0.cost);
        p("step0_new_cost", s0.new_cost);
        p("step0_step_norm", s0.step_norm);
        p("step0_grad_max", s0.grad_max);
        pi("stepN_iter", (int)sn.iter);
        pi("stepN_accepted", sn.accepted ? 1 : 0);
        p("stepN_cost", sn.cost);
        p("stepN_new_cost", sn.new_cost);
        int steps_ok = 1;
        for (const auto& s : steps) {
            const double ts[] = {s.time, s.assembly, s.analysis,
                                 s.linear_solve, s.cost_eval, s.advance};
            for (double tv : ts)
                if (!std::isfinite(tv) || tv < 0.0)
                    steps_ok = 0;
            if (s.factorization_failed)
                steps_ok = 0;
        }
        pi("steps_ok", steps_ok);
    }
    pi("report_nonempty", std::strlen(r7.report()) > 0 ? 1 : 0);
    pi("report_pretty_nonempty", std::strlen(r7.pretty_report()) > 0 ? 1 : 0);
    auto cov7 = f7.assemble_covariance(CovMode::AllMarginals).value();
    double cc[1];
    pi("cond_n", cov7.conditional(f7.items()[0], cc, 1));
    p("cond_item0", cc[0]);
    // The report lives on the result: another solve on the same model
    // must not disturb it.
    std::string rep7 = r7.report();
    f7.solve_dense(cfg).value();
    pi("report_survives_next_solve", rep7 == r7.report() ? 1 : 0);

    // Compound params: the universal euler-angle param, the quaternion
    // param, and a user component, pinned to rotation-row targets.
    Fit f10;
    fill(f10);
    vect3d ea_a{0.2, -0.3, 0.7};
    vect3d ea_b{-0.4, 0.1, -1.2};
    matrix3d rot_a = matrix3d::rotation_from_euler_angles(ea_a);
    matrix3d rot_b = matrix3d::rotation_from_euler_angles(ea_b);
    f10.rigs().reserve(2);
    auto rig0 = f10.rigs().push();
    rig0.set_target_u0(rot_a.row(0));
    rig0.set_target_u2(rot_a.row(2));
    rig0.set_target_q0(rot_b.row(0));
    rig0.set_target_q2(rot_b.row(2));
    rig0.set_target_g(1.75);
    rig0.set_ea_u({0.15, -0.25, 0.6});
    rig0.set_q(quaternd::from_euler_angles({-0.35, 0.05, -1.1}));
    rig0.gain().set_g(0.25);
    // Second rig with the euler param frozen: it must stay put.
    auto rig1 = f10.rigs().push();
    rig1.set_target_u0(rot_b.row(0));
    rig1.set_target_u2(rot_b.row(2));
    rig1.set_target_q0(rot_a.row(0));
    rig1.set_target_q2(rot_a.row(2));
    rig1.set_target_g(-0.5);
    rig1.set_ea_u(ea_a);
    rig1.set_ea_u_optimize(false);
    rig1.set_q(quaternd::from_euler_angles(ea_a));
    rig1.gain().set_g(-0.75);
    LmResult r10 = f10.solve_dense(cfg).value();
    pi("rig_status", long(r10.status));
    p("rig_end", r10.end_cost);
    vect3d r0e = rig0.ea_u();
    p("rig0_ea_x", r0e.x); p("rig0_ea_y", r0e.y); p("rig0_ea_z", r0e.z);
    quaternd r0q = rig0.q();
    p("rig0_q_t", r0q.t); p("rig0_q_x", r0q.v.x);
    p("rig0_q_y", r0q.v.y); p("rig0_q_z", r0q.v.z);
    p("rig0_g", rig0.gain().g());
    vect3d r1e = rig1.ea_u();
    p("rig1_ea_x", r1e.x); p("rig1_ea_y", r1e.y); p("rig1_ea_z", r1e.z);
    p("rig1_g", rig1.gain().g());

    // Observer termination: false stops the solve.
    Fit f8;
    fill(f8);
    LmConfig cfg8 = cfg;
    cfg8.observer = [](void*, const LmIter*) -> bool { return false; };
    LmResult r8 = f8.solve_dense(cfg8).value();
    pi("obs_stop_status", long(r8.status));
    pi("obs_stop_iters", r8.iterations);

    // Band solve: the fixture is not banded, so kd spans the whole
    // parameter vector -- a dense band, numerically the same solve.
    Fit fitb;
    fill(fitb);
    LmResult rb2 = fitb.solve_band(4, cfg).value();
    pi("band_status", long(rb2.status));
    p("band_end", rb2.end_cost);
    p("band_m", fitb.m());
    p("band_c", fitb.c());
    // std_dev at the band solution (sqrt of the marginal diagonal).
    auto covb = fitb.assemble_covariance(CovMode::AllMarginals);
    pi("band_cov_ok", covb.is_ok() ? 1 : 0);
    double sd1[1];
    pi("band_sd_n", covb->std_dev(fitb.items()[0], sd1, 1));
    p("band_sd_item0", sd1[0]);

    // Stage 3 surface: math types, deque pose chain with ties through
    // refs, arena with a removal, nested Info with an Option entity,
    // fixed euler param, param optimize flags.
    Fit f3;
    fill(f3);
    f3.set_cal({0.25, -0.5});

    vect3d targets[3] = {{0, 0, 0}, {1, 0.5, 0}, {2, 1, 0}};
    // p0/p1/p2 are held while further pushes happen, so the capacity has
    // to be there before the first one.
    f3.poses().reserve(3);
    f3.ties().reserve(2);
    auto p1 = f3.poses().push_back();
    auto p2 = f3.poses().push_back();
    auto p0 = f3.poses().push_front();
    Pose ps[3] = {p0, p1, p2};
    for (int i = 0; i < 3; i++) {
        ps[i].set_target(targets[i]);
        ps[i].set_pos({0.1 * i, -0.1 * i, 0.05});
        ps[i].set_ea({0.1, 0.2, 0.3 * i});
        ps[i].set_ea_optimize(false);
        double th = 0.2 + 0.3 * i;
        ps[i].set_target_dir({std::cos(th), std::sin(th)});
    }
    auto gps = ps[0].info().make_gps();
    gps.set_pos({7.0, 8.0, 9.0});
    gps.set_isigma(2.5f);

    auto t01 = f3.ties().push();
    t01.set_a(f3.poses().ref_at(0));
    t01.set_b(f3.poses().ref_at(1));
    t01.set_d({1.0, 0.4, 0.0});
    t01.set_w(3.0);
    auto t12 = f3.ties().push();
    t12.set_a(f3.poses().ref_at(1));
    t12.set_b(f3.poses().ref_at(2));
    t12.set_d({1.0, 0.6, 0.0});
    t12.set_w(3.0);

    auto m0 = f3.marks().push();
    auto m1 = f3.marks().push();
    auto m2 = f3.marks().push();
    f3.marks().get(m0).set_t(0.4);
    f3.marks().get(m0).set_w(1.0);
    f3.marks().get(m1).set_t(9.0);
    f3.marks().get(m1).set_w(1.0);
    f3.marks().get(m2).set_t(-0.6);
    f3.marks().get(m2).set_w(2.0);
    f3.marks().remove(m1);

    pi("s3_clean", std::strlen(f3.validate()) == 0 ? 1 : 0);
    // Saved before the solve, loaded into a fresh model after it: the
    // refs, the deque's front, the arena's removal, the Option entity and
    // the optimize flags come back, and the loaded model solves as this
    // one does.
    const char* json = std::getenv("ARAEL_PARITY_JSON");
    pi("s3_saved", json != nullptr && f3.save_json(json) ? 1 : 0);
    LmResult r3 = f3.solve_dense(cfg).value();
    pi("s3_status", long(r3.status));
    p("s3_end", r3.end_cost);
    p("s3_cal_x", f3.cal().x);
    p("s3_cal_y", f3.cal().y);
    for (int i = 0; i < 3; i++) {
        vect3d q = f3.poses()[i].pos();
        char name[24];
        std::snprintf(name, sizeof name, "s3_p%d", i);
        std::string base = name;
        p((base + "_x").c_str(), q.x);
        p((base + "_y").c_str(), q.y);
        p((base + "_z").c_str(), q.z);
        p((base + "_h").c_str(), f3.poses()[i].heading_angle());
    }
    vect3d ea0 = f3.poses()[0].ea();
    p("s3_ea0_z", ea0.z);
    pi("s3_has_gps0", ps[0].info().has_gps() ? 1 : 0);
    pi("s3_has_gps1", ps[1].info().has_gps() ? 1 : 0);
    p("s3_gps0_y", ps[0].info().gps()->pos().y);
    p("s3_gps0_isigma", double(ps[0].info().gps()->isigma()));
    {
        Fit f3l;
        pi("s3_loaded", json != nullptr && f3l.load_json(json) ? 1 : 0);
        LmResult r3l = f3l.solve_dense(cfg).value();
        p("s3_loaded_end", r3l.end_cost);
        p("s3_loaded_p2_x", f3l.poses()[2].pos().x);
        pi("load_missing", f3l.load_json("/nonexistent/fit.json") ? 1 : 0);
        pi("load_missing_says", std::strlen(f3l.last_error()) > 0 ? 1 : 0);
    }
    pi("s3_marks_len", f3.marks().size());
    // Range-for over every container kind: vec, deque, and the arena
    // cursor (which must skip the removed slot).
    double it_obs = 0;
    for (auto o : f3.obs()) it_obs += o.y();
    p("it_obs_sum", it_obs);
    double it_pose = 0;
    for (auto q : f3.poses()) it_pose += q.pos().x;
    p("it_pose_sum", it_pose);
    double it_marks = 0;
    uint32_t it_marks_n = 0;
    for (auto mk : f3.marks()) { it_marks += mk.t(); it_marks_n++; }
    p("it_marks_sum", it_marks);
    pi("it_marks_n", it_marks_n);
    // Manual iterators with operator->.
    double it_arrow = 0;
    for (auto it = f3.obs().begin(); it != f3.obs().end(); ++it)
        it_arrow += it->x();
    for (auto it = f3.marks().begin(); it != f3.marks().end(); ++it)
        it_arrow += it->w();
    p("it_arrow_sum", it_arrow);
    // Backward walks: position-weighted sums pin the ORDER, not just
    // the membership.
    double back_obs = 0;
    int k = 1;
    for (auto it = f3.obs().end(); it != f3.obs().begin();) {
        --it;
        back_obs += k * it->y();
        k++;
    }
    p("back_obs", back_obs);
    double back_marks = 0;
    k = 1;
    for (auto it = f3.marks().end(); it != f3.marks().begin();) {
        --it;
        back_marks += k * it->t();
        k++;
    }
    p("back_marks", back_marks);
    // rbegin/rend with the arrow proxy, over vec and the holed arena.
    double r_obs = 0;
    k = 1;
    for (auto rit = f3.obs().rbegin(); rit != f3.obs().rend(); ++rit) {
        r_obs += k * rit->y();
        k++;
    }
    p("r_obs", r_obs);
    double r_marks = 0;
    k = 1;
    for (auto rit = f3.marks().rbegin(); rit != f3.marks().rend(); ++rit) {
        r_marks += k * rit->t();
        k++;
    }
    p("r_marks", r_marks);
    p("s3_mark0_v", f3.marks().get(m0).v());
    p("s3_mark2_v", f3.marks().get(m2).v());

    // Container removal ops on a scratch model: vec pop/truncate/clear,
    // deque pops from both ends, arena clear.
    Fit f4;
    fill(f4);
    f4.obs().pop();
    pi("ops_obs_after_pop", f4.obs().size());
    f4.obs().truncate(2);
    pi("ops_obs_after_trunc", f4.obs().size());
    f4.obs().clear();
    pi("ops_obs_after_clear", f4.obs().size());
    f4.poses().push_back();
    f4.poses().push_back();
    f4.poses().push_front();
    f4.poses().pop_front();
    f4.poses().pop_back();
    pi("ops_poses_left", f4.poses().size());
    pi("ops_pop_empty", f4.obs().pop() ? 1 : 0);
    f4.marks().push();
    f4.marks().push();
    f4.marks().clear();
    pi("ops_marks_after_clear", f4.marks().size());

    // reserve/empty/contains/try_get/front/back on a scratch model.
    Fit f5;
    f5.obs().reserve(64);
    f5.items().reserve(64);
    f5.poses().reserve(64);
    f5.marks().reserve(64);
    pi("cap_obs_empty", f5.obs().empty() ? 1 : 0);
    auto i5 = f5.items().push();
    i5.set_t(0.25);
    auto d5 = f5.poses().push_back();
    d5.set_pos(vect3d{1.5, 0, 0});
    f5.poses().push_back().set_pos(vect3d{2.5, 0, 0});
    auto a5 = f5.marks().push();
    f5.marks().get(a5).set_t(0.75);
    auto a5b = f5.marks().push();
    pi("cap_obs_still_empty", f5.obs().empty() ? 1 : 0);
    pi("cap_items_nonempty", f5.items().empty() ? 1 : 0);
    NRef i5r = f5.items().ref_at(0);
    pi("cap_items_contains", f5.items().contains(i5r) ? 1 : 0);
    pi("cap_items_contains_default", f5.items().contains(NRef{}) ? 1 : 0);
    p("cap_items_try_get", f5.items().try_get(i5r).value().t());
    pi("cap_poses_contains", f5.poses().contains(f5.poses().ref_at(1)) ? 1 : 0);
    p("cap_poses_front_x", f5.poses().front().pos().x);
    p("cap_poses_back_x", f5.poses().back().pos().x);
    pi("cap_marks_contains", f5.marks().contains(a5) ? 1 : 0);
    p("cap_marks_try_get", f5.marks().try_get(a5).value().t());
    f5.marks().remove(a5b);
    pi("cap_marks_stale_contains", f5.marks().contains(a5b) ? 1 : 0);
    pi("cap_marks_stale_try_get", f5.marks().try_get(a5b).has_value() ? 1 : 0);
    // End refs and the null sentinel on empty containers.
    pi("cap_items_first_valid", f5.items().first_ref().valid() ? 1 : 0);
    p("cap_items_last_get", f5.items().get(f5.items().last_ref()).t());
    p("cap_poses_front_ref_x", f5.poses().get(f5.poses().front_ref()).pos().x);
    p("cap_poses_back_ref_x", f5.poses().get(f5.poses().back_ref()).pos().x);
    Fit f6;
    pi("cap_empty_first_valid", f6.items().first_ref().valid() ? 1 : 0);
    pi("cap_empty_front_valid", f6.poses().front_ref().valid() ? 1 : 0);

    // Degenerate model: the root's m/c stay unconstrained (no obs)
    // while one item gives a nonzero cost, so assembly reaches the
    // zero diagonal. The failure comes back as a status code plus
    // text, not a crash.
    Fit bad;
    auto n = bad.items().push();
    n.set_t(1.0);
    n.set_w(1.0);
    SolveResult rb = bad.solve_dense(cfg);
    pi("bad_status", long(rb.is_err() ? rb.error().status : rb.value().status));
    pi("bad_has_error", rb.is_err() && std::strlen(rb.error().message) > 0 ? 1 : 0);
    pi("bad_partial_has",
       rb.is_err() && rb.error().partial.has_value() ? 1 : 0);
    // The structured failure: kind, fault, and the parameter index.
    pi("bad_kind", rb.is_err() ? long(rb.error().failure.kind) : -99);
    pi("bad_fault", rb.is_err() ? long(rb.error().failure.fault) : -99);
    pi("bad_param", rb.is_err() ? long(rb.error().failure.param) : -99);
    // The two CostJump costs, NaN for any other kind: the fields after
    // `reduced` line up with the shim's.
    pi("bad_costs_nan", rb.is_err() && std::isnan(rb.error().failure.lowest)
                            && std::isnan(rb.error().failure.cost) ? 1 : 0);

    LmConfig invalid_damping;
    invalid_damping.lambda_floor = NAN;
    SolveResult bad_lambda = bad.solve_dense(invalid_damping);
    pi("bad_lambda", bad_lambda.is_err() &&
                         bad_lambda.error().failure.kind == SolveFailureKind::NonFiniteLambda &&
                         !bad_lambda.error().partial.has_value() &&
                         std::strstr(bad_lambda.error().message, "lambda_floor") != nullptr);

    // The transform views on a pose field and the value types behind
    // them, against Rust's transform3 / scaled_transform3.
    Fit ft;
    ft.frames().reserve(2);
    quaternd qa = quaternd::from_euler_angles({0.1, 0.2, 0.3});
    quaternd qb = quaternd::from_euler_angles({0.4, -0.1, 0.2});
    quaternd qc = quaternd::from_euler_angles({0.0, 0.3, 0.1});
    auto fa = ft.frames().push();
    fa.pose().set_translation({0.3, -0.2, 0.5});
    fa.pose().set_rotation(qa);
    fa.st().set_translation({1.0, 2.0, 3.0});
    fa.st().set_rotation(qa);
    fa.st().set_scale(1.3);
    auto fb = ft.frames().push();
    fb.pose().set_translation({1.1, 0.4, 0.2});
    fb.pose().set_rotation(qb);
    fb.st().set_translation({0.5, 0.5, 0.5});
    fb.st().set_rotation(qc);
    fb.st().set_scale(0.8);
    vect3d tx{1.0, 0.4, -0.3};
    vect3d v = fa.pose() * tx;
    p("tf_px", v.x); p("tf_py", v.y); p("tf_pz", v.z);
    v = fa.pose().inv() * tx;
    p("tf_ix", v.x); p("tf_iy", v.y); p("tf_iz", v.z);
    v = (fa.pose().inv() * fb.pose()).translation;
    p("tf_relx", v.x); p("tf_rely", v.y); p("tf_relz", v.z);
    v = fa.st() * tx;
    p("tf_sx", v.x); p("tf_sy", v.y); p("tf_sz", v.z);
    v = fa.st().inv() * tx;
    p("tf_six", v.x); p("tf_siy", v.y); p("tf_siz", v.z);
    p("tf_srel_s", (fa.st().inv() * fb.st()).scale);
    v = (fa.pose() * fb.st()) * tx;
    p("tf_mixx", v.x); p("tf_mixy", v.y); p("tf_mixz", v.z);
    v = fa.pose().rotate(tx);
    p("tf_rx", v.x); p("tf_ry", v.y); p("tf_rz", v.z);
    // writes through the view land on the flat accessor, and the reverse
    fa.pose().set_translation({9.0, 8.0, 7.0});
    fa.st().set_scale(2.0);
    fa.pose().set_optimize_rotation(false);
    pi("tf_write", (fa.pose_translation().x == 9.0 && fa.st_scale() == 2.0
                    && !fa.pose_optimize_rotation()) ? 1 : 0);
    fa.set_pose_translation({0.3, -0.2, 0.5});
    p("tf_read_back", fa.pose().translation().y);
    fa.set_dir_optimize(false);
    pi("tf_dir_frozen", (!fa.dir_optimize() && fb.dir_optimize()) ? 1 : 0);

    // The log sink: a verbose solve's trace reaches it, at Info; nothing
    // does at Off; a second sink takes the first one's place; an empty
    // one puts stderr back.
    {
        LmConfig cfgl;
        cfgl.max_iters = 50;
        cfgl.verbose = true;
        const auto solve = [&] {
            Fit f;
            fill(f);
            f.solve_dense(cfgl).value();
        };
        std::atomic<long> first{0}, second{0}, bad{0};
        set_log_sink([&](LogLevel level, const char* message) {
            first++;
            if (level != LogLevel::Info || message == nullptr || message[0] == 0) {
                bad++;
            }
        });
        set_log_level(LogLevel::Info);
        solve();
        const long seen = first;
        pi("log_sink_called", seen > 0 ? 1 : 0);
        pi("log_sink_messages_ok", bad == 0 ? 1 : 0);
        set_log_level(LogLevel::Off);
        solve();
        pi("log_sink_at_off", first - seen);
        set_log_level(LogLevel::Info);
        set_log_sink([&](LogLevel, const char*) { second++; });
        solve();
        pi("log_sink_replaced", (first == seen && second == seen) ? 1 : 0);
        set_log_level(LogLevel::Warn);
        set_log_sink(nullptr);
        solve();
        pi("log_sink_reset", second == seen ? 1 : 0);
    }

    return 0;
}
