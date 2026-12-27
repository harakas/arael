// The fixture problem through the generated JavaScript interface under
// node: composed as parity_verify::fill composes it in Rust, solved
// dense, the result printed as `name value` lines for wasm.rs to
// compare against the Rust solve exactly.
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const pkg = process.argv[2];
const w = require(pkg + "/cxx_fit_wasm.js");

// The module logs to the console: Warn keeps the backends' Info lines
// out of the output this script prints.
w.setLogLevel(w.LogLevel.Warn);

const fit = new w.Fit();
const obs = fit.obs();
for (let i = 0; i < 6; i++) {
  const o = obs.push();
  o.x = i;
  o.y = 2.0 * i + 1.0 + (i % 2 === 0 ? 0.05 : -0.05);
}
const t = [1.5, -0.3, 0.7];
const wt = [1.0, 2.0, 0.5];
const items = fit.items();
for (let i = 0; i < 3; i++) {
  const n = items.push();
  n.t = t[i];
  n.w = wt[i];
}
const vn = fit.vns().push();
vn.v = [0.4, -0.1, 0.9, 0.0];
vn.t = [0.1, 0.2, 0.5, -0.3];
vn.h = [[1.0, 0.5, 0.0, -0.2], [0.0, 1.0, 0.3, 0.4]];
vn.wp = 0.7;
vn.w = 1.3;

const p = (name, v) => console.log(`${name} ${v}`);
const ver = w.araelVersion();
p("arael_version_major", ver.major);
p("arael_version_minor", ver.minor);
p("arael_version_patch", ver.patch);
p("arael_version_pre_len", ver.pre.length);
p("clean", fit.validate() === "" ? 1 : 0);
p("n_obs", obs.length);
p("n_items", items.length);
p("obs3_y", obs.at(3).y);
p("vn_h11", vn.h[1][1]);
p("vn_v2", vn.v[2]);
p("initial_cost", fit.cost());

const cfg = new w.LmConfig();
cfg.maxIters = 50;
const r = fit.solveDense(cfg);
p("status", r.status);
p("status_named", r.status === w.LmStatus.Converged ? 1 : 0);
p("status_text_len", r.statusText.length);
const th = r.threads();
p("th_sweeps_asked", th.sweepsAsked);
p("th_linear", th.linear);
p("th_fell_back", th.fellBack ? 1 : 0);
p("th_has_sweeps", th.sweeps === undefined ? 0 : 1);
p("enum_schur_force", w.SchurPolicy.Force);
const sparse = new w.SparseOptions();
p("schur_grouping_default", sparse.schurGrouping);
p("schur_grouping_width", sparse.schurGroupingMaxWidth);
p("schur_grouping_l2", sparse.schurGroupingL2Factor);
p("schur_short_sums", sparse.schurShortSums ? 1 : 0);
p("grouping_status_order", w.SchurGroupingStatus.ExplicitOrdering);
p("grouping_status_other", w.SchurGroupingStatus.Other);
sparse.schurGrouping = w.SchurGrouping.Auto;
p("schur_grouping_auto", sparse.schurGrouping);
sparse.free();
p("iterations", r.iterations);
p("start_cost", r.startCost);
p("end_cost", r.endCost);
p("m", fit.m);
p("c", fit.c);
for (let i = 0; i < 3; i++) p(`item${i}_v`, items.at(i).v);
const v = fit.vns().at(0).v;
for (let i = 0; i < 4; i++) p(`vn_v${i}_after`, v[i]);

// A session solve from the solution, then the covariance over the
// session's context.
const s = new w.LmSession();
const rs = s.solve(fit, cfg);
p("sess_end", rs.endCost);
const cs = s.assembleCovariance(fit);
p("sess_cov_item0", cs.marginalN(items.at(0))[0]);

// The covariance asked for in the config, carried by the result.
const cfgc = new w.LmConfig();
cfgc.maxIters = 50;
cfgc.covariance = w.CovMode.AllMarginals;
const rc = fit.solveDense(cfgc);
p("cfg_cov_item0", rc.covariance().marginalN(items.at(0))[0]);
let absent = 0;
try { r.covariance(); } catch (e) { absent = 1; }
p("cfg_cov_absent", absent);

// The log sink: a verbose solve's trace reaches it, at Info; nothing
// does at Off; a second sink takes the first one's place; null puts the
// console back, which gets the lines as arael prints them.
const cfgl = new w.LmConfig();
cfgl.maxIters = 50;
cfgl.verbose = true;
const log = { first: 0, second: 0, bad: 0 };
w.setLogSink((level, message) => {
  log.first += 1;
  if (level !== w.LogLevel.Info || typeof message !== "string" || message.length === 0) {
    log.bad += 1;
  }
});
w.setLogLevel(w.LogLevel.Info);
fit.solveDense(cfgl);
const seen = log.first;
p("log_sink_called", seen > 0 ? 1 : 0);
p("log_sink_messages_ok", log.bad === 0 ? 1 : 0);
w.setLogLevel(w.LogLevel.Off);
fit.solveDense(cfgl);
p("log_sink_at_off", log.first - seen);
w.setLogLevel(w.LogLevel.Info);
w.setLogSink(() => { log.second += 1; });
fit.solveDense(cfgl);
const replaced = log.second;
p("log_sink_replaced", log.first === seen && replaced > 0 ? 1 : 0);
const lines = [];
const consoleLog = console.log;
console.log = (line) => { lines.push(line); };
w.setLogSink(null);
fit.solveDense(cfgl);
console.log = consoleLog;
w.setLogLevel(w.LogLevel.Warn);
p("log_sink_reset", log.second === replaced ? 1 : 0);
p("log_console", lines.length > 0
  && lines.every((s) => typeof s === "string" && s.startsWith("[arael INFO] ")) ? 1 : 0);

// The plan names why grouping was skipped.
const grouped = new w.SparseOptions();
grouped.schur = w.SchurPolicy.Force;
grouped.ordering = w.SolveOrdering.Natural;
grouped.schurGrouping = w.SchurGrouping.Auto;
p("plan_grouping_status", fit.solveSparse(cfg, grouped).plan().groupingStatus);
