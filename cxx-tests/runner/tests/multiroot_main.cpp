// One translation unit using BOTH roots of the multi-root fixture:
// nested namespaces keep the two solver surfaces apart (the roots
// solve at different precisions), and the single capi staticlib
// carries both symbol sets. Prints "name value" lines for the Rust
// side to compare.
#include <line.hpp>
#include <decay.hpp>
#include <cstdio>

static void p(const char* n, double v) { std::printf("%s %.17e\n", n, v); }

int main() {
    cxx_mr::line::Line line;
    for (int i = 1; i <= 4; i++) {
        auto ob = line.obs().push();
        ob.set_x(double(i));
        ob.set_y(3.0 * i + (i % 2 == 0 ? 0.25 : -0.25));
    }
    cxx_mr::line::LmConfig lc;
    lc.max_iters = 30;
    auto lr = line.solve_dense(lc).value();
    p("line_status", double(lr.status));
    p("line_end", double(lr.end_cost));
    p("line_k", line.k());

    cxx_mr::decay::Decay decay;
    const float t[3] = {0.5f, -1.5f, 2.0f};
    for (int i = 0; i < 3; i++) {
        auto c = decay.cells().push();
        c.set_t(t[i]);
        c.set_w(1.0f + float(i));
    }
    // A tie is not generic and names the generic Cell: its refs are
    // CellRef handles, its math value a vect2f.
    auto tie = decay.ties().push();
    tie.set_a(decay.cells().ref_at(0));
    tie.set_b(decay.cells().ref_at(2));
    tie.set_d(0.75f);
    tie.set_at(cxx_mr::decay::vect2f{1.5f, -2.5f});
    cxx_mr::decay::CellRef tb = tie.b();
    p("tie_a_is_cell0", tie.a().raw == decay.cells().ref_at(0).raw ? 1.0 : 0.0);
    p("tie_b_is_cell2", tb.raw == decay.cells().ref_at(2).raw ? 1.0 : 0.0);
    p("tie_at_x", double(tie.at().x));
    p("tie_at_y", double(tie.at().y));
    // The built-in components at the root's f32, and `fine` at its own f64:
    // set by element, by view and by column.
    using namespace arael;
    const quaternf q{0.6f, {0.0f, 0.8f, 0.0f}};
    for (int i = 0; i < 2; i++) {
        auto part = decay.parts().push();
        part.set_arm({0.5f, -0.25f, 1.0f});
        part.set_at({1.1f + float(i), 2.2f, 3.3f});
        part.set_axis({0.6f, 0.8f, 0.0f});
        part.set_gain(1.7f + float(i));
        part.set_turn(0.3f + float(i));
        part.set_pose_rotation(q);
        part.set_pose_optimize_rotation(false);
        part.scaled().set_rotation(q);
        part.scaled().set_optimize_rotation(false);
        part.set_dir_unit({1.0f, 0.0f, 0.0f});
        part.mount().set_at_rotation(q);
        part.mount().set_at_optimize_rotation(false);
        part.fine().set_optimize_translation(false);
        part.fine().set_optimize_rotation(false);
    }
    const vect3f from[2] = {{0.1f, 0.2f, 0.3f}, {0.4f, 0.5f, 0.6f}};
    const vect3d fine[2] = {{1.0 / 3.0, 0.1, 1e-12}, {2.0 / 3.0, 0.2, 2e-12}};
    const float scale[2] = {1.25f, 1.5f};
    p("part_columns_set", decay.parts().set_pose_translation(0, from, 2)
        && decay.parts().set_fine_translation(0, fine, 2)
        && decay.parts().set_scaled_scale(0, scale, 2) ? 1.0 : 0.0);
    p("part_from", double(decay.parts()[1].pose_translation().y));
    // f64 parameters and data in the f32 root, 4500 km from the origin.
    auto far = decay.fars().push();
    far.set_pos({4500000.25, -2200000.5, 1.0});
    far.set_goal({4500000.1, -2200000.7, 1.3});
    far.set_seen({0.5f, -0.25f, 1.0f});
    far.set_frame_translation({4500001.0, -2200001.0, 0.0});
    far.set_frame_rotation(quaternd{0.6, {0.0, 0.8, 0.0}});
    far.set_frame_optimize_rotation(false);

    cxx_mr::decay::LmConfig dc;
    dc.max_iters = 30;
    auto dr = decay.solve_dense(dc).value();
    p("decay_status", double(dr.status));
    p("decay_end", double(dr.end_cost));
    for (int i = 0; i < 3; i++) {
        char name[16];
        std::snprintf(name, sizeof name, "cell%d", i);
        p(name, double(decay.cells()[uint32_t(i)].v()));
    }
    vect3f poses[2];
    vect3d fines[2];
    decay.parts().get_pose_translation(0, poses, 2);
    decay.parts().get_fine_translation(0, fines, 2);
    for (int i = 0; i < 2; i++) {
        auto part = decay.parts()[uint32_t(i)];
        auto pv = [i](const char* n, double v) {
            char name[32];
            std::snprintf(name, sizeof name, "part%d_%s", i, n);
            p(name, v);
        };
        pv("pose_x", double(poses[i].x));
        pv("pose_z", double(part.pose().translation().z));
        pv("pose_qy", double(part.pose_rotation().v.y));
        pv("scaled_y", double(part.scaled_translation().y));
        pv("scale", double(part.scaled_scale()));
        pv("dir_y", double(part.dir_unit().y));
        pv("heading", double(part.heading_angle()));
        pv("mount_x", double(part.mount().at_translation().x));
        pv("mount_gain", double(part.mount().gain()));
        pv("fine_x", part.fine_translation().x);
        pv("fine_z", fines[i].z);
    }
    p("far_pos_x", far.pos().x);
    p("far_pos_y", far.pos().y);
    p("far_pos_z", far.pos().z);
    p("far_frame_x", far.frame_translation().x);
    p("far_frame_y", far.frame().translation().y);
    p("far_frame_z", far.frame_translation().z);
    return 0;
}
