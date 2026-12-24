# Both roots of the multi-root fixture from ONE interpreter: separate
# modules share the package and the cdylib ($ARAEL_CAPI). Prints the
# same "name value" lines as multiroot_main.cpp.
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "mr", "python"))

from cxx_mr import decay, line  # noqa: E402
from cxx_mr.arael.math import quaternd, quaternf, vect2f, vect3d, vect3f  # noqa: E402


def p(n, v):
    print("%s %.17e" % (n, v))


ln = line.Line()
for i in range(1, 5):
    ob = ln.obs.push()
    ob.x = float(i)
    ob.y = 3.0 * i + (0.25 if i % 2 == 0 else -0.25)
lc = line.LmConfig()
lc.max_iters = 30
lr = ln.solve_dense(lc)
p("line_status", float(int(lr.status)))
p("line_end", lr.end_cost)
p("line_k", ln.k)

dc_model = decay.Decay()
for i, t in enumerate([0.5, -1.5, 2.0]):
    c = dc_model.cells.push()
    c.t = t
    c.w = 1.0 + i
# A tie is not generic and names the generic Cell: its refs are CellRef
# handles, its math value a vect2f.
tie = dc_model.ties.push()
tie.a = dc_model.cells.ref_at(0)
tie.b = dc_model.cells.ref_at(2)
tie.d = 0.75
tie.at = vect2f(1.5, -2.5)
p("tie_a_is_cell0", 1.0 if tie.a == dc_model.cells.ref_at(0) else 0.0)
p("tie_b_is_cell2", 1.0 if tie.b == dc_model.cells.ref_at(2) else 0.0)
p("tie_at_x", tie.at.x)
p("tie_at_y", tie.at.y)
# The built-in components at the root's f32, and `fine` at its own f64: set
# by keyword, by property, by view and by column.
q = quaternf(0.6, vect3f(0.0, 0.8, 0.0))
for i in range(2):
    part = dc_model.parts.push(
        arm=(0.5, -0.25, 1.0), axis=(0.6, 0.8, 0.0), gain=1.7 + i,
        turn=0.3 + i, pose_rotation=q, pose_optimize_rotation=False,
        dir_unit=(1.0, 0.0, 0.0), fine_optimize_translation=False,
        fine_optimize_rotation=False)
    part.at = vect3f(1.1 + i, 2.2, 3.3)
    part.scaled.rotation = q
    part.scaled.optimize_rotation = False
    part.mount.at_rotation = q
    part.mount.at_optimize_rotation = False
parts = dc_model.parts
parts.set_pose_translation([(0.1, 0.2, 0.3), (0.4, 0.5, 0.6)])
parts.set_fine_translation([(1.0 / 3.0, 0.1, 1e-12), (2.0 / 3.0, 0.2, 2e-12)])
parts.set_scaled_scale([1.25, 1.5])
p("part_columns_set", 1.0)
p("part_from", parts[1].pose_translation.y)
# f64 parameters and data in the f32 root, 4500 km from the origin.
far = dc_model.fars.push(
    pos=(4500000.25, -2200000.5, 1.0), goal=(4500000.1, -2200000.7, 1.3),
    seen=(0.5, -0.25, 1.0), frame_translation=(4500001.0, -2200001.0, 0.0),
    frame_optimize_rotation=False)
far.frame_rotation = quaternd(0.6, vect3d(0.0, 0.8, 0.0))

dc = decay.LmConfig()
dc.max_iters = 30
dr = dc_model.solve_dense(dc)
p("decay_status", float(int(dr.status)))
p("decay_end", dr.end_cost)
for i in range(3):
    p("cell%d" % i, dc_model.cells[i].v)


def column(v):
    """A column as one flat sequence, with and without numpy."""
    return v.ravel() if hasattr(v, "ravel") else v


poses = column(parts.get_pose_translation())
fines = column(parts.get_fine_translation())
for i in range(2):
    part = parts[i]
    for name, value in [
            ("pose_x", poses[3 * i]),
            ("pose_z", part.pose.translation.z),
            ("pose_qy", part.pose_rotation.v.y),
            ("scaled_y", part.scaled_translation.y),
            ("scale", part.scaled_scale),
            ("dir_y", part.dir_unit.y),
            ("heading", part.heading_angle),
            ("mount_x", part.mount.at_translation.x),
            ("mount_gain", part.mount.gain),
            ("fine_x", part.fine_translation.x),
            ("fine_z", fines[3 * i + 2])]:
        p("part%d_%s" % (i, name), value)
p("far_pos_x", far.pos.x)
p("far_pos_y", far.pos.y)
p("far_pos_z", far.pos.z)
p("far_frame_x", far.frame_translation.x)
p("far_frame_y", far.frame.translation.y)
p("far_frame_z", far.frame_translation.z)
