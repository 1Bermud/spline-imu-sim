"""Проверки геометрии, граничных условий и скачков в узлах статьи."""
import numpy as np
from spline_imu import ModelA, ModelB, ModelV, demo_keyframes, demo_rig, vee


def max_norm(v):
    return np.linalg.norm(v, axis=-1).max()


kf = demo_keyframes()
A, B, V = ModelA(kf), ModelB(kf), ModelV(kf, refine=True)
tk = kf.t0 + kf.dt * np.arange(kf.K + 1)
ends = tk[[0, -1]]
target = np.stack([kf.v0, kf.vK])
# Производная равномерного кубического B-сплайна в крайних узлах.
vel_v = (V.c[[2, -1]] - V.c[[0, -3]]) / (2 * kf.dt)
for model, vel in [(B, B.cs(ends, 1)), (V, vel_v)]:
    print(model.name, "boundary velocity residuals (m/s):", vel - target)
    np.testing.assert_allclose(vel, target, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.eval(tk)[1], kf.p, rtol=0, atol=1e-12)

rot_err, w0, wK = V.key_residuals()
print("V: max rotation residual (rad):", max_norm(rot_err))
np.testing.assert_allclose(rot_err, 0, atol=1e-12)
np.testing.assert_allclose([w0, wK], [kf.w0, kf.wK], atol=1e-12, rtol=0)

t = np.linspace(0.13, 9.7, 37)
e = 1e-5
R, p, a, om, al = V.eval(t)
Rp, pp, _, omp, _ = V.eval(t + e)
Rm, pm, _, omm, _ = V.eval(t - e)
np.testing.assert_allclose(a, (pp - 2*p + pm)/e**2, atol=3e-5, rtol=0)
np.testing.assert_allclose(om, vee(R.transpose(0, 2, 1) @ ((Rp-Rm)/(2*e))), atol=1e-8)
np.testing.assert_allclose(al, (omp-omm)/(2*e), atol=1e-8)
np.testing.assert_allclose(B.eval(t)[1], p, rtol=0, atol=1e-12)

rig = demo_rig()
knots = tk[1:-1]
# Аргумент ref выбирает участок, но время вычисления с обеих сторон одинаково.
left, right = knots - kf.dt/2, knots + kf.dt/2
for model in (A, B, V):
    oL, fL = rig.ideal_imu(model, knots, ref=left)
    oR, fR = rig.ideal_imu(model, knots, ref=right)
    gyro, accel = max_norm(oL-oR), max_norm(fL-fR)
    print(model.name, "max jump (rad/s, m/s²):", gyro, accel)
    if model is B:
        np.testing.assert_allclose(accel, 0.006453, atol=2e-6)
    if model is V:
        np.testing.assert_allclose([gyro, accel], 0, atol=1e-11)
        np.testing.assert_allclose(V.eval(knots, left)[4], V.eval(knots, right)[4],
                                   rtol=0, atol=1e-11)
