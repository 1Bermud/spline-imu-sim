"""Синтетическая запись для модели В, РК4, шаг 5 мс, сдвинутая сетка."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from spline_imu import (ModelV, demo_keyframes, demo_rig, imu_velocity,
                        integrate_rk4, Log)

OUT = Path(__file__).resolve().parents[1] / "out"
CSV = OUT / "imu.csv"
HEADER = "t_s,wx,wy,wz,fx,fy,fz,px,py,pz,qw,qx,qy,qz"
H = 1 / 200
START = 0.37 * H


def generate(model, rig):
    steps = int((model.kf.tK - 1e-9 - START) / H)
    t = START + H / 2 * np.arange(2 * steps + 1)
    R, p, _, _ = rig.imu_state(model, t)
    w, f = rig.ideal_imu(model, t)
    q = np.roll(Rotation.from_matrix(R).as_quat(), 1, axis=1)  # w, x, y, z
    return np.column_stack((t, w, f, p, q))


def check(model, rig, expected):
    with CSV.open() as stream:
        if stream.readline().strip() != HEADER:
            raise ValueError("Заголовок CSV не совпадает с описанием")
        data = np.loadtxt(stream, delimiter=",")
    if not np.isfinite(data).all() or data.shape != (3999, 14):
        raise ValueError("Некорректные значения или размер CSV")
    np.testing.assert_allclose(data[:, :10], expected[:, :10], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(data[:, 10:], axis=1), 1, atol=1e-13, rtol=0)
    rot = Rotation.from_quat(data[:, [11, 12, 13, 10]]).as_matrix()
    np.testing.assert_allclose(rot, Rotation.from_quat(expected[:, [11, 12, 13, 10]]).as_matrix(), atol=1e-11)
    ref = data[::2, 7:10]
    v0 = imu_velocity(rig, model, START)
    R, p = integrate_rk4(rot[0], v0, ref[0], data[:, 1:4], data[:, 4:7], H)
    dr = Log(R.transpose(0, 2, 1) @ rot[::2])
    errors = [np.sqrt(np.mean(np.sum(x*x, axis=1))) for x in (p-ref, dr)]
    rows = json.loads((OUT / "convergence_refined.json").read_text())
    row = next(r for r in rows if (r["model"], r["grid"], r["scheme"], r["f"])
               == ("V", "shifted", "rk4", 200))
    np.testing.assert_allclose(errors, [row["ep"], row["eR"]], rtol=0.002, atol=2e-14)
    print("rows:", len(data), "v0:", v0.tolist(), "RMS (m, rad):", *errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Проверить готовый CSV без записи")
    args = parser.parse_args()
    model = ModelV(demo_keyframes(), refine=True)
    rig = demo_rig()
    values = generate(model, rig)
    if not args.check:
        np.savetxt(CSV, values, delimiter=",", header=HEADER, comments="",
                   fmt=["%.5f"] + ["%.16g"] * 13)
    check(model, rig, values)
