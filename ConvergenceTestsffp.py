"""
convergence_tests.py -- physical + numerical convergence checks 

Imports your simulation script (set SCRIPT_MODULE below). All stages are cached on disk, so
a long job can be split up or resumed.  Everything uses the same seed-42 initial particles.

  python convergence_tests.py --stage fid    --n 100000   # fiducial run: physical convergence,
                                                          #   dispersion by starting radius, dr decomposition
  python convergence_tests.py --stage h0.005 --n 100000   # finite-difference step 0.005 kpc
  python convergence_tests.py --stage h0.02  --n 100000
  python convergence_tests.py --stage h0.04  --n 100000
  python convergence_tests.py --stage dt     --n 100000   # halved timestep (5e4 yr)
  python convergence_tests.py --stage report --n 100000   # comparison table + energy errors
  python convergence_tests.py --stage all    --n 100000   # all of the above in one go

  python convergence_tests.py --stage detect --n 1000000  # no-kick controls: who ends with E > 0?
  python convergence_tests.py --stage rerun               # re-integrate those with smaller timesteps

--n is the number of kicked particles (an equal number of controls is evolved with them).
Cost is roughly 2*n/1e6 * 0.25 s per step per run on a laptop-class CPU.
"""
import importlib
import json
import os
import sys
import time

import numpy as np

SCRIPT_MODULE = "FINALFFPCODE"          # <-- CHANGE to your script's filename (no .py)
sim = importlib.import_module(SCRIPT_MODULE)

SEED, T_YR, DT_FID, H_FID = 42, 1e9, 1e5, 1e-2
TF = T_YR / 1e6                    # final time in Myr
REC = [1, 3, 10, 30, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]


def arg(name, default, cast=float):
    return cast(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def phi(pos):
    return sim.total_potential_v(pos[:, 0], pos[:, 1], pos[:, 2])


def energy(pos, vel):
    return 0.5 * np.sum(vel ** 2, axis=1) + phi(pos)


def evolve(pos, vel, h, dt_yr, t_yr, rec_myr=()):
    """Leapfrog with force step h. Returns {t_myr: (pos, vel)} at rec_myr and at the end."""
    sim.GRAD_H = h                          # compute_accelerations reads this module-level global
    n_steps = int(round(t_yr / dt_yr))
    rec = {int(round(t * 1e6 / dt_yr)): t for t in rec_myr}
    acc = sim.compute_accelerations(pos)
    snaps = {}
    for s in range(1, n_steps + 1):
        pos, vel, acc = sim.leapfrog_step(pos, vel, dt_yr, acc)
        if s in rec:
            snaps[float(rec[s])] = (pos.copy(), vel.copy())
    snaps[t_yr / 1e6] = (pos.copy(), vel.copy())
    return snaps


def mad_sigma(a):
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def state_summary(pk, vk, pc, vc):
    out = {}
    for tag, (p, v) in (("kick", (pk, vk)), ("ctrl", (pc, vc))):
        _, z, vR, _, vz = sim.to_cylindrical(p, v)
        out["sR_" + tag], out["sz_" + tag] = np.std(vR), np.std(vz)
        out["sRmad_" + tag], out["szmad_" + tag] = mad_sigma(vR), mad_sigma(vz)
        out["zd_" + tag] = np.mean(np.abs(z))
        out["fdep_" + tag] = np.mean(np.abs(z) > 2.0)
    return out


def decompose(pk, pc):
    """Split the kicked-minus-control separation in the control's local (R, tangential, z) basis."""
    d = pk - pc
    Rc = np.maximum(np.hypot(pc[:, 0], pc[:, 1]), 1e-3)
    Rh = pc[:, :2] / Rc[:, None]
    Th = np.column_stack([-Rh[:, 1], Rh[:, 0]])
    dR, dT, dz = np.sum(d[:, :2] * Rh, 1), np.sum(d[:, :2] * Th, 1), d[:, 2]
    dr = np.linalg.norm(d, axis=1)
    tot = np.mean(dr ** 2)
    return dict(dr50=np.median(dr), dR50=np.median(np.abs(dR)), dT50=np.median(np.abs(dT)),
                dz50=np.median(np.abs(dz)), shR=np.mean(dR ** 2) / tot,
                shT=np.mean(dT ** 2) / tot, shz=np.mean(dz ** 2) / tot)


def setup(n):
    rng = np.random.default_rng(SEED)
    sim.MASS_COUPLED = True
    pos, vel, _, _, _ = sim.initialize_ffps(n, f_cb=sim.F_CB, rng=rng)
    pc, vc = sim.initialize_control_population(pos)
    P0, V0 = np.vstack([pos, pc]), np.vstack([vel, vc])
    return P0, V0, energy(P0, V0)


def final_summary(p, v, n, E0):
    s = state_summary(p[:n], v[:n], p[n:], v[n:])
    s["dr50"] = decompose(p[:n], p[n:])["dr50"]
    Ef = energy(p[n:], v[n:])
    eps = np.abs(Ef - E0[n:]) / np.abs(E0[n:])
    s.update(eps_med=np.median(eps), eps_p99=np.percentile(eps, 99), eps_max=np.max(eps),
             fE_ctrl=np.mean(Ef > 0), fE_kick=np.mean(energy(p[:n], v[:n]) > 0))
    return {k: float(x) for k, x in s.items()}


RUNS = {"fid": ("h=0.01, dt=1e5 (fiducial)", H_FID, DT_FID), "h0.005": ("h=0.005", 0.005, DT_FID),
        "h0.02": ("h=0.02", 0.02, DT_FID), "h0.04": ("h=0.04", 0.04, DT_FID),
        "dt": ("dt=5e4 (halved)", H_FID, DT_FID / 2)}


def stage_fid(n, P0, V0, E0, res):
    t0 = time.time()
    snaps = evolve(P0, V0, H_FID, DT_FID, T_YR, REC)
    print(f"fiducial run done in {time.time()-t0:.0f}s\n", flush=True)

    print("== PHYSICAL CONVERGENCE (kicked / control) ==")
    print(f"{'t[Myr]':>7s} {'sigR k/c':>13s} {'sigz k/c':>13s} {'zd k/c':>13s} {'fdep% k/c':>13s} "
          f"{'MADsigR k/c':>13s} {'MADsigz k/c':>13s}")
    for t in REC:
        p, v = snaps[float(t)]
        s = state_summary(p[:n], v[:n], p[n:], v[n:])
        print(f"{t:7.0f} {s['sR_kick']:6.2f}/{s['sR_ctrl']:5.2f} {s['sz_kick']:6.2f}/{s['sz_ctrl']:5.2f} "
              f"{s['zd_kick']:6.3f}/{s['zd_ctrl']:5.3f} {100*s['fdep_kick']:6.2f}/{100*s['fdep_ctrl']:5.2f} "
              f"{s['sRmad_kick']:6.2f}/{s['sRmad_ctrl']:5.2f} {s['szmad_kick']:6.2f}/{s['szmad_ctrl']:5.2f}")

    print("\n== WHO CARRIES THE DISPERSION? no-kick controls split by STARTING radius ==")
    R0 = np.hypot(P0[n:, 0], P0[n:, 1])
    for t in (100.0, TF):
        p, v = snaps[t]
        _, _, vR, _, vz = sim.to_cylindrical(p[n:], v[n:])
        print(f"  t = {t:.0f} Myr (all: sigma_R {np.std(vR):.1f}, sigma_z {np.std(vz):.1f}; "
              f"MAD-sigma_R {mad_sigma(vR):.1f}, MAD-sigma_z {mad_sigma(vz):.1f})")
        for lo, hi in ((0, 1), (1, 3), (3, 1e9)):
            m = (R0 >= lo) & (R0 < hi)
            print(f"    start R in [{lo},{hi if hi < 1e8 else 'inf'}) kpc: {100*m.mean():5.1f}% of particles, "
                  f"sigma_R {np.std(vR[m]):6.1f}, sigma_z {np.std(vz[m]):6.1f}")
        m = R0 >= 1
        print(f"    excluding start R<1 kpc: sigma_R {np.std(vR[m]):.1f}, sigma_z {np.std(vz[m]):.1f}")

    print("\n== DECOMPOSITION of the kicked-minus-control separation ==")
    print(f"{'t[Myr]':>7s} {'dr50':>8s} {'|dR|50':>8s} {'|dTan|50':>9s} {'|dz|50':>8s} "
          f"{'share R':>8s} {'share tan':>9s} {'share z':>8s}")
    for t in REC:
        p, _ = snaps[float(t)]
        d = decompose(p[:n], p[n:])
        print(f"{t:7.0f} {d['dr50']:8.4f} {d['dR50']:8.4f} {d['dT50']:9.4f} {d['dz50']:8.4f} "
              f"{d['shR']:8.3f} {d['shT']:9.3f} {d['shz']:8.3f}")
    res[RUNS["fid"][0]] = final_summary(*snaps[TF], n, E0)


def stage_numeric(key, n, P0, V0, E0, res):
    name, h, dt = RUNS[key]
    t0 = time.time()
    p, v = evolve(P0, V0, h, dt, T_YR)[TF]
    print(f"[{name}] done in {time.time()-t0:.0f}s", flush=True)
    res[name] = final_summary(p, v, n, E0)


def stage_report(res):
    names = [v[0] for v in RUNS.values()]
    missing = [nm for nm in names if nm not in res]
    if missing:
        print("missing stages:", missing)
        return
    fid = res[names[0]]
    keys = ["sR_kick", "sz_kick", "sRmad_kick", "szmad_kick", "zd_kick", "fdep_kick", "sR_ctrl", "sz_ctrl", "dr50"]
    print(f"\n{'run':28s} " + " ".join(f"{k[:10]:>10s}" for k in keys))
    for nm in names:
        print(f"{nm:28s} " + " ".join(f"{res[nm][k]:10.4f}" for k in keys))
    print("\n|fractional change| relative to the fiducial run, percent:")
    for nm in names[1:]:
        print(f"  {nm:24s} " + "  ".join(f"{k[:8]}:{100*abs(res[nm][k]-fid[k])/abs(fid[k]):5.2f}" for k in keys))
    print("\ncontrol-particle energy error |dE/E0| after 1 Gyr; fraction with E>0:")
    for nm in names:
        s = res[nm]
        print(f"  {nm:26s} median {s['eps_med']:.2e}  p99 {s['eps_p99']:.2e}  max {s['eps_max']:.2e}  "
              f"f(E>0): control {s['fE_ctrl']:.2e}, kicked {s['fE_kick']:.2e}")


def stage_detect(n):
    rng = np.random.default_rng(SEED)
    sim.MASS_COUPLED = True
    pos, _, _, _, _ = sim.initialize_ffps(n, f_cb=sim.F_CB, rng=rng)
    pc, vc = sim.initialize_control_population(pos)
    E0 = energy(pc, vc)
    print(f"{n} control particles; initial E>0: {np.sum(E0>0)}; max initial E = {E0.max():.0f} (km/s)^2")
    t0 = time.time()
    pf, vf = evolve(pc, vc, H_FID, DT_FID, T_YR)[TF]
    E1 = energy(pf, vf)
    bad = E1 > 0
    eps = np.abs(E1 - E0) / np.abs(E0)
    print(f"fiducial control run: {time.time()-t0:.0f}s; E>0 at 1 Gyr: {bad.sum()} ({bad.mean():.2e})")
    print(f"|dE/E0|: median {np.median(eps):.2e}, p99 {np.percentile(eps,99):.2e}, max {eps.max():.2e}")
    if bad.sum():
        R0 = np.hypot(pc[bad, 0], pc[bad, 1])
        print(f"flagged particles' starting R: median {np.median(R0):.2f} kpc, max {R0.max():.2f} kpc; "
              f"median initial E = {np.median(E0[bad]):.0f}, median E at 1 Gyr = {np.median(E1[bad]):.0f} (km/s)^2")
        np.savez("flagged_controls.npz", p=pc[bad], v=vc[bad], E0=E0[bad])


def stage_rerun():
    d = np.load("flagged_controls.npz")
    pb, vb, E0b = d["p"], d["v"], d["E0"]
    print(f"re-integrating {len(pb)} flagged no-kick controls with smaller timesteps")
    for dt in (DT_FID, 2.5e4, 1e4):
        t0 = time.time()
        p2, v2 = evolve(pb, vb, H_FID, dt, T_YR)[TF]
        E2 = energy(p2, v2)
        e2 = np.abs(E2 - E0b) / np.abs(E0b)
        print(f"  dt = {dt:.1e} yr: still E>0: {np.sum(E2>0)}/{len(pb)}; |dE/E0| median {np.median(e2):.2e}, "
              f"max {e2.max():.2e}  ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    stage = arg("--stage", "all", str)
    n = int(arg("--n", 1000000))
    if stage == "detect":
        stage_detect(int(arg("--n", 200000)))
    elif stage == "rerun":
        stage_rerun()
    else:
        cache = f"conv_results_n{n}.json"
        res = json.load(open(cache)) if os.path.exists(cache) else {}
        if stage != "report":
            P0, V0, E0 = setup(n)
            print(f"N = {n} kicked + {n} control particles, seed {SEED}; initial E>0 fraction {np.mean(E0>0):.1e}")
            todo = list(RUNS) if stage == "all" else [stage]
            for key in todo:
                (stage_fid(n, P0, V0, E0, res) if key == "fid" else stage_numeric(key, n, P0, V0, E0, res))
                json.dump(res, open(cache, "w"))
        if stage in ("all", "report"):
            stage_report(res)
