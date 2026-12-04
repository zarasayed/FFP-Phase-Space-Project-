"""
run_1gyr_displacement.py

One 1 Gyr run (seed 42, 1e6 particles, dt = 1e5 yr) that produces EVERY number
in the paper from the same initial sample:

  * kicked-vs-control displacement  dr(t) = |r_kicked(t) - r_control(t)|
    at ~45 times from 1 Myr to 1 Gyr, per mass bin / channel
  * kicked-vs-control velocity dispersions and sigma_excess
  * the usual snapshot statistics, disk-departure, escape fractions and plots
"""

import csv
import importlib
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_MODULE = "FINALFFPCODE"          # <-- CHANGE to your script's filename (no .py)
sim = importlib.import_module(SCRIPT_MODULE)

SEED = 42
GROUPS_CHANNEL = ["ALL", "CB", "PL"]
TABLE_TIMES_MYR = [1, 10, 30, 100, 500, 1000]   # times printed in the summary tables


# ----------------------------------------------------------------------------
def make_record_steps(n_steps, total_time_yr):
    """Steps at which displacement / dispersion statistics are recorded:
    ~40 log-spaced times from 1 Myr to the end, plus the table times."""
    dt = total_time_yr / n_steps
    t_max_myr = total_time_yr / 1e6
    t_myr = np.concatenate([np.logspace(0, np.log10(t_max_myr), 40),
                            TABLE_TIMES_MYR, [t_max_myr]])
    steps = np.round(np.unique(t_myr) * 1e6 / dt).astype(int)
    steps = np.unique(steps[(steps >= 1) & (steps <= n_steps)])
    return steps


def sigma_excess(sig_kick, sig_ctrl):
    return float(np.sqrt(max(0.0, sig_kick**2 - sig_ctrl**2)))


def record(step, t_myr, pos_k, vel_k, pos_c, vel_c, masses, labels, bin_masks, bin_names,
           disp_rows, vel_rows):
    """Append displacement rows and velocity-dispersion rows for this time."""
    dr = np.linalg.norm(pos_k - pos_c, axis=1)
    Rgc = np.hypot(pos_k[:, 0], pos_k[:, 1])

    groups = {}
    for ch in GROUPS_CHANNEL:
        groups[ch] = np.ones(len(labels), bool) if ch == "ALL" else (labels == ch)
    for bm, bn in zip(bin_masks, bin_names):
        groups["bin " + bn] = bm

    for name, mask in groups.items():
        if not mask.any():
            continue
        disp_rows.append(dict(t_myr=t_myr, group=name, N=int(mask.sum()),
                              dr50=float(np.median(dr[mask])),
                              dr90=float(np.percentile(dr[mask], 90)),
                              Rgc_med=float(np.median(Rgc[mask]))))

    _, _, vRk, vphik, vzk = sim.to_cylindrical(pos_k, vel_k)
    _, _, vRc, vphic, vzc = sim.to_cylindrical(pos_c, vel_c)
    for ch in GROUPS_CHANNEL:
        m = groups[ch]
        row = dict(t_myr=t_myr, group=ch)
        for comp, ak, ac in (("R", vRk, vRc), ("phi", vphik, vphic), ("z", vzk, vzc)):
            sk, sc = float(np.std(ak[m])), float(np.std(ac[m]))
            row["sig_%s_kick" % comp] = sk
            row["sig_%s_ctrl" % comp] = sc
            row["sig_%s_excess" % comp] = sigma_excess(sk, sc)
        vel_rows.append(row)


def write_csv(rows, fname):
    with open(fname, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"    wrote {fname}")


def plot_displacement(disp_rows, bin_names, run_label, total_myr):
    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = plt.get_cmap("viridis")
    for i, bn in enumerate(bin_names):
        rows = [r for r in disp_rows if r["group"] == "bin " + bn]
        t = [r["t_myr"] for r in rows]
        c = cmap(i / max(1, len(bin_names) - 1))
        ax.plot(t, [r["dr50"] for r in rows], '-', color=c, label=bn.replace(" Me", r" $M_\oplus$"))
        ax.plot(t, [r["dr90"] for r in rows], '--', color=c)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("t [Myr]"); ax.set_ylabel(r"$\Delta r$ [kpc]")
    ax.set_title(f"Kicked vs control displacement (solid: median, dashed: 90th) [{run_label}]", fontsize=9)
    ax.legend(fontsize=8)
    fname = f"Displacement_vs_time_{sim._safe_filename_tag(run_label)}.png"
    plt.savefig(fname, dpi=150, bbox_inches="tight"); plt.close()
    print(f"    saved {fname}")


def print_summary(disp_rows, vel_rows, bin_names, run_label, speeds, labels, masks):
    print(f"\n{'=' * 78}\nDISPLACEMENT SUMMARY [{run_label}]  (kicked vs matched control, same time)\n{'=' * 78}")
    print(f"{'t [Myr]':>8s} {'dr50':>9s} {'dr90':>9s} {'R_GC,med':>9s}    (ALL particles)")
    for r in disp_rows:
        if r["group"] == "ALL" and any(abs(r["t_myr"] - t) < 1e-6 for t in TABLE_TIMES_MYR):
            print(f"{r['t_myr']:8.0f} {r['dr50']:9.4f} {r['dr90']:9.4f} {r['Rgc_med']:9.3f}")

    t_end = max(r["t_myr"] for r in disp_rows)
    print(f"\nMass-resolved displacement at t = {t_end:.0f} Myr and at t = 100 Myr:")
    print(f"{'Mass bin':<14s}{'N':>9s}{'med v_kick':>12s}{'dr50(100Myr)':>14s}{'dr50(end)':>12s}")
    for bn, bm in zip(bin_names, masks):
        r100 = [r for r in disp_rows if r["group"] == "bin " + bn and abs(r["t_myr"] - 100) < 1e-6]
        rend = [r for r in disp_rows if r["group"] == "bin " + bn and abs(r["t_myr"] - t_end) < 1e-6]
        print(f"{bn:<14s}{int(bm.sum()):9d}{np.median(speeds[bm]):12.3f}"
              f"{(r100[0]['dr50'] if r100 else float('nan')):14.4f}{rend[0]['dr50']:12.4f}")

    print(f"\n{'=' * 78}\nKICKED vs CONTROL velocity dispersions [{run_label}] (km/s)\n{'=' * 78}")
    print(f"{'t [Myr]':>8s} {'Ch':>4s} | {'sigR k/c/exc':>22s} | {'sigz k/c/exc':>22s} | {'sigphi k/c':>16s}")
    for r in vel_rows:
        if any(abs(r["t_myr"] - t) < 1e-6 for t in [0, 100, 500, t_end]):
            print(f"{r['t_myr']:8.0f} {r['group']:>4s} | "
                  f"{r['sig_R_kick']:7.2f}/{r['sig_R_ctrl']:6.2f}/{r['sig_R_excess']:6.2f} | "
                  f"{r['sig_z_kick']:7.2f}/{r['sig_z_ctrl']:6.2f}/{r['sig_z_excess']:6.2f} | "
                  f"{r['sig_phi_kick']:7.2f}/{r['sig_phi_ctrl']:7.2f}")


# ----------------------------------------------------------------------------
def run(coupled, n_particles, n_steps, total_time_yr):
    import time
    sim.MASS_COUPLED = coupled            # initialize_ffps reads this module-level flag
    run_label = "coupled_f(v|M)" if coupled else "null_f(v)"
    dt = total_time_yr / n_steps
    rng = np.random.default_rng(seed=SEED)

    print(f"\n=== FFP run: {run_label} | n={n_particles} steps={n_steps} dt={dt:.2e} yr "
          f"total={total_time_yr:.1e} yr | seed={SEED} ===")

    pos, vel, masses, labels, speeds = sim.initialize_ffps(n_particles, f_cb=sim.F_CB, rng=rng)
    acc = sim.compute_accelerations(pos)
    pos_c, vel_c = sim.initialize_control_population(pos)
    acc_c = sim.compute_accelerations(pos_c)

    bin_masks, bin_names_full = sim._mass_bin_masks(masses / sim.M_earth)
    bin_names = [b.replace(" Me", "") + " Me" for b in bin_names_full]

    sim.check_escape_velocity(pos, speeds, labels)
    sim.mass_resolved_kick_report(masses, speeds, labels, tag=run_label)

    disp_rows, vel_rows = [], []
    record(0, 0.0, pos, vel, pos_c, vel_c, masses, labels, bin_masks, bin_names, disp_rows, vel_rows)

    record_steps = set(make_record_steps(n_steps, total_time_yr).tolist())
    midway = n_steps // 2
    snapshots = {'initial': (pos.copy(), vel.copy(), labels.copy())}
    control_snapshots = {'initial': pos_c.copy()}

    t0 = time.time()
    for step in range(1, n_steps + 1):
        pos, vel, acc = sim.leapfrog_step(pos, vel, dt, acc)
        pos_c, vel_c, acc_c = sim.leapfrog_step(pos_c, vel_c, dt, acc_c)
        t_myr = step * dt / 1e6
        if step in record_steps:
            record(step, t_myr, pos, vel, pos_c, vel_c, masses, labels, bin_masks, bin_names,
                   disp_rows, vel_rows)
        if step == midway:
            snapshots['midway'] = (pos.copy(), vel.copy(), labels.copy())
            control_snapshots['midway'] = pos_c.copy()
        if step == n_steps:
            snapshots['final'] = (pos.copy(), vel.copy(), labels.copy())
            control_snapshots['final'] = pos_c.copy()
        if step % max(1, n_steps // 20) == 0:
            el = time.time() - t0
            print(f"    step {step}/{n_steps}  t={t_myr:.0f} Myr  elapsed {el/60:.1f} min  "
                  f"ETA {(el/step)*(n_steps-step)/60:.1f} min", flush=True)

    tag = sim._safe_filename_tag(run_label)
    write_csv(disp_rows, f"displacement_{tag}.csv")
    write_csv(vel_rows, f"velocity_kick_vs_control_{tag}.csv")
    plot_displacement(disp_rows, bin_names, run_label, total_time_yr / 1e6)
    print_summary(disp_rows, vel_rows, bin_names, run_label, speeds, labels, bin_masks)

    print("\nGenerating snapshot statistics, escape fractions and plots...")
    for time_label, (p, v, lbl) in snapshots.items():
        t = f"{time_label} [{run_label}]"
        sim.print_snapshot_statistics(p, v, lbl, tag=t)
        sim.compute_disk_departure_fraction(p, lbl, masses, tag=t)
        sim.compute_galactic_escape_fraction(p, v, lbl, tag=t)
        sim.plot_snapshot(p, v, lbl, time_label, run_label=run_label)
        sim.plot_mass_resolved_spatial(p, control_snapshots.get(time_label), masses,
                                       time_label, run_label=run_label)
    print(f"\nDone. [{run_label}]")


if __name__ == "__main__":
    if "--test" in sys.argv:
        # small, fast check that everything runs end to end (NOT for the paper)
        N, STEPS, T = 20000, 200, 2e7
    else:
        N, STEPS, T = 1_000_000, 10_000, 1e9
    for coupled in (False, True):
        run(coupled, N, STEPS, T)
