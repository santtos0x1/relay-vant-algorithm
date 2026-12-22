import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PARENT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PARENT_DIR))

import config as cfg
from channel import simulate_lora_reception
from lora_network import EmbeddedNode
from pso_resolver import BlindPSOResolver

# =============================================================================
# Configurações
# =============================================================================
OUT_DIR = Path("figures")
SHOW_TITLES = False
SAVE_FORMATS = ("png", "pdf")
DPI = 300
XLIM = (50, 840)
YLIM = (290, 660)
MARKER_STEP = 3  # Subamostragem visual dos marcadores de resgate/outage (1 = todos)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
    "savefig.dpi": DPI,
})


def update_scout_kinematics(scout: EmbeddedNode, wp_idx: int) -> int:
    if wp_idx >= len(cfg.SCOUT_WAYPOINTS):
        scout.vel = np.zeros(2)
        return wp_idx

    target = cfg.SCOUT_WAYPOINTS[wp_idx]
    diff = target - scout.pos
    dist = float(np.linalg.norm(diff))
    step_dist = cfg.V_SCOUT * cfg.DELTA_T

    if dist <= step_dist:
        scout.pos = target.copy()
        wp_idx += 1
        if wp_idx < len(cfg.SCOUT_WAYPOINTS):
            next_diff = cfg.SCOUT_WAYPOINTS[wp_idx] - scout.pos
            next_norm = float(np.linalg.norm(next_diff))
            scout.vel = (next_diff / next_norm) * cfg.V_SCOUT if next_norm > 1e-6 else np.zeros(2)
        else:
            scout.vel = np.zeros(2)
    else:
        scout.vel = (diff / dist) * cfg.V_SCOUT
        scout.pos = np.clip(scout.pos + scout.vel * cfg.DELTA_T, cfg.AREA_MIN, cfg.AREA_MAX)

    return wp_idx


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in SAVE_FORMATS:
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"[OK] Salvo: {OUT_DIR / stem}.{{{','.join(SAVE_FORMATS)}}}")


def run_episode_traj(use_pso: bool, seed: int) -> dict:
    # Fluxos independentes para que o PSO não altere o sombreamento do canal LoRa
    ss = np.random.SeedSequence(seed)
    rng_ch, rng_pso = [np.random.default_rng(s) for s in ss.spawn(2)]

    base = EmbeddedNode(0, cfg.POS_BASE, cfg.POS_BASE)
    relay = EmbeddedNode(1, cfg.POS_RELAY_INIT, cfg.POS_RELAY_INIT)
    scout = EmbeddedNode(2, cfg.POS_SCOUT_INIT, cfg.POS_SCOUT_INIT)

    wp_idx = 0
    first_dir = cfg.SCOUT_WAYPOINTS[0] - scout.pos
    scout.vel = (first_dir / np.linalg.norm(first_dir)) * cfg.V_SCOUT

    pso = BlindPSOResolver(cfg.POS_RELAY_INIT)
    k_ciclos = int(np.floor(cfg.T_SIM / cfg.DELTA_T))

    n_scout_generated = 0
    n_scout_direct = 0
    n_scout_rescued = 0
    outage_cycles = 0
    d_relay = 0.0

    traj_relay = [np.array(relay.pos, dtype=float, copy=True)]
    traj_scout = [np.array(scout.pos, dtype=float, copy=True)]
    pos_scout_t, target_t = [], []
    direct_ok_log, rescued_ok_log = [], []

    for k in range(k_ciclos):
        t_now = k * cfg.DELTA_T

        for rx_node in (relay, scout):
            ok, rssi, snr = simulate_lora_reception(base.pos, rx_node.pos, rng_ch)
            if ok:
                rx_node.on_packet_received(0, base.pos, rssi, snr, t_now)

        n_scout_generated += 1
        direct_ok, rssi_sb, snr_sb = simulate_lora_reception(scout.pos, base.pos, rng_ch)
        if direct_ok:
            n_scout_direct += 1
            base.on_packet_received(2, scout.pos, rssi_sb, snr_sb, t_now)

        ok_sr, rssi_sr, snr_sr = simulate_lora_reception(scout.pos, relay.pos, rng_ch)
        if ok_sr:
            relay.on_packet_received(2, scout.pos, rssi_sr, snr_sr, t_now)
            if not direct_ok:
                relay.relay_buffer_pos = scout.pos.copy()

        rescued_ok = False
        ok_rb, rssi_rb, snr_rb = simulate_lora_reception(relay.pos, base.pos, rng_ch)
        if ok_rb:
            base.on_packet_received(1, relay.pos, rssi_rb, snr_rb, t_now)
            if relay.relay_buffer_pos is not None:
                n_scout_rescued += 1
                rescued_ok = True
                base.on_packet_received(2, relay.relay_buffer_pos, rssi_rb, snr_rb, t_now)

        ok_rs, rssi_rs, snr_rs = simulate_lora_reception(relay.pos, scout.pos, rng_ch)
        if ok_rs:
            scout.on_packet_received(1, relay.pos, rssi_rs, snr_rs, t_now)

        relay.relay_buffer_pos = None

        if not (direct_ok or rescued_ok):
            outage_cycles += 1

        x_target = relay.pos.copy()
        if use_pso:
            active_nbs = relay.get_active_neighbors(t_now)
            x_target, v_cmd = pso.step(relay.pos, relay.pos_nom, active_nbs, rng_pso)
            relay.vel = v_cmd
        else:
            relay.vel = np.zeros(2)

        pos_scout_t.append(np.array(scout.pos, dtype=float, copy=True))
        target_t.append(np.array(x_target, dtype=float, copy=True))
        direct_ok_log.append(bool(direct_ok))
        rescued_ok_log.append(bool(rescued_ok))

        prev_relay = relay.pos.copy()
        relay.pos = np.clip(relay.pos + relay.vel * cfg.DELTA_T, cfg.AREA_MIN, cfg.AREA_MAX)
        wp_idx = update_scout_kinematics(scout, wp_idx)
        d_relay += float(np.linalg.norm(relay.pos - prev_relay))

        traj_relay.append(np.array(relay.pos, dtype=float, copy=True))
        traj_scout.append(np.array(scout.pos, dtype=float, copy=True))

    return {
        "pdr_direto": (n_scout_direct / max(n_scout_generated, 1)) * 100.0,
        "pdr_e2e": ((n_scout_direct + n_scout_rescued) / max(n_scout_generated, 1)) * 100.0,
        "d_relay": d_relay,
        "t_outage": outage_cycles * cfg.DELTA_T,
        "base": np.array(cfg.POS_BASE, dtype=float),
        "traj_relay": np.array(traj_relay, dtype=float),
        "traj_scout": np.array(traj_scout, dtype=float),
        "pos_scout_t": np.array(pos_scout_t, dtype=float),
        "target_t": np.array(target_t, dtype=float),
        "direct_ok": np.array(direct_ok_log, dtype=bool),
        "rescued_ok": np.array(rescued_ok_log, dtype=bool),
    }


def plot_fig2_trajetoria_comparativa(res_base: dict, res_pso: dict) -> None:
    delta_d_extra = res_pso["d_relay"] - res_base["d_relay"]
    obs_c = np.array(cfg.OBS_CENTER, dtype=float)
    obs_r = float(cfg.OBS_RADIUS)

    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    ax.add_patch(patches.Circle(
        obs_c, obs_r,
        linewidth=1.5, edgecolor="crimson", facecolor="salmon", alpha=0.35,
        label="Zona de Atenuação (Desconhecida pelo Relay)"
    ))

    ax.plot(res_pso["traj_scout"][:, 0], res_pso["traj_scout"][:, 1], "--", lw=1.6,
            c="tab:blue", alpha=0.85, zorder=3, label="Trajetória Batedor (Nó 2)")
    ax.plot(res_base["traj_relay"][:, 0], res_base["traj_relay"][:, 1], "-", lw=1.6,
            c="dimgray", alpha=0.85, zorder=3)
    ax.scatter(*res_base["traj_relay"][0], c="dimgray", marker="o", s=85, zorder=7,
               label="Relay Baseline (sem PSO, estático)")
    ax.plot(res_pso["traj_relay"][:, 0], res_pso["traj_relay"][:, 1], "-", lw=2.2,
            c="tab:green", zorder=4, label="Trajetória Relay PSO (Nó 1)")

    # Subamostragem preservando o primeiro evento de cada categoria
    idx_rescue = np.flatnonzero((~res_pso["direct_ok"]) & res_pso["rescued_ok"])[::MARKER_STEP]
    idx_outage = np.flatnonzero((~res_pso["direct_ok"]) & (~res_pso["rescued_ok"]))[::MARKER_STEP]
    if idx_rescue.size > 0:
        ax.scatter(
            res_pso["pos_scout_t"][idx_rescue, 0], res_pso["pos_scout_t"][idx_rescue, 1],
            facecolors="none", edgecolors="limegreen", marker="o", s=20, linewidths=1.0,
            alpha=0.75, zorder=5, label="Pacote Resgatado pelo Relay"
        )
    if idx_outage.size > 0:
        ax.scatter(
            res_pso["pos_scout_t"][idx_outage, 0], res_pso["pos_scout_t"][idx_outage, 1],
            c="crimson", marker="x", s=18, linewidths=1.0,
            alpha=0.85, zorder=5, label="Outage (sem enlace)"
        )

    ax.scatter(*res_pso["base"], c="black", marker="s", s=100, zorder=8,
               label="Estação Base (Nó 0)")
    ax.scatter(*res_pso["traj_scout"][-1], c="tab:blue", marker=">", s=95, zorder=8,
               label="Posição Final Batedor")
    ax.scatter(*res_pso["traj_relay"][-1], c="darkgreen", marker="^", s=110, zorder=8,
               label="Posição Final Relay PSO")
    ax.scatter(*res_pso["target_t"][-1], c="darkorange", marker="x", s=80, linewidths=2.0,
               zorder=9, label=r"Alvo Final PSO ($g_{\mathrm{best}}$)")

    hud = (
        f"Seed: {cfg.SEED} | T_sim: {cfg.T_SIM:.0f} s\n"
        f"{'':<12} {'Base':>7} {'PSO':>7}\n"
        f"PDR Direto : {res_base['pdr_direto']:6.1f}% {res_pso['pdr_direto']:6.1f}%\n"
        f"PDR E2E    : {res_base['pdr_e2e']:6.1f}% {res_pso['pdr_e2e']:6.1f}%\n"
        f"Outage (s) : {res_base['t_outage']:7.1f} {res_pso['t_outage']:7.1f}\n"
        f"ΔD_extra   : {delta_d_extra:6.1f} m"
    )
    ax.text(
        0.02, 0.97, hud, transform=ax.transAxes, verticalalignment="top",
        fontsize=8.2, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.92),
        zorder=10,
    )

    # Expande os eixos dinamicamente para exibir toda a trajetória e os alvos finais
    all_x = np.concatenate([
        res_pso["traj_relay"][:, 0],
        res_pso["traj_scout"][:, 0],
        res_base["traj_relay"][:, 0],
        [float(res_pso["base"][0]), float(res_pso["target_t"][-1, 0]), obs_c[0] - obs_r, obs_c[0] + obs_r],
    ])
    all_y = np.concatenate([
        res_pso["traj_relay"][:, 1],
        res_pso["traj_scout"][:, 1],
        res_base["traj_relay"][:, 1],
        [float(res_pso["base"][1]), float(res_pso["target_t"][-1, 1]), obs_c[1] - obs_r, obs_c[1] + obs_r],
    ])
    pad = 40.0
    ax.set_xlim(min(XLIM[0], float(np.min(all_x)) - pad), max(XLIM[1], float(np.max(all_x)) + pad))
    ax.set_ylim(min(YLIM[0], float(np.min(all_y)) - pad), max(YLIM[1], float(np.max(all_y)) + pad))

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Coordenada X (m)")
    ax.set_ylabel("Coordenada Y (m)")
    if SHOW_TITLES:
        ax.set_title("Trajetória Comparativa — Baseline (sem PSO) vs. PSO Embarcado")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)

    fig.tight_layout()
    save_figure(fig, "fig2_trajetoria_comparativa")

    print(
        f"PDR Direto -> Base: {res_base['pdr_direto']:.2f}% | PSO: {res_pso['pdr_direto']:.2f}% | "
        f"Relay final: {np.round(res_pso['traj_relay'][-1], 1)} | "
        f"g_best final: {np.round(res_pso['target_t'][-1], 1)} | ΔD_extra: {delta_d_extra:.1f} m"
    )


def main() -> None:
    res_base = run_episode_traj(use_pso=False, seed=cfg.SEED)
    res_pso = run_episode_traj(use_pso=True, seed=cfg.SEED)
    plot_fig2_trajetoria_comparativa(res_base, res_pso)


if __name__ == "__main__":
    main()