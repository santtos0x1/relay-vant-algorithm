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


def cfg_get_with_source(names: tuple[str, ...], default: float) -> tuple[float, str]:
    for name in names:
        if hasattr(cfg, name):
            return float(getattr(cfg, name)), f"cfg.{name}"
    return float(default), f"fallback ({default})"


D_SAFE, D_SAFE_SRC = cfg_get_with_source(("D_SAFE", "SAFE_DIST", "D_MIN"), 15.0)
SIGMA_GPS, SIGMA_GPS_SRC = cfg_get_with_source(("SIGMA_GPS", "GPS_SIGMA", "GPS_STD"), 2.0)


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


def versor_ortogonal_2d(p_i: np.ndarray, p_j: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    d = p_j - p_i
    dist = float(np.linalg.norm(d))
    if dist < eps:
        return np.array([0.0, 0.0])
    return np.array([-d[1] / dist, d[0] / dist])


def dist_point_to_segment(a: np.ndarray, b: np.ndarray, center: np.ndarray) -> float:
    ab = b - a
    ab_sq = float(np.dot(ab, ab))
    if ab_sq < 1e-12:
        return float(np.linalg.norm(a - center))
    t = float(np.clip(np.dot(center - a, ab) / ab_sq, 0.0, 1.0))
    closest = a + t * ab
    return float(np.linalg.norm(closest - center))


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in SAVE_FORMATS:
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"[OK] Salvo: {OUT_DIR / stem}.{{{','.join(SAVE_FORMATS)}}}")


def run_pso_snapshot_logs(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = EmbeddedNode(0, cfg.POS_BASE, cfg.POS_BASE)
    relay = EmbeddedNode(1, cfg.POS_RELAY_INIT, cfg.POS_RELAY_INIT)
    scout = EmbeddedNode(2, cfg.POS_SCOUT_INIT, cfg.POS_SCOUT_INIT)

    wp_idx = 0
    first_dir = cfg.SCOUT_WAYPOINTS[0] - scout.pos
    scout.vel = (first_dir / np.linalg.norm(first_dir)) * cfg.V_SCOUT

    pso = BlindPSOResolver(cfg.POS_RELAY_INIT)
    k_ciclos = int(np.floor(cfg.T_SIM / cfg.DELTA_T))

    traj_scout = [np.array(scout.pos, dtype=float, copy=True)]
    t_log, pos_relay_t, pos_scout_t, target_t = [], [], [], []
    direct_ok_log, rescued_ok_log = [], []

    for k in range(k_ciclos):
        t_now = k * cfg.DELTA_T

        for rx_node in (relay, scout):
            ok, rssi, snr = simulate_lora_reception(base.pos, rx_node.pos, rng)
            if ok:
                rx_node.on_packet_received(0, base.pos, rssi, snr, t_now)

        direct_ok, rssi_sb, snr_sb = simulate_lora_reception(scout.pos, base.pos, rng)
        if direct_ok:
            base.on_packet_received(2, scout.pos, rssi_sb, snr_sb, t_now)

        ok_sr, rssi_sr, snr_sr = simulate_lora_reception(scout.pos, relay.pos, rng)
        if ok_sr:
            relay.on_packet_received(2, scout.pos, rssi_sr, snr_sr, t_now)
            if not direct_ok:
                relay.relay_buffer_pos = scout.pos.copy()

        rescued_ok = False
        ok_rb, rssi_rb, snr_rb = simulate_lora_reception(relay.pos, base.pos, rng)
        if ok_rb:
            base.on_packet_received(1, relay.pos, rssi_rb, snr_rb, t_now)
            if relay.relay_buffer_pos is not None:
                rescued_ok = True
                base.on_packet_received(2, relay.relay_buffer_pos, rssi_rb, snr_rb, t_now)

        ok_rs, rssi_rs, snr_rs = simulate_lora_reception(relay.pos, scout.pos, rng)
        if ok_rs:
            scout.on_packet_received(1, relay.pos, rssi_rs, snr_rs, t_now)

        relay.relay_buffer_pos = None

        active_nbs = relay.get_active_neighbors(t_now)
        x_target, v_cmd = pso.step(relay.pos, relay.pos_nom, active_nbs, rng)
        relay.vel = v_cmd

        t_log.append(t_now)
        pos_relay_t.append(np.array(relay.pos, dtype=float, copy=True))
        pos_scout_t.append(np.array(scout.pos, dtype=float, copy=True))
        target_t.append(np.array(x_target, dtype=float, copy=True))
        direct_ok_log.append(bool(direct_ok))
        rescued_ok_log.append(bool(rescued_ok))

        relay.pos = np.clip(relay.pos + relay.vel * cfg.DELTA_T, cfg.AREA_MIN, cfg.AREA_MAX)
        wp_idx = update_scout_kinematics(scout, wp_idx)
        traj_scout.append(np.array(scout.pos, dtype=float, copy=True))

    return {
        "t": np.array(t_log, dtype=float),
        "base": np.array(cfg.POS_BASE, dtype=float),
        "relay_init": np.array(cfg.POS_RELAY_INIT, dtype=float),
        "traj_scout": np.array(traj_scout, dtype=float),
        "pos_relay_t": np.array(pos_relay_t, dtype=float),
        "pos_scout_t": np.array(pos_scout_t, dtype=float),
        "target_t": np.array(target_t, dtype=float),
        "direct_ok": np.array(direct_ok_log, dtype=bool),
        "rescued_ok": np.array(rescued_ok_log, dtype=bool),
    }


def plot_fig1_esquema_nlos(logs: dict) -> None:
    p_base = logs["base"]
    p_nom = logs["relay_init"]
    obs_c = np.array(cfg.OBS_CENTER, dtype=float)
    obs_r = float(cfg.OBS_RADIUS)

    # Seleciona o instante em que o enlace direto corta mais perto do centro do obstáculo
    candidatos = [
        (dist_point_to_segment(logs["pos_scout_t"][k], p_base, obs_c), k)
        for k in range(len(logs["t"]))
        if (not logs["direct_ok"][k])
        and logs["rescued_ok"][k]
        and dist_point_to_segment(logs["pos_scout_t"][k], p_base, obs_c) < obs_r
    ]
    if candidatos:
        k_snap = min(candidatos, key=lambda item: item[0])[1]
    else:
        candidatos_geo = [
            (dist_point_to_segment(logs["pos_scout_t"][k], p_base, obs_c), k)
            for k in range(len(logs["t"]))
            if (not logs["direct_ok"][k])
            and dist_point_to_segment(logs["pos_scout_t"][k], p_base, obs_c) < obs_r
        ]
        if candidatos_geo:
            k_snap = min(candidatos_geo, key=lambda item: item[0])[1]
        else:
            k_snap = next(
                (k for k in range(len(logs["t"])) if not logs["direct_ok"][k]),
                len(logs["t"]) // 2,
            )

    p_i = logs["pos_relay_t"][k_snap]
    p_j = logs["pos_scout_t"][k_snap]
    x_tgt = logs["target_t"][k_snap]
    u_perp = versor_ortogonal_2d(p_i, p_j)
    r_eff = D_SAFE + 2.0 * SIGMA_GPS

    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    ax.add_patch(patches.Circle(
        obs_c, obs_r,
        linewidth=1.5, edgecolor="crimson", facecolor="salmon", alpha=0.35,
        label="Zona de Atenuação (Desconhecida pelo Relay)"
    ))
    ax.add_patch(patches.Circle(
        p_j, r_eff, fill=False, edgecolor="darkorange", linestyle="--", linewidth=1.4,
        label=rf"Margem $D_{{\mathrm{{safe}}}} + 2\sigma_{{\mathrm{{GPS}}}} = {r_eff:.1f}\,\mathrm{{m}}$"
    ))
    ax.add_patch(patches.Circle(
        p_base, r_eff, fill=False, edgecolor="darkorange", linestyle="--", linewidth=1.4
    ))

    ax.plot(logs["traj_scout"][:, 0], logs["traj_scout"][:, 1], "--", lw=1.4,
            c="tab:blue", alpha=0.45, label="Rota Planejada do Batedor")
    ax.plot([p_j[0], p_base[0]], [p_j[1], p_base[1]], ":", lw=1.8, c="crimson",
            label="Enlace Direto Bloqueado (NLoS)")
    ax.plot([p_i[0], p_j[0]], [p_i[1], p_j[1]], "-", lw=2.0, c="limegreen", alpha=0.9,
            label=r"Ponte Relay $(i, j)$ Ativa")
    ax.plot([p_i[0], p_base[0]], [p_i[1], p_base[1]], "-", lw=2.0, c="limegreen", alpha=0.9)

    pts_x = [float(p_i[0]), float(p_j[0]), float(x_tgt[0])]
    pts_y = [float(p_i[1]), float(p_j[1]), float(x_tgt[1])]
    s_escolhido = 0
    proj = 0.0

    # Destaca em verde o sentido de u_perp alinhado com o alvo g_best real
    if float(np.linalg.norm(u_perp)) > 0.0:
        vec_len = 55.0
        proj = float(np.dot(x_tgt - p_i, u_perp))
        s_escolhido = 1 if proj >= 0.0 else -1
        s_oposto = -s_escolhido

        p_escolhido = p_i + s_escolhido * vec_len * u_perp
        p_oposto = p_i + s_oposto * vec_len * u_perp

        pts_x.extend([float(p_escolhido[0]), float(p_oposto[0])])
        pts_y.extend([float(p_escolhido[1]), float(p_oposto[1])])

        ax.annotate("", xy=p_escolhido, xytext=p_i, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", lw=2.0, color="darkgreen"), zorder=8)
        ax.annotate("", xy=p_oposto, xytext=p_i, annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", lw=1.4, color="dimgray", linestyle="--"), zorder=8)

        if s_escolhido == 1:
            lbl_esc = r"$+\hat{\mathbf{u}}_{\perp, ij}$" + "\n" + r"($s_{\mathrm{lat}}=+1$)"
            lbl_opo = r"$-\hat{\mathbf{u}}_{\perp, ij}$" + "\n" + r"($s_{\mathrm{lat}}=-1$)"
        else:
            lbl_esc = r"$-\hat{\mathbf{u}}_{\perp, ij}$" + "\n" + r"($s_{\mathrm{lat}}=-1$)"
            lbl_opo = r"$+\hat{\mathbf{u}}_{\perp, ij}$" + "\n" + r"($s_{\mathrm{lat}}=+1$)"

        for p_end, lbl, color, weight in (
            (p_escolhido, lbl_esc, "darkgreen", "bold"),
            (p_oposto, lbl_opo, "dimgray", "normal"),
        ):
            if p_end[1] < p_i[1]:
                # Abaixo do Relay: joga para o lado oposto ao g_best
                if x_tgt[0] >= p_end[0]:
                    ha, dx_off = "right", -4
                else:
                    ha, dx_off = "left", 4
                va, dy_off = "top", -2
            else:
                # Acima do Relay: sobe para o vão livre entre a linha verde e a rota azul
                ha, dx_off = "center", -4
                va, dy_off = "bottom", 14

            ax.annotate(
                lbl,
                xy=p_end,
                xytext=(dx_off, dy_off),
                textcoords="offset points",
                fontsize=7.9,
                color=color,
                weight=weight,
                ha=ha,
                va=va,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.5),
                zorder=10,
            )

    print(
        f"Corte k={k_snap} (t={logs['t'][k_snap]:.1f}s) | "
        f"p_i={np.round(p_i, 1)} | p_j={np.round(p_j, 1)} | "
        f"g_best={np.round(x_tgt, 1)} | proj={proj:.2f} | s_lat={s_escolhido:+d}"
    )

    ax.scatter(*p_base, c="black", marker="s", s=105, zorder=7, label="Estação Base (Nó 0)")
    ax.scatter(*p_nom, facecolors="none", edgecolors="tab:green", marker="o", s=95, linewidths=1.8,
               zorder=6, label=r"Posição Nominal $\mathbf{p}_{\mathrm{nom},i}(t)$")
    ax.scatter(*p_i, c="darkgreen", marker="^", s=120, zorder=8, label=r"Relay $\mathbf{p}_i(t)$ (Nó 1)")
    ax.scatter(*p_j, c="tab:blue", marker=">", s=110, zorder=8, label=r"Batedor $\hat{\mathbf{p}}_j(t)$ (Nó 2)")
    ax.scatter(*x_tgt, c="darkorange", marker="x", s=80, linewidths=2.0, zorder=9, label=r"Alvo PSO ($g_{\mathrm{best}}$)")

    ax.annotate(
        rf"$D_{{\mathrm{{safe}}}}+2\sigma_{{\mathrm{{GPS}}}}$",
        xy=(p_j[0] + r_eff * 0.7, p_j[1] - r_eff * 0.7),
        xytext=(p_j[0] + r_eff + 10, p_j[1] - r_eff),
        fontsize=7.8, color="darkorange", va="center",
        arrowprops=dict(arrowstyle="->", color="darkorange", lw=0.9)
    )
    ax.text(
        0.02, 0.96, rf"Corte geométrico em $t = {logs['t'][k_snap]:.1f}\,\mathrm{{s}}$",
        transform=ax.transAxes, verticalalignment="top", fontsize=8.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="gray", alpha=0.9)
    )

    # Expande os eixos dinamicamente para nunca recortar g_best nem as setas
    pad = 40.0
    ax.set_xlim(min(XLIM[0], min(pts_x) - pad), max(XLIM[1], max(pts_x) + pad))
    ax.set_ylim(min(YLIM[0], min(pts_y) - pad), max(YLIM[1], max(pts_y) + pad))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Coordenada X (m)")
    ax.set_ylabel("Coordenada Y (m)")
    if SHOW_TITLES:
        ax.set_title("Esquema Geométrico 2D do Cenário e Contorno Ortogonal NLoS")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=True)

    fig.tight_layout()
    save_figure(fig, "fig1_esquema_cenario_nlos")


def main() -> None:
    print(f"D_SAFE = {D_SAFE} m ({D_SAFE_SRC}) | SIGMA_GPS = {SIGMA_GPS} m ({SIGMA_GPS_SRC})")
    logs = run_pso_snapshot_logs(seed=cfg.SEED)
    plot_fig1_esquema_nlos(logs)


if __name__ == "__main__":
    main()