from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

import sys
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


RSSI_TH, RSSI_TH_SRC = cfg_get_with_source(("RSSI_TH", "RSSI_MIN", "P_TH", "RSSI_LIMIT"), -110.0)
D_SAFE, D_SAFE_SRC = cfg_get_with_source(("D_SAFE", "SAFE_DIST", "D_MIN"), 15.0)
SIGMA_GPS, SIGMA_GPS_SRC = cfg_get_with_source(("SIGMA_GPS", "GPS_SIGMA", "GPS_STD"), 2.0)
ALPHA_EMA, ALPHA_EMA_SRC = cfg_get_with_source(("EMA_ALPHA", "ALPHA_EMA", "ALPHA"), 0.3)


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


def to_float_or_nan(val) -> float:
    if val is None:
        return float("nan")
    f = float(val)
    return f if np.isfinite(f) else float("nan")


def update_ema(prev: float, val: float, alpha: float) -> float:
    if not np.isfinite(val):
        return prev
    if not np.isfinite(prev):
        return val
    return alpha * val + (1.0 - alpha) * prev


def shade_status_spans(
    ax: plt.Axes, t_arr: np.ndarray, mask: np.ndarray, color: str, alpha: float, label: str | None
) -> None:
    if len(t_arr) == 0 or not np.any(mask):
        return
    dt = float(t_arr[1] - t_arr[0]) if len(t_arr) > 1 else float(cfg.DELTA_T)
    in_span = False
    start_t = 0.0
    labeled = False
    for i, flag in enumerate(mask):
        if flag and not in_span:
            start_t = float(t_arr[i])
            in_span = True
        elif not flag and in_span:
            ax.axvspan(
                start_t, float(t_arr[i]),
                color=color, alpha=alpha, linewidth=0,
                label=(label if not labeled else None), zorder=0
            )
            labeled = True
            in_span = False
    if in_span:
        ax.axvspan(
            start_t, float(t_arr[-1]) + dt,
            color=color, alpha=alpha, linewidth=0,
            label=(label if not labeled else None), zorder=0
        )


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in SAVE_FORMATS:
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"[OK] Salvo: {OUT_DIR / stem}.{{{','.join(SAVE_FORMATS)}}}")


def run_pso_timeseries(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = EmbeddedNode(0, cfg.POS_BASE, cfg.POS_BASE)
    relay = EmbeddedNode(1, cfg.POS_RELAY_INIT, cfg.POS_RELAY_INIT)
    scout = EmbeddedNode(2, cfg.POS_SCOUT_INIT, cfg.POS_SCOUT_INIT)

    wp_idx = 0
    first_dir = cfg.SCOUT_WAYPOINTS[0] - scout.pos
    scout.vel = (first_dir / np.linalg.norm(first_dir)) * cfg.V_SCOUT

    pso = BlindPSOResolver(cfg.POS_RELAY_INIT)
    k_ciclos = int(np.floor(cfg.T_SIM / cfg.DELTA_T))

    t_log, direct_ok_log, rescued_ok_log = [], [], []
    rssi_sb_log, ema_sb_log, ema_sr_log, ema_rb_log = [], [], [], []
    dist_rs_log, dist_rb_log, dist_sb_log = [], [], []
    ema_sb = ema_sr = ema_rb = float("nan")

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
        _, v_cmd = pso.step(relay.pos, relay.pos_nom, active_nbs, rng)
        relay.vel = v_cmd

        val_sb = to_float_or_nan(rssi_sb)
        val_sr = to_float_or_nan(rssi_sr)
        val_rb = to_float_or_nan(rssi_rb)

        if direct_ok:
            ema_sb = update_ema(ema_sb, val_sb, ALPHA_EMA)
        if ok_sr:
            ema_sr = update_ema(ema_sr, val_sr, ALPHA_EMA)
        if ok_rb:
            ema_rb = update_ema(ema_rb, val_rb, ALPHA_EMA)

        t_log.append(t_now)
        direct_ok_log.append(bool(direct_ok))
        rescued_ok_log.append(bool(rescued_ok))
        rssi_sb_log.append(val_sb)
        ema_sb_log.append(ema_sb)
        ema_sr_log.append(ema_sr)
        ema_rb_log.append(ema_rb)
        dist_rs_log.append(float(np.linalg.norm(relay.pos - scout.pos)))
        dist_rb_log.append(float(np.linalg.norm(relay.pos - base.pos)))
        dist_sb_log.append(float(np.linalg.norm(scout.pos - base.pos)))

        relay.pos = np.clip(relay.pos + relay.vel * cfg.DELTA_T, cfg.AREA_MIN, cfg.AREA_MAX)
        wp_idx = update_scout_kinematics(scout, wp_idx)

    return {
        "t": np.array(t_log, dtype=float),
        "direct_ok": np.array(direct_ok_log, dtype=bool),
        "rescued_ok": np.array(rescued_ok_log, dtype=bool),
        "rssi_sb": np.array(rssi_sb_log, dtype=float),
        "ema_sb": np.array(ema_sb_log, dtype=float),
        "ema_sr": np.array(ema_sr_log, dtype=float),
        "ema_rb": np.array(ema_rb_log, dtype=float),
        "dist_rs": np.array(dist_rs_log, dtype=float),
        "dist_rb": np.array(dist_rb_log, dtype=float),
        "dist_sb": np.array(dist_sb_log, dtype=float),
    }


def plot_fig3_serie_temporal(logs: dict) -> None:
    t = logs["t"]
    mask_rescue = (~logs["direct_ok"]) & logs["rescued_ok"]
    mask_outage = (~logs["direct_ok"]) & (~logs["rescued_ok"])
    r_eff = D_SAFE + 2.0 * SIGMA_GPS

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9.5, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [1.35, 1.0], "hspace": 0.14}
    )

    for ax, show_lbl in ((ax1, True), (ax2, False)):
        shade_status_spans(ax, t, mask_rescue, "limegreen", 0.14, "Resgate Relay" if show_lbl else None)
        shade_status_spans(ax, t, mask_outage, "crimson", 0.18, "Outage" if show_lbl else None)

    if np.any(np.isfinite(logs["rssi_sb"])):
        ok_sb = logs["direct_ok"] & np.isfinite(logs["rssi_sb"])
        drop_sb = (~logs["direct_ok"]) & np.isfinite(logs["rssi_sb"])
        ax1.scatter(t[ok_sb], logs["rssi_sb"][ok_sb], s=10, c="tab:blue", alpha=0.30,
                    label="RSSI bruto Direto OK (Nó 2 → 0)")
        ax1.scatter(t[drop_sb], logs["rssi_sb"][drop_sb], s=16, c="crimson", marker="x", alpha=0.45,
                    label="RSSI bruto Direto Perdido (Nó 2 → 0)")

    ax1.plot(t, logs["ema_sb"], "--", lw=1.5, c="tab:blue",
             label=rf"$\mathrm{{RSSI}}_{{\mathrm{{EMA}}}}$ Direto (Nó 2 → 0, $\alpha={ALPHA_EMA:g}$)")
    ax1.plot(t, logs["ema_sr"], "-", lw=1.9, c="tab:green",
             label=r"$\mathrm{RSSI}_{\mathrm{EMA}}$ Salto 1 (Nó 2 → 1)")
    ax1.plot(t, logs["ema_rb"], "-.", lw=1.7, c="darkorange",
             label=r"$\mathrm{RSSI}_{\mathrm{EMA}}$ Salto 2 (Nó 1 → 0)")
    ax1.axhline(RSSI_TH, color="crimson", linestyle="--", lw=1.3,
                label=rf"Limiar $\mathrm{{RSSI}}_{{\mathrm{{th}}}} = {RSSI_TH:.0f}\,\mathrm{{dBm}}$")

    ax1.set_ylabel("RSSI (dBm)")
    ax1.text(0.01, 0.94, "(a)", transform=ax1.transAxes, weight="bold", va="top")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3, frameon=True, fontsize=7.8)

    ax2.plot(t, logs["dist_rs"], "-", lw=1.8, c="tab:blue", label=r"Distância Relay–Batedor $\|\mathbf{p}_1 - \mathbf{p}_2\|$")
    ax2.plot(t, logs["dist_rb"], "-", lw=1.8, c="tab:green", label=r"Distância Relay–Base $\|\mathbf{p}_1 - \mathbf{p}_0\|$")
    ax2.plot(t, logs["dist_sb"], "--", lw=1.2, c="dimgray", alpha=0.8, label=r"Distância Batedor–Base $\|\mathbf{p}_2 - \mathbf{p}_0\|$")
    ax2.axhline(D_SAFE, color="dimgray", linestyle=":", lw=1.2,
                label=rf"$D_{{\mathrm{{safe}}}} = {D_SAFE:.1f}\,\mathrm{{m}}$")
    ax2.axhline(r_eff, color="crimson", linestyle="--", lw=1.2,
                label=rf"$D_{{\mathrm{{safe}}}} + 2\sigma_{{\mathrm{{GPS}}}} = {r_eff:.1f}\,\mathrm{{m}}$")

    d_min_global = float(min(np.min(logs["dist_rs"]), np.min(logs["dist_rb"])))
    ax2.text(
        0.99, 0.94,
        rf"$d_{{\min,\mathrm{{Relay}}}} = {d_min_global:.1f}\,\mathrm{{m}}$",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.3, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.9)
    )

    ax2.set_ylim(bottom=0.0)
    ax2.set_xlabel("Tempo (s)")
    ax2.set_ylabel("Distância (m)")
    ax2.text(0.01, 0.94, "(b)", transform=ax2.transAxes, weight="bold", va="top")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=True, fontsize=7.9)

    if SHOW_TITLES:
        fig.suptitle("Evolução Temporal do Enlace LoRa e das Distâncias de Segurança (PSO)", y=1.08)

    fig.align_ylabels((ax1, ax2))
    save_figure(fig, "fig3_serie_temporal_rssi_seguranca")


def main() -> None:
    print(f"RSSI_TH = {RSSI_TH} dBm ({RSSI_TH_SRC}) | D_SAFE = {D_SAFE} m ({D_SAFE_SRC})")
    print(f"SIGMA_GPS = {SIGMA_GPS} m ({SIGMA_GPS_SRC}) | ALPHA_EMA = {ALPHA_EMA} ({ALPHA_EMA_SRC})")
    logs = run_pso_timeseries(seed=cfg.SEED)
    plot_fig3_serie_temporal(logs)


if __name__ == "__main__":
    main()