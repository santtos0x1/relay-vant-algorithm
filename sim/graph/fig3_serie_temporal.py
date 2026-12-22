import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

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
SHOW_SAFETY_INSET = True  # Recorte em zoom na região de d_min em (b)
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
    # Fluxos independentes para manter o mesmo canal LoRa da Figura 2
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

    t_log, direct_ok_log, rescued_ok_log = [], [], []
    rssi_sb_log, ema_sb_log, ema_sr_log, ema_rb_log = [], [], [], []
    dist_rs_log, dist_rb_log, dist_sb_log = [], [], []
    ema_sb = ema_sr = ema_rb = float("nan")

    for k in range(k_ciclos):
        t_now = k * cfg.DELTA_T

        for rx_node in (relay, scout):
            ok, rssi, snr = simulate_lora_reception(base.pos, rx_node.pos, rng_ch)
            if ok:
                rx_node.on_packet_received(0, base.pos, rssi, snr, t_now)

        direct_ok, rssi_sb, snr_sb = simulate_lora_reception(scout.pos, base.pos, rng_ch)
        if direct_ok:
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
                rescued_ok = True
                base.on_packet_received(2, relay.relay_buffer_pos, rssi_rb, snr_rb, t_now)

        ok_rs, rssi_rs, snr_rs = simulate_lora_reception(relay.pos, scout.pos, rng_ch)
        if ok_rs:
            scout.on_packet_received(1, relay.pos, rssi_rs, snr_rs, t_now)

        relay.relay_buffer_pos = None

        active_nbs = relay.get_active_neighbors(t_now)
        _, v_cmd = pso.step(relay.pos, relay.pos_nom, active_nbs, rng_pso)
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
    ax1.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.19),
        ncol=4, frameon=True, fontsize=7.1,
        columnspacing=0.85, handletextpad=0.35, handlelength=2.0,
    )

    ax2.plot(t, logs["dist_rs"], "-", lw=1.8, c="tab:blue", zorder=4,
             label=r"Distância Relay–Batedor $\|\mathbf{p}_1 - \mathbf{p}_2\|$")
    ax2.plot(t, logs["dist_rb"], "-", lw=1.8, c="tab:green", zorder=4,
             label=r"Distância Relay–Base $\|\mathbf{p}_1 - \mathbf{p}_0\|$")
    ax2.plot(t, logs["dist_sb"], "--", lw=1.2, c="dimgray", alpha=0.8, zorder=3,
             label=r"Distância Batedor–Base $\|\mathbf{p}_2 - \mathbf{p}_0\|$")
    ax2.axhline(D_SAFE, color="dimgray", linestyle=":", lw=1.2, zorder=2,
                label=rf"$D_{{\mathrm{{safe}}}} = {D_SAFE:.1f}\,\mathrm{{m}}$")
    ax2.axhline(r_eff, color="crimson", linestyle="--", lw=1.2, zorder=2,
                label=rf"$D_{{\mathrm{{safe}}}} + 2\sigma_{{\mathrm{{GPS}}}} = {r_eff:.1f}\,\mathrm{{m}}$")

    idx_rs = int(np.argmin(logs["dist_rs"]))
    idx_rb = int(np.argmin(logs["dist_rb"]))
    if logs["dist_rs"][idx_rs] <= logs["dist_rb"][idx_rb]:
        d_min_global = float(logs["dist_rs"][idx_rs])
        t_dmin = float(t[idx_rs])
        d_min_pair = "Relay–Batedor"
    else:
        d_min_global = float(logs["dist_rb"][idx_rb])
        t_dmin = float(t[idx_rb])
        d_min_pair = "Relay–Base"

    # Margem superior para evitar que ||p2 - p0|| encoste na borda
    max_d = float(np.max(np.concatenate([logs["dist_rs"], logs["dist_rb"], logs["dist_sb"]])))
    ax2.set_ylim(0.0, max(720.0, max_d * 1.12))

    # Caixa d_min movida para o quadrante superior esquerdo (região livre)
    ax2.text(
        0.06, 0.95,
        rf"$d_{{\min,\mathrm{{Relay}}}} = {d_min_global:.1f}\,\mathrm{{m}}$ ($t = {t_dmin:.1f}\,\mathrm{{s}}$)",
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.1, family="monospace",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.92),
        zorder=7,
    )

    if SHOW_SAFETY_INSET:
        t_half = 5.0
        t_lo = max(float(t[0]), t_dmin - t_half)
        t_hi = min(float(t[-1]), t_lo + 2.0 * t_half)
        t_lo = max(float(t[0]), t_hi - 2.0 * t_half)
        y_lo = max(0.0, min(d_min_global, D_SAFE) - 6.0)
        y_hi = max(r_eff + 18.0, d_min_global + 18.0, 48.0)

        ax_ins = ax2.inset_axes([0.075, 0.46, 0.25, 0.30], zorder=6)
        ax_ins.set_facecolor("white")
        shade_status_spans(ax_ins, t, mask_rescue, "limegreen", 0.14, None)
        shade_status_spans(ax_ins, t, mask_outage, "crimson", 0.18, None)
        ax_ins.plot(t, logs["dist_rs"], "-", lw=1.5, c="tab:blue", zorder=4)
        ax_ins.plot(t, logs["dist_rb"], "-", lw=1.5, c="tab:green", zorder=4)
        ax_ins.plot(t, logs["dist_sb"], "--", lw=1.0, c="dimgray", alpha=0.6, zorder=3)
        ax_ins.axhline(D_SAFE, color="dimgray", linestyle=":", lw=1.1, zorder=2)
        ax_ins.axhline(r_eff, color="crimson", linestyle="--", lw=1.1, zorder=2)
        ax_ins.set_xlim(t_lo, t_hi)
        ax_ins.set_ylim(y_lo, y_hi)
        ax_ins.tick_params(axis="both", labelsize=6.8, pad=1.5)
        ax_ins.grid(True, linestyle=":", alpha=0.5)
        for spine in ax_ins.spines.values():
            spine.set_edgecolor("gray")
            spine.set_linewidth(0.8)
        ax2.indicate_inset_zoom(ax_ins, edgecolor="dimgray", alpha=0.75, lw=0.8)

    ax2.set_xlabel("Tempo (s)")
    ax2.set_ylabel("Distância (m)")
    ax2.text(0.01, 0.94, "(b)", transform=ax2.transAxes, weight="bold", va="top")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3, frameon=True, fontsize=7.9)

    if SHOW_TITLES:
        fig.suptitle("Evolução Temporal do Enlace LoRa e das Distâncias de Segurança (PSO)", y=1.08)

    fig.align_ylabels((ax1, ax2))
    save_figure(fig, "fig3_serie_temporal_rssi_seguranca")

    mask_post = t >= 10.0
    if np.any(mask_post):
        d_min_post = float(min(np.min(logs["dist_rs"][mask_post]), np.min(logs["dist_rb"][mask_post])))
        post_info = f" | d_min (t>=10s) = {d_min_post:.2f} m"
    else:
        post_info = ""
    print(
        f"d_min,Relay = {d_min_global:.2f} m ({d_min_pair}, em t = {t_dmin:.1f} s)"
        f"{post_info} | D_SAFE = {D_SAFE:.1f} m | D_SAFE+2σ = {r_eff:.1f} m"
    )


def main() -> None:
    print(f"RSSI_TH = {RSSI_TH} dBm ({RSSI_TH_SRC}) | D_SAFE = {D_SAFE} m ({D_SAFE_SRC})")
    print(f"SIGMA_GPS = {SIGMA_GPS} m ({SIGMA_GPS_SRC}) | ALPHA_EMA = {ALPHA_EMA} ({ALPHA_EMA_SRC})")
    logs = run_pso_timeseries(seed=cfg.SEED)
    plot_fig3_serie_temporal(logs)


if __name__ == "__main__":
    main()