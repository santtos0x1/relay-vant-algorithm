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
N_SEEDS = 30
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


def run_episode_metrics(use_pso: bool, seed: int) -> dict:
    rng = np.random.default_rng(seed)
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

    for k in range(k_ciclos):
        t_now = k * cfg.DELTA_T

        for rx_node in (relay, scout):
            ok, rssi, snr = simulate_lora_reception(base.pos, rx_node.pos, rng)
            if ok:
                rx_node.on_packet_received(0, base.pos, rssi, snr, t_now)

        n_scout_generated += 1
        direct_ok, rssi_sb, snr_sb = simulate_lora_reception(scout.pos, base.pos, rng)
        if direct_ok:
            n_scout_direct += 1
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
                n_scout_rescued += 1
                rescued_ok = True
                base.on_packet_received(2, relay.relay_buffer_pos, rssi_rb, snr_rb, t_now)

        ok_rs, rssi_rs, snr_rs = simulate_lora_reception(relay.pos, scout.pos, rng)
        if ok_rs:
            scout.on_packet_received(1, relay.pos, rssi_rs, snr_rs, t_now)

        relay.relay_buffer_pos = None

        if not (direct_ok or rescued_ok):
            outage_cycles += 1

        if use_pso:
            active_nbs = relay.get_active_neighbors(t_now)
            _, v_cmd = pso.step(relay.pos, relay.pos_nom, active_nbs, rng)
            relay.vel = v_cmd
        else:
            relay.vel = np.zeros(2)

        prev_relay = relay.pos.copy()
        relay.pos = np.clip(relay.pos + relay.vel * cfg.DELTA_T, cfg.AREA_MIN, cfg.AREA_MAX)
        wp_idx = update_scout_kinematics(scout, wp_idx)
        d_relay += float(np.linalg.norm(relay.pos - prev_relay))

    return {
        "pdr_direto": (n_scout_direct / max(n_scout_generated, 1)) * 100.0,
        "pdr_e2e": ((n_scout_direct + n_scout_rescued) / max(n_scout_generated, 1)) * 100.0,
        "d_relay": d_relay,
        "t_outage": outage_cycles * cfg.DELTA_T,
    }


def plot_fig4_monte_carlo(mc_base: list[dict], mc_pso: list[dict]) -> None:
    metrics = [
        ("pdr_direto", "(a) PDR Direto (%)", "Taxa de entrega (%)"),
        ("pdr_e2e", "(b) PDR Fim-a-Fim / E2E (%)", "Taxa de entrega (%)"),
        ("t_outage", "(c) Tempo de Outage (s)", "Duração (s)"),
        ("d_relay", "(d) Deslocamento do Relay (m)", "Distância total (m)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    rng_jitter = np.random.default_rng(0)

    for ax, (key, subtitle, ylabel) in zip(axes.flat, metrics):
        vals_b = np.array([r[key] for r in mc_base], dtype=float)
        vals_p = np.array([r[key] for r in mc_pso], dtype=float)

        bp = ax.boxplot(
            [vals_b, vals_p],
            positions=[1, 2],
            widths=0.46,
            patch_artist=True,
            showmeans=True,
            meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=5),
            medianprops=dict(color="black", linewidth=1.6),
            whiskerprops=dict(color="dimgray", linewidth=1.1),
            capprops=dict(color="dimgray", linewidth=1.1),
            flierprops=dict(marker="", markersize=0),
        )

        for box_patch, fc, ec in zip(bp["boxes"], ["lightgray", "#b7e4c7"], ["dimgray", "darkgreen"]):
            box_patch.set_facecolor(fc)
            box_patch.set_edgecolor(ec)
            box_patch.set_linewidth(1.4)

        for pos, vals, ec in ((1, vals_b, "dimgray"), (2, vals_p, "darkgreen")):
            jitter = rng_jitter.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(pos + jitter, vals, s=14, c=ec, alpha=0.42, zorder=4)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Baseline\n(sem PSO)", "PSO\nEmbarcado"])
        ax.set_ylabel(ylabel)
        ax.set_title(subtitle, fontsize=9.8, loc="left", pad=6)
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)

        if key in ("pdr_direto", "pdr_e2e"):
            low = max(0.0, float(min(vals_b.min(), vals_p.min())) - 5.0)
            ax.set_ylim(low, 102.0)

    if SHOW_TITLES:
        fig.suptitle(f"Avaliação Estatística de Monte Carlo ({len(mc_pso)} sementes independentes)")

    fig.tight_layout()
    save_figure(fig, "fig4_montecarlo_boxplots")

    print("\n" + "=" * 76)
    print(f"RESUMO MONTE CARLO ({len(mc_pso)} SEMENTES: {cfg.SEED} .. {cfg.SEED + len(mc_pso) - 1})")
    print("=" * 76)
    print(f"{'MÉTRICA':<28} | {'BASELINE (média ± dp)':<21} | {'PSO (média ± dp)':<21}")
    print("-" * 76)
    for key, label, _ in metrics:
        vb = np.array([r[key] for r in mc_base], dtype=float)
        vp = np.array([r[key] for r in mc_pso], dtype=float)
        print(f"{label:<28} | {vb.mean():>7.2f} ± {vb.std(ddof=1):<10.2f} | {vp.mean():>7.2f} ± {vp.std(ddof=1):<10.2f}")
    print("=" * 76)


def main() -> None:
    print(f"Executando Monte Carlo ({N_SEEDS} sementes por método)...")
    mc_base, mc_pso = [], []
    for i in range(N_SEEDS):
        seed_i = int(cfg.SEED) + i
        mc_base.append(run_episode_metrics(use_pso=False, seed=seed_i))
        mc_pso.append(run_episode_metrics(use_pso=True, seed=seed_i))

    plot_fig4_monte_carlo(mc_base, mc_pso)


if __name__ == "__main__":
    main()