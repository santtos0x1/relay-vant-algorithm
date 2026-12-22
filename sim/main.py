from time import sleep
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import config as cfg
from channel import simulate_lora_reception
from lora_network import EmbeddedNode
from pso_resolver import BlindPSOResolver

# Equação de movimentação do drone batedor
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


def run_episode(use_pso: bool, seed: int, realtime: bool = False) -> dict:
    """Executa a simulação com LoRa P2P periódico (opcionalmente com renderização ao vivo)."""
    rng = np.random.default_rng(seed)

    # Determina os nós do simulador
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

    traj_relay = [relay.pos.copy()]
    traj_scout = [scout.pos.copy()]

    if realtime:
        plt.ion()
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.add_patch(
            patches.Circle(
                cfg.OBS_CENTER,
                cfg.OBS_RADIUS,
                linewidth=1.5, edgecolor="crimson", facecolor="salmon", alpha=0.35,
                label="Zona de Atenuação (Desconhecida pelo Relay)"
            )
        )

        ax.scatter(*cfg.POS_BASE, c="black", marker="s", s=100, zorder=6, label="Estação Base (Nó 0)")
        line_scout, = ax.plot([], [], "--", lw=1.6, c="tab:blue", alpha=0.8, label="Trajetória Batedor (Nó 2)")
        line_relay, = ax.plot([], [], "-", lw=2.2, c="tab:green", label="Trajetória Relay PSO (Nó 1)")

        pt_scout = ax.scatter(*scout.pos, c="tab:blue", marker=">", s=95, zorder=7)
        pt_relay = ax.scatter(*relay.pos, c="darkgreen", marker="^", s=105, zorder=7)
        pt_target = ax.scatter(*relay.pos, c="darkorange", marker="x", s=75, linewidths=2.0, zorder=6, label="Alvo PSO (g_best)")

        # Linhas de enlaces RF instantâneos
        link_direct, = ax.plot([], [], "-", lw=1.5, c="dodgerblue", alpha=0.8, label="Enlace Direto (Ativo)")
        link_blocked, = ax.plot([], [], ":", lw=1.4, c="crimson", alpha=0.75, label="Enlace Direto (Bloqueado)")
        link_hop1, = ax.plot([], [], "-", lw=2.0, c="limegreen", alpha=0.95, label="Ponte Relay (Ativa)")
        link_hop2, = ax.plot([], [], "-", lw=2.0, c="limegreen", alpha=0.95)

        hud_text = ax.text(
            0.02, 0.97, "", transform=ax.transAxes, verticalalignment="top",
            fontsize=9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="gray", alpha=0.9)
        )

        ax.set_xlim(50, 840)
        ax.set_ylim(290, 660)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel("Coordenada X (m)")
        ax.set_ylabel("Coordenada Y (m)")
        ax.set_title("Simulação em Tempo Real — Contorno do Batedor e Resgate pelo Relay PSO")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="lower left", fontsize=8, ncol=2)
        plt.tight_layout()

    for k in range(k_ciclos):
        t_now = k * cfg.DELTA_T

        # 1. Difusão Periódica da Estação Base (Nó 0 -> Nós 1 e 2)
        for rx_node in (relay, scout):
            ok, rssi, snr = simulate_lora_reception(base.pos, rx_node.pos, rng)
            if ok:
                rx_node.on_packet_received(0, base.pos, rssi, snr, t_now)

        # 2. Difusão Periódica do Batedor (Nó 2 -> Base e Relay)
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

        # 3. Difusão Periódica do Relay + Store-and-Forward (Nó 1 -> Base e Batedor)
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

        # 4. Execução do PSO Padrão e Controle de Velocidade no Relay
        x_target = relay.pos.copy()
        if use_pso:
            active_nbs = relay.get_active_neighbors(t_now)
            x_target, v_cmd = pso.step(relay.pos, relay.pos_nom, active_nbs, rng)
            relay.vel = v_cmd
        else:
            relay.vel = np.zeros(2)

        # 5. Atualização Cinemática Discreta
        prev_relay = relay.pos.copy()
        relay.pos = np.clip(relay.pos + relay.vel * cfg.DELTA_T, cfg.AREA_MIN, cfg.AREA_MAX)
        wp_idx = update_scout_kinematics(scout, wp_idx)
        d_relay += float(np.linalg.norm(relay.pos - prev_relay))

        traj_relay.append(relay.pos.copy())
        traj_scout.append(scout.pos.copy())

        # Atualização gráfica quadro a quadro
        if realtime and (k % 2 == 0 or k == k_ciclos - 1):
            if not plt.fignum_exists(fig.number):
                realtime = False
                continue

            arr_s = np.array(traj_scout)
            arr_r = np.array(traj_relay)
            line_scout.set_data(arr_s[:, 0], arr_s[:, 1])
            line_relay.set_data(arr_r[:, 0], arr_r[:, 1])

            pt_scout.set_offsets(scout.pos)
            pt_relay.set_offsets(relay.pos)
            pt_target.set_offsets(x_target)

            if direct_ok:
                link_direct.set_data([scout.pos[0], base.pos[0]], [scout.pos[1], base.pos[1]])
                link_blocked.set_data([], [])
            else:
                link_direct.set_data([], [])
                link_blocked.set_data([scout.pos[0], base.pos[0]], [scout.pos[1], base.pos[1]])

            if ok_sr and ok_rb:
                link_hop1.set_data([scout.pos[0], relay.pos[0]], [scout.pos[1], relay.pos[1]])
                link_hop2.set_data([relay.pos[0], base.pos[0]], [relay.pos[1], base.pos[1]])
            else:
                link_hop1.set_data([], [])
                link_hop2.set_data([], [])

            pdr_dir_now = (n_scout_direct / n_scout_generated) * 100.0
            pdr_e2e_now = ((n_scout_direct + n_scout_rescued) / n_scout_generated) * 100.0
            outage_now = outage_cycles * cfg.DELTA_T
            status_link = "DIRETO OK" if direct_ok else ("RESGATE RELAY" if rescued_ok else "OUTAGE")

            hud_text.set_text(
                f"Tempo: {t_now:5.1f}s / {cfg.T_SIM:.0f}s\n"
                f"Enlace Atual:  {status_link}\n"
                f"PDR Direto:    {pdr_dir_now:6.2f}%\n"
                f"PDR E2E (PSO): {pdr_e2e_now:6.2f}%\n"
                f"Outage:        {outage_now:6.2f}s\n"
                f"Dist. Relay:   {d_relay:6.1f}m"
            )
            plt.pause(0.015)

    pdr_direto = (n_scout_direct / max(n_scout_generated, 1)) * 100.0
    pdr_e2e = ((n_scout_direct + n_scout_rescued) / max(n_scout_generated, 1)) * 100.0
    t_outage = outage_cycles * cfg.DELTA_T

    if realtime and plt.fignum_exists(fig.number):
        plt.ioff()
        plt.show()

    return {
        "pdr_direto": pdr_direto,
        "pdr_e2e": pdr_e2e,
        "d_relay": d_relay,
        "t_outage": t_outage,
    }


def main():
    print("Calculando cenário Baseline (sem PSO) em segundo plano...")
    res_base = run_episode(use_pso=False, seed=cfg.SEED, realtime=False)

    print("Iniciando visualização em tempo real do PSO Embarcado...")
    res_pso = run_episode(use_pso=True, seed=cfg.SEED, realtime=True)
    delta_d_extra = res_pso["d_relay"] - res_base["d_relay"]

    print("=" * 65)
    print(f"{'MÉTRICA':<32} | {'BASELINE (SEM PSO)':<14} | {'PSO EMBARCADO':<14}")
    print("=" * 65)
    print(f"{'PDR Direto Batedor->Base (%)':<32} | {res_base['pdr_direto']:>13.2f}% | {res_pso['pdr_direto']:>13.2f}%")
    print(f"{'PDR Fim-a-Fim (E2E) (%)':<32} | {res_base['pdr_e2e']:>13.2f}% | {res_pso['pdr_e2e']:>13.2f}%")
    print(f"{'Tempo de Outage T_outage (s)':<32} | {res_base['t_outage']:>13.2f}s | {res_pso['t_outage']:>13.2f}s")
    print(f"{'Deslocamento Relay D_Relay (m)':<32} | {res_base['d_relay']:>13.2f}m | {res_pso['d_relay']:>13.2f}m")
    print(f"{'Deslocamento Extra ΔD_extra (m)':<32} | {'0.00':>13}m | {delta_d_extra:>13.2f}m")
    print("=" * 65)


if __name__ == "__main__":
    main()