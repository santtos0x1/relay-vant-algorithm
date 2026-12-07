import numpy as np
import config as cfg


def liang_barsky_intersection_length(p1: np.ndarray, p2: np.ndarray, rect: tuple) -> float:
    """Calcula l_int do segmento p1->p2 dentro da zona de obstrução (exclusivo do ambiente)."""
    xmin, ymin, xmax, ymax = rect
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]

    p = [-dx, dx, -dy, dy]
    q = [p1[0] - xmin, xmax - p1[0], p1[1] - ymin, ymax - p1[1]]

    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0:
            if qi < 0:
                return 0.0
        else:
            t = qi / pi
            if pi < 0:
                u1 = max(u1, t)
            else:
                u2 = min(u2, t)

    if u1 > u2:
        return 0.0

    return (u2 - u1) * float(np.hypot(dx, dy))


def compute_obstacle_loss(p_tx: np.ndarray, p_rx: np.ndarray) -> float:
    """Atenuação adicional L_obs(p_i, p_j) imposta pelo obstáculo."""
    l_int = liang_barsky_intersection_length(p_tx, p_rx, cfg.OBS_RECT)
    return 0.0 if l_int <= 0.0 else (cfg.L_OBS_BASE + cfg.GAMMA_OBS * l_int)


def simulate_lora_reception(
    p_tx: np.ndarray, p_rx: np.ndarray, rng: np.random.Generator
) -> tuple[bool, float, float]:
    """Modela P_sig(p_i, p_j), SNR_ij e o corte físico de demodulação LoRa (Seções 1.1 e 1.2)."""
    d_ij = max(float(np.linalg.norm(p_tx - p_rx)), cfg.D0)
    l_obs = compute_obstacle_loss(p_tx, p_rx)
    x_sigma = float(rng.normal(0.0, cfg.SIGMA_SHADOWING))

    p_sig = (
        cfg.P_TX
        + cfg.G_TX
        + cfg.G_RX
        - cfg.L_D0
        - 10.0 * cfg.N_PATH_LOSS * np.log10(d_ij / cfg.D0)
        - l_obs
        + x_sigma
    )
    snr_raw = (p_sig - cfg.NOISE_FLOOR_DBM) + float(rng.normal(0.0, cfg.SIGMA_SNR))

    packet_lost = (p_sig < cfg.RSSI_SENS) or (snr_raw < cfg.SNR_LIM)
    return (not packet_lost), p_sig, snr_raw
