import numpy as np
import config as cfg


def is_obstructed_by_cylinder(
    p1: np.ndarray,
    p2: np.ndarray,
    center: tuple | np.ndarray,
    radius: float,
    height: float | None = None,
) -> bool:
    """Verifica se o segmento p1->p2 intercepta um obstáculo cilíndrico (exclusivo do ambiente)."""
    p1_xy = np.asarray(p1[:2], dtype=float)
    p2_xy = np.asarray(p2[:2], dtype=float)
    c_xy = np.asarray(center[:2], dtype=float)

    seg = p2_xy - p1_xy
    seg_len_sq = float(np.dot(seg, seg))

    if seg_len_sq == 0.0:
        d_obs = float(np.linalg.norm(c_xy - p1_xy))
        if d_obs >= radius:
            return False
        if height is not None and len(p1) >= 3 and len(p2) >= 3:
            return min(float(p1[2]), float(p2[2])) < height
        return True

    t = float(np.clip(np.dot(c_xy - p1_xy, seg) / seg_len_sq, 0.0, 1.0))
    closest = p1_xy + t * seg
    d_obs = float(np.linalg.norm(c_xy - closest))

    if d_obs >= radius:
        return False

    if height is not None and len(p1) >= 3 and len(p2) >= 3:
        z_at_closest = float(p1[2] + t * (p2[2] - p1[2]))
        return z_at_closest < height

    return True


def compute_obstacle_loss(p_tx: np.ndarray, p_rx: np.ndarray) -> float:
    """Atenuação adicional L_obs(p_i, p_j) imposta pelo obstáculo em condição NLoS."""
    blocked = is_obstructed_by_cylinder(
        p_tx,
        p_rx,
        cfg.OBS_CENTER,
        cfg.OBS_RADIUS,
        getattr(cfg, "OBS_HEIGHT", None),
    )
    return cfg.L_OBS_BASE if blocked else 0.0


def simulate_lora_reception(
    p_tx: np.ndarray, p_rx: np.ndarray, rng: np.random.Generator
) -> tuple[bool, float, float]:
    """Modela P_sig(p_i, p_j), SNR_ij e o corte físico de demodulação LoRa."""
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