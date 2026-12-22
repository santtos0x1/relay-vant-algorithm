import numpy as np
import config as cfg

EIRP_MINUS_LD0 = cfg.P_TX + cfg.G_TX + cfg.G_RX - cfg.L_D0
R_SAFE_GNSS = cfg.D_SAFE + 2.0 * cfg.SIGMA_GPS
DV_MAX = cfg.A_MAX * cfg.DELTA_T


class BlindPSOResolver:
    """Controlador PSO Padrão cego com detecção NLoS direcional, histerese e lei de voo."""
    def __init__(self, initial_pos: np.ndarray):
        self.x_target_prev = initial_pos.astype(float).copy()
        self.v_prev = np.zeros(2)
        self.lat_signs: dict[int, float] = {}

    def _evaluate_swarm(
        self,
        positions: np.ndarray,
        p_i: np.ndarray,
        p_nom: np.ndarray,
        active_neighbors: dict[int, tuple[np.ndarray, float, np.ndarray]],
    ) -> np.ndarray:
        """Avalia a função objetivo multiobjetivo J(x_p) para todas as P partículas."""
        c_link = np.zeros(len(positions))
        c_safe = np.zeros(len(positions))
        c_nlos = np.zeros(len(positions))

        for j, (p_hat_j, rssi_ema, vel_j) in active_neighbors.items():
            vec_ij = p_hat_j - p_i
            norm_ij = float(np.linalg.norm(vec_ij))
            d_curr = max(norm_ij, cfg.D0)

            # 3.3 Detecção cega de anomalia NLoS
            rssi_fs = EIRP_MINUS_LD0 - 10.0 * cfg.N_EST * np.log10(d_curr / cfg.D0)
            is_nlos = (rssi_fs - rssi_ema) > cfg.DELTA_NLOS_TH

            dist_raw = np.linalg.norm(positions - p_hat_j, axis=1)
            d_cand = np.maximum(dist_raw, cfg.D0)

            # 3.3 Predição espacial radial e termos C_link / C_safe
            rssi_prev = rssi_ema - 10.0 * cfg.N_EST * np.log10(d_cand / d_curr)
            c_link += np.maximum(0.0, cfg.RSSI_TH - rssi_prev) ** 2
            c_safe += np.maximum(0.0, R_SAFE_GNSS - dist_raw) ** 2

            # 4.2 Contorno lateral direcional reativo C_NLoS
            if is_nlos:
                u_perp = (
                    np.array([-vec_ij[1], vec_ij[0]]) / norm_ij if norm_ij > 1e-6 else np.array([0.0, 1.0])
                )
                if j not in self.lat_signs:
                    if float(np.linalg.norm(vel_j)) > 0.5:
                        proj = float(np.dot(u_perp, -vel_j))
                        self.lat_signs[j] = 1.0 if proj >= 0.0 else -1.0
                    else:
                        self.lat_signs[j] = -1.0

                lat_proj = self.lat_signs[j] * ((positions - p_i) @ u_perp)
                c_nlos -= np.maximum(0.0, lat_proj)
            else:
                self.lat_signs.pop(j, None)

        c_mission = np.sum((positions - p_nom) ** 2, axis=1)
        c_stab = np.sum((positions - self.x_target_prev) ** 2, axis=1)

        return (
            cfg.W1_LINK * c_link
            + cfg.W2_SAFE * c_safe
            + cfg.W3_MISSION * c_mission
            + cfg.W4_STAB * c_stab
            + cfg.W5_NLOS * c_nlos
        )

    def step(
        self,
        p_i: np.ndarray,
        p_nom: np.ndarray,
        active_neighbors: dict[int, tuple[np.ndarray, float, np.ndarray]],
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Executa um ciclo do PSO amortecido e calcula o comando v_i(t) para a controladora."""
        if not active_neighbors:
            # Se não tiver vizinhos, ele fica parado.
            x_target = self.x_target_prev.copy()
        else:
            P, M = cfg.PSO_PARTICLES, cfg.PSO_ITERS
            positions = np.empty((P, 2))
            velocities = np.zeros((P, 2))

            # 4.1 Inicialização com âncora de segurança na partícula p = 0
            positions[0] = p_i
            if P > 1:
                positions[1:] = np.clip(
                    p_i + rng.uniform(-cfg.R_BUSCA, cfg.R_BUSCA, size=(P - 1, 2)),
                    cfg.AREA_MIN,
                    cfg.AREA_MAX,
                )

            p_best = positions.copy()
            p_best_cost = self._evaluate_swarm(positions, p_i, p_nom, active_neighbors)
            g_idx = int(np.argmin(p_best_cost))
            g_best = p_best[g_idx].copy()
            g_best_cost = float(p_best_cost[g_idx])

            # 4.3 Atualização amortecida de inércia, velocidade e posição
            for m in range(M):
                w = cfg.W_MAX - ((cfg.W_MAX - cfg.W_MIN) / M) * m
                r1 = rng.uniform(0.0, 1.0, size=(P, 2))
                r2 = rng.uniform(0.0, 1.0, size=(P, 2))

                velocities = (
                    w * velocities
                    + cfg.C1 * r1 * (p_best - positions)
                    + cfg.C2 * r2 * (g_best - positions)
                )
                step_clipped = np.clip(velocities, -cfg.V_PART_MAX, cfg.V_PART_MAX)
                positions = np.clip(positions + step_clipped, cfg.AREA_MIN, cfg.AREA_MAX)

                costs = self._evaluate_swarm(positions, p_i, p_nom, active_neighbors)
                improved = costs < p_best_cost
                p_best[improved] = positions[improved]
                p_best_cost[improved] = costs[improved]

                min_idx = int(np.argmin(p_best_cost))
                if p_best_cost[min_idx] < g_best_cost:
                    g_best_cost = float(p_best_cost[min_idx])
                    g_best = p_best[min_idx].copy()

            x_target = g_best

        self.x_target_prev = x_target.copy()

        # 4.4 Lei de Controle de Velocidade (Zona Morta + Rampa de Aceleração + Saturação V_max)
        err = x_target - p_i
        v_bruto = np.zeros(2) if float(np.linalg.norm(err)) < cfg.R_DEAD else cfg.KP_VEL * err
        v_k = self.v_prev + np.clip(v_bruto - self.v_prev, -DV_MAX, DV_MAX)

        speed = float(np.linalg.norm(v_k))
        v_cmd = (v_k / speed) * cfg.V_MAX if speed > cfg.V_MAX else v_k
        self.v_prev = v_cmd.copy()
        return x_target, v_cmd
