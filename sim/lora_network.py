import numpy as np
import config as cfg


class NeighborState:
    """Estado de enlace e cinemática mantido em O(1) para cada vizinho j."""
    def __init__(self):
        self.has_received = False
        self.rssi_ema = cfg.RSSI_SENS
        self.last_rx_time = -1e9
        self.last_pos = np.zeros(2)
        self.est_vel = np.zeros(2)


class EmbeddedNode:
    """Nó embarcado operando com LoRa P2P periódico"""
    def __init__(self, node_id: int, pos_init: np.ndarray, pos_nom: np.ndarray):
        self.node_id = node_id
        self.pos = pos_init.astype(float).copy()
        self.pos_nom = pos_nom.astype(float).copy()
        self.vel = np.zeros(2)
        
        # Pega os nós vizinhos, sem considerar ele próprio
        self.neighbors = {j: NeighborState() for j in range(cfg.NUM_NODES) if j != node_id}
        self.relay_buffer_pos: np.ndarray | None = None

    def on_packet_received(self, src_id: int, tx_pos: np.ndarray, rssi_raw: float, snr_raw: float, t_now: float):
        """Atualiza RSSI_eff, filtro EMA O(1) e velocidade estimada para Dead Reckoning."""
        nb = self.neighbors[src_id]
        
        # Seção 3.1
        rssi_eff = rssi_raw + min(0.0, cfg.KAPPA_SNR * (snr_raw - cfg.SNR_LIM))

        if not nb.has_received:
            nb.rssi_ema = rssi_eff
            nb.has_received = True
        else:
            # Seção 3.1
            nb.rssi_ema = cfg.ALPHA_EMA * rssi_eff + (1.0 - cfg.ALPHA_EMA) * nb.rssi_ema
            
            dt_rx = t_now - nb.last_rx_time
            if dt_rx > 1e-6:
                # Velocidade média
                nb.est_vel = (tx_pos - nb.last_pos) / dt_rx

        nb.last_pos = tx_pos.copy()
        nb.last_rx_time = t_now

    def get_active_neighbors(self, t_now: float) -> dict[int, tuple[np.ndarray, float, np.ndarray]]:
        """Retorna vizinhos ativos dentro de T_timeout com posição projetada p_hat_j(t) e velocidade."""
        active = {}
        for j, nb in self.neighbors.items():
            dt = t_now - nb.last_rx_time
            if nb.has_received and dt <= cfg.T_TIMEOUT:
                active[j] = (nb.last_pos + nb.est_vel * dt, nb.rssi_ema, nb.est_vel.copy())
        return active
