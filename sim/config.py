import numpy as np


SEED = 42
NUM_NODES = 3
T_SIM = 130.0               # Duração da varredura no talhão (s)
DELTA_T = 0.20              # Ciclo LoRa P2P e controle embarcado (s) -> 5 Hz
AREA_MIN = np.array([0.0, 0.0])
AREA_MAX = np.array([1000.0, 1000.0])

POS_BASE = np.array([80.0, 480.0])
POS_RELAY_INIT = np.array([100.0, 500.0])
POS_SCOUT_INIT = np.array([80.0, 480.0])
V_SCOUT = 7.8               # Velocidade do Batedor (m/s)

# Rota de missão
SCOUT_WAYPOINTS = [
    np.array([225.0, 480.0]),
    np.array([245.0, 345.0]),
    np.array([465.0, 345.0]),
    np.array([500.0, 480.0]),
    np.array([740.0, 480.0]),  
    np.array([740.0, 540.0]),
]

P_TX = 14.0                 # Potência TX LoRa (dBm)
G_TX = 2.0                  # Ganho antena TX (dBi)
G_RX = 2.0                  # Ganho antena RX (dBi)
L_D0 = 40.0                 # Perda de referência em d0 = 1 m (dB)
D0 = 1.0                    # Distância de referência (m)
N_PATH_LOSS = 2.6           # Expoente de perda de percurso em área rural aberta
SIGMA_SHADOWING = 3.5       # Desvio padrão do shadowing por folhagem/vento (dB)

# Ruído térmico e sensibilidade LoRa (SF7, BW 125 kHz)
NOISE_FLOOR_DBM = -117.0    # Piso de ruído térmico + figura de ruído (dBm)
SIGMA_SNR = 1.5             # Ruído de medição do SNR (dB)
RSSI_SENS = -115.0          # Limiar de sensibilidade RSSI (dBm)
SNR_LIM = -7.5              # Limiar mínimo de SNR para SF7 (dB)

# Obstáculo cilíndrico / área de obstrução (DESCONHECIDO pelo firmware)
OBS_CENTER = np.array([350.0, 475.0])  # Centro (x, y) da zona de obstrução (m)
OBS_RADIUS = 85.0                      # Raio do obstáculo cilíndrico (m)
OBS_HEIGHT = None                      # Altura (m); None mantém o modelo em 2D
L_OBS_BASE = 30.0                      # Atenuação fixa em NLoS por blindagem metálica e dossel (dB)

KAPPA_SNR = 1.0             # Fator de penalidade do SNR no RSSI_eff (dB/dB)
ALPHA_EMA = 0.40            # Ganho do filtro EMA O(1)
T_TIMEOUT = 15.0            # Janela de retenção para Dead Reckoning (s)
N_EST = 2.6                 # Expoente de perda estimado embarcado
DELTA_NLOS_TH = 5.0         # Limiar de anomalia NLoS para disparo do contorno (dB)

PSO_PARTICLES = 30          # Número de partículas (P)
PSO_ITERS = 25              # Iterações internas por ciclo (M)
R_BUSCA = 220.0             # Raio da janela local de busca das partículas (m)
W_MAX = 0.72                # Inércia inicial amortecida
W_MIN = 0.35                # Inércia final amortecida
C1 = 1.4                    # Coeficiente cognitivo
C2 = 1.4                    # Coeficiente social
V_PART_MAX = 0.15 * R_BUSCA # Saturação de passo das partículas virtuais (m/iter)

# Pesos da Função Objetivo Local Multiobjetivo J(xp)
RSSI_TH = -92.0             # Margem alvo de RSSI para manter ponte multihop (dBm)
D_SAFE = 25.0               # Distância mínima de segurança entre VANTs (m)
SIGMA_GPS = 2.0             # Desvio padrão do erro GNSS (m)

W1_LINK = 4.0               # Peso conectividade (C_link)
W2_SAFE = 50.0              # Peso anticolisão com margem GNSS (C_safe)
W3_MISSION = 0.0002         # Peso residual de retorno nominal (C_mission)
W4_STAB = 0.80              # Peso histerese / estabilidade temporal (C_stab)
W5_NLOS = 65.0              # Peso contorno lateral direcional sob NLoS (C_NLoS)

# Lei de Controle de Velocidade para a Controladora de Voo
R_DEAD = 3.0                # Zona morta de posicionamento (m)
KP_VEL = 0.85               # Ganho proporcional (1/s)
A_MAX = 4.5                 # Aceleração máxima permitida (m/s^2)
V_MAX = 14.0                # Velocidade máxima horizontal do VANT (m/s)