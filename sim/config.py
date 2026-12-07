import numpy as np

# ==============================================================================
# 1. CENÁRIO AGRICULTURA DE PRECISÃO (N = 3 NÓS EM CAMADAS FIXAS DE ALTITUDE)
# ==============================================================================
SEED = 42
NUM_NODES = 3
T_SIM = 130.0               # Duração da varredura no talhão (s)
DELTA_T = 0.20              # Ciclo LoRa P2P e controle embarcado (s) -> 5 Hz
AREA_MIN = np.array([0.0, 0.0])
AREA_MAX = np.array([1000.0, 1000.0])

# Unidade Móvel no carreador oeste; Batedor a 30 m e Relay a 50 m de altitude
POS_BASE = np.array([80.0, 480.0])
POS_RELAY_INIT = np.array([100.0, 500.0])
POS_SCOUT_INIT = np.array([80.0, 480.0])
V_SCOUT = 7.8               # Velocidade de mapeamento multiespectral do Batedor (m/s)

# Rota de missão: carreador oeste -> contorno sul dos silos -> talhão leste
SCOUT_WAYPOINTS = [
    np.array([225.0, 480.0]),  # Avanço pelo carreador oeste em visada limpa
    np.array([245.0, 345.0]),  # Desvio pelo carreador sul contornando os silos
    np.array([465.0, 345.0]),  # Travessia ao longo da borda sul do quebra-vento
    np.array([500.0, 480.0]),  # Entrada no talhão leste (enlace direto bloqueado)
    np.array([740.0, 480.0]),  # Primeira linha de varredura fitossanitária
    np.array([740.0, 540.0]),  # Segunda linha de varredura no fundo do talhão
]

# ==============================================================================
# 2. CANAL LORA 915 MHz E SILOS METÁLICOS / QUEBRA-VENTO (APENAS AMBIENTE)
# ==============================================================================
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

# Complexo de silos metálicos + cortina de eucaliptos (DESCONHECIDO pelo firmware)
OBS_RECT = (260.0, 390.0, 440.0, 560.0)
L_OBS_BASE = 30.0           # Atenuação fixa por blindagem metálica e dossel (dB)
GAMMA_OBS = 0.28            # Atenuação interna por metro dentro do complexo (dB/m)

# ==============================================================================
# 3. ESTIMAÇÃO EMBARCADA SEM MAPA (FIRMWARE STM32)
# ==============================================================================
KAPPA_SNR = 1.0             # Fator de penalidade do SNR no RSSI_eff (dB/dB)
ALPHA_EMA = 0.40            # Ganho do filtro EMA O(1)
T_TIMEOUT = 15.0            # Janela de retenção para Dead Reckoning (s)
N_EST = 2.6                 # Expoente de perda estimado embarcado
DELTA_NLOS_TH = 10.0        # Limiar de anomalia NLoS para disparo do contorno (dB)

# ==============================================================================
# 4. PSO PADRÃO AMORTECIDO, FUNÇÃO OBJETIVO E LEI DE CONTROLE DE VOO
# ==============================================================================
PSO_PARTICLES = 30          # Número de partículas (P)
PSO_ITERS = 25              # Iterações internas por ciclo (M)
R_BUSCA = 220.0             # Raio da janela local de busca das partículas (m)
W_MAX = 0.72                # Inércia inicial amortecida
W_MIN = 0.35                # Inércia final amortecida
C1 = 1.4                    # Coeficiente cognitivo
C2 = 1.4                    # Coeficiente social
V_PART_MAX = 0.15 * R_BUSCA # Saturação de passo das partículas virtuais (m/iter)

# Pesos da Função Objetivo Local Multiobjetivo J(x_p)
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
