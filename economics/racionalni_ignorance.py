from future import annotations

import itertools
import numpy as np

# 1. VSTUPY

THETA_SIGMA = np.array([0.015, 0.019, 0.023, 0.026, 0.030], dtype=float)
THETA_ETA = np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=float)
THETA_T = np.array([10, 12, 20, 30, 45], dtype=float) / 60.0
THETA_W = np.array([100, 188, 250, 340, 500], dtype=float)
THETA_Q0 = np.array([0.45, 0.48, 0.51, 0.54, 0.57], dtype=float)
THETA_QBAR = np.array([0.60, 0.65, 0.70, 0.75, 0.80], dtype=float)
THETA_H = np.array([15, 24, 33, 43, 52], dtype=float)
THETA_B = 1e9 * np.array([55, 109, 218, 436, 872], dtype=float)
THETA_ALPHA = np.array([1e-8, 1e-6, 1e-4, 1e-3, 3e-3], dtype=float)
THETA_K = np.array([0.04, 0.05, 0.055, 0.07, 0.09], dtype=float)
THETA_D = np.array([100, 125, 150, 200, 250], dtype=int)

# Fixní vstup základní specifikace.
N = 10.9e6
V = (0.28/63)*5.1e6

# Základní specifikace používá c_travel = 0.
C_TRAVEL = 0.0

# Velikost bloku pro vektorovaný výpočet.
CHUNK_SIZE = 500

# 2. MODELOVÉ FUNKCE

def p_pivot(sigma_tilde: float, eta: float, V: float) -> float:
    return (
        1.0
        / (sigma_tilde * V * np.sqrt(2.0 * np.pi))
        * np.exp(-((1.0 - 2.0 * eta) ** 2) / (8.0 * sigma_tilde**2))
    )


def B_rep(B: float, alpha: float, k: float, D: int, N: float) -> float:
    d = np.arange(1, D + 1, dtype=float)
    social_network_term = np.sum(1.0 / (1.0 + k * d))
    return (
        B / N
        * (
            1.0
            + social_network_term
            + alpha * (N - D - 1.0)
        )
    )


def optimal_t_and_ev(
    K: np.ndarray,
    T: np.ndarray,
    w: np.ndarray,
    q0: np.ndarray,
    qbar: np.ndarray,
    h: np.ndarray,
    c_travel: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:

    delta_q = qbar - q0

    R = 2.0 * K * delta_q * np.log(2.0) / (w * h)

    t_star = np.zeros_like(R, dtype=float)
    mask = R > 1.0
    t_star[mask] = h[mask] * np.log2(R[mask])

    q_star = qbar - delta_q * np.power(2.0, -t_star / h)

    ev_star = (
        K * (2.0 * q_star - 1.0)
        - w * (T + t_star)
        - c_travel
    )

    return t_star, ev_star

# 3. PŘESNÁ ENUMERACE H1

def run_h1() -> dict[str, float | int | str]:

    # Část A: všechny kombinace parametrů pivotality.
    pivot_values = np.array(
        [
            p_pivot(sigma, eta, V)
            for sigma, eta in itertools.product(
                THETA_SIGMA, THETA_ETA
            )
        ],
        dtype=float,
    )

    # Část B: všechny kombinace hodnotové funkce B_i^rep.
    benefit_values = np.array(
        [
            B_rep(B, alpha, k, int(D), N)
            for B, alpha, k, D in itertools.product(
                THETA_B, THETA_ALPHA, THETA_K, THETA_D
            )
        ],
        dtype=float,
    )

    # K = p_pivot * B_i^rep.
    # 5^2 * 5^4 = 15 625 hodnot.
    K_values = (pivot_values[:, None] * benefit_values[None, :]).ravel()

    # Část C: všechny epistemicko-nákladové kombinace.
    # 5^5 = 3 125 kombinací.
    epistemic_cost = np.array(
        list(
            itertools.product(
                THETA_T,
                THETA_W,
                THETA_Q0,
                THETA_QBAR,
                THETA_H,
            )
        ),
        dtype=float,
    )

    T = epistemic_cost[:, 0]
    w = epistemic_cost[:, 1]
    q0 = epistemic_cost[:, 2]
    qbar = epistemic_cost[:, 3]
    h = epistemic_cost[:, 4]

    negative = 0
    zero = 0
    positive = 0
    t_star_positive = 0
    total = 0

    # K zpracováváme po blocích
    for start in range(0, len(K_values), CHUNK_SIZE):
        K_chunk = K_values[start : start + CHUNK_SIZE]

        # Rozměry: (počet K v bloku, 3125).
        K2 = np.broadcast_to(K_chunk[:, None], (len(K_chunk), len(T)))
        T2 = np.broadcast_to(T[None, :], K2.shape)
        w2 = np.broadcast_to(w[None, :], K2.shape)
        q02 = np.broadcast_to(q0[None, :], K2.shape)
        qbar2 = np.broadcast_to(qbar[None, :], K2.shape)
        h2 = np.broadcast_to(h[None, :], K2.shape)

        t_star, ev_star = optimal_t_and_ev(
            K2, T2, w2, q02, qbar2, h2, C_TRAVEL
        )

        negative += int(np.count_nonzero(ev_star < 0.0))
        zero += int(np.count_nonzero(ev_star == 0.0))
        positive += int(np.count_nonzero(ev_star > 0.0))
        t_star_positive += int(np.count_nonzero(t_star > 0.0))
        total += int(ev_star.size)

    S_minus = negative / total
    share_t_positive = t_star_positive / total

    if S_minus > 0.8:
        category = "H1 silně podpořena"
    elif S_minus > 0.6:
        category = "H1 podpořena"
    elif S_minus > 0.4:
        category = "H1 ani podpořena, ani nepodpořena"
    elif S_minus > 0.2:
        category = "H1 nepodpořena"
    else:
        category = "H1 silně nepodpořena"

    return {
        "total": total,
        "negative": negative,
        "zero": zero,
        "positive": positive,
        "S_minus": S_minus,
        "share_t_star_positive": share_t_positive,
        "category": category,
    }

# 4. SPUŠTĚNÍ

if name == "main":
    result = run_h1()

    print(f"Počet specifikací:          {result['total']:,}")
    print(f"EV* > 0:                    {result['positive']:,}")
    print(f"S_-:                        {result['S_minus']:.10f}")
    print(
        "Podíl specifikací s t* > 0: "
        f"{100 * result['share_t_star_positive']:.6f} %"
    )
    print(f"Závěr:                      {result['category']}")

# Sázky
# Michal: 0.76
# Richard: 0.85
