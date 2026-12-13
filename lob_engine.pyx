import numpy as np
cimport numpy as cnp

from libc.math cimport exp, log, sqrt, fabs
from libc.stdlib cimport rand, srand, RAND_MAX

def generate_synthetic_ticks(long n_ticks, double start_price=150.0, double tick_size=0.01,
                            double base_intensity=1.5, double alpha=0.65, double beta=1.8,
                            int session_start_hour=9, int session_end_hour=16):
    cdef cnp.ndarray[cnp.float64_t, ndim=2] out = np.empty((n_ticks, 9), dtype=np.float64)
    cdef double[:, :] v = out
    cdef long i
    cdef double ts = 0.0
    cdef double price = start_price
    cdef int regime = 0
    cdef double lam = base_intensity
    cdef double eff_base = base_intensity
    cdef int hour = 0
    cdef int in_session = 1
    cdef double dt, u, r
    cdef double drift, vol, spread_mult, liq
    cdef double bid, ask, half, spread
    cdef double bid_size, ask_size, obi
    cdef double p_buy, size
    cdef double buy_vol, sell_vol
    cdef double mid_impact
    srand(12345)
    with nogil:
        for i in range(n_ticks):
            hour = <int>((ts / 3600000.0)) % 24
            if session_start_hour < session_end_hour:
                in_session = 1 if (hour >= session_start_hour and hour < session_end_hour) else 0
            else:
                in_session = 1 if (hour >= session_start_hour or hour < session_end_hour) else 0
            if in_session:
                eff_base = base_intensity
            else:
                eff_base = base_intensity * 0.4
            r = rand() / (<double>RAND_MAX)
            if regime == 0:
                if r < 0.0005:
                    regime = 1
                elif r < 0.0010:
                    regime = 2
            elif regime == 1:
                if r < 0.0008:
                    regime = 0
                elif r < 0.0012:
                    regime = 2
            else:
                if r < 0.0010:
                    regime = 0
                elif r < 0.0015:
                    regime = 1

            if regime == 0:
                drift = 0.0
                vol = 0.00008
                spread_mult = 1.0
            elif regime == 1:
                drift = 0.000002
                vol = 0.00012
                spread_mult = 1.15
            else:
                drift = -0.0000003
                vol = 0.00025
                spread_mult = 2.2

            if not in_session:
                spread_mult = spread_mult * 2.0
            u = rand() / (<double>RAND_MAX)
            if u < 1e-12:
                u = 1e-12
            dt = -log(u) / (lam if lam > 1e-9 else 1e-9)
            if dt < 0.0001:
                dt = 0.0001
            if dt > 2.0:
                dt = 2.0
            ts += dt * 1000.0

            lam = eff_base + (lam - eff_base) * exp(-beta * dt)
            if lam < 0.1 * eff_base:
                lam = 0.1 * eff_base
                lam = 0.1

            liq = 1.0 / (1.0 + (lam - eff_base) * 0.6)
            if liq < 0.2:
                liq = 0.2
            bid_size = (100.0 + (50.0 if regime == 1 else 0.0)) * liq * (0.7 + 0.6 * (rand() / (<double>RAND_MAX)))
            ask_size = (100.0 + (50.0 if regime == 2 else 0.0)) * liq * (0.7 + 0.6 * (rand() / (<double>RAND_MAX)))
            if bid_size < 1.0:
                bid_size = 1.0
            if ask_size < 1.0:
                ask_size = 1.0
            obi = (bid_size - ask_size) / (bid_size + ask_size)

            adj_drift = drift + alpha * obi * 0.000001

            spread = tick_size * (1.0 + (2.0 if regime == 2 else 0.0)) * spread_mult * (1.0 + 0.4 * (lam - base_intensity))
            if spread < tick_size:
                spread = tick_size
            half = spread * 0.5

            mid_price = price
            bid = mid_price - half
            ask = mid_price + half

            p_buy = 0.5 + 0.35 * obi
            if regime == 1:
                p_buy += 0.12
            elif regime == 2:
                p_buy -= 0.12
            if p_buy < 0.05:
                p_buy = 0.05
            if p_buy > 0.95:
                p_buy = 0.95

            buy_vol = 0.0
            sell_vol = 0.0
            r = rand() / (<double>RAND_MAX)
            if r < 0.35:
                size = 1.0 + (rand() / (<double>RAND_MAX)) * 5.0
                if rand() / (<double>RAND_MAX) < p_buy:
                    buy_vol = size
                    mid_impact = (size / (bid_size + ask_size)) * price * vol * 1.0
                    price += mid_impact
                    lam += alpha * size
                else:
                    sell_vol = size
                    mid_impact = (size / (bid_size + ask_size)) * price * vol * 1.0
                    price -= mid_impact
                    lam += alpha * size

            # diffusion
            r = rand() / (<double>RAND_MAX)
            price += adj_drift * price * dt + (r - 0.5) * 2.0 * price * vol + 0.000005 * (start_price - price)

            if price < 1.0:
                price = 1.0

            v[i, 0] = ts
            v[i, 1] = bid
            v[i, 2] = ask
            v[i, 3] = price
            v[i, 4] = bid_size
            v[i, 5] = ask_size
            v[i, 6] = buy_vol
            v[i, 7] = sell_vol
            v[i, 8] = <double>regime
    return out
