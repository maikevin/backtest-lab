"""Black-Scholes option pricing — pure Python, no external deps."""
import math


def _norm_cdf(x: float) -> float:
    """Standard normal CDF via erf."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-x * x / 2.0) / math.sqrt(2.0 * math.pi)


def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call") -> float:
    """Black-Scholes price for a European option.

    S     — spot price of underlying
    K     — strike price
    T     — time to expiry in YEARS (e.g. 7/365 for weekly)
    r     — risk-free rate (annualized, e.g. 0.05)
    sigma — volatility (annualized, e.g. 0.20 for 20%)
    """
    if T <= 0:
        # Intrinsic value at expiry
        if option_type == "call":
            return max(0.0, S - K)
        return max(0.0, K - S)

    if sigma <= 0:
        # Degenerate: discounted intrinsic
        if option_type == "call":
            return max(0.0, S - K * math.exp(-r * T))
        return max(0.0, K * math.exp(-r * T) - S)

    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "call":
        return S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    else:
        return K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)


def bs_delta(S, K, T, r, sigma, option_type="call"):
    if T <= 0 or sigma <= 0:
        return 1.0 if (option_type == "call" and S > K) else 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return _norm_cdf(d1) if option_type == "call" else _norm_cdf(d1) - 1


def bs_theta_per_day(S, K, T, r, sigma, option_type="call"):
    """Theta in dollars per day."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    first = -(S * _norm_pdf(d1) * sigma) / (2 * math.sqrt(T))
    if option_type == "call":
        second = -r * K * math.exp(-r * T) * _norm_cdf(d2)
    else:
        second = r * K * math.exp(-r * T) * _norm_cdf(-d2)
    return (first + second) / 365.0
