import numpy as np
import sys
import os

def romberg(f, a, b, tol=1e-10, max_iter=20): # max_iter: maximum number of Romberg levels (rows of the tableau)

    R = np.zeros((max_iter, max_iter), dtype=float)
    
    h = b - a
    R[0, 0] = 0.5 * h * (f(a) + f(b))  # R[0,0] = trapezoidal rule
    
    for i in range(1, max_iter):
        h = h / 2

        # Composite trapezoidal rule: sum at midpoints
        # sum_f = sum(f(a + (2*k - 1)*h) for k in range(1, 2**(i-1) + 1))
        
        # Composite trapezoidal rule: sum on the left points
        sum_f = sum(f(a + k * h) for k in range(1, 2**i, 2))

        R[i, 0] = 0.5 * R[i-1, 0] + h * sum_f

        # Richardson extrapolation
        for k in range(1, i+1):
            R[i, k] = R[i, k-1] + (R[i, k-1] - R[i-1, k-1]) / (4**k - 1)

        # Check relative convergence
        if np.fabs(R[i, i] - R[i-1, i-1]) / max(np.fabs(R[i, i]), 1e-12) < tol:
            return R[i, i]

    print("Warning: Romberg integration did not converge.")
    return R[max_iter-1, max_iter-1]

# OPTIONAL EXAMPLE BLOCK — only runs if script is executed directly
if __name__ == "__main__":
    import math

    def f(x):
        return math.exp(-x**2)

    result = romberg(f, -5, 5)
    print("Integral result:", result)