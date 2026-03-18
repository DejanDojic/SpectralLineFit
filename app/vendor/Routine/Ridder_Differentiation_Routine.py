import numpy as np
from numba import njit
import numpy as np
import sys
import os



# @njit
def dfridr(func, x, h):
    ntab = 10                     # Maximum number of rows/columns in the tableau
    con = 1.4                     # Factor to decrease step size each iteration
    con2 = con * con              # Its square, used in extrapolation
    big = 1e30                    # A large number used for initializing error
    safe = 2.0                    # Threshold for early stopping if error worsens
    a = np.zeros((ntab, ntab), dtype=float)   # Create a 2D array (Neville tableau) for extrapolation

    if h == 0.0:
        raise ValueError("h must be nonzero in dfridr.")  # Step size must not be zero

    hh = h
    # Initial central difference approximation for derivative
    a[0, 0] = (func(x + hh) - func(x - hh)) / (2.0 * hh)

    err = big            # Initialize error to a very large value
    ans = a[0, 0]        # Initial answer is the first estimate

    # Loop over decreasing step sizes
    for i in range(1, ntab):
        hh = hh / con        # Reduce step size
        # Central difference at smaller step
        a[0, i] = (func(x + hh) - func(x - hh)) / (2.0 * hh)
        fac = con2       # Used in Richardson extrapolation

        # Neville’s algorithm for polynomial extrapolation
        for j in range(1, i + 1):
            # Extrapolate to higher accuracy using previous entries
            a[j, i] = (a[j - 1, i] * fac - a[j - 1, i - 1]) / (fac - 1.0)
            fac = fac * con2  # Update factor for next order

            # Estimate error by comparing adjacent orders
            errt = max(np.fabs(a[j, i] - a[j - 1, i]),
                       np.fabs(a[j, i] - a[j - 1, i - 1]))

            # If new error is smaller, update result and store best error
            if errt < err:
                err = errt
                ans = a[j, i]

        # Early exit if extrapolation becomes unreliable
        if np.fabs(a[i, i] - a[i - 1, i - 1]) >= safe * err:
            break

    return ans  # Return best estimate of derivative. For the error report just put return ans, err

if __name__ == '__main__':
    # @njit

    def f(x):
        return np.sin(x)

    x = np.pi/2
    h = 0.1
    res = dfridr(f, x, h)

    print(res)