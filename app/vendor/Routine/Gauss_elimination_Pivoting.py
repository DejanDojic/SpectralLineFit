import numpy as np
import sys
import os

def gauss_elimin_pivot(A, b):

    n = len(b)
    
    # Augmented matrix
    Ab = np.hstack([A, b.reshape(-1, 1)])
    
    # Forward elimination with partial pivoting
    for i in range(n):
        # Pivot: Find the row with the maximum element in the current column
        max_row = np.argmax(abs(Ab[i:n, i])) + i
        # Swap rows
        if i != max_row:
            Ab[[i, max_row]] = Ab[[max_row, i]]
        
        # Eliminate the entries below the pivot
        for j in range(i + 1, n):
            factor = Ab[j, i] / Ab[i, i]
            Ab[j, i:] = Ab[j, i:] - factor * Ab[i, i:]
    
    # Back substitution
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (Ab[i, -1] - np.dot(Ab[i, i + 1:n], x[i + 1:n])) / Ab[i, i]
    
    return x

# Test case: Solving Ax = b
if __name__=='__main__':

    A = np.array([[2, 1, -1], 
                [-3, -1, 2], 
                [-2, 1, 2]], dtype=float)

    b = np.array([8, -11, -3], dtype=float)

    A = np.array([[0, -1],
                [1, 1]], dtype=float)

    b = np.array([1, 2], dtype=float)

    # Solve the system
    # x = gauss_elimin_pivot(A, b)

    # Output the solution
    # print(f"Solution: {x}")


    # print(gauss_elimin_pivot(A, b))
