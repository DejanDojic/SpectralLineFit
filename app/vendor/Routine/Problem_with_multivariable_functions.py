import numpy as np
import sys
import os
from numba import njit
sys.path.append(os.path.abspath("C:\\DD\\Numerical methods"))
import Clear_Terminal


def multi_var_calc(f, params, operation, **kwargs):

    result = {}
    for i in range(len(params)):
        base_params = params.copy()
        def dim(x, i=i, base_params=base_params):
            temp_params = base_params.copy()
            temp_params[i] = x
            return f(*temp_params)
    
        result[f'param_{i}'] = operation(dim, **kwargs)
    return result


if __name__=='__main__':
    from Ridder_Differentiation_Routine import dfridr
    from Romberg_Integration_Routine import romberg

    def funkcija_1(u, t, g):
        return u**2 * t**3 + g**4

    params = [3, 2, 1]
    delta_params = [0.1, 0.2, 0.1]
    operation = dfridr

    for i in range(len(params)):
        results = multi_var_calc(funkcija_1, params, operation, x=params[i], h=0.1)
        for param_name, result in results.items():
            print(f"Result for {param_name}: {result}")
        print('------------')



dictionary = {'one':1, 'two':2, 'three':3}

# for key, value in dictionary.items():
#     print(f'{key}: {value}') 
    
    



# import numpy as np
# import sys
# import os
# from numba import njit
# sys.path.append(os.path.abspath("C:\\DD\\Numerical methods"))
# import Clear_Terminal


# def multi_var_calc(f, params, operation, x_values, **kwargs):
#     """
#     General function to calculate partial derivatives (or any operation) for each x value and its corresponding parameter.
#     """
#     result = {}

#     # Loop over each x value in x_values
#     for j, x in enumerate(x_values):
#         # Determine which parameter to calculate the derivative for
#         i = j % len(params)  # This ensures that each x corresponds to a different parameter
        
#         base_params = params.copy()
        
#         # Create a function for each parameter that only depends on that specific parameter
#         def dim(x, i=i, base_params=base_params):
#             temp_params = base_params.copy()
#             temp_params[i] = x
#             return f(*temp_params)  # Call the function with the modified parameter
        
#         # Calculate the partial derivative or other operation for the given x
#         result[f'param_{i}_x_{x}'] = operation(dim, **kwargs)

#     return result


# if __name__ == '__main__':
#     from Ridder_Differentiation_Routine import dfridr
#     from Romberg_Integration_Routine import romberg

#     # Define the function for which you want to calculate the integral or derivative
#     def funkcija_1(u, t, g):
#         return u**2 * t**3 + g**4  # Example function

#     params = [3, 2, 1]  # Example parameter values
#     x_values = [1, 2, 3]  # Different x values for which we want to calculate only specific derivatives
#     operation = dfridr  # Choose the operation (differentiation in this case)

#     # Perform the operation (differentiation) for each parameter over the given x values
#     results = multi_var_calc(funkcija_1, params, operation, x_values=x_values, h=0.1)  # Derivative with step size h

#     # Print results
#     for param_name, result in results.items():
#         print(f"{param_name}: {result}")
