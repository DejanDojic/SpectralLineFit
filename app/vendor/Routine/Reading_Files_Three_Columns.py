import numpy as np
import sys
import os
import csv
import matplotlib.pyplot as plt

# Read files that contain two or three columns with a header or without.

def import_data(file_path):

  x_axis = []
  y_axis = []
  dy = []

  with open(file_path, 'r') as rd:
    reading = csv.reader(rd, delimiter='\t')
    for row_number, row in enumerate(reading):
      if row_number == 0:
        try:
          x_axis.append(float(row[0]))
          y_axis.append(float(row[1]))
          try:
            dy.append(float(row[2]))
          except IndexError:
            pass
        except ValueError:
          pass

      else:
        x_axis.append(row[0])
        y_axis.append(row[1])

        try:
          dy.append(row[2])
        except IndexError:
          pass

  x_axis = np.array(x_axis, dtype=float)
  y_axis = np.array(y_axis, dtype=float)

  if len(dy) == 0:
    dy = np.ones(len(x_axis), dtype=float)

  else:
    dy = np.array(dy, dtype=float)

  return x_axis, y_axis, dy

if __name__== '__main__':
  file_path = 'C:\\DD\\Numerical methods\\Fitovanje\\Spectral_line_fit_functions\\Lorentzian\\Generated_Lorentz_Distribution.txt'
  x_axis, y_axis, dy = import_data(file_path)

  plt.plot(x_axis, y_axis)
  plt.show()

