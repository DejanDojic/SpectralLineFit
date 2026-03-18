import numpy as np
import csv
import sys
import os

sys.path.append(os.path.abspath("C:\\DD\\Numerical methods"))
import Clear_Terminal

def import_data_SB(file_path):

  x_axis = []
  y_axis = []
  dy = []

  with open(file_path, 'r') as rd:
    reading = csv.reader(rd, delimiter=""      "")
    for row_number, row in enumerate(reading):
      values = row[0].split()

      x_axis.append(values[0])
      y_axis.append(values[1])

      try:
        dy.append(values[3])
      except: IndexError

  x_axis = np.array(x_axis, dtype=float)
  y_axis = np.array(y_axis, dtype=float)
  
  if len(dy) == 0:
    dy = np.ones(row_number + 1, dtype=float)

  else:
    dy = np.array(dy, dtype=float)

  return x_axis, y_axis, dy



