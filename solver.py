import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
import cv2

import random

from itertools import product

IMG_PATH = "SOME_IMG.jpg"

TAU = 10e-4

NV, NH = 4, 4 

DELTA_X = [0, -1, 0, 1]
DELTA_Y = [1, 0, -1, 0]


def chopp(img, n_v, n_h):
  """
  img: np.array image of shape (H, W, C)
  ret: list of individual images
  """
  height, width = img.shape[0] // n_v, img.shape[1] // n_h

  ret = []
  for i in range(n_v):
    for j in range(n_h):
      ret.append(img[i*height : (i+1)*height, j*width : (j+1)*width])
  return ret

def reconstruct(pieces, n_v, n_h):
  out = []
  for i in range(n_v):
    current = pieces[i * n_h]

    for j in range(1, n_h):
      current = np.hstack((current, pieces[i * n_h + j]))

    out.append(current)
  return np.vstack(out)

def mgc(img1, img2, o):
  img1, img2 = img1.astype(np.int16), img2.astype(np.int16)
  
  if o == 0:
    g_i = img1[0, :] - img1[1, :]
    g_ij_lr = (img2[-2, :] - img1[0, :]).reshape(-1, 1, 3)
  elif o == 1:
    g_i = img1[:, -1] - img1[:, -2]
    g_ij_lr = (img2[:, 1] - img1[:, -1]).reshape(-1, 1, 3)
  elif o == 2:
    g_i = img1[-1, :] - img1[-2, :]
    g_ij_lr = (img2[1, :] - img1[-1, :]).reshape(-1, 1, 3)
  elif o == 3:
    g_i = img1[:, 0] - img1[:, 1]
    g_ij_lr = (img2[:, -2] - img1[:, 0]).reshape(-1, 1, 3)
  else:
    print("Unknown orientation")
    return None

  mu = g_i.mean(axis=0).reshape(1, 3)

  sigma = np.cov(g_i.T) + np.eye(3) * 10e-6
  sigma_inv = np.linalg.inv(sigma)


  mgc = np.sqrt(((g_ij_lr - mu) @ np.linalg.inv(sigma) @ (g_ij_lr - mu).transpose(0, 2, 1))).sum()
  return mgc

def gen_pairwise_match(puzzle):
  U = np.ones((len(puzzle), len(puzzle), 4)) #set(product(range(len(puzzle)), range(len(puzzle)), range(1, 5)))
  D = np.zeros((len(puzzle), len(puzzle), 4))

  for i, j, o in  product(range(len(puzzle)), range(len(puzzle)), range(4)):
    if i == j:
      D[i, j, o] = np.inf
    else:
      score = mgc(puzzle[i], puzzle[j], o)
      D[i, j, o] = score        

  return U, D

def select_A(universe, D):
  masked = np.where(universe == 1, D, np.inf)
  A = np.argmin(masked, axis=1, keepdims=True)

  return A

def compute_weights(A, D):
  weights = []
  for i, matches in enumerate(A):
    for o, j in enumerate(matches):
      min_i = min(D[i, k, o] for k in range(len(A)) if k != i)
      min_j = min(D[k, j, o] for k in range(len(A)) if k != j)

      w_ij = min(min_i, min_j) / D[i, j, o]
      weights.append(w_ij)
  return weights


def solve_LP(A, weights):    
  # build weight vector c = [0 0 w w]
  # we have n pieces with m different adjacencies (m = 4n)
  n = len(A)
  m = len(weights)
  
  c = np.array([0] * n * 2 + weights + weights)

  # build B
  B = np.zeros((m, n))

  for k in range(m):
    i = k // 4
    j = A[i, k % 4]
    B[k, i] = 1
    B[k, j] = -1

  # WARNING check np.eye
  
  A_ub = np.vstack([np.hstack([B, np.zeros((m, n)), -np.eye(m), np.zeros((m, m))]),
                    np.hstack([-B, np.zeros((m, n)), -np.eye(m), np.zeros((m, m))]),
                    np.hstack([np.zeros((m, n)), B, np.zeros((m, m)), -np.eye(m)]),
                    np.hstack([np.zeros((m, n)), -B, np.zeros((m, m)), -np.eye(m)])])



  # compute deltas [b_ub]
  d_x = np.zeros(m)
  d_y = np.zeros(m)

  for k in range(m):
    o = k % 4
    d_x[k] = DELTA_X[o]
    d_y[k] = DELTA_Y[o]

  b_ub = np.hstack([d_x, -d_x, d_y, -d_y])


  # traslation remove by anchoring first piece to 0, 0
  e_a = np.zeros(n)
  e_a[0] = 1

  A_eq = np.vstack([np.hstack([e_a, np.zeros(n), np.zeros(2 * m)]),
                    np.hstack([np.zeros(n), e_a, np.zeros(2 * m)])])

  b_eq = np.zeros(2)

  solution = linprog(c, A_ub=A_ub, b_ub=b_ub)
  x, y = solution.x[:n], solution.x[n:2*n]

  ret = []
  for (x, y) in zip(x, y):
    ret.append([x, y])
      
  return np.array(ret)

def reject(U, A, x, y):
  for i, matches in enumerate(A):
    for o, j in enumerate(matches):
      if abs(x[i] - x[j] - DELTA_X[o]) > TAU:
         U[i, j, o] = 0
      if abs(y[i] - y[j] - DELTA_Y[o]) > TAU:
         U[i, j, o] = 0
  return U

def solve(puzzle):
  U, D = gen_pairwise_match(puzzle)
  A = select_A(U, D).reshape(-1, 4)

  weights = compute_weights(A, D)

  xy = solve_LP(A, weights)

  old_xy = None
  while not np.array_equal(old_xy, xy):
    U = reject(U, A, xy[:, 0], xy[:, 1])
    A = select_A(U, D).reshape(-1, 4)

    weights = compute_weights(A, D)

    old_xy = xy
    xy = solve_LP(A, weights)
  
  positions = []
  for i, (x, y) in enumerate(xy):
    positions.append((int(x), int(y), i))

  piece_order = sorted(positions, key=lambda x: (x[1], x[0]))
  return [puzzle[i] for _, _, i in piece_order]

if __name__ == "__main__":
  img = cv2.cvtColor(cv2.imread(IMG_PATH), cv2.COLOR_BGR2RGB)
  puzzle = chopp(img, NV, NH)

  random.shuffle(puzzle)

  rec = reconstruct(puzzle, NV, NH)

  plt.imshow(rec)
  plt.show()

  solution = solve(puzzle)

  rec = reconstruct(solution, NV, NH)

  plt.imshow(rec)
  plt.show()
  




