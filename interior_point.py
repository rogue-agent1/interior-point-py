#!/usr/bin/env python3
"""Interior point method — log-barrier for LP: min c·x s.t. Ax<=b."""
import math

def interior_point_lp(c, A, b, tol=1e-6, max_iter=100):
    m, n = len(A), len(c)
    # Start from feasible interior point
    x = [0.1]*n  # assuming feasible
    mu = 10.0
    for _ in range(max_iter):
        # Gradient: c - mu * sum(A[i] / (b[i] - A[i]·x))
        grad = list(c)
        for i in range(m):
            slack = b[i] - sum(A[i][j]*x[j] for j in range(n))
            if slack <= 0: slack = 1e-10
            for j in range(n):
                grad[j] -= mu * A[i][j] / slack
        # Add barrier for x >= 0
        for j in range(n):
            if x[j] <= 0: x[j] = 1e-10
            grad[j] -= mu / x[j]
        # Gradient step
        step = 0.01
        x = [x[j] - step * grad[j] for j in range(n)]
        x = [max(1e-10, v) for v in x]
        mu *= 0.9
        if mu < tol: break
    return sum(c[j]*x[j] for j in range(n)), x

def main():
    # min -5x - 4y s.t. x+y<=5, 10x+6y<=45
    val, x = interior_point_lp([-5,-4], [[1,1],[10,6]], [5,45])
    print(f"Optimal ~{-val:.2f}, x=[{x[0]:.2f}, {x[1]:.2f}]")

if __name__ == "__main__": main()
