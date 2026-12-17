# -*- coding: utf-8 -*-

import sympy as sp


# ======================================单极化观测量的与角度相关的常系数矩阵======================================

theta_alpha_prime = sp.Symbol(r"\theta_{\alpha'}", real=True)
x = sp.cos(theta_alpha_prime)

def P(m):
    """二阶连带勒让德多项式 P_2^m(cos(theta_alpha_prime))。"""
    return sp.assoc_legendre(2, m, x)

# ======================== p 系数 ========================
# p_m = [P_2^m]^2
p2   = P(2) ** 2    # p_2
p1   = P(1) ** 2    # p_1
p0   = P(0) ** 2    # p_0
p_m1 = P(-1) ** 2   # p_{-1}

# ======================== q 系数 ========================
# q_{a,b} = P_2^a P_2^b
q2_m1 = P(2) * P(-1)   # q_{2,-1} = P_2^2 P_2^{-1}
q1_0  = P(1) * P(0)    # q_{1,0}  = P_2^1 P_2^0

q2_1  = P(2) * P(1)    # q_{2,1}  = P_2^2 P_2^1
q0_m1 = P(0) * P(-1)   # q_{0,-1} = P_2^0 P_2^{-1}

q2_0  = P(2) * P(0)    # q_{2,0}  = P_2^2 P_2^0
q1_m1 = P(1) * P(-1)   # q_{1,-1} = P_2^1 P_2^{-1}


# ======================== 9×16 矩阵 M ========================
M = sp.Matrix([
    # 第 1 行 M1
    [
        sp.Rational(5, 8) * p1 + 10 * p0 + sp.Rational(135, 2) * p_m1,
        sp.Rational(5, 6) * p2 + sp.Rational(5, 8) * p1 + sp.Rational(15, 2) * p_m1,
        sp.Rational(5, 12) * p1 + 15 * p0 + 45 * p_m1,
        sp.Rational(5, 24) * p2 + sp.Rational(5, 2) * p1 + 30 * p_m1,
        -sp.Rational(5, 4) * p1 + 45 * p_m1,
        sp.Rational(5, 6) * p2 - sp.Rational(5, 2) * p1 - 30 * p_m1,
        -sp.Rational(5, 12) * sp.sqrt(6) * p1 + 15 * sp.sqrt(6) * p_m1,
        sp.Rational(5, 2) * p1 - 90 * p_m1,
        sp.Rational(5, 12) * sp.sqrt(6) * p1 - 10 * sp.sqrt(6) * p0 + 45 * sp.sqrt(6) * p_m1,
        sp.Rational(5, 6) * sp.sqrt(6) * p1 - 30 * sp.sqrt(6) * p_m1,
        0, 0, 0, 0, 0, 0,
    ],

    # 第 2 行 M2
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -15 * q2_m1 + 5 * q1_0,
        sp.Rational(25, 2) * q2_m1,
        -5 * sp.sqrt(6) * q2_m1 - sp.Rational(5, 2) * sp.sqrt(6) * q1_0,
        sp.Rational(15, 2) * q2_m1 + 10 * q1_0,
        sp.Rational(25, 6) * sp.sqrt(6) * q1_0,
        -sp.Rational(5, 2) * sp.sqrt(6) * q2_m1 + 5 * sp.sqrt(6) * q1_0,
    ],

    # 第 3 行 M3
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -sp.sqrt(5) / 2 * q2_1 - 2 * sp.sqrt(5) * q1_0 - 6 * sp.sqrt(5) * q0_m1,
        -sp.Rational(5, 4) * sp.sqrt(5) * q2_1,
        -sp.sqrt(30) / 6 * q2_1 + sp.sqrt(30) * q1_0 + 3 * sp.sqrt(30) * q0_m1,
        sp.sqrt(5) / 4 * q2_1 - 4 * sp.sqrt(5) * q1_0 - 12 * sp.sqrt(5) * q0_m1,
        -sp.Rational(5, 3) * sp.sqrt(30) * q1_0 + 15 * sp.sqrt(30) * q0_m1,
        -sp.sqrt(30) / 12 * q2_1 - 2 * sp.sqrt(30) * q1_0 - 6 * sp.sqrt(30) * q0_m1,
    ],

    # 第 4 行 M4
    [
        sp.Rational(15, 2) * sp.sqrt(3) * q1_m1,
        -sp.Rational(5, 2) * sp.sqrt(3) * q1_m1,
        5 * sp.sqrt(3) * q1_m1,
        -10 * sp.sqrt(3) * q1_m1,
        -sp.Rational(10, 3) * sp.sqrt(3) * q2_0 - 5 * sp.sqrt(3) * q1_m1,
        10 * sp.sqrt(3) * q1_m1,
        5 * sp.sqrt(2) * q2_0 - 5 * sp.sqrt(2) * q1_m1,
        -sp.Rational(5, 3) * sp.sqrt(3) * q2_0 + 10 * sp.sqrt(3) * q1_m1,
        15 * sp.sqrt(2) * q1_m1,
        sp.Rational(5, 2) * sp.sqrt(2) * q2_0 + 10 * sp.sqrt(2) * q1_m1,
        0, 0, 0, 0, 0, 0,
    ],

    # 第 5 行 M5
    [
        30 * sp.sqrt(3) * q0_m1,
        -sp.Rational(5, 6) * sp.sqrt(3) * q2_1,
        -30 * sp.sqrt(3) * q0_m1,
        sp.Rational(5, 6) * sp.sqrt(3) * q2_1,
        sp.Rational(5, 6) * sp.sqrt(3) * q2_1 + 10 * sp.sqrt(3) * q0_m1,
        sp.Rational(5, 4) * sp.sqrt(3) * q2_1,
        sp.Rational(5, 6) * sp.sqrt(2) * q2_1 - 15 * sp.sqrt(2) * q0_m1,
        sp.Rational(5, 12) * sp.sqrt(3) * q2_1 - 20 * sp.sqrt(3) * q0_m1,
        -15 * sp.sqrt(2) * q0_m1,
        sp.Rational(5, 12) * sp.sqrt(2) * q2_1 + 30 * sp.sqrt(2) * q0_m1,
        0, 0, 0, 0, 0, 0,
    ],

    # 第 6 行 M6
    [
        -sp.Rational(5, 8) * p1 - 10 * p0 + sp.Rational(135, 2) * p_m1,
        sp.Rational(5, 6) * p2 - sp.Rational(5, 8) * p1 + sp.Rational(15, 2) * p_m1,
        -sp.Rational(5, 12) * p1 - 15 * p0 + 45 * p_m1,
        sp.Rational(5, 24) * p2 - sp.Rational(5, 2) * p1 + 30 * p_m1,
        sp.Rational(5, 4) * p1 + 45 * p_m1,
        sp.Rational(5, 6) * p2 + sp.Rational(5, 2) * p1 - 30 * p_m1,
        sp.Rational(5, 12) * sp.sqrt(6) * p1 + 15 * sp.sqrt(6) * p_m1,
        -sp.Rational(5, 2) * p1 - 90 * p_m1,
        -sp.Rational(5, 12) * sp.sqrt(6) * p1 + 10 * sp.sqrt(6) * p0 + 45 * sp.sqrt(6) * p_m1,
        -sp.Rational(5, 6) * sp.sqrt(6) * p1 - 30 * sp.sqrt(6) * p_m1,
        0, 0, 0, 0, 0, 0,
    ],

    # 第 7 行 M7
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -15 * sp.sqrt(2) * q2_m1,
        sp.Rational(25, 2) * sp.sqrt(2) * q2_m1,
        -10 * sp.sqrt(3) * q2_m1,
        sp.Rational(15, 2) * sp.sqrt(2) * q2_m1,
        0,
        -5 * sp.sqrt(3) * q2_m1,
    ],

    # 第 8 行 M8
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        sp.Rational(10, 3) * sp.sqrt(3) * q2_0 - 10 * sp.sqrt(3) * q1_m1,
        0,
        -5 * sp.sqrt(2) * q2_0 - 10 * sp.sqrt(2) * q1_m1,
        -sp.Rational(5, 3) * sp.sqrt(3) * q2_0 - 20 * sp.sqrt(3) * q1_m1,
        0,
        -sp.Rational(5, 2) * sp.sqrt(2) * q2_0 + 20 * sp.sqrt(2) * q1_m1,
    ],

    # 第 9 行 M9
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        -sp.sqrt(30) / 6 * q2_1 + sp.sqrt(30) * q1_0 - 2 * sp.sqrt(30) * q0_m1,
        -sp.Rational(5, 12) * sp.sqrt(30) * q2_1,
        -sp.sqrt(5) / 3 * q2_1 - 3 * sp.sqrt(5) * q1_0 + 6 * sp.sqrt(5) * q0_m1,
        sp.sqrt(30) / 12 * q2_1 + 2 * sp.sqrt(30) * q1_0 - 4 * sp.sqrt(30) * q0_m1,
        5 * sp.sqrt(5) * q1_0 + 30 * sp.sqrt(5) * q0_m1,
        -sp.sqrt(5) / 6 * q2_1 + 6 * sp.sqrt(5) * q1_0 - 12 * sp.sqrt(5) * q0_m1,
    ],
])

assert M.shape == (9, 16)

# ======================================单极化观测量矩阵======================================

O1, O2, O3, O4, O5, O6, O7, O8, O9 = sp.symbols(
    "O1 O2 O3 O4 O5 O6 O7 O8 O9", real=True
)

O = sp.Matrix([
    O1,     # O1 = F I8 F†
    O2,     # O2 = F Sigma_y^(1/2) F†
    O3,     # O3 = F Sigma_12^(3/2) F†
    O4,     # O4 = F Gamma_21^(3/2) F†
    O5,     # O5 = F Gamma_23^(3/2) F†
    O6,     # O6 = F Gamma_25^(3/2) F†
    O7,     # O7 = F Omega_32^(3/2) F†
    O8,     # O8 = F Omega_34^(3/2) F†
    O9,     # O9 = F Omega_36^(3/2) F†
])
assert O.shape == (9, 1)

# ======================================跃迁矩阵元双线性乘积矩阵======================================

# b^T = (
#   |K11|^2, |K21|^2, |K13|^2, |K23|^2,
#   Re(K21* K11), Re(K21* K23), Re(K21* K13),
#   Re(K11* K23), Re(K11* K13), Re(K23* K13),
#   Im(K21* K11), Im(K21* K23), Im(K21* K13),
#   Im(K11* K23), Im(K11* K13), Im(K23* K13)
# )

b1, b2, b3, b4 = sp.symbols("b1 b2 b3 b4", real=True)
b5, b6, b7, b8 = sp.symbols("b5 b6 b7 b8", real=True)
b9, b10, b11, b12 = sp.symbols("b9 b10 b11 b12", real=True)
b13, b14, b15, b16 = sp.symbols("b13 b14 b15 b16", real=True)

b = sp.Matrix([
    b1,    # |K11|^2
    b2,    # |K21|^2
    b3,    # |K13|^2
    b4,    # |K23|^2
    b5,    # Re(K21* K11)
    b6,    # Re(K21* K23)
    b7,    # Re(K21* K13)
    b8,    # Re(K11* K23)
    b9,    # Re(K11* K13)
    b10,   # Re(K23* K13)
    b11,   # Im(K21* K11)
    b12,   # Im(K21* K23)
    b13,   # Im(K21* K13)
    b14,   # Im(K11* K23)
    b15,   # Im(K11* K13)
    b16,   # Im(K23* K13)
])

assert b.shape == (16, 1)





if __name__ == "__main__":
    M_num = M.subs({theta_alpha_prime: sp.pi / 4}).evalf(4)

    C = M_num * b

    print(C.shape)

    C = C[0]

    print(C)