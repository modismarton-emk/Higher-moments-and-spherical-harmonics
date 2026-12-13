# Invariant moments and spherical harmonics

import numpy as np
from math import comb, factorial
from scipy.special import binom

# %% Input data
v = np.array([1, 2, 3]) / np.sqrt(14)  # Arbitrary unit vector whose images define the point set
n = 15  # Order of the moment
exp_x = 0  # Exponent of x
exp_y = 0  # Exponent of y
l = n  # Degree of the spherical harmonic
m = 0  # Order of the spherical harmonic
symm = "I"  # 'T', 'O' or 'I'


# %% Spherical harmonics
def Associated_Legendre_Polynomial(l, m, x):
    prefac = (-1) ** abs(m) * 2**l * (1 - x**2) ** (abs(m) / 2)
    Binom = 0
    for k in range(abs(m), l + 1):
        Binom += (
            factorial(k)
            / factorial(k - abs(m))
            * x ** (k - abs(m))
            * comb(l, k)
            * binom((l + k - 1) / 2, l)
        )
    P_l_m = prefac * Binom
    if m < 0:
        P_l_m *= (-1) ** m * factorial(l - m) / factorial(l + m)
    return P_l_m


def Spherical_Harmonic(l, m, phi, Theta):
    prefac = np.sqrt(
        (2 * l + 1) / (4 * np.pi) * factorial(l - m) / factorial(l + m)
    )
    P_l_m = Associated_Legendre_Polynomial(l, m, np.cos(Theta))
    phase = np.exp(1j * m * phi)
    Y_l_m = prefac * P_l_m * phase
    return Y_l_m


def Cart_2_sph(x, y, z):
    R = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(z / R)
    phi = np.atan2(y, x)
    return R, theta, phi


def Sph_2_Cart(R, theta, phi):
    x = R * np.sin(theta) * np.cos(phi)
    y = R * np.sin(theta) * np.sin(phi)
    z = R * np.cos(theta)
    return np.array([x, y, z])


# %% Rodrigues' rotation formula
def Rodrigues(k, alpha):
    # k is the axis of rotation (normalised)
    # alpha is the angle of rotation
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) + np.sin(alpha) * K + (1 - np.cos(alpha)) * (K @ K)
    return R


# %% Generators of the group I (see Altmann & Herzig, 2021)
if symm == "I":

    def Generate_I(RC51, RC31, RC2a):
        Rot_Mat_Cart = [
            np.eye(3),
            RC51,
            np.matmul(np.matmul(np.matmul(RC51, RC51), RC2a), RC31),
            np.matmul(np.matmul(np.matmul(RC51, RC2a), RC31), RC51),
            np.matmul(np.matmul(RC31, RC51), RC2a),
            np.matmul(np.matmul(np.matmul(RC51, RC2a), RC51), RC2a),
            np.matmul(np.matmul(np.matmul(RC2a, RC51), RC2a), RC51),
            np.matmul(np.matmul(RC31, RC51), RC31),
            np.matmul(np.matmul(RC2a, RC51), RC2a),
            np.matmul(np.matmul(RC51, RC31), RC31),
            np.matmul(np.matmul(RC2a, RC31), RC51),
            np.matmul(np.matmul(RC31, RC31), RC51),
            np.matmul(np.matmul(RC51, RC2a), RC31),
            np.matmul(RC51, RC51),
            np.matmul(np.matmul(RC31, RC2a), RC51),
            np.matmul(np.matmul(np.matmul(RC31, RC2a), RC31), RC51),
            np.matmul(np.matmul(RC51, RC31), RC2a),
            np.matmul(np.matmul(np.matmul(RC2a, RC31), RC51), RC31),
            np.matmul(np.matmul(np.matmul(RC31, RC51), RC31), RC2a),
            np.matmul(np.matmul(RC51, RC51), RC51),
            np.matmul(np.matmul(np.matmul(RC2a, RC51), RC51), RC2a),
            np.matmul(
                np.matmul(np.matmul(np.matmul(RC31, RC31), RC2a), RC51), RC2a
            ),
            np.matmul(np.matmul(RC2a, RC51), RC31),
            np.matmul(RC51, RC2a),
            np.matmul(RC2a, RC51),
            RC31,
            np.matmul(RC31, RC2a),
            np.matmul(np.matmul(RC2a, RC31), RC2a),
            np.matmul(RC2a, RC31),
            np.matmul(np.matmul(RC51, RC2a), RC51),
            np.matmul(
                np.matmul(np.matmul(np.matmul(RC31, RC2a), RC51), RC31), RC2a
            ),
            np.matmul(np.matmul(np.matmul(RC2a, RC31), RC2a), RC51),
            np.matmul(np.matmul(np.matmul(RC2a, RC51), RC2a), RC31),
            np.matmul(np.matmul(np.matmul(RC31, RC51), RC2a), RC31),
            np.matmul(np.matmul(np.matmul(RC31, RC2a), RC51), RC2a),
            np.matmul(RC31, RC31),
            np.matmul(np.matmul(RC2a, RC31), RC31),
            np.matmul(np.matmul(RC31, RC2a), RC31),
            np.matmul(np.matmul(RC31, RC31), RC2a),
            np.matmul(np.matmul(np.matmul(RC51, RC2a), RC31), RC2a),
            np.matmul(np.matmul(np.matmul(RC31, RC51), RC2a), RC51),
            np.matmul(np.matmul(RC2a, RC51), RC51),
            np.matmul(np.matmul(RC31, RC51), RC51),
            np.matmul(np.matmul(RC51, RC51), RC31),
            np.matmul(np.matmul(RC51, RC51), RC2a),
            RC2a,
            np.matmul(np.matmul(np.matmul(RC31, RC2a), RC31), RC31),
            np.matmul(np.matmul(np.matmul(RC31, RC31), RC2a), RC31),
            np.matmul(RC31, RC51),
            np.matmul(np.matmul(np.matmul(RC31, RC2a), RC51), RC31),
            np.matmul(np.matmul(np.matmul(RC51, RC31), RC2a), RC51),
            np.matmul(RC51, RC31),
            np.matmul(np.matmul(np.matmul(RC51, RC51), RC31), RC2a),
            np.matmul(np.matmul(np.matmul(RC2a, RC51), RC31), RC31),
            np.matmul(np.matmul(np.matmul(RC2a, RC51), RC31), RC2a),
            np.matmul(np.matmul(np.matmul(RC51, RC31), RC31), RC2a),
            np.matmul(np.matmul(np.matmul(RC2a, RC51), RC51), RC31),
            np.matmul(np.matmul(np.matmul(RC2a, RC31), RC51), RC2a),
            np.matmul(np.matmul(np.matmul(RC31, RC31), RC2a), RC51),
            np.matmul(
                np.matmul(np.matmul(np.matmul(RC31, RC51), RC2a), RC51), RC2a
            ),
        ]
        return Rot_Mat_Cart

    a = 4 / np.sqrt(10 - 2 * np.sqrt(5))
    s = a * (np.sqrt(5) - 1) / 2
    ax_C51 = np.array([s / 2, 0, a / 2])
    ax_C31 = np.array([1 / np.sqrt(3), 1 / np.sqrt(3), 1 / np.sqrt(3)])
    ax_C2a = np.array([1, 0, 0])
    ang_C5 = 2 * np.pi / 5
    ang_C3 = 2 * np.pi / 3
    ang_C2 = np.pi

    C51 = Rodrigues(ax_C51, ang_C5)
    C31 = Rodrigues(ax_C31, ang_C3)
    C2a = Rodrigues(ax_C2a, ang_C2)
    Gen_I = Generate_I(C51, C31, C2a)

    Ims_v = []
    for rot_mat in Gen_I:
        Ims_v.append(rot_mat @ v)

    # A C3 axis is directed along a vector (sin(Theta)cos(phi), sin(Theta)sin(phi), cos(theta))
    num_Theta = 101
    num_phi = 201
    THETA = np.linspace(0, np.pi, num_Theta)
    PHI = np.linspace(0, 2 * np.pi, num_phi)
    PHI, THETA = np.meshgrid(PHI, THETA)
    MOM = np.zeros([num_Theta, num_phi])
    HAR = np.zeros([num_Theta, num_phi], dtype="complex128")
    for i in range(num_Theta):
        for j in range(num_phi):
            ax_C5_act = Sph_2_Cart(1, THETA[i, j], PHI[i, j])
            # Find the Euler angles between C51 and C51_act
            rot_ang = np.atan2(
                np.linalg.norm(np.cross(ax_C51, ax_C5_act)),
                np.dot(ax_C51, ax_C5_act),
            )
            rot_ax = np.cross(ax_C51, ax_C5_act) / np.linalg.norm(
                np.cross(ax_C51, ax_C5_act)
            )
            ax_C3_act = Rodrigues(rot_ax, rot_ang) @ ax_C31
            ax_C2_act = Rodrigues(rot_ax, rot_ang) @ ax_C2a

            C51_act = Rodrigues(ax_C5_act, ang_C5)
            C31_act = Rodrigues(ax_C3_act, ang_C3)
            C2a_act = Rodrigues(ax_C2_act, ang_C2)
            Gen_I_act = Generate_I(C51_act, C31_act, C2a_act)

            v_act = Rodrigues(rot_ax, rot_ang) @ v
            Ims_v_act = []
            for rot_mat in Gen_I_act:
                Ims_v_act.append(rot_mat @ v_act)

            mu = 0
            har = 0
            for p in Ims_v_act:
                mu += (
                    p[0] ** exp_x * p[1] ** exp_y * p[2] ** (n - exp_x - exp_y)
                )
                R, theta, phi = Cart_2_sph(p[0], p[1], p[2])
                har += Spherical_Harmonic(n, 0, phi, theta)
            MOM[i, j] = mu
            HAR[i, j] = har

# %% Generators of the group O (see Altmann & Herzig, 2021)
if symm == "O":

    def Generate_O(C4z, C4x):
        GO = [
            np.eye(3),
            C4x @ C4x,
            C4z @ C4z @ C4x @ C4x,
            C4z @ C4z,
            C4x @ C4z,
            C4x @ C4x @ C4x @ C4z,
            C4z @ C4z @ C4x @ C4x @ C4x @ C4z,
            C4z @ C4z @ C4x @ C4z,
            C4z @ C4x @ C4z @ C4z,
            C4z @ C4z @ C4z @ C4x,
            C4z @ C4z @ C4z @ C4x @ C4z @ C4z,
            C4z @ C4x,
            C4x,
            C4z @ C4z @ C4z @ C4x @ C4z,
            C4z,
            C4x @ C4x @ C4x,
            C4z @ C4x @ C4z @ C4z @ C4z,
            C4z @ C4z @ C4z,
            C4x @ C4x @ C4z,
            C4z @ C4z @ C4x @ C4x @ C4z,
            C4z @ C4x @ C4z,
            C4z @ C4z @ C4x @ C4x @ C4x,
            C4z @ C4z @ C4z @ C4x @ C4z @ C4z @ C4z,
            C4z @ C4z @ C4x,
        ]
        return GO

    ax_C4x = np.array([1, 0, 0])
    ax_C4z = np.array([0, 0, 1])
    ang_C4x = np.pi / 2
    ang_C4z = np.pi / 2

    C4x = Rodrigues(ax_C4x, ang_C4x)
    C4z = Rodrigues(ax_C4z, ang_C4z)
    Gen_O = Generate_O(C4z, C4x)

    Ims_v = []
    for rot_mat in Gen_O:
        Ims_v.append(rot_mat @ v)

    # A C4x axis is directed along a vector (sin(Theta)cos(phi), sin(Theta)sin(phi), cos(theta))
    num_Theta = 101
    num_phi = 201
    THETA = np.linspace(0, np.pi, num_Theta)
    PHI = np.linspace(0, 2 * np.pi, num_phi)
    PHI, THETA = np.meshgrid(PHI, THETA)
    MOM = np.zeros([num_Theta, num_phi])
    HAR = np.zeros([num_Theta, num_phi], dtype="complex128")
    for i in range(num_Theta):
        for j in range(num_phi):
            ax_C4z_act = Sph_2_Cart(1, THETA[i, j], PHI[i, j])
            if np.linalg.norm(ax_C4z_act - ax_C4z) <= 1e-07:
                Gen_O_act = Generate_O(C4z, C4x)
                Ims_v_act = []
                for rot_mat in Gen_O_act:
                    Ims_v_act.append(rot_mat @ v)
                mu = 0
                har = 0
                for p in Ims_v_act:
                    mu += (
                        p[0] ** exp_x
                        * p[1] ** exp_y
                        * p[2] ** (n - exp_x - exp_y)
                    )
                    R, theta, phi = Cart_2_sph(p[0], p[1], p[2])
                    har += Spherical_Harmonic(n, -1, phi, theta)
                MOM[i, j] = mu
                HAR[i, j] = har

            # Find the Euler angles between C4z and C4z_act
            else:
                rot_ang = np.atan2(
                    np.linalg.norm(np.cross(ax_C4z, ax_C4z_act)),
                    np.dot(ax_C4z, ax_C4z_act),
                )
                rot_ax = np.cross(ax_C4z, ax_C4z_act) / np.linalg.norm(
                    np.cross(ax_C4z, ax_C4z_act)
                )
                ax_C4x_act = Rodrigues(rot_ax, rot_ang) @ ax_C4x

                C4z_act = Rodrigues(ax_C4z_act, ang_C4z)
                C4x_act = Rodrigues(ax_C4x_act, ang_C4x)
                Gen_O_act = Generate_O(C4z_act, C4x_act)

                v_act = Rodrigues(rot_ax, rot_ang) @ v
                Ims_v_act = []
                for rot_mat in Gen_O_act:
                    Ims_v_act.append(rot_mat @ v_act)

                mu = 0
                har = 0
                for p in Ims_v_act:
                    mu += (
                        p[0] ** exp_x
                        * p[1] ** exp_y
                        * p[2] ** (n - exp_x - exp_y)
                    )
                    R, theta, phi = Cart_2_sph(p[0], p[1], p[2])
                    har += Spherical_Harmonic(n, -1, phi, theta)
                MOM[i, j] = mu
                HAR[i, j] = har

# %% Generators of the group T (see Altmann & Herzig, 2021)
if symm == "T":

    def Generate_T(C31, C21):
        GT = [
            np.eye(3),
            C31,
            C21 @ C31,
            C21 @ C31 @ C21,
            C31 @ C21,
            C31 @ C31,
            C21 @ C31 @ C21 @ C31,
            C31 @ C21 @ C31,
            C31 @ C21 @ C31 @ C21,
            C21,
            C21 @ C31 @ C21 @ C31 @ C31,
            C31 @ C21 @ C31 @ C31,
        ]
        return GT

    ax_C31 = np.array([1, 1, 1]) / np.sqrt(3)
    ax_C21 = np.array([1, 0, 0])
    ang_C3 = 2 * np.pi / 3
    ang_C2 = np.pi

    C31 = Rodrigues(ax_C31, ang_C3)
    C21 = Rodrigues(ax_C21, ang_C2)
    Gen_T = Generate_T(C31, C21)

    Ims_v = []
    for rot_mat in Gen_T:
        Ims_v.append(rot_mat @ v)

    # A C3 axis is directed along a vector (sin(Theta)cos(phi), sin(Theta)sin(phi), cos(theta))
    num_Theta = 101
    num_phi = 201
    THETA = np.linspace(0, np.pi, num_Theta)
    PHI = np.linspace(0, 2 * np.pi, num_phi)
    PHI, THETA = np.meshgrid(PHI, THETA)
    MOM = np.zeros([num_Theta, num_phi])
    HAR = np.zeros([num_Theta, num_phi], dtype="complex128")
    for i in range(num_Theta):
        for j in range(num_phi):
            ax_C3_act = Sph_2_Cart(1, THETA[i, j], PHI[i, j])
            # Find the Euler angles between C31 and C3_act
            rot_ang = np.atan2(
                np.linalg.norm(np.cross(ax_C31, ax_C3_act)),
                np.dot(ax_C31, ax_C3_act),
            )
            rot_ax = np.cross(ax_C31, ax_C3_act) / np.linalg.norm(
                np.cross(ax_C31, ax_C3_act)
            )
            ax_C2_act = Rodrigues(rot_ax, rot_ang) @ ax_C21

            C31_act = Rodrigues(ax_C3_act, ang_C3)
            C21_act = Rodrigues(ax_C2_act, ang_C2)
            Gen_T_act = Generate_T(C31_act, C21_act)

            v_act = Rodrigues(rot_ax, rot_ang) @ v
            Ims_v_act = []
            for rot_mat in Gen_T_act:
                Ims_v_act.append(rot_mat @ v_act)

            mu = 0
            har = 0
            for p in Ims_v_act:
                mu += (
                    p[0] ** exp_x * p[1] ** exp_y * p[2] ** (n - exp_x - exp_y)
                )
                R, theta, phi = Cart_2_sph(p[0], p[1], p[2])
                har += Spherical_Harmonic(n, -1, phi, theta)
            MOM[i, j] = mu
            HAR[i, j] = har

# %% Plots
import matplotlib.pyplot as plt

plt.close("all")
fig1 = plt.figure()
ax1 = fig1.add_subplot(projection="3d")
ax1.set_xlabel(r"$\varphi$")
ax1.set_ylabel(r"$\theta$")
ax1.set_title(r"Moment $\sum x^iy^jz^{n-i-j}$ if an axis of symmetry is incident with $[\sin\theta\cos\varphi, \sin\theta\sin\varphi, \cos\theta]$")
surf = ax1.plot_surface(PHI, THETA, MOM, cmap="viridis")

plt.show()
