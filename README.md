# Higher-moments-and-spherical-harmonics
3D moments of T, O or I-symmetric point sets of arbitrary order, implemented in Python. Spherical harmonics of arbitrary degree and order evaluated at the descrete points of the sets.

## Description
This repository contains a numerical approach to the methods presented in the paper ``On rotational invariance of higher-order moments under point group symmetry''.
Possible sets of matrices representing the symmetry operations of groups T, O and I are implemented. As input variables an arbitrary unit vector to be rotated, the order of the moment and the exponents of x and y can be given. For the spherical harmonics, the degree and the order must be provided.
The surface of the unit sphere is discretised with the spherical coordinates phi and theta. A C3, C4 and C5 axis, respectively for the groups T, O and I, respectively is incident with the actual unit vector expressed as (sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta)). A C2, a different C4 and C3 and a C2 axis, respectively, for T, O and I, respectively are needed to construct the whole symmetry group; their relative orientation with the C3, C4 and C5 axis expressed as (sin(theta)*cos(phi), sin(theta)*sin(phi), cos(theta)) is fixed; the moment of the given order and exponents and the sum of the spherical harmonics of the given degree and order for the actual theta and phi are calculated.
A moment is considered invariant, if its value remains unchanged for all theta and phi.
The highest invariant even-order moments: T and O: 2nd; I: 4th. The highest invariant odd-order moments: T: 1st; O: 7th; I: 13th.
A surface plot of the moment as a function of theta and phi is given.

## Requirements
- Math
- NumPy
- SciPy
