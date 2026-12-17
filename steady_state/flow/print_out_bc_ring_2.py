import colorama as col
from fenics import *
import importlib
import ufl as ufl

import differential_geometry.boundary.geometry as bgeo
import differential_geometry.manifold.geometry as geo
from input_output import utils as io
import mesh.utils as msh
import switch_problem as swi

rmsh = importlib.import_module(swi.rmsh)
vp = importlib.import_module(swi.vp)

i, j, k, l = ufl.indices(4)

import print_out_solution as prout

print("Check of BCs:")
print(
    f"\t\t<<|v^i - v_r^i|^2>>_[partial Omega r] = {col.Fore.RED}{msh.abs_wrt_measure(sqrt((prout.v_output[i] - vp.v_r[i]) * (prout.v_output[i] - vp.v_r[i])), rmsh.ds_r):.{io.number_of_decimals}e}{col.Style.RESET_ALL}")
print(
    f"\t\t<<(n^i v_i - n^i v_R_i)|^2>>_[partial Omega R] = {col.Fore.RED}{msh.difference_wrt_measure(bgeo.n_circle(prout.omega_output)[i] * geo.g(prout.omega_output)[i, j] * prout.v_output[j], bgeo.n_circle(prout.omega_output)[i] * geo.g(prout.omega_output)[i, j] * vp.v_R[j], rmsh.ds_R):.{io.number_of_decimals}e}{col.Style.RESET_ALL}")
# print( f"\t\t<<(n_i n_j Pi^[ij])^2>>_[partial Omega R] = {col.Fore.RED}{msh.abs_wrt_measure((bgeo.n_circle( prout.omega_output )[i] * geo.g( prout.omega_output )[i, j] * bgeo.n_circle( prout.omega_output )[k] * geo.g( prout.omega_output )[k, l] * phys.Pi( prout.v_output, w_output, prout.omega_output, prout.sigma_output, rpam.parameters['eta'] )[j, l]), rmsh.ds_R ):.{io.number_of_decimals}e}{col.Style.RESET_ALL}" )

print(
    f"\t\t<<(w - w_R)^2>>_[partial Omega R] = {col.Fore.RED}{msh.difference_wrt_measure(prout.w_output, vp.w_R, rmsh.ds_R):.{io.number_of_decimals}e}{col.Style.RESET_ALL}")

print(
    f"\t\t<<(sigma - sigma_r)^2>>_[partial Omega r] = {col.Fore.RED}{msh.difference_wrt_measure(prout.sigma_output, vp.sigma_R, rmsh.ds_R):.{io.number_of_decimals}e}{col.Style.RESET_ALL}")

print(
    f"\t\t<<(z - phi)^2>>_[partial Omega R] = {col.Fore.RED}{msh.difference_wrt_measure(prout.z_output, vp.z_R, rmsh.ds_R):.{io.number_of_decimals}e}{col.Style.RESET_ALL}")

print(
    f"\t\t<<|\omega_i - omega_r_i |^2>>_[partial Omega r] = {col.Fore.RED}{msh.abs_wrt_measure(sqrt((prout.omega_output[i] - vp.omega_r[i]) * (prout.omega_output[i] - vp.omega_r[i])), rmsh.ds_r):.{io.number_of_decimals}e}{col.Style.RESET_ALL}")
print(
    f"\t\t<<|\omega_i - omega_R_i |^2>>_[partial Omega R] = {col.Fore.RED}{msh.abs_wrt_measure(sqrt((prout.omega_output[i] - vp.omega_R[i]) * (prout.omega_output[i] - vp.omega_R[i])), rmsh.ds_R):.{io.number_of_decimals}e}{col.Style.RESET_ALL}")

print(
    f"\t\t<<[mu - H(omega)]^2>>_[partial Omega] = {col.Fore.RED}{msh.difference_wrt_measure(prout.mu_output, geo.H(prout.omega_output), rmsh.ds):.{io.number_of_decimals}e}{col.Style.RESET_ALL}")


print(
    f"\n\t\t<z>_[partial Omega r] = {col.Fore.YELLOW}{assemble(prout.z_output * rmsh.ds_r) / assemble(Constant(1.0) * rmsh.ds_r)}{col.Style.RESET_ALL}")


import print_out_force_on_boundary_bc_ring
