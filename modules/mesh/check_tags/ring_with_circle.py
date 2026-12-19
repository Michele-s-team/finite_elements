import colorama as col
from fenics import *
import importlib

from calculus import utils as cal
from input_output import utils as io
import mesh.load as lmsh
import mesh.test_function as tf
import mesh.utils as msh
import runtime_arguments as rarg

rmsh = importlib.import_module('mesh.read.2d.ring.circle.ring_circle')

print(f'Module {__file__} called {rmsh.__file__}', flush=True)

integral_exact_dx_r_rho = cal.surface_integral_ring(tf.function_test_integrals, rmsh.lmsh.parameters["r"], rmsh.lmsh.parameters["rho"], rmsh.lmsh.parameters["c_r"][:2])
integral_exact_dx_rho_R = cal.surface_integral_ring(tf.function_test_integrals, rmsh.lmsh.parameters["rho"], rmsh.lmsh.parameters["R"], rmsh.lmsh.parameters["c_r"][:2])

integral_exact_dx = integral_exact_dx_r_rho + integral_exact_dx_rho_R

integral_exact_ds_r = cal.curve_integral_circle(tf.function_test_integrals, rmsh.lmsh.parameters["r"], rmsh.lmsh.parameters["c_r"][:2])
integral_exact_ds_rho = cal.curve_integral_circle(tf.function_test_integrals, rmsh.lmsh.parameters["rho"], rmsh.lmsh.parameters["c_rho"][:2])
integral_exact_ds_R = cal.curve_integral_circle(tf.function_test_integrals, rmsh.lmsh.parameters["R"], rmsh.lmsh.parameters["c_R"][:2])

integral_exact_ds = integral_exact_ds_r + integral_exact_ds_R

integral_exact_dS = cal.curve_integral_dS(rmsh.lmsh.mesh, tf.function_test_integrals)


test_mesh_integral_errors = dict([])

test_mesh_integral_errors['\int f dx_r_rho'] = msh.test_mesh_integral(integral_exact_dx_r_rho, tf.function_test_integrals_fenics, rmsh.dx_r_rho, '\int f dx_r_rho')
test_mesh_integral_errors['\int f dx_rho_R'] = msh.test_mesh_integral(integral_exact_dx_rho_R, tf.function_test_integrals_fenics, rmsh.dx_rho_R, '\int f dx_rho_R')

test_mesh_integral_errors['\int f dx'] = msh.test_mesh_integral(integral_exact_dx, tf.function_test_integrals_fenics, rmsh.dx, '\int f dx')

test_mesh_integral_errors['\int f ds_r'] = msh.test_mesh_integral(integral_exact_ds_r, tf.function_test_integrals_fenics, rmsh.ds_r, '\int f ds_r')
test_mesh_integral_errors['\int f ds_rho'] = msh.test_mesh_integral(integral_exact_ds_rho, tf.function_test_integrals_fenics, rmsh.ds_rho, '\int f ds_rho')
test_mesh_integral_errors['\int f ds_R'] = msh.test_mesh_integral(integral_exact_ds_R, tf.function_test_integrals_fenics, rmsh.ds_R, '\int f ds_R')

test_mesh_integral_errors['\int f ds'] = msh.test_mesh_integral(integral_exact_ds, tf.function_test_integrals_fenics, rmsh.ds, '\int f ds')

test_mesh_integral_errors['\int dS f'] = msh.test_mesh_integral(integral_exact_dS, tf.function_test_integrals_fenics, rmsh.dS, '\int f dS')


# print to file the residuals of the tests of the mesh integrals
io.write_parameters_to_csv_file(io.add_trailing_slash(rarg.args.output_directory) + 'test_integral_errors.csv', test_mesh_integral_errors)

print(f'Maximum relative error of mesh integrals = {col.Fore.RED}{io.max_dictionary(test_mesh_integral_errors):.{io.number_of_decimals}e}{col.Fore.RESET}')
msh.check_mesh_symmetry(lmsh.mesh, rmsh.lmsh.parameters["c_r"][:2])
