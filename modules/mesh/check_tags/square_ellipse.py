import colorama as col
from fenics import *
import importlib
import numpy as np

from calculus import utils as cal
from input_output import utils as io
import mesh.utils as msh
import mesh.test_function as tf
import runtime_arguments as rarg

rmsh = importlib.import_module('mesh.read.2d.square.ellipse.square_ellipse')

print(f'Module {__file__} called {rmsh.__file__}', flush=True)


integral_exact_dx = cal.surface_integral_rectangle(tf.function_test_integrals, [0, 0], [rmsh.lmsh.parameters["L"], rmsh.lmsh.parameters["h"]]) - \
                    cal.surface_integral_ellipse(tf.function_test_integrals,
                                                 rmsh.lmsh.parameters["a"], rmsh.lmsh.parameters["b"],
                                                 # the ellipse here is rotated about its focal point by phi, thus its center is the following
                                                 np.add(rmsh.focus, np.dot(cal.R_z(rmsh.lmsh.parameters["phi"]), np.subtract(rmsh.lmsh.parameters["c"], rmsh.focus)))[:2],
                                                 rmsh.lmsh.parameters["phi"])

integral_exact_ds_l = cal.curve_integral_line(tf.function_test_integrals, [0, 0], [0, rmsh.lmsh.parameters["h"]])
integral_exact_ds_r = cal.curve_integral_line(tf.function_test_integrals, [rmsh.lmsh.parameters["L"], 0], [rmsh.lmsh.parameters["L"], rmsh.lmsh.parameters["h"]])
integral_exact_ds_t = cal.curve_integral_line(tf.function_test_integrals, [0, rmsh.lmsh.parameters["h"]], [rmsh.lmsh.parameters["L"], rmsh.lmsh.parameters["h"]])
integral_exact_ds_b = cal.curve_integral_line(tf.function_test_integrals, [0, 0], [rmsh.lmsh.parameters["L"], 0])

integral_exact_ds_ellipse = cal.curve_integral_ellipse(tf.function_test_integrals,
                                                       rmsh.lmsh.parameters["a"], rmsh.lmsh.parameters["b"],
                                                       rmsh.lmsh.parameters["c"][:2],
                                                       phi=rmsh.lmsh.parameters["phi"])

integral_exact_ds_lr = integral_exact_ds_l + integral_exact_ds_r
integral_exact_ds_tb = integral_exact_ds_t + integral_exact_ds_b

integral_exact_ds_square = integral_exact_ds_lr + integral_exact_ds_tb

integral_exact_ds = integral_exact_ds_square + integral_exact_ds_ellipse

integral_exact_dS = cal.curve_integral_dS(rmsh.lmsh.mesh, tf.function_test_integrals)


test_mesh_integral_errors = dict([])

test_mesh_integral_errors['\int f dx'] = msh.test_mesh_integral(integral_exact_dx, tf.function_test_integrals_fenics, rmsh.dx, '\int f dx')

test_mesh_integral_errors['\int f ds_l'] = msh.test_mesh_integral(integral_exact_ds_l, tf.function_test_integrals_fenics, rmsh.ds_l, '\int f ds_l')
test_mesh_integral_errors['\int f ds_r'] = msh.test_mesh_integral(integral_exact_ds_r, tf.function_test_integrals_fenics, rmsh.ds_r, '\int f ds_r')
test_mesh_integral_errors['\int f ds_t'] = msh.test_mesh_integral(integral_exact_ds_t, tf.function_test_integrals_fenics, rmsh.ds_t, '\int f ds_t')
test_mesh_integral_errors['\int f ds_b'] = msh.test_mesh_integral(integral_exact_ds_b, tf.function_test_integrals_fenics, rmsh.ds_b, '\int f ds_b')

test_mesh_integral_errors['\int f ds_lr'] = msh.test_mesh_integral(integral_exact_ds_lr, tf.function_test_integrals_fenics, rmsh.ds_lr, '\int f ds_lr')
test_mesh_integral_errors['\int f ds_tb'] = msh.test_mesh_integral(integral_exact_ds_tb, tf.function_test_integrals_fenics, rmsh.ds_tb, '\int f ds_tb')

test_mesh_integral_errors['\int f ds_square'] = msh.test_mesh_integral(integral_exact_ds_square, tf.function_test_integrals_fenics, rmsh.ds_square, '\int f ds_square')
test_mesh_integral_errors['\int f ds_ellipse'] = msh.test_mesh_integral(integral_exact_ds_ellipse, tf.function_test_integrals_fenics, rmsh.ds_ellipse, '\int f ds_ellipse')

test_mesh_integral_errors['\int f ds_{l + tb + ellipse}'] = msh.test_mesh_integral(integral_exact_ds_l + integral_exact_ds_tb + integral_exact_ds_ellipse, tf.function_test_integrals_fenics, rmsh.ds_l_tb_ellipse, '\int f ds_{l + tb + ellipse}')

test_mesh_integral_errors['\int f ds'] = msh.test_mesh_integral(integral_exact_ds, tf.function_test_integrals_fenics, rmsh.ds, '\int f ds')

test_mesh_integral_errors['\int dS f'] = msh.test_mesh_integral(integral_exact_dS, tf.function_test_integrals_fenics, rmsh.dS, '\int f dS')


# print to file the residuals of the tests of the mesh integrals
io.write_parameters_to_csv_file(io.add_trailing_slash(rarg.args.output_directory) + 'test_integral_errors.csv', test_mesh_integral_errors)

print(f'Maximum relative error of mesh integrals = {col.Fore.RED}{io.max_dictionary(test_mesh_integral_errors):.{io.number_of_decimals}e}{col.Fore.RESET}')