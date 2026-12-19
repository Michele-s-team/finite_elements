import colorama as col
from fenics import *
import importlib
import numpy as np

from calculus import utils as cal
import differential_geometry.manifold.geometry as geo
from input_output import utils as io
import mesh.load as lmsh
import mesh.test_function as tf
import mesh.utils as msh
import runtime_arguments as rarg

rmsh = importlib.import_module('mesh.read.2d.square.ellipse.circle.square_ellipse_circle')

print(f'Module {__file__} called {rmsh.__file__}', flush=True)

integral_exact = [''] * len(lmsh.sub_meshes)

integral_exact[0] = dict([ \
    ('dx', 0), \
    ('ds_circle', 0), \
    ('ds_ellipse', 0), \
    ('dS_I', 0)
    ])

integral_exact[1] = dict([ \
    ('dx', 0), \
    ('ds_l', 0), \
    ('ds_r', 0), \
    ('ds_t', 0), \
    ('ds_b', 0), \
    ('ds_lr', 0), \
    ('ds_tb', 0), \
    ('ds_ellipse', 0), \
    ('ds', 0), \
    ('dS_I', 0)
    ])

# exact surface integrals
integral_exact[0]['dx'] = cal.surface_integral_ellipse(tf.function_test_integrals, rmsh.lmsh.parameters['a'], rmsh.lmsh.parameters['b'], rmsh.lmsh.parameters['c'], 0) \
                          - cal.surface_integral_disk(tf.function_test_integrals, rmsh.lmsh.parameters['r'], rmsh.lmsh.parameters['c'])
integral_exact[1]['dx'] = cal.surface_integral_rectangle(tf.function_test_integrals, [0, 0], [rmsh.lmsh.parameters['L'], rmsh.lmsh.parameters['h']]) \
                          - cal.surface_integral_ellipse(tf.function_test_integrals, rmsh.lmsh.parameters['a'], rmsh.lmsh.parameters['b'], rmsh.lmsh.parameters['c'], 0)
# exact line integrals
# form mesh #0
integral_exact[0]['ds_circle'] = cal.curve_integral_circle(tf.function_test_integrals, rmsh.lmsh.parameters['r'], rmsh.lmsh.parameters['c'][:2])
integral_exact[0]['ds_ellipse'] = cal.curve_integral_ellipse(tf.function_test_integrals, rmsh.lmsh.parameters['a'], rmsh.lmsh.parameters['b'], rmsh.lmsh.parameters['c'][:2])

integral_exact[0]['dS_I'] = cal.curve_integral_dS(rmsh.lmsh.mesh, tf.function_test_integrals, rmsh.sf, rmsh.lmsh.parameters[f"sub_mesh_{0}_id"])


# for mesh #1
integral_exact[1]['ds_l'] = cal.curve_integral_line(tf.function_test_integrals, [0, 0], [0, rmsh.lmsh.parameters["h"]])
integral_exact[1]['ds_r'] = cal.curve_integral_line(tf.function_test_integrals, [rmsh.lmsh.parameters['L'], 0], [rmsh.lmsh.parameters['L'], rmsh.lmsh.parameters["h"]])
integral_exact[1]['ds_t'] = cal.curve_integral_line(tf.function_test_integrals, [0, rmsh.lmsh.parameters['h']], [rmsh.lmsh.parameters['L'], rmsh.lmsh.parameters["h"]])
integral_exact[1]['ds_b'] = cal.curve_integral_line(tf.function_test_integrals, [0, 0], [rmsh.lmsh.parameters['L'], 0])

integral_exact[1]['ds_lr'] = integral_exact[1]['ds_l'] + integral_exact[1]['ds_r']
integral_exact[1]['ds_tb'] = integral_exact[1]['ds_t'] + integral_exact[1]['ds_b']

integral_exact[1]['ds_lrtb'] = integral_exact[1]['ds_lr'] + integral_exact[1]['ds_tb']
integral_exact[1]['ds_ellipse'] = cal.curve_integral_ellipse(tf.function_test_integrals, rmsh.lmsh.parameters['a'], rmsh.lmsh.parameters['b'], rmsh.lmsh.parameters['c'][:2])

integral_exact[1]['ds'] = integral_exact[1]['ds_lrtb'] + integral_exact[1]['ds_ellipse']

integral_exact[1]['dS_I'] = cal.curve_integral_dS(rmsh.lmsh.mesh, tf.function_test_integrals, rmsh.sf, rmsh.lmsh.parameters[f"sub_mesh_{1}_id"])


test_mesh_integral_errors = dict([])

# 1. check mesh integral on the whole mesh

print(f'Check integrals on the whole mesh: ')

test_mesh_integral_errors[f'\int_mesh f dx'] = msh.test_mesh_integral(integral_exact[0]['dx'] + integral_exact[1]['dx'], tf.function_test_integrals_fenics, rmsh.dx, f'\int_mesh f dx')

test_mesh_integral_errors[f'\int f ds_mesh_circle'] = msh.test_mesh_integral(integral_exact[0]['ds_circle'], tf.function_test_integrals_fenics, rmsh.ds_circle, f'\int f ds_mesh_circle')
test_mesh_integral_errors[f'\int f ds_mesh_ellipse'] = msh.test_mesh_integral(integral_exact[0]['ds_ellipse'], tf.function_test_integrals_fenics, rmsh.dS_ellipse, f'\int f ds_mesh_ellipse')

test_mesh_integral_errors[f'\int f ds_mesh_l'] = msh.test_mesh_integral(integral_exact[1]['ds_l'], tf.function_test_integrals_fenics, rmsh.ds_l, f'\int f ds_mesh_l')
test_mesh_integral_errors[f'\int f ds_mesh_r'] = msh.test_mesh_integral(integral_exact[1]['ds_r'], tf.function_test_integrals_fenics, rmsh.ds_r, f'\int f ds_mesh_r')
test_mesh_integral_errors[f'\int f ds_mesh_t'] = msh.test_mesh_integral(integral_exact[1]['ds_t'], tf.function_test_integrals_fenics, rmsh.ds_t, f'\int f ds_mesh_t')
test_mesh_integral_errors[f'\int f ds_mesh_b'] = msh.test_mesh_integral(integral_exact[1]['ds_b'], tf.function_test_integrals_fenics, rmsh.ds_b, f'\int f ds_mesh_b')

test_mesh_integral_errors[f'\int f ds_mesh_lr'] = msh.test_mesh_integral(integral_exact[1]['ds_lr'], tf.function_test_integrals_fenics, rmsh.ds_lr, f'\int f ds_mesh_lr')
test_mesh_integral_errors[f'\int f ds_mesh_tb'] = msh.test_mesh_integral(integral_exact[1]['ds_tb'], tf.function_test_integrals_fenics, rmsh.ds_tb, f'\int f ds_mesh_tb')

test_mesh_integral_errors[f'\int f ds_mesh_lrtb'] = msh.test_mesh_integral(integral_exact[1]['ds_lrtb'], tf.function_test_integrals_fenics, rmsh.ds_lrtb, f'\int f ds_mesh_lrtb')

test_mesh_integral_errors[f'\int_mesh f dS_I_{0}'] = msh.test_mesh_integral(integral_exact[0]['dS_I'], tf.function_test_integrals_fenics, rmsh.dS_I[0], f'\int_mesh f dS_I_{0}')
test_mesh_integral_errors[f'\int_mesh f dS_I_{1}'] = msh.test_mesh_integral(integral_exact[1]['dS_I'], tf.function_test_integrals_fenics, rmsh.dS_I[1], f'\int_mesh f dS_I_{1}')


# 2. check mesh integral in the sub_meshes
print(f'Check integrals on the sub_meshes: ')



# surface integrals
for i in range(len(lmsh.sub_meshes)):
    test_mesh_integral_errors[f'\int_sub_mesh_{i} f dx'] = msh.test_mesh_integral(integral_exact[i]['dx'], tf.function_test_integrals_fenics, rmsh.dx_sub_mesh[i], f'\int_sub_mesh_{i} f dx')

# line intergrals
# for mesh #0
test_mesh_integral_errors[f'\int f ds_sub_mesh_{0}_circle'] = msh.test_mesh_integral(integral_exact[0]['ds_circle'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[0]['ds_circle'], f'\int f ds_sub_mesh_{0}_circle')
test_mesh_integral_errors[f'\int f ds_sub_mesh_{0}_ellipse'] = msh.test_mesh_integral(integral_exact[0]['ds_ellipse'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[0]['ds_ellipse'], f'\int f ds_sub_mesh_{0}_ellipse')

# for mesh #1
test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}_l'] = msh.test_mesh_integral(integral_exact[1]['ds_l'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds_l'], f'\int f ds_sub_mesh_{1}_l')
test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}_r'] = msh.test_mesh_integral(integral_exact[1]['ds_r'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds_r'], f'\int f ds_sub_mesh_{1}_r')
test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}_t'] = msh.test_mesh_integral(integral_exact[1]['ds_t'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds_t'], f'\int f ds_sub_mesh_{1}_t')
test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}_b'] = msh.test_mesh_integral(integral_exact[1]['ds_b'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds_b'], f'\int f ds_sub_mesh_{1}_b')

test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}_lr'] = msh.test_mesh_integral(integral_exact[1]['ds_lr'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds_lr'], f'\int f ds_sub_mesh_{1}_lr')
test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}_tb'] = msh.test_mesh_integral(integral_exact[1]['ds_tb'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds_tb'], f'\int f ds_sub_mesh_{1}_tb')

test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}_lrtb'] = msh.test_mesh_integral(integral_exact[1]['ds_lrtb'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds_lrtb'], f'\int f ds_sub_mesh_{1}_lrtb')
test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}_ellipse'] = msh.test_mesh_integral(integral_exact[1]['ds_ellipse'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds_ellipse'], f'\int f ds_sub_mesh_{1}_ellipse')

test_mesh_integral_errors[f'\int f ds_sub_mesh_{1}'] = msh.test_mesh_integral(integral_exact[1]['ds'], tf.function_test_integrals_fenics, rmsh.ds_sub_mesh[1]['ds'], f'\int f ds_sub_mesh_{1}')

# print to file the residuals of the tests of the mesh integrals
io.write_parameters_to_csv_file(io.add_trailing_slash(rarg.args.output_directory) + 'test_integral_errors.csv', test_mesh_integral_errors)

print(f'Maximum relative error of mesh integrals = {col.Fore.RED}{io.max_dictionary(test_mesh_integral_errors):.{io.number_of_decimals}e}{col.Fore.RESET}')