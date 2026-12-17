'''
this module prints some useful data (mean displacement of the elastic body, pressure at the interface ... ) to monitor the time iteration
'''

import importlib
from fenics import *
import numpy as np 
import os
import ufl as ufl

import differential_geometry.boundary.geometry as bgeo
import differential_geometry.manifold.geometry as geo
import geometry.utils as geo_u
from input_output import utils as io
import physics.elasticity as ela
import mesh_quality as msh_qu
import mesh.utils as msh
import parameters.read.solution as rpam
import runtime_arguments as rarg
import physics.fluid_mechanics as flu
import switch_problem as swi

fi = importlib.import_module(swi.fi)
fsp = importlib.import_module(swi.fsp)
rmsh = importlib.import_module(swi.rmsh)
vp = importlib.import_module(swi.vp)

i, j, k = ufl.indices(3)





def f_fluid():
    return as_tensor(ela.detF(msh.side(fsp.u_n, rmsh.I_sub_mesh_0_0)) * msh.side(bgeo.facet_normal[0], rmsh.I_sub_mesh_0_0)[k] * ela.G(msh.side(fsp.u_n, rmsh.I_sub_mesh_0_1))[k, j] * flu.sigma_ale(msh.side(fsp.v_n, rmsh.I_sub_mesh_0_1), msh.side(fsp.sigma_n, rmsh.I_sub_mesh_0_1), msh.side(fsp.u_n, rmsh.I_sub_mesh_0_1), rpam.parameters['mu_square'])[i, j], (i))

def print_data(step):

    mesh_0_parameters = io.read_parameters_from_csv_file(os.path.join(rarg.args.input_directory, f'mesh_{0}', 'mesh_metadata.csv')) 

    v_n_dummy, _, u_n_dummy, _, _, _, _ = fsp.psi.split( deepcopy=True )

    # compute the shape coordinates displaced with u_n in order to obtain the aspect ratio of the shape in the current configuration
    shape_coordinates = []
    for alpha in range(len(mesh_0_parameters["shape_coordinates"])):
        # run through all coordinates of the nodes of the boundary

        coordinate = mesh_0_parameters["shape_coordinates"][alpha]
        shape_coordinates.append(np.add(coordinate, u_n_dummy(coordinate)).tolist())


    fi.writer_data.writerows([{
        fi.fieldnames_data[0]: \
            step,\
        fi.fieldnames_data[1]: \
            f"{msh.average_wrt_measure(u_n_dummy[1], rmsh.dx_mesh[0]['dx_shape']):.{rpam.parameters['print_out_digits']}e}",\
        fi.fieldnames_data[2]: \
            f"{[msh.average_wrt_measure(fsp.y[i] + u_n_dummy[i], rmsh.dx_mesh[0]['dx_shape']) for i in range(2)]}",\
        fi.fieldnames_data[3]: \
            f"{assemble(ela.detF(u_n_dummy) * rmsh.dx_mesh[0]['dx_shape']):.{rpam.parameters['print_out_digits']}e}",\
        fi.fieldnames_data[4]: \
            f"{msh_qu.quality:.{rpam.parameters['print_out_digits']}e}",\
        fi.fieldnames_data[5]: \
            f"{[assemble(v_n_dummy[i] * ela.detF(u_n_dummy) * rmsh.dx_mesh[0]['dx_shape']) / assemble(ela.detF(u_n_dummy) * rmsh.dx_mesh[0]['dx_shape']) for i in range(len(v_n_dummy))]}",\
        fi.fieldnames_data[6]: \
            f"{msh.average_wrt_measure(geo.ufl_norm(f_fluid()), rmsh.ds_mesh[0]['dS_shape']):.{rpam.parameters['print_out_digits']}e}",\
        fi.fieldnames_data[7]: \
            f"{msh.average_wrt_measure(geo.ufl_norm(vp.f_shape(msh.side(fsp.c_n, rmsh.I_sub_mesh_0_1), msh.average(fsp.u_n), msh.average(fsp.mu_n), msh.side(bgeo.facet_normal[0], rmsh.I_sub_mesh_0_0))), rmsh.ds_mesh[0]['dS_shape']):.{rpam.parameters['print_out_digits']}e}",\
        fi.fieldnames_data[8]: \
            f"{geo_u.aspect_ratio(shape_coordinates) - 1:.{rpam.parameters['print_out_digits']}e}",\
        fi.fieldnames_data[9]: \
            rmsh.lmsh.parameters['c']
        }])

    fi.csvfile_data.flush()
