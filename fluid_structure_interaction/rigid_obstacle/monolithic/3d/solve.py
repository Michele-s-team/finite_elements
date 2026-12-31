"""
This code solves for the dynamics of the Navier Stokes equations in 3d, with a rigid obstacle which is pinned on one axis, and can only rotate about it, on a flat manifold with the monolithic scheme, by defining all fields on discontinuous spaces and using the monolithic approach

NOTE: 
    - in the remeshing block, I do not transfer past fields *_n_1 because they are overwritten right after remeshing
    - if 'remesh_stride' is in 'rpam.parameters', remeshing is done every rpam.parameters['remesh_stride'] steps, while if 'mesh_quality_threshold' is in 'rpam.parameters', remeshing is made when mesh quality drops below 'rpam.parameters['mesh_quality_threshold']'

run with:
    rm -r solution; mkdir solution; python3 solve.py [path where to read the mesh] [path where to store the solution]

Examples:

    MESH_PATH="/home/fenics/shared/generate_mesh/3d/box/surface/solution/"; SOLUTION_PATH="/home/fenics/shared/fluid_structure_interaction/rigid_obstacle/monolithic/3d/solution"; rm -rf $SOLUTION_PATH; python3 solve.py box_surface $MESH_PATH $SOLUTION_PATH
"""


import colorama as col
import dolfin
from fenics import *
import gc
import importlib
import numpy as np
import os
import pandas as pd
import pymeshlab
import sys
import time
import trimesh
from trimesh import transformations as tr


# add the path where to find the shared modules
module_path = '/home/fenics/shared/modules'
sys.path.append(module_path)

from calculus import utils as cal
import continuation as cont
from calculus import function as fu
from input_output import utils as io
import mesh.utils as msh
import mesh_quality as msh_qu
import parameters.read.solution as rpam
import runtime_arguments as rarg
import solution_paths as solpath
import switch_problem as swi
import sys
import variational_problem.utils as var_pr

fi = importlib.import_module(swi.fi)

mesh_parameters = io.read_parameters_from_csv_file(os.path.join(rarg.args.input_directory, '../', 'mesh_parameters.csv')) 


# 1. generate the initial mesh
print(f'Generating initial mesh ...')


# 1.1 load the file: here `surface_0` is the surface mesh

surface_0 = trimesh.load(os.path.join(rarg.args.input_directory, '../', 'mesh.obj'), force='mesh')

# 1.2 isotropic remeshing: replaces the surface triangulation with near-equilateral triangles of uniform size

mesh_0_set = pymeshlab.MeshSet()
mesh_0_set.add_mesh(pymeshlab.Mesh(vertex_matrix=surface_0.vertices, face_matrix=surface_0.faces))

# here `mesh_set` is remeshed by building triangles of relative size `triangle_relative_target_length` with respect to the size of the box enclosing `mesh_set`
mesh_0_set.remeshing_isotropic_explicit_remeshing(
    targetlen=pymeshlab.Percentage(100.0 * mesh_parameters['triangle_relative_target_length']),
)

current_mesh_0 = mesh_0_set.current_mesh()
surface_0 = trimesh.Trimesh(vertices=current_mesh_0.vertex_matrix(), faces=current_mesh_0.face_matrix())


# 1.3 obtain the coordinates of the center of mass of the bounding box of `mesh_0`

c_surface_0 = surface_0.vertices.mean(axis=0)

# 1.4 define the translation done according to the translation matrix `T`: translate `mesh_0` in such a way that it has center of mass equal to [center of the box] +  surface_com_offset

T = tr.translation_matrix(
                np.add(np.subtract(np.add(np.multiply(mesh_parameters['L'], 0.5), mesh_parameters['r']), c_surface_0), mesh_parameters['surface_com_offset'])
        )

# 1.5 define the rotation 
R = tr.rotation_matrix(rpam.parameters['theta_0'], mesh_parameters['surface_rotation_axis'],
                       point=mesh_parameters['c'])


# 1.6 translate and rotate the surface, incorporate it into a box, mesh the volumes, and write this into a 3d mesh
msh.generate_box_surface_mesh(surface_0, os.path.join(rarg.args.input_directory, '../'), rarg.args.input_directory, 
                              additional_metadata={'phi': rpam.parameters["theta_0"]},
                              T=T,
                              R=R)

# mesh vertices of initial mesh
data_vertices_0 = pd.read_csv(os.path.join(rarg.args.input_directory, "vertices.csv")).set_index('id')
print(f'data vertices 0 = {data_vertices_0}')

print(f'... done.')


'''
# sys.exit(1)
R_0 = tr.rotation_matrix(2.0, mesh_parameters['surface_rotation_axis'],
                       point=mesh_parameters['c'])

msh.generate_box_surface_mesh(surface_0, os.path.join(rarg.args.input_directory, '../'), rarg.args.input_directory, 
                              additional_metadata={'phi': rpam.parameters["theta_0"]},
                              T=T,
                              R=R_0,
                              data_additional_vertices=data_vertices_0,
                              r_vertices=rpam.parameters['r_vertices'])
sys.exit(1)

'''



dt = rpam.parameters['T'] / rpam.parameters['num_steps']  # time step size

'''
# set the solver parameters here
params = {'nonlinear_solver': 'newton',
          'newton_solver':
              {
                  'linear_solver': 'mumps',
                  'absolute_tolerance': 1e-6,
                  'relative_tolerance': 1e-6,
                #   'maximum_iterations': 1000000,
                #   'relaxation_parameter': 0.95,
              }
          }
'''


params = {
    'nonlinear_solver': 'snes',
    'snes_solver': {
        'method': 'newtonls',
        'linear_solver': 'mumps',
        'line_search': 'bt',
        'absolute_tolerance': 1e-6,
        'relative_tolerance': 1e-6,
        'maximum_iterations': 50,
        'report': True,
    }
}

PETScOptions.clear()
PETScOptions.set('snes_lag_jacobian', 5)                  # refactorize every 5 Newton iterations...
PETScOptions.set('snes_lag_jacobian_persists', True)      # ...counted across time steps
PETScOptions.set('snes_lag_preconditioner', 5)
PETScOptions.set('snes_lag_preconditioner_persists', True)
PETScOptions.set('snes_monitor')





# first load of modules
import differential_geometry.manifold.geometry as geo
import differential_geometry.boundary.geometry as bgeo
rmsh = importlib.import_module(swi.rmsh)
fsp = importlib.import_module(swi.fsp)
vp = importlib.import_module(swi.vp)
pr_bc = importlib.import_module(swi.prout_bc)
pr_ic = importlib.import_module(swi.prout_ic)
pr_da = importlib.import_module(swi.prout_da)
pr_sol = importlib.import_module(swi.prout_sol)

dolfin.parameters["form_compiler"]["quadrature_degree"] = rpam.parameters['quadrature_degree']

# 2. store metadata

# 2.1 store mesh metadata
mesh_metadata = rmsh.lmsh.parameters.copy()
io.write_parameters_to_csv_file(os.path.join(rarg.args.output_directory, 'mesh_metadata.csv'), mesh_metadata)

# 2.2 store solution metadata
solution_metadata = rpam.parameters.copy()
io.write_parameters_to_csv_file(os.path.join(rarg.args.output_directory, 'solution_metadata.csv'), solution_metadata)


#3. set the initial profiles

#3.1 set from expressions

class v_0_expression(UserExpression):
    def eval(self, values, x):

        values[0] = 0
        values[1] = 0
        values[2] = 0

    def value_shape(self):
        return (3,)


class sigma_0_expression(UserExpression):
    def eval(self, values, x):

        values[0] = 0

    def value_shape(self):
        return (1,)

# 3.1.1 theta_n, omega_n

fsp.theta_0.assign(Constant(rpam.parameters['theta_0']))
fsp.theta_n_1.assign(Constant(rpam.parameters['theta_0']))

fsp.omega_0.assign(Constant(rpam.parameters['omega_0']))
fsp.omega_n_1.assign(Constant(rpam.parameters['omega_0']))


# 3.1.2 v_n, sigma_n

msh.interpolate_dg(fsp.v_0, v_0_expression())
msh.interpolate_dg(fsp.v_n_1, v_0_expression())

msh.interpolate_dg(fsp.sigma_0, sigma_0_expression())

# 3.1.3 u_n, u_dot_n


# assign _0 fields to `psi` so as to make it start from a good initial guess
fsp.assigner.assign(fsp.psi, [fsp.theta_0, fsp.omega_0, fsp.v_0, fsp.sigma_0, fsp.u_0, fsp.u_dot_0])




#4. Time-stepping

print("Starting time iteration ...", flush=True)

t = 0
step = 0
do_remesh = False

# create folder to store the full mesh data and save mesh data at the initial configuration 
os.system(f'mkdir -p {solpath.snapshots_mesh_path}')
os.system(f'cp -r {rarg.args.input_directory} {os.path.join(solpath.snapshots_mesh_path, f"mesh_n_{step}")}')

# build the variational problem the first time
solver = var_pr.build_vp(vp.F, fsp.psi, vp.bcs, fsp.J_psi, parameters=params)


for n in range(rpam.parameters['num_steps']):

    time_start = time.time()

    #4.1 Update current time

    t += dt
    step += 1

    #4.2 solve variational problem

    print('Solving monolithic problem ... ')

    if step <= rpam.parameters['n_hold']:
        
        cont.pressure_scale.assign(Constant(0.0))
    
    elif step <= rpam.parameters['n_hold'] + rpam.parameters['n_ramp']:
    
        cont.pressure_scale.assign(Constant((step - rpam.parameters['n_hold']) / rpam.parameters['n_ramp']))
    
    else:
        cont.pressure_scale.assign(Constant(1.0))
        
    solver.solve()

    print('... done.', flush=True)

 
    #4.3 print BCs, ICs, data such as mesh quality, and decompose the deformation field. Note: print_bcs and print_ics must be before the fields update to print the correct residuals of BCs

    #4.3.1 compute mesh quality
    _, _, _, _, u_n_dummy_mesh_quality, _ = fsp.psi.split( deepcopy=True )
    msh_qu.quality = msh.custom_mesh_quality(msh.deform_mesh(rmsh.lmsh.mesh, u_n_dummy_mesh_quality))

    #4.3.2 compure BCs, ICs and data
    pr_bc.print_bcs(step)
    pr_ic.print_ics(step)
    pr_da.print_data(step)

    
    if msh.remesh(rpam.parameters, step, msh_qu.quality):
        #5. remesh    

        print(f'{col.Fore.CYAN}Remeshing ... {col.Style.RESET_ALL}')

        #5.1 transfer fields

        #5.1.1 Define _old fields that store the last configurations from the last iteration with the previous mesh

        # 5.1.1.1 body
        
        theta_n_old = Function(fsp.Q_theta_n)
        omega_n_old = Function(fsp.Q_omega_n)

        # 5.1.1.2 fluid

        v_n_old = Function(fsp.Q_v_n)
        sigma_n_old = Function(fsp.Q_sigma_n)

        # 5.1.1.3 domain

        u_n_old = Function(fsp.Q_u_n)
        u_dot_n_old = Function(fsp.Q_u_dot_n)


        #5.1.2 Write in the _old fields the configurations form the last iteration with the previous mesh

        #5.1.2.1 unpack the mixed field 
        theta_n_dummy, omega_n_dummy, v_n_dummy, sigma_n_dummy, u_n_dummy, u_dot_n_dummy = fsp.psi.split( deepcopy=True )

        # 5.1.2.2 write

        # 5.1.2.1 body

        theta_n_old.assign(theta_n_dummy)
        omega_n_old.assign(omega_n_dummy)

        # 5.1.2.2 body

        v_n_old.assign(v_n_dummy)
        sigma_n_old.assign(sigma_n_dummy)

        # 5.1.2.3 domain

        u_n_old.assign(u_n_dummy)
        u_dot_n_old.assign(u_dot_n_dummy)


        #5.1.1.2.4 store the measure and marker function of the old mesh (the reference keeps the old MeshFunction and its mesh alive through the module reloads)
        dx_old = rmsh.dx
        cf_old = rmsh.cf

         
        #5.2 rotate the polygon for the reference configuration
        
        # 5.2.1 obtain the angle of the body in the new reference configuration, `theta_ref`, by averaging `theta_n` over the whole mesh (`theta_n` is constant over the mesh)
        theta_ref = msh.average_wrt_measure(fsp.theta_n, rmsh.dx)

        # 5.2.2 build the rotation matrix corresponding to a rotation by `theta_ref` about `mesh_parameters['c']` with rotation axis mesh_parameters['surface_rotation_axis]``
        R = tr.rotation_matrix(theta_ref, mesh_parameters['surface_rotation_axis'],
                            point=mesh_parameters['c'])
    
        # 5.2.3 translate the surface with `T`, rotate it with `R` incorporate it in the box, mesh the volumes, and write this into a 3d mesh
        msh.generate_box_surface_mesh(
            surface_0, os.path.join(rarg.args.input_directory, '../'), rarg.args.input_directory,
            additional_metadata={'phi': theta_ref},
            T=T,
            R=R,
            data_additional_vertices=data_vertices_0,
            r_vertices=rpam.parameters['r_vertices']
            )

        # 5.2.4 save the full mesh data
        os.system(f'cp -r {rarg.args.input_directory} {os.path.join(solpath.snapshots_mesh_path, f"mesh_n_{step}")}')


        #5.3 reload modules so everything is updated according to the mesh change

        # ----- WARNING : FROM THIS LINE ON, FIELDS RELATIVE TO THE OLD MESH SET UP WILL BE OVERWRITTEN -----
        importlib.reload(geo)
        importlib.reload(rmsh.lmsh)
        importlib.reload(bgeo)
        rmsh = importlib.reload(rmsh)
        fsp = importlib.reload(fsp)
        vp = importlib.reload(importlib.import_module(swi.vp))  
        pr_bc = importlib.reload(pr_bc)
        pr_ic = importlib.reload(pr_ic)
        pr_da = importlib.reload(pr_da)
        pr_sol = importlib.reload(pr_sol)

        #5.3.1 re-build the variational problem
        solver = var_pr.build_vp(vp.F, fsp.psi, vp.bcs, fsp.J_psi, parameters=params)

        #5.4 transfer the values stored in the _old fields to the fields defined on the new mesh


        # 5.4.1 body: there the fields `theta` and `omega` are constant across the mesh, so I simply transfer them with 

        fsp.theta_0.assign(Constant(msh.average_wrt_measure(theta_n_old, dx_old)))
        fsp.omega_0.assign(Constant(msh.average_wrt_measure(omega_n_old, dx_old)))

        # 5.4.2: fluid

        msh.transfer_dg(v_n_old, fsp.v_0, u_n_old, cf_old, rmsh.cf)
        msh.transfer_dg(sigma_n_old, fsp.sigma_0, u_n_old, cf_old, rmsh.cf)


        # 5.4.3: domain

        fsp.u_0.assign(Constant((0, 0, 0)))
        msh.transfer_dg(u_dot_n_old, fsp.u_dot_0, u_n_old, cf_old, rmsh.cf)

        fsp.assigner.assign(fsp.psi, [fsp.theta_0, fsp.omega_0, fsp.v_0, fsp.sigma_0, fsp.u_0, fsp.u_dot_0])

        msh.interpolate_dg(fsp.y, fu.identity_expression(rmsh.lmsh.mesh.topology().dim(), element=fsp.y.ufl_element()))

        #5.4.3 clean up

        del theta_n_old, omega_n_old, v_n_old, sigma_n_old, u_n_old, u_dot_n_old
        gc.collect()


        print(f'{col.Fore.CYAN}... done.{col.Style.RESET_ALL}')


           

    #6. Update fields

    #6.1 unpack the mixed field 
    theta_n_dummy, omega_n_dummy, v_n_dummy, sigma_n_dummy, u_n_dummy, u_dot_n_dummy = fsp.psi.split( deepcopy=True )

    #6.2 update fields

    fsp.theta_n_1.assign(theta_n_dummy)
    fsp.omega_n_1.assign(omega_n_dummy)

    fsp.v_n_1.assign(v_n_dummy)

    fsp.u_n_1.assign(u_n_dummy)
    fsp.u_dot_n_1.assign(u_dot_n_dummy)

    #6.3 clean up
    del theta_n_dummy, omega_n_dummy, v_n_dummy, sigma_n_dummy, u_n_dummy, u_dot_n_dummy, u_n_dummy_mesh_quality

    # 7 print the solution
    if step % rpam.parameters['print_out_stride'] == 0:
        # step is a multiple of rpam.parameters['print_out_stride'] -> print the solution. This is done in order not to produce too many files in the output
        
        pr_sol.print_solution(t, step)

    time_end = time.time()

    print(f"\t{(100.0 * (t / rpam.parameters['T']))} % in {time_end - time_start} s", flush=True)
    

print("... done.", flush=True)

# 8. close files
fi.csvfile_bcs.close()
fi.csvfile_data.close()
fi.csvfile_ics.close()