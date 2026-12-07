from fenics import *
import importlib
import os

import input_output as io
import mesh.utils as msh
import physics.elasticity as ela
import runtime_arguments as rarg
import solution_paths as solpath
import switch_problem as swi

fi = importlib.import_module(swi.fi)
fsp = importlib.import_module(swi.fsp)
rmsh = importlib.import_module(swi.rmsh)




def print_solution(t, step):

    #1 unpack the mixed field 

    theta_n_dummy, omega_n_dummy, v_n_dummy, sigma_n_dummy, u_n_dummy, u_dot_n_dummy = fsp.psi.split( deepcopy=True )

    '''
    #2 write to xdmf files

    fi.xdmffile_v_n.write(v_n_dummy, t)
    fi.xdmffile_sigma_n.write(sigma_n_dummy, t)

    fi.xdmffile_u_n.write(u_n_dummy, t)
    fi.xdmffile_u_dot_n.write(u_dot_n_dummy, t)


    # 3 write snapshots

    # 3.1 reference configuration and deformation fields

    # 3.1.1 body

    io.full_print(theta_n_dummy, 'theta_n_' + str(step), \
                  solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])    
    io.full_print(omega_n_dummy, 'omega_n_' + str(step), \
                  solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])    


    # 3.1.2 fluid

    io.full_print(v_n_dummy, 'v_n_' + str(step), \
                  solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])    
    io.full_print(sigma_n_dummy, 'sigma_n_' + str(step), \
                  solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])

    # 3.1.3 domain

    io.full_print(u_n_dummy, 'u_n_' + str(step), \
                solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])
    io.full_print(u_dot_n_dummy, 'u_dot_n_' + str(step), \
                solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])


    # 3.2 current configuration

    # 3.2.1 deformed

    io.full_print_deformed(v_n_dummy, u_n_dummy, 'v_n_' + str(step), \
                           solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])
    
    io.full_print_deformed(sigma_n_dummy, u_n_dummy, 'sigma_n_' + str(step), \
                           solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])
    
   

    # 3.3 y
    io.full_print(fsp.y, 'y_n_' + str(step), \
                solpath.snapshots_path, solpath.snapshots_h5_path, solpath.snapshots_csv_path, solpath.snapshots_csv_nodal_values_path, rmsh.sf[0])
    


    #4. Write the deformed mesh to file

    # 4.1 write the mesh deformed with u_n
    deformed_mesh = msh.deform_mesh(rmsh.lmsh.mesh[0], u_n_dummy)

    with XDMFFile(solpath.snapshots_path + 'mesh_n_' + str(step) + '.xdmf') as xdmf:
        xdmf.write(deformed_mesh)

    io.print_mesh_vertices_to_csv(deformed_mesh, os.path.join(solpath.snapshots_csv_path, f'vertex_mesh_n_{step}.csv'))
    io.print_mesh_lines_to_csv(deformed_mesh, os.path.join(solpath.snapshots_csv_path, f'line_mesh_n_{step}.csv'))


    # 5 write shape vertices 

    input_path = os.path.join(rarg.args.input_directory, f"mesh_0/boundary_points_id_{rmsh.lmsh.parameters['shape_id']}.csv")
    output_path = os.path.join(rarg.args.output_directory, f"snapshots/csv/boundary_points_id_{rmsh.lmsh.parameters['shape_id']}_n_{step}.csv")
    os.system(f'cp {input_path} {output_path}')

    '''
