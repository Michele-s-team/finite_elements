'''
this module prints some useful data (mean displacement of the elastic body, pressure at the interface ... ) to monitor the time iteration
'''

import importlib
from fenics import *
import ufl

import continuation as cont
import differential_geometry.boundary.geometry as bgeo
import physics.elasticity as ela
import mesh_quality as msh_qu
import mesh.utils as msh
import physics.fluid_mechanics as flu
import parameters.read.solution as rpam
import switch_problem as swi

fi = importlib.import_module(swi.fi)
fsp = importlib.import_module(swi.fsp)
rmsh = importlib.import_module(swi.rmsh)

i, j, k = ufl.indices(3)


def print_data(step):

    theta_n_dummy, omega_n_dummy, v_n_dummy, sigma_n_dummy, u_n_dummy, _  = fsp.psi.split( deepcopy=True )

    n_digits = rpam.parameters['print_out_digits']

    # total force exerted by the fluid on the body
    F = [- assemble(  msh.side(bgeo.facet_normal, rmsh.I_box)[k] * ela.G(msh.side(u_n_dummy, rmsh.I_box))[k, j] * flu.sigma_ale(msh.side(v_n_dummy, rmsh.I_box), msh.side(sigma_n_dummy, rmsh.I_box), msh.side(u_n_dummy, rmsh.I_box), rpam.parameters['mu'])[i, j] * ela.detF(msh.side(u_n_dummy, rmsh.I_box)) * rmsh.dS_surface ) for i in range(3)]

    v_average = [msh.average_wrt_measure(v_n_dummy[i], rmsh.dx_box) for i in range(3)]
    
    fi.writer_data.writerows([{
        fi.fieldnames_data[0]: \
            step,
        fi.fieldnames_data[1]: \
            f"{msh.average_wrt_measure(theta_n_dummy, rmsh.dx):.{n_digits}e}",
        fi.fieldnames_data[2]: \
            f"{msh.average_wrt_measure(omega_n_dummy, rmsh.dx):.{n_digits}e}",
        fi.fieldnames_data[3]: \
            f"{float(cont.pressure_scale):.{n_digits}e}",
        fi.fieldnames_data[4]: \
            f"{msh_qu.quality:.{n_digits}e}",
        fi.fieldnames_data[5]: \
            f"[{','.join(f'{F_i:.{n_digits}e}' for F_i in F)}]",
        fi.fieldnames_data[6]: \
            f"[{','.join(f'{v_average_i:.{n_digits}e}' for v_average_i in v_average)}]"
        }])
    
    fi.csvfile_data.flush()

