import csv
import importlib
from fenics import *
import os
import ufl as ufl

import differential_geometry.boundary.geometry as bgeo
import function_spaces as fsp
import mesh.utils as msh
import runtime_arguments as rarg
import switch_problem as swi

rmsh = importlib.import_module(swi.rmsh)
vp = importlib.import_module(swi.vp)


i, j, k, l = ufl.indices( 4 )

# create the path for the csv file if it does not exist
filename_bcs = os.path.join(rarg.args.output_directory, 'bcs.csv')
os.makedirs(os.path.dirname(filename_bcs), exist_ok=True)

csvfile = open(filename_bcs, 'a', newline='' )
fieldnames = [ \
    '<<(profile_v_bar^i - v_bar^i)(profile_v_bar_i - v_bar_i)>>_{le + to + bo + sphere}',\
    '<<(phi - r_iprofile_phi)^2>>_r' ,\
    '<<(n^i  \partial_i phi)^2>>_{le + to + bo + sphere}' \
    ]
writer = csv.DictWriter( csvfile, fieldnames=fieldnames )
writer.writeheader()


# this function prints out the residuals of BCs
def print_bcs():
    # get the solution and write it to file

    # write the residual of natural BCs on step 2 to file
    writer.writerows( [{ \
        fieldnames[0]: \
            (sqrt( assemble( (fsp.v_[i] - vp.v__profile_le[i])  * (fsp.v_[i] - vp.v__profile_le[i]) * rmsh.ds_le ) + assemble( fsp.v_[i] * fsp.v_[i] * (rmsh.ds_tobo + rmsh.ds_frba + rmsh.ds_sphere) ) ) / \
            (assemble( Constant( 1.0 ) * rmsh.ds_le ) \
            + assemble( Constant( 1.0 ) * (rmsh.ds_tobo + rmsh.ds_frba) ) \
            + assemble( Constant( 1.0 ) * rmsh.ds_sphere ) ) ), \
        fieldnames[1]: \
            sqrt( (assemble( (bgeo.facet_normal[i] * (fsp.phi.dx( i ))) ** 2 * rmsh.ds_le ) \
            + assemble( (bgeo.facet_normal[i] * (fsp.phi.dx( i ))) ** 2 * (rmsh.ds_tobo + rmsh.ds_frba) ) \
            + assemble( (bgeo.facet_normal[i] * (fsp.phi.dx( i ))) ** 2 * rmsh.ds_sphere )) \
            / (assemble( Constant( 1.0 ) * rmsh.ds_le ) \
                        + assemble( Constant( 1.0 ) * (rmsh.ds_tobo + rmsh.ds_frba) ) \
                        + assemble( Constant( 1.0 ) * rmsh.ds_sphere ) ) ), \
        fieldnames[2]: \
            msh.average_wrt_measure(sqrt(fsp.phi**2), rmsh.ds_ri) \
        }] )

    csvfile.flush()
